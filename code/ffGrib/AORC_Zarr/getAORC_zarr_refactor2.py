#!/usr/bin/env python3.12
# -*- coding: utf-8 -*-
"""
Created on Mon Jun  6 20:07:26 2022

@author: nanette.hosenfeld
"""

# %% Imports
import dask
from dask import delayed, compute
import rioxarray
import xarray as xr
from dask.distributed import Client, LocalCluster
import json
from pathlib import Path
import rasterio.features
from rasterio.features import rasterize

import os
from datetime import datetime, timedelta
import time
import numpy as np
import pandas as pd
import geopandas as gpd
import dask
import dask.array as da
import zarr
import fsspec
import rasterio
from shapely.geometry import Point, Polygon, mapping
from sklearn.cluster import DBSCAN
from shapely.ops import unary_union
# from dask.distributed import performance_report

from dask.diagnostics import ProgressBar



def ensure_utc_datetime(obj):
    """Force pandas/xarray datetime objects to UTC tz-aware."""
    return pd.to_datetime(obj, utc=True)


# -- 2: configs and constants
AORC_ZARR_PATH = "s3://noaa-nws-aorc-v1-1-1km/"
REPORTS_CSV_PATH = "/home/nanette.hosenfeld/code/ffGrib/lsrData/lsr_filtered_subset_202301010000_202507282359.csv"
BASINS_SHP_PATH = "/home/nanette.hosenfeld/code/ffGrib/basinShapefiles/ffmpBasins_merged_leah_corrected/FFMP_all_102423.shp"
BUFFER_DISTANCE_METERS = 15000  # 15 km
TIME_DELTA = pd.Timedelta(hours=12)

keepColumns_basins = ["BASIN_ID", "BASIN_TXT", "geometry"]
keepColumns_reports = [
    "VALID",
    "VALID2",
    "LAT",
    "LON",
    "VALID2_datetime",
    "report_id",
    "start_time",
    "end_time",
    "geometry",
]


def create_report_id(row):
    wfo = row["WFO"]
    datetime_str = row["VALID2_datetime"].strftime("%m%d%Y%H%M")
    index_str = str(row.name)
    return f"{wfo}-{datetime_str}-{index_str}"

def inspect_variable(da: xr.DataArray, name="variable"):
    print(f"\n--- Inspecting {name} ---")
    print("Attributes:", da.attrs)
    print("Encoding:", da.encoding)
    scale = da.encoding.get("scale_factor", 1.0)
    offset = da.encoding.get("add_offset", 0.0)
    fill_value = da.encoding.get("_FillValue", None)
    units = da.attrs.get("units", "unknown")
    print(f"scale_factor: {scale}, add_offset: {offset}, _FillValue: {fill_value}")
    print(f"Units: {units}")
    if fill_value is not None:
        da = da.where(da != fill_value)
    return da
def check_aorc_year_exists(year):
    path = f"{AORC_ZARR_PATH}{year}.zarr"
    fs = fsspec.filesystem("s3", anon=True)
    return fs.exists(path)
# --- Helpers ---
def rasterize_polygons_to_grid(polygons, data_slice):
    """Rasterize polygons onto data_slice grid."""
    transform = data_slice.rio.transform()
    out_shape = (len(data_slice.latitude), len(data_slice.longitude))

    masks = []
    for poly in polygons:
        mask = rasterize(
            [(poly, 1)],
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype="uint8"
        )
        masks.append(mask)

    return xr.DataArray(
        np.stack(masks),
        coords={
            "report": np.arange(len(polygons)),
            "latitude": data_slice.latitude,
            "longitude": data_slice.longitude,
        },
        dims=("report", "latitude", "longitude"),
    )

def summarize_event_precip(ts_one_report):
    """Summarize 1hr, 3hr, 6hr accumulations around max."""
    values = ts_one_report.values
    times = ts_one_report.time.values

    if len(values) == 0:
        return {"1hr": np.nan, "3hr": np.nan, "6hr": np.nan, "event_time": None}

    event_idx = int(np.nanargmax(values))
    event_max = values[event_idx]

    accum_1hr = event_max
    accum_3hr = values[max(event_idx - 1, 0):min(event_idx + 2, len(values))].sum()
    accum_6hr = values[max(event_idx - 3, 0):min(event_idx + 3, len(values))].sum()

    return {
        "1hr": float(accum_1hr),
        "3hr": float(accum_3hr),
        "6hr": float(accum_6hr),
        "event_time": pd.to_datetime(times[event_idx])
    }
import time
@delayed
def process_cluster(cluster_id, cluster_df, apcp):
    """Process one cluster and return summaries for all reports."""
    print(f"--> Processing cluster {cluster_id} with {len(cluster_df)} reports.")
    t0 = time.time()

    # 1. Get a single data slice for the entire cluster's bounds
    start_time_earliest = cluster_df["start_time"].min()
    end_time_latest = cluster_df["end_time"].max()
    min_lon, min_lat, max_lon, max_lat = cluster_df["geometry_buffered"].total_bounds

    data_slice = apcp.sel(
        time=slice(start_time_earliest, end_time_latest),
        latitude=slice(max_lat, min_lat), # Use max_lat, min_lat for descending coordinates
        longitude=slice(min_lon, max_lon),
    ).load() # Load the small slice into memory to speed up repeated access

    print(f"    Cluster {cluster_id}: Data slice loaded in {time.time() - t0:.2f}s. Size: {data_slice.nbytes / 1e6:.2f} MB")

    if data_slice.size == 0:
        print(f"    Cluster {cluster_id}: No data found in slice.")
        return [
            {"report_id": rep.report_id, "cluster_id": cluster_id,
             "1hr": np.nan, "3hr": np.nan, "6hr": np.nan, "event_time": None}
            for rep in cluster_df.itertuples()
        ]

    results = []
    transform = data_slice.rio.transform()
    out_shape = (len(data_slice.latitude), len(data_slice.longitude))

    # 2. Loop through each report in the cluster
    for rep in cluster_df.itertuples():
        t_rep = time.time()
        
        # 3. Create a mask for just this one report
        mask = rasterize(
            [(rep.geometry_buffered, 1)],
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype="uint8"
        )
        
        # 4. Apply the mask and get the max precip time series
        # This is much more memory-efficient than expand_dims
        ts_one = data_slice.where(mask == 1).max(dim=["latitude", "longitude"])
        
        # 5. Summarize the results for the report
        summary = summarize_event_precip(ts_one)
        results.append({"report_id": rep.report_id, "cluster_id": cluster_id, **summary})
        # print(f"        Report {rep.report_id} processed in {time.time() - t_rep:.2f}s")

    print(f"<-- Finished cluster {cluster_id} in {time.time() - t0:.2f}s.")
    return results


if __name__ == '__main__':
    # Initialize Dask client
    cluster = LocalCluster(
        n_workers=4,
        threads_per_worker=2,
        memory_limit='4GB'
    )
    client = Client(cluster)

    # --- 3. Data Loading and Preparation ---

    print("📂 Loading basin shapefile...")
    basins_gdf = gpd.read_file(BASINS_SHP_PATH)
    basins_gdf = basins_gdf[keepColumns_basins]
    print("✅ Basins loaded. CRS:", basins_gdf.crs)

    basins_gdf = basins_gdf.to_crs("EPSG:4326")
    print("🌍 Reprojected basins to WGS84 (EPSG:4326)")

    print("📂 Loading reports CSV...")
    reports_df = pd.read_csv(REPORTS_CSV_PATH)
    reports_df["VALID2_datetime"] = pd.to_datetime(reports_df["VALID2"], errors="coerce", utc=True)
    reports_df["VALID2_datetime"] = ensure_utc_datetime(reports_df["VALID2_datetime"])
    reports_df.dropna(subset=["VALID2_datetime"], inplace=True)
    print(f"✅ Loaded {len(reports_df)} total reports")


    reports_df["report_id"] = reports_df.apply(create_report_id, axis=1)
    reports_df["start_time"] = reports_df["VALID2_datetime"] - TIME_DELTA
    reports_df["end_time"] = reports_df["VALID2_datetime"] + TIME_DELTA

    reports_gdf = gpd.GeoDataFrame(
        reports_df,
        geometry=gpd.points_from_xy(reports_df["LON"], reports_df["LAT"]),
        crs="EPSG:4326",
    )
    reports_gdf = reports_gdf[keepColumns_reports]
    print("🗺️ Converted reports to GeoDataFrame")

    print("🔗 Spatial join: matching reports to basins...")
    reports_with_basins = gpd.sjoin(reports_gdf, basins_gdf, how="inner", predicate="within")
    print(f"✅ {len(reports_with_basins)} reports matched to basins")

    unique_basin_ids = reports_with_basins["BASIN_ID"].unique()
    unique_report_basins_gdf = basins_gdf[basins_gdf["BASIN_ID"].isin(unique_basin_ids)].copy()
    unique_report_basins_gdf["geometry_buffered"] = (
        unique_report_basins_gdf["geometry"]
        .to_crs(3857)
        .buffer(BUFFER_DISTANCE_METERS)
        .to_crs(4326)
    )
    unique_report_basins_gdf = unique_report_basins_gdf[["BASIN_ID", "geometry_buffered"]]
    reports_with_buffered_geoms = reports_with_basins.merge(
        unique_report_basins_gdf,
        on="BASIN_ID",
        suffixes=("_report", "_basin"),
        how="left",
    )

    print("📅 Determining min/max years in reports...")
    min_year = reports_df["VALID2_datetime"].dt.year.min()
    max_year = reports_df["VALID2_datetime"].dt.year.max()
    print(f"✅ Reports span years {min_year} → {max_year}")


    years = list(range(min_year, max_year + 1))
    available_years = [y for y in years if check_aorc_year_exists(y)]
    print("📂 Requested years:", years)
    print("✅ Available years:", available_years)

    paths = [f"{AORC_ZARR_PATH}{y}.zarr" for y in available_years]

    print("📂 Opening AORC Zarr datasets...")
    ds = xr.open_mfdataset(
        paths,
        engine="zarr",
        combine="by_coords",
        parallel=True,
        chunks={},  # use dataset’s native chunks
        storage_options={"anon": True, "max_concurrency": 20} 
    )
    ds = ds.assign_coords(time=pd.to_datetime(ds.time.values, utc=True))



    # Inspect, clean, set CRS, rechunk, convert mm → inches
    apcp = inspect_variable(ds["APCP_surface"], "APCP_surface").rio.write_crs("EPSG:4326")
    apcp = apcp.chunk({"time": 24})
    MM_TO_INCH = 1.0 / 25.4
    apcp = apcp * MM_TO_INCH
    apcp.attrs["units"] = "inches"
    print("✅ AORC dataset ready. Time dtype:", ds.time.dtype, "| APCP units:", apcp.attrs.get("units"))

    # --- Clustering ---
    print("🔎 Performing DBSCAN clustering...")
    reports_with_buffered_geoms["VALID2_unix"] = (
        reports_with_buffered_geoms["VALID2_datetime"].astype("int64") // 10**9
    )

    time_eps = pd.Timedelta(hours=24).total_seconds()
    geo_eps = 0.5  # degrees
    min_samples = 1

    time_clusters = DBSCAN(eps=time_eps, min_samples=min_samples).fit(
        reports_with_buffered_geoms[["VALID2_unix"]]
    )
    reports_with_buffered_geoms["time_cluster_id"] = time_clusters.labels_

    final_cluster_counter = 0
    reports_with_buffered_geoms["final_cluster_id"] = -1

    for time_id in reports_with_buffered_geoms["time_cluster_id"].unique():
        if time_id == -1:
            continue
        time_cluster_df = reports_with_buffered_geoms[
            reports_with_buffered_geoms["time_cluster_id"] == time_id
        ].copy()
        geo_clusters = DBSCAN(eps=geo_eps, min_samples=min_samples).fit(
            time_cluster_df[["LAT", "LON"]].values
        )
        new_labels = geo_clusters.labels_
        num_new_clusters = len(np.unique(new_labels))
        new_labels = new_labels + final_cluster_counter
        if len(new_labels) > 0:
            reports_with_buffered_geoms.loc[
                time_cluster_df.index, "final_cluster_id"
            ] = new_labels
        final_cluster_counter += num_new_clusters

    print(f"✅ Finished clustering. {final_cluster_counter} clusters created.")
    print("🚀 Ready to process clusters with Dask")



    # --- Build Dask tasks ---
    print("🧮 Building Dask tasks for clusters...")

    all_clusters = list(reports_with_buffered_geoms.groupby("final_cluster_id"))
    n_clusters = len(all_clusters)
    print(f"   Found {n_clusters} clusters total")

    tasks = []
    for cluster_id, cluster_df in all_clusters:
        print('processing cluster', cluster_id)
        if cluster_id == -1: continue # Skip un-clustered points
        tasks.append(process_cluster(cluster_id, cluster_df, apcp))

    print(f"🚀 Computing {len(tasks)} tasks...")
    with ProgressBar():
        results_list = compute(*tasks)

    print("✅ All clusters processed. Consolidating results...")
    final_df = pd.DataFrame([item for sublist in results_list for item in sublist])
    
    output_path = "final_results.csv"
    final_df.to_csv(output_path, index=False)
    print(f"💾 Results saved to {output_path}")

    client.close()