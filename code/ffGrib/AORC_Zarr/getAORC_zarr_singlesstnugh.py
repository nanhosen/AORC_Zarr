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

def ensure_utc_datetime(obj):
    """Force pandas/xarray datetime objects to UTC tz-aware."""
    return pd.to_datetime(obj, utc=True)
def create_report_id(row):
    wfo = row["WFO"]
    datetime_str = row["VALID2_datetime"].strftime("%m%d%Y%H%M")
    index_str = str(row.name)
    return f"{wfo}-{datetime_str}-{index_str}"
def check_aorc_year_exists(year):
    path = f"{AORC_ZARR_PATH}{year}.zarr"
    fs = fsspec.filesystem("s3", anon=True)
    return fs.exists(path)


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
#%%
print(reports_with_buffered_geoms)
# %%
cluster_df = reports_with_buffered_geoms.copy()
start_time_earliest = cluster_df["start_time"].min()
end_time_latest = cluster_df["end_time"].max()
min_lon, min_lat, max_lon, max_lat = cluster_df["geometry_buffered"].total_bounds
# %%
print(min_lon, min_lat, max_lon, max_lat)
# %%
data_slice = apcp.sel(
        time=slice(start_time_earliest, end_time_latest),
        latitude=slice(min_lat, max_lat),
        longitude=slice(min_lon, max_lon),
    )

# print(type(data_slice))

transform = data_slice.rio.transform()
out_shape = (len(data_slice.latitude), len(data_slice.longitude))

masks = []
polygons = cluster_df["geometry_buffered"]
for poly in polygons:
    mask = rasterize(
        [(poly,1)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype='uint8',
        all_touched=True
    )
    masks.append(mask)
print('done',np.unique(masks[0],return_counts=True))

xrDatar = xr.DataArray(
    np.stack(masks),
    coords = {
        "report":np.arange(len(polygons)),
        "latitude":data_slice.latitude,
        "longitude":data_slice.longitude
    },
    dims=("report","latitude","longitude")
)
print(xrDatar)

# %%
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

results = []
for mask in masks:
    masked = data_slice.where(mask == 1)
    ts_one = masked.max(dim=["latitude", "longitude"])
    summary = summarize_event_precip(ts_one)
    print(summary)
    # results.append({"report_id": rep.report_id, "cluster_id": cluster_id, **summary})
  # values = ts_one.values
  # times = ts_one.time.values
  # print('values', values)

# 5. Summarize the results for the report
# summary = summarize_event_precip(ts_one)# %%

# %%
print(mask)

# %%
