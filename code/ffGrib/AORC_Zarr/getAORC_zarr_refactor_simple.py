#!/usr/bin/env python3.12
# -*- coding: utf-8 -*-
"""
Created on Mon Jun  6 20:07:26 2022

@author: nanette.hosenfeld
"""

# %%


from dask import delayed, compute
import rioxarray
import xarray as xr

import json
from pathlib import Path
import rasterio.features

from rasterio.features import rasterize
# -- 1: imports and setup
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import geopandas as gpd
import dask
import dask.array as da
import zarr
# import s3fs
import fsspec
import rasterio
from shapely.geometry import Point, Polygon, mapping
from sklearn.cluster import DBSCAN
from shapely.ops import unary_union
# from google.colab import drive

# drive.mount('/content/drive')

def ensure_utc_datetime(obj):
    """Force pandas/xarray datetime objects to UTC tz-aware."""
    return pd.to_datetime(obj, utc=True)

# Define the S3 filesystem object.
# The `anon=True` argument should be passed directly to fsspec.get_mapper
# via the storage_options keyword.

# -- 2: configs and constants
# Define file paths and years of interest
AORC_ZARR_PATH = 's3://noaa-nws-aorc-v1-1-1km/'
REPORTS_CSV_PATH = '/home/nanette.hosenfeld/code/ffGrib/lsrData/lsr_filtered_202301010000_202507282359.csv'
BASINS_SHP_PATH = '/home/nanette.hosenfeld/code/ffGrib/basinShapefiles/ffmpBasins_merged_leah_corrected/FFMP_all_102423.shp'
BUFFER_DISTANCE_METERS = 15000  # 15 km
# YEAR = 2023 # Example year
# Define the time window duration for a report (e.g., 12 hours before and after)
TIME_DELTA = pd.Timedelta(hours=12)
keepColumns_basins = ["BASIN_ID","BASIN_TXT","geometry"]# Define the buffer distance for basins in meters
# --- 3. Data Loading and Preparation ---

# doing basins here and then separating becuase the basins take forever to ooad
basins_gdf = gpd.read_file(BASINS_SHP_PATH)
basins_gdf = basins_gdf[keepColumns_basins]
print('basins gdf crs bef', basins_gdf.crs)

basins_gdf = basins_gdf.to_crs("EPSG:4326")  # Ensure CRS is WGS84 (lat/lon)
print('basins gdf crs aft', basins_gdf.crs)
reports_df_new = pd.read_csv(REPORTS_CSV_PATH)

keepColumns_reports = ["VALID","VALID2","LAT","LON","VALID2_datetime","report_id","start_time","end_time","geometry"]

def create_report_id(row):
  """
  Creates a unique and informative report_id for a given row.
  """
  wfo = row['WFO']
  # Format the datetime object directly
  datetime_str = row['VALID2_datetime'].strftime('%m%d%Y%H%M')
  # Get the index of the current row and convert it to a string
  index_str = str(row.name)
  return f"{wfo}-{datetime_str}-{index_str}"





reports_df = pd.read_csv(REPORTS_CSV_PATH)
reports_df["VALID2_datetime"] = pd.to_datetime(reports_df["VALID2"], errors="coerce", utc=True)
reports_df["VALID2_datetime"] = ensure_utc_datetime(reports_df["VALID2_datetime"])

#this is here just for testing speed
reports_df = reports_df[reports_df["VALID2_datetime"].dt.year == 2023]



# reports_df['VALID2_unixTimestamp'] =reports_df['VALID2_datetime'].apply(lambda x: x.timestamp())
reports_df.dropna(subset=['VALID2_datetime'], inplace=True)
reports_df['report_id'] = reports_df.apply(create_report_id, axis=1)
reports_df['start_time'] = reports_df['VALID2_datetime'] - TIME_DELTA
# reports_df['start_time_unixTimestamp'] =reports_df['start_time'].apply(lambda x: x.timestamp())

reports_df['end_time'] = reports_df['VALID2_datetime'] + TIME_DELTA
# reports_df['end_time_unixTimestamp'] =reports_df['end_time'].apply(lambda x: x.timestamp())

# Create GeoDataFrame for reports
reports_gdf = gpd.GeoDataFrame(
    reports_df,
    geometry=gpd.points_from_xy(reports_df['LON'], reports_df['LAT']),
    crs="EPSG:4326"
  )
reports_gdf = reports_gdf[keepColumns_reports]
# print('loading basin shapefile - this is slow because there are like 200,000')

reports_with_basins  = gpd.sjoin(reports_gdf, basins_gdf, how='inner', predicate='within')
unique_basin_ids = reports_with_basins['BASIN_ID'].unique()
unique_report_basins_gdf = basins_gdf[basins_gdf['BASIN_ID'].isin(unique_basin_ids)].copy()
unique_report_basins_gdf['geometry_buffered'] = unique_report_basins_gdf['geometry'].to_crs(3857).buffer(BUFFER_DISTANCE_METERS).to_crs(4326)
unique_report_basins_gdf = unique_report_basins_gdf[['BASIN_ID','geometry_buffered']]
reports_with_buffered_geoms = reports_with_basins.merge(unique_report_basins_gdf,
                                                               on='BASIN_ID',
                                                               suffixes=('_report', '_basin'),
                                                               how='left')
# %%

# Figure out min/max years in the reports
min_year = reports_df["VALID2_datetime"].dt.year.min()
max_year = reports_df["VALID2_datetime"].dt.year.max()

print('min max year', min_year, max_year)

def check_aorc_year_exists(year):
    path = f"{AORC_ZARR_PATH}{year}.zarr"
    fs = fsspec.filesystem("s3", anon=True)
    return fs.exists(path)

years = list(range(min_year, max_year + 1))
available_years = [y for y in years if check_aorc_year_exists(y)]


print("Requested years:", years)
print("Available years:", available_years)


paths = [f"{AORC_ZARR_PATH}{y}.zarr" for y in available_years]

# Open as one continuous dataset
ds = xr.open_mfdataset(
    paths,
    engine="zarr",
    combine="by_coords",
    parallel=True,
    chunks={},  # use dataset’s native chunks
    storage_options={"anon": True}
)
ds = ds.assign_coords(time=pd.to_datetime(ds.time.values, utc=True))
# apcp = ds['APCP_surface']  # already a Dask-backed DataArray
apcp = ds["APCP_surface"].rio.write_crs("EPSG:4326")

# Inspect dataset time attributes to see whether it's stored as epoch seconds or already datetimes
print("time dtype:", ds.time.dtype, "| sample:", ds.time.values[:5], "| attrs:", ds.time.attrs)

print("Performing DBSCAN clustering...")
reports_with_buffered_geoms["VALID2_unix"] = (
    reports_with_buffered_geoms["VALID2_datetime"].astype("int64") // 10**9
)

time_eps = pd.Timedelta(hours=24).total_seconds()
geo_eps = 0.5 #degrees
min_samples = 1
time_clusters = DBSCAN(eps=time_eps, min_samples=min_samples).fit(reports_with_buffered_geoms[['VALID2_unix']])
reports_with_buffered_geoms['time_cluster_id'] = time_clusters.labels_
# reports_with_buffered_geoms['final_cluster_id'] = -1
final_cluster_counter = 0
# noise_df =
#  Perform geographic clustering within each time cluster
reports_with_buffered_geoms['final_cluster_id'] = -1
for time_id in reports_with_buffered_geoms['time_cluster_id'].unique():
    if time_id == -1:
        continue
    time_cluster_df = reports_with_buffered_geoms[reports_with_buffered_geoms['time_cluster_id'] == time_id].copy()
    geo_clusters = DBSCAN(eps=geo_eps, min_samples=min_samples).fit(time_cluster_df[['LAT', 'LON']].values)

    # Add the current counter to the new cluster labels to ensure uniqueness
    # This correctly handles the -1 (noise) labels
    new_labels = geo_clusters.labels_
    print('new labels', new_labels)
    # max_cluster_id = reports_with_buffered_geoms['final_cluster_id'].max()
    num_new_clusters = len(np.unique(new_labels))
    print('num_new_clusters', num_new_clusters)
    print('new labels before inc', new_labels)
    # nonNeglabels = new_labels[new_labels != -1]
    # print('nonNeglabels', nonNeglabels)
    new_labels =new_labels+ final_cluster_counter
    print('new labels after inc', new_labels)
    # Assign the new labels to the main DataFrame
    if len(new_labels)>0:
      reports_with_buffered_geoms.loc[time_cluster_df.index, 'final_cluster_id'] = new_labels
    print('final_cluster_counter ber', final_cluster_counter)
    final_cluster_counter += num_new_clusters
    print(final_cluster_counter)
    print('')


reports_with_buffered_geoms.groupby('final_cluster_id')
#%% okay, now running this with the code suggestions by gpt
print('hhere 206')

def rasterize_polygons_to_grid(polygons, data_slice):
    """Rasterize list of polygons to match data_slice grid."""
    print('rasterizing polygon')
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

    masks = np.stack(masks)  # shape = (n_reports, lat, lon)

    return xr.DataArray(
        masks,
        coords={
            "report": np.arange(len(polygons)),
            "latitude": data_slice.latitude,
            "longitude": data_slice.longitude,
        },
        dims=("report", "latitude", "longitude"),
    )
def summarize_event_precip(ts_one_report):
    """Same as before, returns dict with 1hr, 3hr, 6hr accumulations centered on event max"""
    print('summarzing event precip')
    # import numpy as np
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


@delayed
def process_cluster(cluster_id, cluster_df, ds):
    """Return list of dicts with summary stats for all reports in one cluster."""
    print('processing cluster', cluster_id)
    results = []
    start_time_earliest = cluster_df["start_time"].min()
    end_time_latest = cluster_df["end_time"].max()

    min_lon, min_lat, max_lon, max_lat = cluster_df["geometry_buffered"].total_bounds
    print('slicing data')
    data_slice = ds["APCP_surface"].sel(
        time=slice(start_time_earliest, end_time_latest),
        latitude=slice(min_lat, max_lat),
        longitude=slice(min_lon, max_lon),
    )
    print('data sliced')
    if data_slice.size == 0:
        return [
            {"report_id": rep.report_id, "cluster_id": cluster_id,
             "1hr": np.nan, "3hr": np.nan, "6hr": np.nan, "event_time": None}
            for rep in cluster_df.itertuples()
        ]

    cluster_reports = cluster_df.reset_index(drop=True)
    print('rasterizing')
    mask_da = rasterize_polygons_to_grid(
        cluster_reports["geometry_buffered"], data_slice
    )
    print('expanding')

    expanded = data_slice.expand_dims(report=mask_da.report)
    print('masking')
    masked = expanded.where(mask_da == 1)
    print('masked, now doing coords thing')
    ts = masked.max(dim=["latitude", "longitude"])
    ts = ts.assign_coords(report_id=("report", cluster_reports["report_id"].values))
    print('looping through loops to make stuff')

    for i, rep in enumerate(cluster_reports.itertuples()):
        ts_one = ts.isel(report=i)
        summary = summarize_event_precip(ts_one)
        results.append({
            "report_id": rep.report_id,
            "cluster_id": cluster_id,
            **summary
        })
    print('don with that now returning the resuls')
    return results


# Build all delayed tasks
tasks = []
for cluster_id, cluster_df in reports_with_buffered_geoms.groupby("final_cluster_id"):
    print('cluster id', cluster_id)
    tasks.append(process_cluster(cluster_id, cluster_df, ds))

# Trigger parallel execution
results_nested = compute(*tasks)[0:]  # list of lists
# Flatten
all_results = [item for sublist in results_nested for item in sublist]

results_df = pd.DataFrame(all_results)
# def rasterize_polygons_to_grid(polygons, data_slice):
#     """Rasterize list of polygons to match data_slice grid."""
#     transform = data_slice.rio.transform()
#     out_shape = (len(data_slice.latitude), len(data_slice.longitude))

#     masks = []
#     for poly in polygons:
#         mask = rasterize(
#             [(poly, 1)],
#             out_shape=out_shape,
#             transform=transform,
#             fill=0,
#             dtype="uint8"
#         )
#         masks.append(mask)

#     masks = np.stack(masks)  # shape = (n_reports, lat, lon)

#     return xr.DataArray(
#         masks,
#         coords={
#             "report": np.arange(len(polygons)),
#             "latitude": data_slice.latitude,
#             "longitude": data_slice.longitude,
#         },
#         dims=("report", "latitude", "longitude"),
#     )
# results = []
# tasks = []
# badReports = []
# for cluster_id, cluster_df in reports_with_buffered_geoms.groupby("final_cluster_id"):
#     start_time_earliest = cluster_df["start_time"].min()
#     end_time_latest = cluster_df["end_time"].max()

#     # bounding box from all polygons in cluster
#     min_lon, min_lat, max_lon, max_lat = cluster_df["geometry_buffered"].total_bounds

#     # slice dask-backed array lazily
#     data_slice = ds["APCP_surface"].sel(
#         time=slice(start_time_earliest, end_time_latest),
#         latitude=slice(min_lat, max_lat),
#         longitude=slice(min_lon, max_lon),
#     )

#     if data_slice.size == 0:
#         for _, report in cluster_df.iterrows():
#             badReports.append({"report": report, "cluster_id": cluster_id})
#         continue

#     # rasterize polygons → mask
#     cluster_reports = cluster_df.reset_index(drop=True)
#     mask_da = rasterize_polygons_to_grid(
#         cluster_reports["geometry_buffered"], data_slice
#     )

#     # broadcast + mask
#     expanded = data_slice.expand_dims(report=mask_da.report)
#     masked = expanded.where(mask_da == 1)

#     ts = masked.max(dim=["latitude", "longitude"])  # dims: (report, time)

#     # attach report_id coord
#     ts = ts.assign_coords(report_id=("report", cluster_reports["report_id"].values))

#     # add cluster_id coord (optional, for grouping later)
#     ts = ts.assign_coords(cluster_id=("report", [cluster_id] * len(cluster_reports)))

#     # store as xarray instead of DataFrame
#     results.append(ts)
# print('here now')
# # combine all clusters into one big DataArray
# # if results:
# #     all_ts = xr.concat(results, dim="report")
# # else:
# #     all_ts = xr.DataArray(
# #         [], dims=("report", "time"),
# #         coords={"report_id": [], "time": []}
# #     )

# # # Get transform and shape from the slice
# # transform = data_slice.rio.transform()
# # out_shape = (len(data_slice.latitude), len(data_slice.longitude))

# # # Rasterize all polygons from the cluster
# # mask = rasterize(
# #     [(geom, 1) for geom in cluster_df["geometry_buffered"]],
# #     out_shape=out_shape,
# #     transform=transform,
# #     fill=0,
# #     dtype="uint8"
# # )

# # # Convert mask to DataArray aligned with data_slice
# # mask_da = xr.DataArray(
# #     mask,
# #     coords={"latitude": data_slice.latitude, "longitude": data_slice.longitude},
# #     dims=("latitude", "longitude")
# # )

# # # Apply mask across all timesteps
# # masked = data_slice.where(mask_da == 1)


# # %%
# print('hi')
# ts.values
# # %%

# %%
