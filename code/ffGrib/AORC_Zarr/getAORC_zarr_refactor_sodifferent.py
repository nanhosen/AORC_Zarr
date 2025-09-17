#!/usr/bin/env python3.12
# -*- coding: utf-8 -*-
"""
A new, grid-centric approach to efficiently extract AORC data for LSR reports.
This method identifies all necessary grid cells first, extracts their time series
in a single pass, and then performs analysis in-memory for maximum speed.
"""

# %% Imports
import time
import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
import rioxarray
import fsspec
from shapely.geometry import box

# --- 1. Configuration ---
AORC_ZARR_PATH = "s3://noaa-nws-aorc-v1-1-1km/"
REPORTS_CSV_PATH = "/home/nanette.hosenfeld/code/ffGrib/lsrData/lsr_filtered_202301010000_202507282359.csv"
BASINS_SHP_PATH = "/home/nanette.hosenfeld/code/ffGrib/basinShapefiles/ffmpBasins_merged_leah_corrected/FFMP_all_102423.shp"
BUFFER_DISTANCE_METERS = 15000  # 15 km
TIME_DELTA = pd.Timedelta(hours=12)
OUTPUT_CSV_PATH = "final_results_fast.csv"

def summarize_event_precip(ts_one_report):
    """Summarize 1hr, 3hr, 6hr accumulations around max."""
    if ts_one_report is None or ts_one_report.empty:
        return {"1hr": np.nan, "3hr": np.nan, "6hr": np.nan, "event_time": None}

    event_idx = ts_one_report['precip_in'].idxmax()
    event_max_val = ts_one_report.loc[event_idx, 'precip_in']
    
    # Get values for 3hr and 6hr windows around the event time
    event_time = ts_one_report.loc[event_idx, 'time']
    three_hour_window = ts_one_report[
        (ts_one_report['time'] >= event_time - pd.Timedelta(hours=1)) &
        (ts_one_report['time'] <= event_time + pd.Timedelta(hours=1))
    ]
    six_hour_window = ts_one_report[
        (ts_one_report['time'] >= event_time - pd.Timedelta(hours=2)) &
        (ts_one_report['time'] <= event_time + pd.Timedelta(hours=3))
    ]

    return {
        "1hr": float(event_max_val),
        "3hr": float(three_hour_window['precip_in'].sum()),
        "6hr": float(six_hour_window['precip_in'].sum()),
        "event_time": event_time
    }

def run_analysis():
    """Main function to execute the grid-centric workflow."""
    t_start = time.time()

    # --- 2. Load and Prepare Report/Basin Geometries ---
    print("STEP 1: Loading and preparing geometries...")
    
    # Load reports
    reports_df = pd.read_csv(REPORTS_CSV_PATH)
    reports_df["VALID2_datetime"] = pd.to_datetime(reports_df["VALID2"], errors="coerce", utc=True)
    reports_df.dropna(subset=["VALID2_datetime"], inplace=True)
    reports_df["report_id"] = reports_df.apply(lambda row: f"{row['WFO']}-{row['VALID2_datetime'].strftime('%m%d%Y%H%M')}-{row.name}", axis=1)
    reports_df["start_time"] = reports_df["VALID2_datetime"] - TIME_DELTA
    reports_df["end_time"] = reports_df["VALID2_datetime"] + TIME_DELTA
    
    reports_gdf = gpd.GeoDataFrame(
        reports_df,
        geometry=gpd.points_from_xy(reports_df["LON"], reports_df["LAT"]),
        crs="EPSG:4326",
    )

    # Load and buffer basins
    basins_gdf = gpd.read_file(BASINS_SHP_PATH).to_crs("EPSG:4326")
    reports_with_basins = gpd.sjoin(reports_gdf, basins_gdf, how="inner", predicate="within")
    
    unique_basin_ids = reports_with_basins["BASIN_ID"].unique()
    unique_basins_gdf = basins_gdf[basins_gdf["BASIN_ID"].isin(unique_basin_ids)].copy()
    unique_basins_gdf["geometry"] = unique_basins_gdf.to_crs(3857).buffer(BUFFER_DISTANCE_METERS).to_crs(4326)
    
    # Create a final lookup of report_id to its buffered basin geometry
    report_to_basin_geom = reports_with_basins.merge(
        unique_basins_gdf[['BASIN_ID', 'geometry']], on='BASIN_ID'
    ).set_index('report_id')['geometry']
    
    print(f"   ...done in {time.time() - t_start:.2f}s. Found {len(report_to_basin_geom)} reports in basins.")

    # --- 3. Open AORC Data and Identify Grid Cells ---
    print("\nSTEP 2: Identifying relevant grid cells from AORC data...")
    t1 = time.time()
    
    min_year = reports_df["VALID2_datetime"].dt.year.min()
    max_year = reports_df["VALID2_datetime"].dt.year.max()
    paths = [f"{AORC_ZARR_PATH}{y}.zarr" for y in range(min_year, max_year + 1)]
    
    ds = xr.open_mfdataset(paths, engine="zarr", combine="by_coords", parallel=True, chunks={})
    apcp = ds["APCP_surface"].rio.write_crs("EPSG:4326")

    # Get the total bounds of all basin geometries
    total_bounds = report_to_basin_geom.unary_union.bounds
    min_lon, min_lat, max_lon, max_lat = total_bounds

    # Slice the grid to this total bounding box
    grid_slice = apcp.sel(longitude=slice(min_lon, max_lon), latitude=slice(max_lat, min_lat))
    
    # Find which grid cells intersect with our basin geometries
    grid_cells_gdf = gpd.GeoDataFrame(
        geometry=[box(x, y, x, y) for y, x in np.ndindex(grid_slice.shape[1:])],
        crs="EPSG:4326"
    )
    grid_cells_gdf['lon'] = grid_slice.longitude.values.flatten()
    grid_cells_gdf['lat'] = grid_slice.latitude.values.flatten()

    # This is the key spatial join to find relevant cells
    relevant_cells = gpd.sjoin(grid_cells_gdf, gpd.GeoDataFrame(geometry=report_to_basin_geom.values), how="inner", predicate="intersects")
    unique_cells = relevant_cells[['lon', 'lat']].drop_duplicates()
    
    # Create DataArrays of the coordinates to select
    lons_to_select = xr.DataArray(unique_cells['lon'], dims="points")
    lats_to_select = xr.DataArray(unique_cells['lat'], dims="points")
    print(f"   ...done in {time.time() - t1:.2f}s. Found {len(unique_cells)} unique grid cells to extract.")

    # --- 4. Extract Time Series Data in a Single Pass ---
    print("\nSTEP 3: Extracting time series for all cells (this is the main data operation)...")
    t2 = time.time()
    
    # This single operation extracts all data we need.
    # It's much faster than slicing for each report.
    extracted_data = apcp.sel(longitude=lons_to_select, latitude=lats_to_select, method="nearest").load()
    
    # Convert to inches and a clean DataFrame
    MM_TO_INCH = 1.0 / 25.4
    extracted_df = (extracted_data * MM_TO_INCH).to_dataframe(name="precip_in").reset_index()
    print(f"   ...done in {time.time() - t2:.2f}s. Data loaded into memory.")

    # --- 5. Process Results In-Memory ---
    print("\nSTEP 4: Analyzing data and generating final report...")
    t3 = time.time()
    
    final_results = []
    # Iterate through each report
    for report_id, basin_geom in report_to_basin_geom.items():
        report_info = reports_df.loc[reports_df['report_id'] == report_id].iloc[0]
        
        # Find which of our extracted cells fall within this report's basin
        min_lon, min_lat, max_lon, max_lat = basin_geom.bounds
        
        # Filter the already-loaded data. This is very fast.
        relevant_points_df = extracted_df[
            (extracted_df['longitude'] >= min_lon) & (extracted_df['longitude'] <= max_lon) &
            (extracted_df['latitude'] >= min_lat) & (extracted_df['latitude'] <= max_lat) &
            (extracted_df['time'] >= report_info['start_time']) &
            (extracted_df['time'] <= report_info['end_time'])
        ]
        
        # Get the max precipitation across all points in the basin for each hour
        if not relevant_points_df.empty:
            max_precip_timeseries = relevant_points_df.groupby('time').max().reset_index()
            summary = summarize_event_precip(max_precip_timeseries)
            final_results.append({"report_id": report_id, **summary})
        else:
            final_results.append({"report_id": report_id, "1hr": np.nan, "3hr": np.nan, "6hr": np.nan, "event_time": None})

    final_df = pd.DataFrame(final_results)
    print(f"   ...done in {time.time() - t3:.2f}s.")

    # --- 6. Save Output ---
    final_df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"\n✅ Success! Analysis complete in {time.time() - t_start:.2f}s.")
    print(f"💾 Results saved to {OUTPUT_CSV_PATH}")

if __name__ == '__main__':
    run_analysis()