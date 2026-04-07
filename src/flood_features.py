"""
Step 2: Flood Risk Feature Extraction
Extract flood hazard, elevation, and terrain features at each property location.
"""

import geopandas as gpd
import numpy as np
import rasterio
from rasterstats import point_query
import osmnx as ox
from shapely.geometry import Point
from shapely.ops import nearest_points
import yaml
import os


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_property_geodata(filepath: str) -> gpd.GeoDataFrame:
    """Load the geocoded property dataset."""
    gdf = gpd.read_parquet(filepath)
    print(f"Loaded {len(gdf):,} geocoded properties")
    return gdf


# ---------------------------------------------------------------------------
# Option A: Extract flood depth from a pre-downloaded GeoTIFF
# ---------------------------------------------------------------------------

def extract_flood_depth_from_raster(
    gdf: gpd.GeoDataFrame,
    raster_path: str,
    column_name: str = "flood_depth_100yr",
) -> gpd.GeoDataFrame:
    """
    Extract flood depth values at each property point from a GeoTIFF raster.
    Download the GloFAS 100-year return period tile for Thailand first.
    """
    values = point_query(gdf, raster_path, interpolate="nearest")
    gdf[column_name] = [v if v is not None else 0.0 for v in values]
    print(f"Extracted {column_name}: mean={gdf[column_name].mean():.2f}m")
    return gdf


# ---------------------------------------------------------------------------
# Option B: Extract flood depth via Google Earth Engine
# ---------------------------------------------------------------------------

def extract_flood_depth_from_gee(
    gdf: gpd.GeoDataFrame,
    return_period: int = 100,
) -> gpd.GeoDataFrame:
    """
    Extract flood depth at property locations using Google Earth Engine.
    Requires: `earthengine authenticate` run beforehand.
    """
    import ee

    ee.Initialize()

    # Load JRC GloFAS flood hazard dataset
    glofas = ee.ImageCollection("JRC/CEMS_GLOFAS/FloodHazard/v2_1")

    # Filter to the desired return period
    # Band naming convention: depth_RP{return_period}
    rp_band = f"depth_RP{return_period}"

    # Get the flood depth image
    flood_image = glofas.select(rp_band).mosaic()

    # Sample at each property location
    points = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point(row.geometry.x, row.geometry.y), {"idx": i})
            for i, row in gdf.iterrows()
        ]
    )

    sampled = flood_image.sampleRegions(
        collection=points, scale=90, geometries=False
    ).getInfo()

    # Map results back
    flood_depths = {f["properties"]["idx"]: f["properties"].get(rp_band, 0.0) for f in sampled["features"]}
    gdf["flood_depth_100yr"] = gdf.index.map(lambda x: flood_depths.get(x, 0.0))

    print(f"GEE extraction complete: {len(flood_depths)} points sampled")
    return gdf


def extract_elevation(
    gdf: gpd.GeoDataFrame,
    dem_raster_path: str = None,
) -> gpd.GeoDataFrame:
    """
    Extract ground elevation at each property location.
    Uses pre-downloaded SRTM DEM raster or falls back to GEE.
    """
    if dem_raster_path and os.path.exists(dem_raster_path):
        values = point_query(gdf, dem_raster_path, interpolate="nearest")
        gdf["elevation_m"] = [v if v is not None else np.nan for v in values]
    else:
        # Fallback: use open-elevation API or GEE
        # TODO: Implement GEE-based elevation extraction
        print("WARNING: No DEM raster provided. Skipping elevation extraction.")
        gdf["elevation_m"] = np.nan

    print(f"Elevation: mean={gdf['elevation_m'].mean():.1f}m")
    return gdf


def compute_hand(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Compute Height Above Nearest Drainage (HAND).
    Simplified: HAND ≈ elevation - nearest waterway elevation.
    For a proper HAND, use a hydrologically conditioned DEM.
    """
    if "elevation_m" in gdf.columns and "nearest_waterway_elev" in gdf.columns:
        gdf["hand_m"] = gdf["elevation_m"] - gdf["nearest_waterway_elev"]
    else:
        # Simplified proxy: just use elevation relative to city median
        median_elev = gdf["elevation_m"].median()
        gdf["hand_m"] = gdf["elevation_m"] - median_elev

    print(f"HAND: mean={gdf['hand_m'].mean():.1f}m, std={gdf['hand_m'].std():.1f}m")
    return gdf


def compute_distance_to_waterways(
    gdf: gpd.GeoDataFrame,
    config: dict,
) -> gpd.GeoDataFrame:
    """
    Compute distance from each property to the nearest waterway
    using OpenStreetMap data via osmnx.
    """
    bbox = config["study_area"]["bbox"]

    # Download waterway network from OSM
    print("Downloading waterway data from OpenStreetMap...")
    tags = config["data"]["waterways"]["osm_tags"]

    try:
        waterways = ox.features_from_bbox(
            bbox=[bbox["north"], bbox["south"], bbox["east"], bbox["west"]],
            tags=tags,
        )
        print(f"Downloaded {len(waterways)} waterway features")

        # Project to UTM for accurate distance calculation
        projected_crs = config["study_area"]["projected_crs"]
        gdf_proj = gdf.to_crs(projected_crs)
        waterways_proj = waterways.to_crs(projected_crs)

        # Merge all waterway geometries into one
        waterway_union = waterways_proj.geometry.unary_union

        # Compute distance for each property
        gdf["distance_to_waterway_m"] = gdf_proj.geometry.apply(
            lambda pt: pt.distance(waterway_union)
        )

        print(
            f"Distance to waterway: mean={gdf['distance_to_waterway_m'].mean():.0f}m, "
            f"median={gdf['distance_to_waterway_m'].median():.0f}m"
        )

    except Exception as e:
        print(f"WARNING: Failed to download waterways: {e}")
        gdf["distance_to_waterway_m"] = np.nan

    return gdf


def create_flood_zone_binary(
    gdf: gpd.GeoDataFrame,
    depth_threshold: float = 0.0,
) -> gpd.GeoDataFrame:
    """Binary flag: is this property in a flood zone?"""
    gdf["flood_zone_binary"] = (gdf["flood_depth_100yr"] > depth_threshold).astype(int)
    pct = gdf["flood_zone_binary"].mean() * 100
    print(f"Properties in flood zone: {pct:.1f}%")
    return gdf


def run_flood_feature_pipeline(config: dict) -> gpd.GeoDataFrame:
    """Execute the full flood feature extraction pipeline."""
    # Load geocoded properties
    input_path = config["data"]["property"]["processed_path"]
    gdf = load_property_geodata(input_path)

    # Extract flood depth (choose Option A or B)
    # Option A: from pre-downloaded raster
    # gdf = extract_flood_depth_from_raster(gdf, "data/raw/glofas_bangkok_100yr.tif")

    # Option B: from Google Earth Engine
    gdf = extract_flood_depth_from_gee(gdf, return_period=100)

    # Extract elevation
    gdf = extract_elevation(gdf)

    # Compute HAND
    gdf = compute_hand(gdf)

    # Distance to waterways
    gdf = compute_distance_to_waterways(gdf, config)

    # Binary flood zone flag
    gdf = create_flood_zone_binary(gdf)

    # Save
    output_path = config["data"]["flood"]["processed_path"]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    gdf.to_parquet(output_path)
    print(f"\nSaved flood-enriched data to {output_path}")

    return gdf


if __name__ == "__main__":
    config = load_config()
    gdf = run_flood_feature_pipeline(config)
    print(f"\nFinal dataset: {len(gdf):,} properties with flood features")
    print(f"Flood features: {[c for c in gdf.columns if 'flood' in c or 'elev' in c or 'hand' in c or 'waterway' in c]}")
