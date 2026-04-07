"""
Step 1: Data Ingestion & Geocoding
Load property data, clean, geocode, and produce a geo-referenced dataset.
"""

import pandas as pd
import geopandas as gpd
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from shapely.geometry import Point
import yaml
import os


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load project configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_property_data(filepath: str) -> pd.DataFrame:
    """
    Load raw property listing data from CSV.
    Source: DDProperty Thailand dataset (Kaggle).
    """
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df):,} property listings")
    return df


def filter_bangkok(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Filter listings to Bangkok metropolitan area.
    Adjust column names based on actual dataset schema.
    """
    # TODO: Inspect actual column names from Kaggle dataset and update
    # Expected columns: province/location, price, area, bedrooms, etc.

    # Filter by Bangkok province/region
    # bangkok_df = df[df["province"].str.contains("Bangkok", case=False, na=False)]

    # Placeholder — update after inspecting data
    bangkok_df = df.copy()
    print(f"Filtered to {len(bangkok_df):,} Bangkok listings")
    return bangkok_df


def clean_property_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean property listings:
    - Remove duplicates
    - Handle missing values
    - Normalize price to THB per sqm
    - Parse numeric columns
    """
    df = df.drop_duplicates()

    # TODO: Adapt column names to actual dataset schema
    # Example cleaning steps:
    # df["price"] = pd.to_numeric(df["price"], errors="coerce")
    # df["floor_area_sqm"] = pd.to_numeric(df["floor_area_sqm"], errors="coerce")
    # df = df.dropna(subset=["price", "floor_area_sqm"])
    # df = df[df["floor_area_sqm"] > 0]
    # df["price_per_sqm"] = df["price"] / df["floor_area_sqm"]

    print(f"Cleaned dataset: {len(df):,} listings")
    return df


def geocode_locations(
    df: pd.DataFrame,
    location_col: str = "district",
    suffix: str = ", Bangkok, Thailand",
) -> pd.DataFrame:
    """
    Geocode location names to lat/lon using Nominatim.
    Rate-limited to respect OSM usage policy.
    """
    geolocator = Nominatim(user_agent="property-flood-analysis")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1.0)

    # Get unique locations to minimize API calls
    unique_locations = df[location_col].dropna().unique()
    print(f"Geocoding {len(unique_locations)} unique locations...")

    location_coords = {}
    for loc in unique_locations:
        try:
            result = geocode(f"{loc}{suffix}")
            if result:
                location_coords[loc] = (result.latitude, result.longitude)
        except Exception as e:
            print(f"  Failed to geocode '{loc}': {e}")

    # Map coordinates back to dataframe
    df["latitude"] = df[location_col].map(
        lambda x: location_coords.get(x, (None, None))[0]
    )
    df["longitude"] = df[location_col].map(
        lambda x: location_coords.get(x, (None, None))[1]
    )

    geocoded = df.dropna(subset=["latitude", "longitude"])
    print(f"Successfully geocoded {len(geocoded):,} / {len(df):,} listings")
    return geocoded


def to_geodataframe(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Convert DataFrame with lat/lon to GeoDataFrame."""
    geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    return gdf


def run_ingestion_pipeline(config: dict) -> gpd.GeoDataFrame:
    """Execute the full data ingestion pipeline."""
    # Load
    raw_path = config["data"]["property"]["raw_path"]
    df = load_property_data(raw_path)

    # Filter to Bangkok
    df = filter_bangkok(df, config)

    # Clean
    df = clean_property_data(df)

    # Geocode
    df = geocode_locations(df)

    # Convert to GeoDataFrame
    gdf = to_geodataframe(df)

    # Save
    output_path = config["data"]["property"]["processed_path"]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    gdf.to_parquet(output_path)
    print(f"Saved processed data to {output_path}")

    return gdf


if __name__ == "__main__":
    config = load_config()
    gdf = run_ingestion_pipeline(config)
    print(f"\nFinal dataset: {len(gdf):,} geo-referenced properties")
    print(f"Columns: {list(gdf.columns)}")
