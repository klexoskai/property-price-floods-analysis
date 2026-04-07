"""
Step 4: Kepler.gl Visualization
Build interactive map overlaying property prices with flood risk.
"""

import geopandas as gpd
import pandas as pd
from keplergl import KeplerGl
import yaml
import os
import json


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_scored_data(filepath: str = "data/processed/bangkok_scored.parquet") -> gpd.GeoDataFrame:
    """Load the scored property dataset."""
    gdf = gpd.read_parquet(filepath)
    print(f"Loaded {len(gdf):,} scored properties")
    return gdf


def prepare_kepler_data(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Prepare data for Kepler.gl.
    Kepler works best with a flat DataFrame with lat/lon columns.
    """
    df = gdf.copy()

    # Ensure lat/lon columns exist
    if "latitude" not in df.columns:
        df["latitude"] = df.geometry.y
    if "longitude" not in df.columns:
        df["longitude"] = df.geometry.x

    # Drop geometry column (Kepler uses lat/lon directly)
    if "geometry" in df.columns:
        df = df.drop(columns=["geometry"])

    # Convert categorical columns to strings for Kepler
    for col in df.select_dtypes(include=["category"]).columns:
        df[col] = df[col].astype(str)

    return df


def build_kepler_config(config: dict) -> dict:
    """
    Build Kepler.gl map configuration.
    Defines layers, colors, tooltips, and map state.
    """
    viz = config["visualization"]

    kepler_config = {
        "version": "v1",
        "config": {
            "visState": {
                "filters": [],
                "layers": [
                    # Layer 1: Property prices (point layer)
                    {
                        "id": "property_prices",
                        "type": "point",
                        "config": {
                            "dataId": "properties",
                            "label": "Property Prices",
                            "color": [255, 203, 153],
                            "highlightColor": [252, 242, 26, 255],
                            "columns": {
                                "lat": "latitude",
                                "lng": "longitude",
                            },
                            "isVisible": True,
                            "visConfig": {
                                "radius": 8,
                                "fixedRadius": False,
                                "opacity": 0.7,
                                "outline": False,
                                "colorRange": {
                                    "name": "Uber Viz Sequential 4",
                                    "type": "sequential",
                                    "category": "Uber",
                                    "colors": [
                                        "#E6FAFA",
                                        "#AAD7DA",
                                        "#65B3BA",
                                        "#009B9E",
                                    ],
                                },
                                "radiusRange": [2, 20],
                            },
                            "colorField": {
                                "name": "price_per_sqm",
                                "type": "real",
                            },
                        },
                    },
                    # Layer 2: Flood risk (heatmap layer)
                    {
                        "id": "flood_risk",
                        "type": "heatmap",
                        "config": {
                            "dataId": "properties",
                            "label": "Flood Risk Heatmap",
                            "columns": {
                                "lat": "latitude",
                                "lng": "longitude",
                            },
                            "isVisible": True,
                            "visConfig": {
                                "opacity": 0.5,
                                "colorRange": {
                                    "name": "Uber Viz Sequential Blue",
                                    "type": "sequential",
                                    "category": "Uber",
                                    "colors": [
                                        "#E8F1F2",
                                        "#B4D5D9",
                                        "#7EB8C0",
                                        "#3B9BA7",
                                        "#00808E",
                                    ],
                                },
                                "radius": 25,
                            },
                            "weightField": {
                                "name": "flood_depth_100yr",
                                "type": "real",
                            },
                        },
                    },
                    # Layer 3: Opportunity zones (hexbin)
                    {
                        "id": "opportunity_zones",
                        "type": "hexagonId",
                        "config": {
                            "dataId": "properties",
                            "label": "Opportunity Zones",
                            "isVisible": False,  # Toggle on manually
                        },
                    },
                ],
                "interactionConfig": {
                    "tooltip": {
                        "fieldsToShow": {
                            "properties": [
                                {"name": "price_per_sqm", "format": ",.0f"},
                                {"name": "flood_depth_100yr", "format": ".2f"},
                                {"name": "elevation_m", "format": ".1f"},
                                {"name": "distance_to_waterway_m", "format": ",.0f"},
                                {"name": "opportunity_score", "format": ".2f"},
                                {"name": "opportunity_zone", "format": None},
                                {"name": "district", "format": None},
                            ]
                        },
                        "enabled": True,
                    },
                    "brush": {"size": 0.5, "enabled": False},
                },
            },
            "mapState": {
                "bearing": 0,
                "latitude": viz["kepler"]["center_lat"],
                "longitude": viz["kepler"]["center_lon"],
                "zoom": viz["kepler"]["zoom"],
                "pitch": 0,
                "dragRotate": False,
            },
            "mapStyle": {
                "styleType": viz["kepler"]["map_style"],
            },
        },
    }

    return kepler_config


def create_kepler_map(
    gdf: gpd.GeoDataFrame,
    config: dict,
) -> KeplerGl:
    """Create the Kepler.gl map with all layers."""
    # Prepare data
    df = prepare_kepler_data(gdf)

    # Build config
    kepler_config = build_kepler_config(config)

    # Create map
    map_instance = KeplerGl(height=700, config=kepler_config)
    map_instance.add_data(data=df, name="properties")

    print(f"Created Kepler.gl map with {len(df):,} data points")
    return map_instance


def export_map(
    map_instance: KeplerGl,
    output_path: str = "outputs/bangkok_flood_property_map.html",
) -> str:
    """Export Kepler.gl map as standalone HTML file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    map_instance.save_to_html(file_name=output_path)
    print(f"Exported interactive map to {output_path}")
    return output_path


def run_visualization_pipeline(config: dict) -> None:
    """Execute the full visualization pipeline."""
    # Load scored data
    gdf = load_scored_data()

    # Create map
    kepler_map = create_kepler_map(gdf, config)

    # Export
    output_path = config["visualization"]["output_path"]
    export_map(kepler_map, output_path)

    print(f"\nOpen {output_path} in a browser to explore the interactive map.")


if __name__ == "__main__":
    config = load_config()
    run_visualization_pipeline(config)
