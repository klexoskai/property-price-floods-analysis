# Property Price × Flood Risk Analysis — Bangkok, Thailand

Overlay property prices with flood risk zones to identify insurable opportunity areas for commercial property insurance in Southeast Asia.

## Why Bangkok?

Thailand ranks among the **top 4 countries globally** for flood risk (risk index 9.8). The 2011 Bangkok floods caused ~$46B in economic losses — one of the costliest natural catastrophe events for the commercial property insurance industry. Bangkok is a low-lying delta city on the Chao Phraya floodplain, with chronic seasonal flooding affecting property values, infrastructure, and insured assets.

FM Global, one of the world's largest commercial property insurers, is headquartered in Asia-Pacific from Singapore and covers the Thai market. Understanding the intersection of **high property value** and **high flood exposure** is central to underwriting, pricing, and loss prevention in this region.

---

## Pipeline Overview

### Step 1 — Data Ingestion & Geocoding

**Objective:** Assemble a geo-referenced property price dataset for Bangkok.

| Data Source | Description | Format |
|---|---|---|
| [DDProperty Thailand (Kaggle)](https://www.kaggle.com/datasets/polartech/200k-homes-for-sale-in-thailand) | 200K+ residential property listings with price, location, property type, bedrooms, floor area | CSV |
| [OpenStreetMap via Nominatim / `geopy`](https://nominatim.openstreetmap.org/) | Geocode property locations to lat/lon | API |
| [Thailand Treasury Dept. Land Appraisal](https://assessprice.treasury.go.th/) | Official government land appraisal prices by area (reference) | Web |

**Tasks:**
- Load and clean DDProperty listings (filter to Bangkok metropolitan area)
- Parse/extract lat/lon from listing data or geocode district/subdistrict names
- Handle missing values, remove duplicates, normalize price to THB/sqm
- Output: `data/processed/bangkok_properties.parquet` — a GeoDataFrame with price + coordinates

**Key libraries:** `pandas`, `geopandas`, `geopy`

---

### Step 2 — Flood Risk Feature Extraction

**Objective:** Compute flood hazard and terrain features at each property location.

| Data Source | Description | Resolution |
|---|---|---|
| [JRC GloFAS Flood Hazard Maps v2](https://developers.google.com/earth-engine/datasets/catalog/JRC_CEMS_GLOFAS_FloodHazard_v2_1) | Modeled flood depth for 10yr, 20yr, 50yr, 100yr return periods | ~90m |
| [SRTM Digital Elevation Model](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003) | Ground elevation | 30m |
| [OpenStreetMap waterways](https://wiki.openstreetmap.org/wiki/Key:waterway) | Rivers, canals, drains | Vector |

**Tasks:**
- Extract flood depth at each property coordinate for 100-year return period (via Google Earth Engine Python API or pre-downloaded GeoTIFF)
- Compute elevation and Height Above Nearest Drainage (HAND) from SRTM DEM
- Calculate distance to nearest waterway (Chao Phraya River, canals) using `osmnx`
- Engineer features: `flood_depth_100yr`, `elevation_m`, `hand_m`, `distance_to_waterway_m`, `flood_zone_binary`
- Output: `data/processed/bangkok_flood_features.parquet`

**Key libraries:** `rasterio`, `rasterstats`, `earthengine-api`, `osmnx`, `shapely`

---

### Step 3 — ML Modeling

**Objective:** Predict property price and quantify the contribution of flood risk features.

**Feature set:**
| Category | Features |
|---|---|
| Property | `floor_area_sqm`, `bedrooms`, `bathrooms`, `property_type`, `district` |
| Flood risk | `flood_depth_100yr`, `elevation_m`, `hand_m`, `distance_to_waterway_m` |
| Location | `latitude`, `longitude` (or spatial cluster ID) |

**Approach:**
1. **Baseline model:** LightGBM/XGBoost regressor to predict `price_per_sqm`
2. **Feature importance:** SHAP values to quantify the "flood risk discount" — how much do flood features depress property prices?
3. **Opportunity scoring:** Flag zones where property values remain high despite elevated flood risk → these are high-value insurable areas (or underpriced risk)
4. **Validation:** 5-fold spatial cross-validation (group by district to avoid leakage)

**Key question answered:** _"Is the Bangkok property market pricing in flood risk, or is there an information asymmetry that an insurer could exploit?"_

**Key libraries:** `lightgbm`, `scikit-learn`, `shap`

---

### Step 4 — Kepler.gl Visualization

**Objective:** Build an interactive map overlaying property prices with flood risk.

**Layers:**
1. **Property prices** — point layer, color-coded by price per sqm (yellow → red gradient)
2. **Flood risk zones** — hexbin heatmap from GloFAS 100-year flood depth raster
3. **Opportunity zones** — highlighted areas where high property value intersects with elevated flood risk (the "insurable gap")
4. **Waterways** — Chao Phraya River and major canals as reference lines

**Output:** Interactive HTML map exported from `keplergl` — deployable as a standalone file.

**Key libraries:** `keplergl`, `folium` (backup)

---

## Project Structure

```
property-price-floods-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── config.yaml          # Data paths, API keys, model hyperparameters
├── data/
│   ├── raw/                  # Original downloaded datasets (not committed)
│   └── processed/            # Cleaned, feature-enriched datasets
├── notebooks/
│   ├── 01_data_ingestion_geocoding.ipynb
│   ├── 02_flood_feature_extraction.ipynb
│   ├── 03_ml_modeling.ipynb
│   └── 04_kepler_visualization.ipynb
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py     # Data loading, cleaning, geocoding utilities
│   ├── flood_features.py     # Flood risk and terrain feature extraction
│   ├── modeling.py           # ML pipeline, SHAP analysis, opportunity scoring
│   └── visualization.py      # Kepler.gl map generation and export
└── outputs/                  # Generated maps, SHAP plots, reports
```

## Quick Start

```bash
# Clone the repo
git clone https://github.com/klexoskai/property-price-floods-analysis.git
cd property-price-floods-analysis

# Set up environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# Authenticate with Google Earth Engine (first time only)
earthengine authenticate

# Run the notebooks in order
jupyter lab notebooks/
```

## Data Sources & Licenses

| Source | License | Notes |
|---|---|---|
| DDProperty Thailand (Kaggle) | Kaggle Terms | 200K+ listings, for research/educational use |
| JRC GloFAS Flood Hazard Maps | Copernicus Open Access | Free for research and commercial use |
| SRTM DEM | Public domain (NASA/USGS) | 30m resolution globally |
| OpenStreetMap | ODbL | Waterways, building footprints |
| Thailand Treasury Dept. | Public government data | Land appraisal reference prices |

## Context

This project explores geospatial data science techniques used in commercial property insurance — specifically the intersection of natural hazard modeling and property valuation that firms like [FM Global](https://www.fm.com) work on. The goal is to identify geographic areas where high asset value meets high flood exposure, which represents the core underwriting question in property catastrophe insurance.

---

_Built as a portfolio project exploring geospatial data science for property insurance applications._
