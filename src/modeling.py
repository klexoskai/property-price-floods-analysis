"""
Step 3: ML Modeling
Predict property prices, quantify flood risk contribution via SHAP,
and score opportunity zones.
"""

import pandas as pd
import geopandas as gpd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import shap
import matplotlib.pyplot as plt
import yaml
import os
import json


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_enriched_data(filepath: str) -> gpd.GeoDataFrame:
    """Load the flood-feature-enriched property dataset."""
    gdf = gpd.read_parquet(filepath)
    print(f"Loaded {len(gdf):,} enriched properties")
    return gdf


def prepare_features(
    gdf: gpd.GeoDataFrame,
    config: dict,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Prepare feature matrix X and target y.
    Encode categorical variables.
    """
    target = config["model"]["target"]

    # Combine all feature names
    feature_names = (
        config["features"]["property"]
        + config["features"]["flood"]
        + config["features"]["location"]
    )

    # Filter to available columns
    available = [f for f in feature_names if f in gdf.columns]
    missing = [f for f in feature_names if f not in gdf.columns]
    if missing:
        print(f"WARNING: Missing features (skipped): {missing}")

    X = gdf[available].copy()
    y = gdf[target].copy()

    # Encode categoricals
    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    # Drop rows with NaN target
    valid_mask = y.notna() & np.isfinite(y)
    X = X[valid_mask]
    y = y[valid_mask]

    print(f"Feature matrix: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"Target ({target}): mean={y.mean():,.0f}, median={y.median():,.0f}")

    return X, y, available


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
    groups: pd.Series = None,
) -> tuple[lgb.LGBMRegressor, dict]:
    """
    Train LightGBM with spatial cross-validation.
    Returns trained model and CV metrics.
    """
    params = config["model"]["hyperparameters"]
    n_splits = config["model"]["cv"]["n_splits"]
    random_state = config["model"]["random_state"]

    model = lgb.LGBMRegressor(**params, random_state=random_state, verbose=-1)

    # Spatial cross-validation (group by district to prevent leakage)
    if groups is not None:
        cv = GroupKFold(n_splits=n_splits)
        splits = cv.split(X, y, groups)
    else:
        from sklearn.model_selection import KFold
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = cv.split(X, y)

    # Manual CV to get detailed metrics
    cv_metrics = {"mae": [], "rmse": [], "r2": []}
    for fold, (train_idx, val_idx) in enumerate(splits):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        cv_metrics["mae"].append(mean_absolute_error(y_val, y_pred))
        cv_metrics["rmse"].append(np.sqrt(mean_squared_error(y_val, y_pred)))
        cv_metrics["r2"].append(r2_score(y_val, y_pred))

        print(
            f"  Fold {fold + 1}: MAE={cv_metrics['mae'][-1]:,.0f}, "
            f"RMSE={cv_metrics['rmse'][-1]:,.0f}, "
            f"R²={cv_metrics['r2'][-1]:.3f}"
        )

    # Final model on full data
    model.fit(X, y)

    summary = {k: {"mean": np.mean(v), "std": np.std(v)} for k, v in cv_metrics.items()}
    print(f"\nCV Summary: MAE={summary['mae']['mean']:,.0f} ± {summary['mae']['std']:,.0f}")
    print(f"            R² ={summary['r2']['mean']:.3f} ± {summary['r2']['std']:.3f}")

    return model, summary


def compute_shap_values(
    model: lgb.LGBMRegressor,
    X: pd.DataFrame,
    output_dir: str = "outputs",
) -> shap.Explanation:
    """
    Compute SHAP values to quantify feature contributions.
    Focus on the flood risk features to measure the 'flood risk discount'.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    # Summary plot
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP summary plot to {output_dir}/shap_summary.png")

    # Flood feature importance
    flood_features = [c for c in X.columns if any(
        kw in c for kw in ["flood", "elev", "hand", "waterway"]
    )]
    if flood_features:
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values[:, flood_features],
            X[flood_features],
            show=False,
        )
        plt.title("SHAP: Flood Risk Features Impact on Price")
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "shap_flood_features.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print(f"Saved flood feature SHAP plot to {output_dir}/shap_flood_features.png")

    return shap_values


def score_opportunity_zones(
    gdf: gpd.GeoDataFrame,
    price_col: str = "price_per_sqm",
    flood_col: str = "flood_depth_100yr",
) -> gpd.GeoDataFrame:
    """
    Identify 'opportunity zones' where high property value
    intersects with elevated flood risk.

    High value + high flood risk = high insurable value
    (large premium pool, significant loss potential).
    """
    # Normalize both metrics to 0-1 scale
    gdf["price_percentile"] = gdf[price_col].rank(pct=True)
    gdf["flood_percentile"] = gdf[flood_col].rank(pct=True)

    # Opportunity score = product of both percentiles
    # High score = expensive property in a flood-prone area
    gdf["opportunity_score"] = gdf["price_percentile"] * gdf["flood_percentile"]

    # Classify zones
    gdf["opportunity_zone"] = pd.cut(
        gdf["opportunity_score"],
        bins=[0, 0.25, 0.5, 0.75, 1.0],
        labels=["Low", "Medium", "High", "Very High"],
    )

    print("\nOpportunity Zone Distribution:")
    print(gdf["opportunity_zone"].value_counts().sort_index())

    return gdf


def run_modeling_pipeline(config: dict) -> None:
    """Execute the full modeling pipeline."""
    # Load enriched data
    input_path = config["data"]["flood"]["processed_path"]
    gdf = load_enriched_data(input_path)

    # Prepare features
    X, y, feature_names = prepare_features(gdf, config)

    # Get spatial groups for CV
    groups = gdf.loc[X.index, "district"] if "district" in gdf.columns else None

    # Train model
    print("\nTraining LightGBM with spatial cross-validation...")
    model, cv_summary = train_model(X, y, config, groups)

    # SHAP analysis
    print("\nComputing SHAP values...")
    shap_values = compute_shap_values(model, X)

    # Opportunity zone scoring
    gdf_scored = score_opportunity_zones(gdf)

    # Save scored dataset
    output_path = "data/processed/bangkok_scored.parquet"
    gdf_scored.to_parquet(output_path)
    print(f"\nSaved scored dataset to {output_path}")

    # Save CV metrics
    metrics_path = "outputs/cv_metrics.json"
    os.makedirs("outputs", exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(cv_summary, f, indent=2)
    print(f"Saved CV metrics to {metrics_path}")


if __name__ == "__main__":
    config = load_config()
    run_modeling_pipeline(config)
