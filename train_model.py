"""Reproduce the Melbourne notebook pipeline and save app-ready artifacts.

Run once:

    python train_model.py

Outputs (in ``artifacts/``):
    model.joblib          full preprocessing + RandomForest pipeline
    suburbs.csv           one row per suburb (map + auto-complete)
    suburb_type_stats.csv median price by suburb and property type
    suburb_sales.csv      individual sales used for local comparison charts
    test_predictions.csv  actual vs predicted prices on the hold-out set
    feature_importance.csv
    metadata.json         metrics, options, market dates
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from melbourne_model import build_model_pipeline

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Melbourne_housing_FULL.csv"
OUT = ROOT / "artifacts"
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42
CBD = {"lat": -37.8136, "lon": 144.9631}


def mode_or_nan(s: pd.Series):
    m = s.mode()
    return m.iloc[0] if len(m) else np.nan


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


print("Loading data ...")
df = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------------------------
# Step 2 cleaning (same order as the notebook)
# ---------------------------------------------------------------------------
df_clean = df.drop_duplicates().copy()
key = ["Address", "Suburb", "Date"]
df_clean = (
    df_clean.sort_values("Price", na_position="last", kind="stable")
    .drop_duplicates(subset=key, keep="first")
    .sort_index()
)
df_clean = df_clean.drop(columns=["Address", "Bedroom2", "Postcode"])

# ---------------------------------------------------------------------------
# Step 3 cleaning
# ---------------------------------------------------------------------------
df3 = df_clean.dropna(subset=["Price"]).copy()
df3.loc[df3["BuildingArea"] == 0, "BuildingArea"] = np.nan
df3.loc[(df3["YearBuilt"] < 1800) | (df3["YearBuilt"] > 2018), "YearBuilt"] = np.nan
suburb_cols = ["Distance", "CouncilArea", "Regionname", "Propertycount"]
df3 = df3.dropna(subset=suburb_cols).reset_index(drop=True)

print(f"Usable rows: {len(df3):,}")

# Same split as the notebook
train, test = train_test_split(df3, test_size=0.2, random_state=RANDOM_STATE)
X_train = train.drop(columns="Price")
y_train = np.log(train["Price"])
X_test = test.drop(columns="Price")
y_test_raw = test["Price"]

# ---------------------------------------------------------------------------
# Fit the exact end-to-end pipeline
# ---------------------------------------------------------------------------
print("Training Random Forest pipeline ...")
model = build_model_pipeline()
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# Hold-out metrics in dollars
# ---------------------------------------------------------------------------
pred_test = np.exp(model.predict(X_test))
pred_train = np.exp(model.predict(X_train))
metrics = {
    "R2": float(r2_score(y_test_raw, pred_test)),
    "MAE": float(mean_absolute_error(y_test_raw, pred_test)),
    "RMSE": float(np.sqrt(mean_squared_error(y_test_raw, pred_test))),
    "MAPE": float(
        np.mean(np.abs((y_test_raw.to_numpy() - pred_test) / y_test_raw.to_numpy()))
        * 100
    ),
    "n_test": int(len(test)),
}
baseline = np.full(len(test), float(train["Price"].median()))
metrics["baseline_MAE"] = float(mean_absolute_error(y_test_raw, baseline))
metrics["baseline_MAPE"] = float(
    np.mean(np.abs((y_test_raw.to_numpy() - baseline) / y_test_raw.to_numpy())) * 100
)

# Calibrated prediction interval from hold-out relative errors.
relative_error = (pred_test - y_test_raw.to_numpy()) / y_test_raw.to_numpy()
metrics["interval_low"] = float(np.quantile(relative_error, 0.10))
metrics["interval_high"] = float(np.quantile(relative_error, 0.90))
metrics["interval_low_50"] = float(np.quantile(relative_error, 0.25))
metrics["interval_high_50"] = float(np.quantile(relative_error, 0.75))

print(
    f"Hold-out  R2={metrics['R2']:.4f}  MAE=${metrics['MAE']:,.0f}  "
    f"MAPE={metrics['MAPE']:.1f}%"
)

# ---------------------------------------------------------------------------
# Save the model
# ---------------------------------------------------------------------------
joblib.dump(model, OUT / "model.joblib", compress=3)

# ---------------------------------------------------------------------------
# Suburb profiles for the map and autofill
# ---------------------------------------------------------------------------
print("Building suburb profiles ...")
suburbs = (
    df3.groupby("Suburb")
    .agg(
        Lattitude=("Lattitude", "median"),
        Longtitude=("Longtitude", "median"),
        median_price=("Price", "median"),
        p25_price=("Price", lambda s: s.quantile(0.25)),
        p75_price=("Price", lambda s: s.quantile(0.75)),
        sales=("Price", "size"),
        median_distance=("Distance", "median"),
        propertycount=("Propertycount", "median"),
        region=("Regionname", mode_or_nan),
        council=("CouncilArea", mode_or_nan),
        top_seller=("SellerG", mode_or_nan),
        median_rooms=("Rooms", "median"),
        median_bathroom=("Bathroom", "median"),
        median_car=("Car", "median"),
        median_landsize=("Landsize", "median"),
        median_building=("BuildingArea", "median"),
        median_year=("YearBuilt", "median"),
    )
    .reset_index()
)
suburbs = suburbs.dropna(subset=["Lattitude", "Longtitude"]).sort_values("Suburb")
suburbs.to_csv(OUT / "suburbs.csv", index=False)

# Median price by suburb + type (for "similar homes")
type_stats = (
    df3.groupby(["Suburb", "Type"])
    .agg(
        median_price=("Price", "median"),
        sales=("Price", "size"),
        median_rooms=("Rooms", "median"),
        median_landsize=("Landsize", "median"),
        median_building=("BuildingArea", "median"),
        median_year=("YearBuilt", "median"),
    )
    .reset_index()
)
type_stats.to_csv(OUT / "suburb_type_stats.csv", index=False)

# Individual sales for the local distribution chart
sales = df3[
    [
        "Suburb",
        "Type",
        "Rooms",
        "Price",
        "Distance",
        "Landsize",
        "BuildingArea",
        "YearBuilt",
        "Date",
        "Regionname",
    ]
].copy()
sales.to_csv(OUT / "suburb_sales.csv", index=False)

# Predictions for the "model performance" tab
pd.DataFrame(
    {
        "actual": y_test_raw.to_numpy(),
        "predicted": pred_test,
        "suburb": test["Suburb"].to_numpy(),
        "type": test["Type"].to_numpy(),
    }
).to_csv(OUT / "test_predictions.csv", index=False)

# Global feature importance
try:
    names = model.named_steps["prep"].get_feature_names_out()
    importances = model.named_steps["model"].feature_importances_
    pd.DataFrame({"feature": names, "importance": importances}).sort_values(
        "importance", ascending=False
    ).to_csv(OUT / "feature_importance.csv", index=False)
except Exception as exc:  # pragma: no cover - purely informational
    print("Could not export feature importance:", exc)

# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
dates = pd.to_datetime(df3["Date"], dayfirst=True, errors="coerce")
metadata = {
    "trained_at": datetime.now().isoformat(timespec="seconds"),
    "n_rows": int(len(df3)),
    "n_train": int(len(train)),
    "n_test": int(len(test)),
    "n_suburbs": int(suburbs.shape[0]),
    "cv_r2": 0.8490,
    "test_metrics": metrics,
    "train_r2": float(r2_score(np.log(train["Price"]), model.predict(X_train))),
    "market_start": str(dates.min().date()),
    "market_end": str(dates.max().date()),
    "cbd": CBD,
    "type_labels": {
        "h": "House",
        "t": "Townhouse",
        "u": "Unit / Apartment",
    },
    "method_labels": {
        "S": "Sold",
        "SP": "Sold prior to auction",
        "PI": "Passed in",
        "VB": "Vendor bid",
        "SA": "Sold after auction",
    },
    "model": "Random Forest (200 trees)",
    "params": {
        "max_depth": 30,
        "min_samples_leaf": 2,
        "max_features": 0.3,
    },
}
with open(OUT / "metadata.json", "w", encoding="utf-8") as fh:
    json.dump(metadata, fh, indent=2)

print(f"Artifacts written to {OUT}")
print(f"Suburbs: {len(suburbs)} | Rows: {len(df3):,}")
