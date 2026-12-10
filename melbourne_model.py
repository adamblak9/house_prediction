"""Shared preprocessing and prediction helpers for the Melbourne price app.

The classes below reproduce, step by step, the preprocessing used in
``Melbourne_project_last_step.ipynb`` so that the Streamlit app can feed a
single raw property row to the exact same pipeline that was trained.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder


# ---------------------------------------------------------------------------
# Custom transformers (identical logic to the notebook)
# ---------------------------------------------------------------------------
class GroupImputer(BaseEstimator, TransformerMixin):
    """Fill missing values with a statistic learned per group on the train set."""

    def __init__(self, columns, chains, strategy="median"):
        self.columns = columns
        self.chains = chains
        self.strategy = strategy

    def _stat(self, s):
        if self.strategy == "median":
            return s.median()
        if self.strategy == "mean":
            return s.mean()
        if self.strategy == "mode":
            m = s.mode()
            return m.iloc[0] if len(m) else np.nan
        raise ValueError("strategy must be 'median', 'mean' or 'mode'")

    def fit(self, X, y=None):
        self.tables_ = {}
        self.global_ = {}
        for col in self.columns:
            self.global_[col] = self._stat(X[col])
            self.tables_[col] = [X.groupby(g)[col].agg(self._stat) for g in self.chains]
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            for g, table in zip(self.chains, self.tables_[col]):
                miss = X[col].isna()
                if not miss.any():
                    break
                keys = X.loc[miss, g]
                idx = (
                    pd.MultiIndex.from_frame(keys)
                    if len(g) > 1
                    else pd.Index(keys[g[0]])
                )
                X.loc[miss, col] = table.reindex(idx).to_numpy()
            X[col] = X[col].fillna(self.global_[col])
        return X


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Clip columns to IQR bounds learned on the train set (optional log1p)."""

    def __init__(self, columns, k=1.5, log=False, sides="both"):
        self.columns = columns
        self.k = k
        self.log = log
        self.sides = sides

    def _values(self, X, c):
        return np.log1p(X[c]) if self.log else X[c]

    def fit(self, X, y=None):
        self.bounds_ = {}
        for c in self.columns:
            q1, q3 = self._values(X, c).quantile([0.25, 0.75])
            iqr = q3 - q1
            lo = q1 - self.k * iqr if self.sides in ("both", "lower") else -np.inf
            hi = q3 + self.k * iqr if self.sides in ("both", "upper") else np.inf
            self.bounds_[c] = (lo, hi)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            lo, hi = self.bounds_[c]
            v = self._values(X, c).clip(lower=lo, upper=hi)
            if self.log:
                X[c + "_log"] = v
                X = X.drop(columns=c)
            else:
                X[c] = v
        return X


class DateFeatures(BaseEstimator, TransformerMixin):
    """Turn the sale date into the two time features used by the model."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["Date"], dayfirst=True, errors="coerce")
        X["DaysSince"] = (d - pd.Timestamp("2016-01-01")).dt.days
        X["SaleMonth"] = d.dt.month
        return X.drop(columns=["Date"])


# ---------------------------------------------------------------------------
# Model recipe
# ---------------------------------------------------------------------------
NUM_FEATURES = [
    "Rooms",
    "Distance",
    "Bathroom",
    "Car",
    "YearBuilt",
    "Lattitude",
    "Longtitude",
    "Propertycount",
    "Landsize_log",
    "BuildingArea_log",
    "DaysSince",
    "SaleMonth",
]
ONEHOT_FEATURES = ["Type", "Method", "Regionname", "CouncilArea"]
TARGET_ENCODED = ["Suburb", "SellerG"]

BEST_RF_PARAMS = {
    "min_samples_leaf": 2,
    "max_features": 0.3,
    "max_depth": 30,
}


def make_preprocessor():
    parts = [
        ("num", StandardScaler(), NUM_FEATURES),
        ("onehot", OneHotEncoder(handle_unknown="ignore"), ONEHOT_FEATURES),
        (
            "target",
            Pipeline(
                [
                    (
                        "te",
                        TargetEncoder(
                            target_type="continuous",
                            smooth="auto",
                            cv=5,
                            random_state=0,
                        ),
                    ),
                    ("scale", StandardScaler()),
                ]
            ),
            TARGET_ENCODED,
        ),
    ]
    return ColumnTransformer(parts, sparse_threshold=0)


def build_model_pipeline() -> Pipeline:
    """Full end-to-end pipeline: raw cleaned row -> log(price) -> model."""
    imputers = [
        (
            "landsize",
            GroupImputer(["Landsize"], [["Suburb", "Type"], ["Type"]], "median"),
        ),
        (
            "car_bath",
            GroupImputer(["Car", "Bathroom"], [["Type", "Rooms"], ["Type"]], "mode"),
        ),
        (
            "coords",
            GroupImputer(
                ["Lattitude", "Longtitude"],
                [["Suburb"], ["CouncilArea"], ["Regionname"]],
                "median",
            ),
        ),
        (
            "bldg",
            GroupImputer(
                ["BuildingArea", "YearBuilt"], [["Type", "Rooms"], ["Type"]], "median"
            ),
        ),
    ]
    cappers = [
        ("counts", OutlierCapper(["Rooms", "Bathroom", "Car"], k=3)),
        ("landsize", OutlierCapper(["Landsize"], k=1.5, log=True, sides="upper")),
        ("building", OutlierCapper(["BuildingArea"], k=1.5, log=True)),
    ]
    return Pipeline(
        [
            ("impute", Pipeline(imputers)),
            ("cap", Pipeline(cappers)),
            ("dates", DateFeatures()),
            ("prep", make_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    n_jobs=-1,
                    random_state=0,
                    **BEST_RF_PARAMS,
                ),
            ),
        ]
    )


def predict_with_interval(model, row: pd.DataFrame):
    """Predict a price and a 10-90 % interval from the forest's trees.

    Returns
    -------
    price, low, high : float
        Values in Australian dollars.
    """
    prep = model[:-1]
    X_prep = prep.transform(row)
    log_price = float(model.named_steps["model"].predict(X_prep)[0])
    tree_logs = np.array(
        [tree.predict(X_prep)[0] for tree in model.named_steps["model"].estimators_]
    )
    price = float(np.exp(log_price))
    low, high = np.exp(np.quantile(tree_logs, [0.10, 0.90]))
    return price, float(low), float(high)
