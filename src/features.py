"""Feature engineering and the shared preprocessing used by every Part B model and the API.

build_features is the FIRST step of every saved pipeline (through FunctionTransformer), so the
API and training run exactly the same code (no training-serving skew).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.utils import SEED

# Raw order columns a request must supply (prep_time_min is excluded: see the leakage register).
INPUT_COLUMNS = ["order_ts", "restaurant_id", "city", "items", "order_value_inr", "distance_km",
                 "rider_load", "weather", "payment_mode", "promo_used"]

NUMERIC_FEATURES = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used",
                    "rating", "avg_prep_min", "price_tier",
                    "hour_sin", "hour_cos", "is_peak", "restaurant_freq", "distance_x_rain"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
DISTANCE_BINS = [0, 3, 7, np.inf]               # short < 3 km, medium 3-7 km, long > 7 km
DISTANCE_LABELS = ["short", "medium", "long"]

_RESTAURANTS = None  # cached copy of data/restaurants.csv


def _restaurants():
    """Load restaurants.csv once and keep it in memory."""
    global _RESTAURANTS
    if _RESTAURANTS is None:
        _RESTAURANTS = pd.read_csv("data/restaurants.csv")
    return _RESTAURANTS


def compute_freq_counts(train):
    """{restaurant_id: number of training orders}; computed once on the training set (no target used)."""
    return train["restaurant_id"].value_counts().to_dict()


def build_features(df, freq_counts):
    """Turn raw order columns into model features. Uses no target and no statistic of df itself."""
    out = df[INPUT_COLUMNS].copy()
    # (a) join restaurant attributes
    out = out.merge(_restaurants(), on="restaurant_id", how="left")
    # (b) hour and peak flag (19 to 21 inclusive)
    hour = pd.to_datetime(out["order_ts"], format="ISO8601").dt.hour
    out["is_peak"] = hour.between(19, 21).astype(int)
    # (c) cyclical hour encoding
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    # (d) frequency encoding from the training-set counts (unknown id -> 0)
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    # (e) interaction feature and binned feature
    is_rain = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_rain"] = out["distance_km"] * is_rain
    band = pd.cut(out["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS, right=False)
    out["distance_band"] = band.astype(object).where(band.notna(), "missing")
    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor(linear):
    """Imputation + scaling + one-hot. drop='first' for the linear family, full one-hot for trees."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    onehot = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", onehot)])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])


def make_pipeline(model, freq_counts, linear):
    """build_features -> preprocessing -> model, all in one scikit-learn pipeline."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])


def eta_validation_split(train):
    """The single ETA validation split (80/20 of the training set, seed 42) reused everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def feature_names(pipeline):
    """Output column names of the fitted preprocessing step."""
    return list(pipeline.named_steps["prep"].get_feature_names_out())
