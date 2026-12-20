"""Part A cleaning functions: clean_orders, flag_outliers, impute_train_test."""
import numpy as np
import pandas as pd

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]  # columns counted in the audit
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]


def load_raw(path="data/orders.csv"):
    """Load the raw file keeping the text NA in weather until cleaning step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_count(df):
    """Total missing cells across the four audited columns."""
    return int(df[MISSING_COLS].isna().sum().sum())


def parse_order_ts(series):
    """Parse the two timestamp formats, each with its own explicit format string."""
    s = series.astype(str).str.strip()
    day_first = s.str.contains("/")                     # DD/MM/YYYY HH:MM strings
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[~day_first] = pd.to_datetime(s[~day_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def parse_value(series):
    """Turn values such as 'INR 1,240' into the float 1240.0."""
    text = series.astype(str).str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip()
    return text.astype(float)


def clean_orders(df):
    """Apply the four cleaning steps in order; return (clean_df, log_rows)."""
    log = [{"step": "raw", "rows": len(df), "missing_cells": missing_count(df)}]

    # step 1: exact duplicate rows, keep the first one
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append({"step": "1 remove exact duplicates", "rows": len(df), "missing_cells": missing_count(df)})

    # step 2: standardise strings; text NA in weather becomes a real missing value
    df["city"] = df["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].astype(str).str.strip().replace({"NA": np.nan})
    df["payment_mode"] = df["payment_mode"].astype(str).str.strip().str.lower()
    log.append({"step": "2 standardise strings", "rows": len(df), "missing_cells": missing_count(df)})

    # step 3: correct types
    df["order_value_inr"] = parse_value(df["order_value_inr"])
    df["order_ts"] = parse_order_ts(df["order_ts"])
    log.append({"step": "3 correct types", "rows": len(df), "missing_cells": missing_count(df)})

    # step 4: impossible values (zero items, negative distance); missing distance is kept
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~bad].reset_index(drop=True)
    log.append({"step": "4 remove impossible values", "rows": len(df), "missing_cells": missing_count(df)})
    return df, log


def check_clean(df):
    """Assertions that must hold after cleaning; they fail loudly."""
    assert df.duplicated().sum() == 0, "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    lo, hi = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
    assert df["order_ts"].between(lo, hi).all(), "timestamp outside window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order value not numeric"


def iqr_fences(values):
    """Q1 - 1.5 IQR and Q3 + 1.5 IQR."""
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(train, test):
    """Add is_value_outlier using fences learned on the training set only. Rows are kept."""
    lo, hi = iqr_fences(train["order_value_inr"])
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, (lo, hi)


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) from the training set, applied to both sets."""
    fill = {c: float(train[c].median()) for c in NUMERIC_IMPUTE_COLS}
    fill["weather"] = train["weather"].mode()[0]
    train_i, test_i = train.fillna(fill), test.fillna(fill)
    assert train_i.isna().sum().sum() == 0 and test_i.isna().sum().sum() == 0, "missing values remain"
    return train_i, test_i, fill
