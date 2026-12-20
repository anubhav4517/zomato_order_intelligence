"""Data-drift checks: two-sample Kolmogorov-Smirnov test and the Population Stability Index (PSI)."""
import numpy as np
import pandas as pd
from scipy import stats

from src.features import NUMERIC_FEATURES

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def psi_from_shares(expected, actual):
    """PSI = sum((actual - expected) * ln(actual / expected)); 1e-4 is added to empty bins."""
    expected = np.where(expected == 0, EPS, expected)
    actual = np.where(actual == 0, EPS, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(ref, cur, n_bins=10):
    """PSI with bin edges at the reference deciles; duplicate edges are dropped. Returns (psi, bins used)."""
    ref, cur = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    bins = len(edges) - 1
    if bins < 1:                      # every reference value equal: one bin, PSI 0 by definition
        return 0.0, 1
    inner = edges[1:-1]               # values below/above the reference range fall in the first/last bin
    exp = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=bins) / len(ref)
    act = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=bins) / len(cur)
    if bins == 1:
        return 0.0, 1
    return psi_from_shares(exp, act), bins


def weather_psi(ref, cur):
    """PSI over clear, rain, heavy_rain and missing (missing is its own category)."""
    r = ref.fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATS, fill_value=0).to_numpy()
    c = cur.fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATS, fill_value=0).to_numpy()
    return psi_from_shares(r, c)


def status(psi):
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def drift_table(ref, cur):
    rows = []
    for col in NUMERIC_INPUTS:
        ks = stats.ks_2samp(ref[col].dropna(), cur[col].dropna())
        psi, bins = numeric_psi(ref[col], cur[col])
        rows.append({"feature": col, "model feature": "yes" if col in NUMERIC_FEATURES else "not a model feature",
                     "KS statistic": ks.statistic, "KS p-value": f"{ks.pvalue:.3g}", "PSI bins": bins,
                     "PSI": psi, "status": status(psi)})
    w = weather_psi(ref["weather"], cur["weather"])
    rows.append({"feature": "weather (4 categories)", "model feature": "yes", "KS statistic": np.nan,
                 "KS p-value": "n/a", "PSI bins": 4, "PSI": w, "status": status(w)})
    return pd.DataFrame(rows)


def shifted_copy(test, seed=42, heavy_share=0.25, distance_shift=4.0):
    """distance + 4 km and enough rows relabelled heavy_rain to reach exactly 25% (rounded) heavy rain."""
    out = test.copy()
    out["distance_km"] = out["distance_km"] + distance_shift
    target = int(round(heavy_share * len(out)))
    current = int((out["weather"] == "heavy_rain").sum())
    candidates = out.index[out["weather"] != "heavy_rain"]          # includes rows with missing weather
    chosen = np.random.default_rng(seed).choice(candidates, size=target - current, replace=False)
    out.loc[chosen, "weather"] = "heavy_rain"
    return out, current, target
