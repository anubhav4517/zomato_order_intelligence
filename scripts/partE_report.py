"""Part E: drift tables, fairness, privacy, human-oversight bands, and the Part E report.

Run from the repository root (after partE_monitoring.py):  PYTHONPATH=. python scripts/partE_report.py
"""
import json

import joblib
import numpy as np
import pandas as pd

from mlops.drift import drift_table, shifted_copy
from src.utils import md_table, set_seed, write_report

set_seed()
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
report = ["# Part E - Serving, MLOps, monitoring and responsible AI",
          "Numbers are printed by `scripts/partE_report.py`, `scripts/partE_monitoring.py`, `tests/api_checks.py` "
          "and `mlops/pipeline_gates.py`; their raw output is pasted in `docs/verification_log.md`."]

# ------------------------------------------------------------ API, packaging, gates (summary)
mon = json.load(open("experiments/partE_monitoring.json"))
lat = mon["snapshot"]["latency_ms"]
report += [
    "## 1. API",
    "`app/main.py` (FastAPI): `GET /`, `GET /health` -> `{\"status\": \"ok\"}`, `GET /info` (model names, versions "
    "= first 12 hex digits of each file's SHA-256, feature lists), `POST /predict/eta`, `POST /predict/cancel-risk`, "
    "`POST /support/ask`, plus `GET /metrics`. Requests are validated by Pydantic (`items >= 1`, `weather` in "
    "clear/rain/heavy_rain, five cities, four payment modes, `promo_used` 0/1). Both pipelines are loaded once in "
    "the start-up lifespan and both start with `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`, "
    "so the service runs exactly the training feature code with the training-set frequency counts (no "
    "training-serving skew). `tests/api_checks.py` asserts 200s for valid input, 422 for `items = 0` and "
    "`weather = 'snow'`, API == offline predictions within 1e-9 for five complete test rows, and a refused "
    "injection on `/support/ask`.",
    "## 2. Packaging",
    "`requirements.txt` pins every imported package; `Dockerfile` starts from `python:3.12-slim`, sets `/app` as the "
    "working directory, copies and installs requirements before the code (layer caching), installs the PyTorch CPU "
    "build, and runs Uvicorn on 0.0.0.0:8000. `.gitignore` excludes caches, virtual environments, `chroma_store/` "
    "and `logs/`. Inside the container `/support/ask` returns the refusal string because the Chroma store and the "
    "Hugging Face models are not in the image; this is documented in the verification log.",
    "## 3. Release gates",
    "`mlops/pipeline_gates.py` runs a data gate (no NaN after the pipeline's imputation, exact feature count, binary "
    "target, no constant feature, minority share >= 5%), a model gate (ETA RMSE at least 30% below baseline, "
    "PR-AUC >= 2 x positive rate, no NaN probabilities) and an output gate (labels in {0, 1}, ETA > 0); any failure "
    "exits with status 1. The verification log shows a passing run and a failing run (distance_km made constant). "
    "The 5% minority threshold is a parameter (`--min-minority`) because a naturally rare event such as a 6.5% "
    "cancellation rate is valid data, and a stricter fixed rule would block every correct release.",
    "## 4. Structured logging and monitoring",
    "Every prediction appends one JSON line to `logs/predictions.jsonl` (git-ignored) with timestamp, endpoint, model "
    "version, prediction, confidence (cancel: max(p, 1 - p); ETA: 1 - test RMSE / estimate) and latency; never the "
    "request body or personal data (asserted). `mlops/monitoring.py` keeps a counter (predictions, errors), a gauge "
    "(flagged share of the last 100 cancel-risk predictions) and the latency distribution.",
    md_table(pd.DataFrame([{"requests": mon["snapshot"]["total_predictions"], "errors (invalid bodies)": mon["snapshot"]["total_errors"],
                            "flagged share (last 100)": mon["snapshot"]["flagged_share_last_100"],
                            "P50 ms": lat["p50"], "P95 ms": lat["p95"], "P99 ms": lat["p99"], "mean ms": mon["mean_ms"],
                            "max ms": mon["max_ms"]}]), 3),
    "P99 matters more than the average because the slowest 1% of requests is what real customers feel at checkout, "
    "and an average hides a long tail. 20 sample log lines are in the verification log."]

# ------------------------------------------------------------ drift
shifted, before, target = shifted_copy(test)
print(f"shifted copy: heavy_rain {before} -> {target} rows of {len(test)} ({target - before} relabelled); distance + 4 km")
print(f"missing weather: train {train.weather.isna().sum()} of {len(train)}, test {test.weather.isna().sum()} of {len(test)}")
d_test, d_shift = drift_table(train, test), drift_table(train, shifted)
print("drift train vs test:\n", d_test.round(4).to_string(index=False))
print("drift train vs shifted:\n", d_shift.round(4).to_string(index=False))
dist_shift = d_shift.loc[d_shift.feature == "distance_km", "PSI"].iloc[0]
assert dist_shift > 0.2 and (d_test.PSI <= 0.2).all()
report += ["## 5. Drift detection (reference: data/train.csv)",
           f"KS test and PSI (10 reference-quantile bins, duplicate edges dropped, 1e-4 added to empty bins; weather "
           f"over clear/rain/heavy_rain/missing with {int(train.weather.isna().sum())} of {len(train)} training rows "
           f"and {int(test.weather.isna().sum())} of {len(test)} test rows missing). prep_time_min is monitored "
           "although it is not a model feature. Status: PSI < 0.1 no drift, 0.1-0.2 monitor, > 0.2 significant.",
           "### (a) data/test.csv", md_table(d_test),
           f"### (b) shifted test copy (distance_km + 4; {target - before} rows relabelled so heavy_rain = {target} of "
           f"{len(test)} rows, 25%)", md_table(d_shift),
           f"The unshifted test set shows no PSI above 0.2; the shifted copy shows significant drift for distance_km "
           f"(PSI {dist_shift:.2f}) and weather.",
           "Retraining rule: if any model feature has PSI above 0.2 for two consecutive weekly checks, or the live "
           "ETA RMSE or cancel PR-AUC breaks its release gate, retrain on the latest 120 days and re-run every gate "
           "before release. A PSI between 0.1 and 0.2 opens a monitoring ticket but does not trigger retraining."]

# ------------------------------------------------------------ fairness
cancel = joblib.load("models/cancel_pipeline.joblib")
thr = json.load(open("models/cancel_threshold.json"))["threshold"]
prob = cancel.predict_proba(test)[:, 1]
flag = (prob >= thr).astype(int)
fr = []
for city, g in test.assign(flag=flag).groupby("city"):
    y, f = g.cancelled.to_numpy(), g.flag.to_numpy()
    fr.append({"city": city, "orders": len(g), "positives": int(y.sum()), "selection rate": f.mean(),
               "TPR": f[y == 1].mean(), "FPR": f[y == 0].mean(),
               "precision": f[y == 1].sum() / max(f.sum(), 1)})
fr = pd.DataFrame(fr)
dpd = fr["selection rate"].max() - fr["selection rate"].min()
eod = fr["TPR"].max() - fr["TPR"].min()
ratio = fr["selection rate"].min() / fr["selection rate"].max()
print(fr.round(4).to_string(index=False))
print(f"demographic parity diff={dpd:.4f} | equal opportunity diff={eod:.4f} | selection ratio={ratio:.4f} (flag < 0.80: {ratio < 0.8})")
report += ["## 6. Responsible AI",
           f"### (i) Fairness by city (test set, threshold {thr:.2f})", md_table(fr),
           md_table(pd.DataFrame([{"demographic parity difference": dpd, "equal-opportunity difference": eod,
                                   "selection ratio (min/max)": ratio, "flag (< 0.80)": "yes" if ratio < 0.8 else "no"}])),
           f"Interpretation: each city has only {fr.positives.min()}-{fr.positives.max()} cancelled test orders, so a "
           "TPR difference of this size can move by several points when two or three orders change; the gaps are "
           "therefore weak evidence. City is not a strong driver in the model (it does not appear in the SHAP top 5), "
           f"so differences mostly reflect each city's mix of distance, COD and rain. The selection ratio is "
           f"{'below' if ratio < 0.8 else 'above'} the 0.80 rule of thumb. Mitigation: monitor these numbers monthly "
           "and, if a gap persists on more data, set per-city thresholds so that TPR is equal across cities; the "
           "trade-off is a higher total cost (the single cost-optimal threshold is no longer used everywhere) and a "
           "rule that is harder to explain."]

# ------------------------------------------------------------ privacy
PRIVACY = {
    "orders.csv": {"order_id": "quasi-identifier", "customer_id": "direct identifier", "restaurant_id": "non-identifying",
                   "order_ts": "quasi-identifier", "city": "quasi-identifier", "items": "non-identifying",
                   "order_value_inr": "non-identifying", "distance_km": "quasi-identifier",
                   "prep_time_min": "non-identifying", "rider_load": "non-identifying", "weather": "non-identifying",
                   "payment_mode": "non-identifying", "promo_used": "non-identifying",
                   "delivery_time_min": "non-identifying", "cancelled": "non-identifying", "refund_issued": "non-identifying"},
    "customers.csv": {"customer_id": "direct identifier", "city": "quasi-identifier", "monthly_orders": "quasi-identifier",
                      "avg_order_value_inr": "quasi-identifier", "promo_share": "non-identifying",
                      "late_night_share": "quasi-identifier"},
    "restaurants.csv": {"restaurant_id": "non-identifying", "cuisine": "non-identifying", "rating": "non-identifying",
                        "avg_prep_min": "non-identifying", "price_tier": "non-identifying"},
    "interactions.csv": {"user_id": "direct identifier", "restaurant_id": "non-identifying", "rating": "non-identifying"},
    "tickets.csv": {"ticket_id": "quasi-identifier", "text": "quasi-identifier", "category": "non-identifying"},
    "anomaly_truth.csv": {"order_id": "quasi-identifier"},
    "help_center.json": {"doc_id": "non-identifying", "text": "non-identifying"},
    "golden_set.json": {"question": "non-identifying", "expected_doc_id": "non-identifying"},
}
REASON = {"direct identifier": "points to one person on its own (a stable personal key)",
          "quasi-identifier": "not identifying alone, but can single a person out when combined (time, place, habits, free text)",
          "non-identifying": "describes the order, restaurant or policy, not the person"}
prows = []
for file, cols in PRIVACY.items():
    path = f"data/{file}"
    actual = (list(pd.read_csv(path, nrows=1).columns) if file.endswith(".csv")
              else list(json.load(open(path, encoding="utf-8"))[0].keys()))
    assert set(actual) == set(cols), f"privacy table does not cover every column of {file}"
    prows += [{"file": file, "column / key": c, "class": k, "reason": REASON[k]} for c, k in cols.items()]
print(f"privacy table covers {len(prows)} columns/keys across {len(PRIVACY)} files (asserted complete)")
report += ["### (ii) Privacy", md_table(pd.DataFrame(prows)),
           "Pseudonymisation replaces an identifier with a key that can be linked back to the person only with "
           "separately held extra information (for example a salted hash). Anonymisation removes identifying "
           "information irreversibly, so nobody can re-identify the person.",
           "Decision: prediction logs store **no identifiers at all** (no customer, order or restaurant id, no request "
           "body). Monitoring only needs the prediction, confidence, model version and latency; if an incident ever "
           "needs a link to an order, a pseudonymised order key (salted hash, salt kept outside the log store) would "
           "be the most that is added, never the raw id."]

# ------------------------------------------------------------ human oversight bands
sweep = pd.read_csv("experiments/cancel_cost_sweep.csv")
CALL_COST = 60   # INR, assumed cost of a human support call (four confirmation messages)
high = float(sweep.loc[sweep.precision >= CALL_COST / 120, "threshold"].min())
bands = [("low", 0.0, thr, "no action", 0), ("medium", thr, high, "proactive confirmation message", 15),
         ("high", high, 1.01, "human support call", CALL_COST)]
orows = []
for name, lo, hi, action, unit in bands:
    in_band = (prob >= lo) & (prob < hi)
    n = in_band.sum()
    cancels = test.cancelled.to_numpy()[in_band].sum()
    per_1000 = n / len(test) * 1000
    action_cost = unit * per_1000
    missed = cancels / len(test) * 1000 * 120 if name == "low" else 0.0
    orows.append({"band": name, "probability range": f"[{lo:.2f}, {min(hi, 1):.2f}{']' if hi > 1 else ')'}",
                  "action": action, "orders per 1,000": per_1000,
                  "cancellations per 1,000": cancels / len(test) * 1000,
                  "action cost INR per 1,000": action_cost, "missed-cancellation cost INR per 1,000": missed})
odf = pd.DataFrame(orows)
print(odf.round(2).to_string(index=False))
report += ["### (iii) Documentation",
           "`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (decision records and "
           "risk register).",
           "### (iv) Human oversight policy",
           f"Bands come from the Stage 2 cost sweep: below the cost-optimal threshold {thr:.2f} acting costs more than "
           f"it saves; from {thr:.2f} a confirmation message (INR 15) pays off; from {high:.2f} - the lowest swept "
           f"threshold where at least half of the flagged training orders (out-of-fold) were really cancelled - a "
           f"human call (assumed INR {CALL_COST}) pays off, because 0.5 x INR 120 = INR 60. Volumes are measured on the "
           "test set.", md_table(odf, 2)]
write_report("reports/partE_serving_and_responsible_ai.md", report)
