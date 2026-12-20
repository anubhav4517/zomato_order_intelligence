# Part E - Serving, MLOps, monitoring and responsible AI

Numbers are printed by `scripts/partE_report.py`, `scripts/partE_monitoring.py`, `tests/api_checks.py` and `mlops/pipeline_gates.py`; their raw output is pasted in `docs/verification_log.md`.

## 1. API

`app/main.py` (FastAPI): `GET /`, `GET /health` -> `{"status": "ok"}`, `GET /info` (model names, versions = first 12 hex digits of each file's SHA-256, feature lists), `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`, plus `GET /metrics`. Requests are validated by Pydantic (`items >= 1`, `weather` in clear/rain/heavy_rain, five cities, four payment modes, `promo_used` 0/1). Both pipelines are loaded once in the start-up lifespan and both start with `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`, so the service runs exactly the training feature code with the training-set frequency counts (no training-serving skew). `tests/api_checks.py` asserts 200s for valid input, 422 for `items = 0` and `weather = 'snow'`, API == offline predictions within 1e-9 for five complete test rows, and a refused injection on `/support/ask`.

## 2. Packaging

`requirements.txt` pins every imported package; `Dockerfile` starts from `python:3.12-slim`, sets `/app` as the working directory, copies and installs requirements before the code (layer caching), installs the PyTorch CPU build, and runs Uvicorn on 0.0.0.0:8000. `.gitignore` excludes caches, virtual environments, `chroma_store/` and `logs/`. Inside the container `/support/ask` returns the refusal string because the Chroma store and the Hugging Face models are not in the image; this is documented in the verification log.

## 3. Release gates

`mlops/pipeline_gates.py` runs a data gate (no NaN after the pipeline's imputation, exact feature count, binary target, no constant feature, minority share >= 5%), a model gate (ETA RMSE at least 30% below baseline, PR-AUC >= 2 x positive rate, no NaN probabilities) and an output gate (labels in {0, 1}, ETA > 0); any failure exits with status 1. The verification log shows a passing run and a failing run (distance_km made constant). The 5% minority threshold is a parameter (`--min-minority`) because a naturally rare event such as a 6.5% cancellation rate is valid data, and a stricter fixed rule would block every correct release.

## 4. Structured logging and monitoring

Every prediction appends one JSON line to `logs/predictions.jsonl` (git-ignored) with timestamp, endpoint, model version, prediction, confidence (cancel: max(p, 1 - p); ETA: 1 - test RMSE / estimate) and latency; never the request body or personal data (asserted). `mlops/monitoring.py` keeps a counter (predictions, errors), a gauge (flagged share of the last 100 cancel-risk predictions) and the latency distribution.

| requests | errors (invalid bodies) | flagged share (last 100) | P50 ms | P95 ms | P99 ms | mean ms | max ms |
|---|---|---|---|---|---|---|---|
| 200 | 1 | 0.150 | 31.647 | 55.897 | 75.893 | 35.046 | 203.040 |

P99 matters more than the average because the slowest 1% of requests is what real customers feel at checkout, and an average hides a long tail. 20 sample log lines are in the verification log.

## 5. Drift detection (reference: data/train.csv)

KS test and PSI (10 reference-quantile bins, duplicate edges dropped, 1e-4 added to empty bins; weather over clear/rain/heavy_rain/missing with 193 of 9568 training rows and 46 of 2392 test rows missing). prep_time_min is monitored although it is not a model feature. Status: PSI < 0.1 no drift, 0.1-0.2 monitor, > 0.2 significant.

### (a) data/test.csv

| feature | model feature | KS statistic | KS p-value | PSI bins | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 0.0080 | 1 | 6 | 0.0007 | no drift |
| order_value_inr | yes | 0.0133 | 0.886 | 10 | 0.0017 | no drift |
| distance_km | yes | 0.0142 | 0.847 | 10 | 0.0031 | no drift |
| prep_time_min | not a model feature | 0.0144 | 0.832 | 10 | 0.0030 | no drift |
| rider_load | yes | 0.0048 | 1 | 5 | 0.0009 | no drift |
| promo_used | yes | 0.0080 | 1 | 1 | 0.0000 | no drift |
| weather (4 categories) | yes | nan | n/a | 4 | 0.0007 | no drift |

### (b) shifted test copy (distance_km + 4; 414 rows relabelled so heavy_rain = 598 of 2392 rows, 25%)

| feature | model feature | KS statistic | KS p-value | PSI bins | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 0.0080 | 1 | 6 | 0.0007 | no drift |
| order_value_inr | yes | 0.0133 | 0.886 | 10 | 0.0017 | no drift |
| distance_km | yes | 0.6178 | 3.41e-321 | 10 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 0.0144 | 0.832 | 10 | 0.0030 | no drift |
| rider_load | yes | 0.0048 | 1 | 5 | 0.0009 | no drift |
| promo_used | yes | 0.0080 | 1 | 1 | 0.0000 | no drift |
| weather (4 categories) | yes | nan | n/a | 4 | 0.2326 | significant drift |

The unshifted test set shows no PSI above 0.2; the shifted copy shows significant drift for distance_km (PSI 4.89) and weather.

Retraining rule: if any model feature has PSI above 0.2 for two consecutive weekly checks, or the live ETA RMSE or cancel PR-AUC breaks its release gate, retrain on the latest 120 days and re-run every gate before release. A PSI between 0.1 and 0.2 opens a monitoring ticket but does not trigger retraining.

## 6. Responsible AI

### (i) Fairness by city (test set, threshold 0.61)

| city | orders | positives | selection rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1641 | 0.4848 | 0.1423 | 0.1882 |
| Delhi | 450 | 25 | 0.1267 | 0.5600 | 0.1012 | 0.2456 |
| Hyderabad | 426 | 29 | 0.1620 | 0.6552 | 0.1259 | 0.2754 |
| Mumbai | 525 | 29 | 0.1810 | 0.6552 | 0.1532 | 0.2000 |
| Pune | 473 | 41 | 0.1543 | 0.4634 | 0.1250 | 0.2603 |

| demographic parity difference | equal-opportunity difference | selection ratio (min/max) | flag (< 0.80) |
|---|---|---|---|
| 0.0543 | 0.1918 | 0.7000 | yes |

Interpretation: each city has only 25-41 cancelled test orders, so a TPR difference of this size can move by several points when two or three orders change; the gaps are therefore weak evidence. City is not a strong driver in the model (it does not appear in the SHAP top 5), so differences mostly reflect each city's mix of distance, COD and rain. The selection ratio is below the 0.80 rule of thumb. Mitigation: monitor these numbers monthly and, if a gap persists on more data, set per-city thresholds so that TPR is equal across cities; the trade-off is a higher total cost (the single cost-optimal threshold is no longer used everywhere) and a rule that is harder to explain.

### (ii) Privacy

| file | column / key | class | reason |
|---|---|---|---|
| orders.csv | order_id | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| orders.csv | customer_id | direct identifier | points to one person on its own (a stable personal key) |
| orders.csv | restaurant_id | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | order_ts | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| orders.csv | city | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| orders.csv | items | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | order_value_inr | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | distance_km | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| orders.csv | prep_time_min | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | rider_load | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | weather | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | payment_mode | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | promo_used | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | delivery_time_min | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | cancelled | non-identifying | describes the order, restaurant or policy, not the person |
| orders.csv | refund_issued | non-identifying | describes the order, restaurant or policy, not the person |
| customers.csv | customer_id | direct identifier | points to one person on its own (a stable personal key) |
| customers.csv | city | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| customers.csv | monthly_orders | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| customers.csv | avg_order_value_inr | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| customers.csv | promo_share | non-identifying | describes the order, restaurant or policy, not the person |
| customers.csv | late_night_share | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| restaurants.csv | restaurant_id | non-identifying | describes the order, restaurant or policy, not the person |
| restaurants.csv | cuisine | non-identifying | describes the order, restaurant or policy, not the person |
| restaurants.csv | rating | non-identifying | describes the order, restaurant or policy, not the person |
| restaurants.csv | avg_prep_min | non-identifying | describes the order, restaurant or policy, not the person |
| restaurants.csv | price_tier | non-identifying | describes the order, restaurant or policy, not the person |
| interactions.csv | user_id | direct identifier | points to one person on its own (a stable personal key) |
| interactions.csv | restaurant_id | non-identifying | describes the order, restaurant or policy, not the person |
| interactions.csv | rating | non-identifying | describes the order, restaurant or policy, not the person |
| tickets.csv | ticket_id | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| tickets.csv | text | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| tickets.csv | category | non-identifying | describes the order, restaurant or policy, not the person |
| anomaly_truth.csv | order_id | quasi-identifier | not identifying alone, but can single a person out when combined (time, place, habits, free text) |
| help_center.json | doc_id | non-identifying | describes the order, restaurant or policy, not the person |
| help_center.json | text | non-identifying | describes the order, restaurant or policy, not the person |
| golden_set.json | question | non-identifying | describes the order, restaurant or policy, not the person |
| golden_set.json | expected_doc_id | non-identifying | describes the order, restaurant or policy, not the person |

Pseudonymisation replaces an identifier with a key that can be linked back to the person only with separately held extra information (for example a salted hash). Anonymisation removes identifying information irreversibly, so nobody can re-identify the person.

Decision: prediction logs store **no identifiers at all** (no customer, order or restaurant id, no request body). Monitoring only needs the prediction, confidence, model version and latency; if an incident ever needs a link to an order, a pseudonymised order key (salted hash, salt kept outside the log store) would be the most that is added, never the raw id.

### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (decision records and risk register).

### (iv) Human oversight policy

Bands come from the Stage 2 cost sweep: below the cost-optimal threshold 0.61 acting costs more than it saves; from 0.61 a confirmation message (INR 15) pays off; from 0.89 - the lowest swept threshold where at least half of the flagged training orders (out-of-fold) were really cancelled - a human call (assumed INR 60) pays off, because 0.5 x INR 120 = INR 60. Volumes are measured on the test set.

| band | probability range | action | orders per 1,000 | cancellations per 1,000 | action cost INR per 1,000 | missed-cancellation cost INR per 1,000 |
|---|---|---|---|---|---|---|
| low | [0.00, 0.61) | no action | 841.56 | 29.26 | 0.00 | 3511.71 |
| medium | [0.61, 0.89) | proactive confirmation message | 144.23 | 27.59 | 2163.46 | 0.00 |
| high | [0.89, 1.00] | human support call | 14.21 | 8.78 | 852.84 | 0.00 |
