# Verification log

Machine: Windows 11, Python 3.12.10, CPU only, 7.7 GB RAM (about 0.7 GB free during the runs).
All commands are run from the repository root. Outputs below are pasted verbatim (library warning lines removed).

## Language-model backend used for these runs
The local Qwen2.5-0.5B-Instruct model was downloaded and loads on this machine (about 40 s, about 7 s per triage
generation), and a two-ticket trial returned valid JSON. The full Part D evaluation with Qwen was stopped by the
operating system for lack of memory (less than 4 GB free), so, as the brief allows, every Part D number and every API
run below uses the deterministic stub (`ZOMATO_LLM=stub`): keyword rules for triage, the top retrieved policy text
for answers, an overlap scorer for the judge. Re-run with `ZOMATO_LLM=qwen` on a machine with at least 4 GB free.

## 1. Data generation
```text
$ .venv/Scripts/python.exe data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
exit status: 0
```

## 2. API checks (Part E task 1)
`PYTHONPATH=. ZOMATO_LLM=stub python tests/api_checks.py`
```text
$ .venv/Scripts/python.exe tests/api_checks.py
both saved pipelines start with build_features
GET /, /health, /info, /metrics -> 200
order 100376: ETA api=49.990697 offline=49.990697 | P(cancel) api=0.155223 offline=0.155223
order 105045: ETA api=58.996369 offline=58.996369 | P(cancel) api=0.658372 offline=0.658372
order 105272: ETA api=57.409238 offline=57.409238 | P(cancel) api=0.230455 offline=0.230455
order 104708: ETA api=37.451230 offline=37.451230 | P(cancel) api=0.011963 offline=0.011963
order 101619: ETA api=58.149082 offline=58.149082 | P(cancel) api=0.926324 offline=0.926324
API == offline for 5 rows: max |ETA diff| = 7.1e-15, max |P diff| = 0.0e+00 (< 1e-9)
invalid body (items = 0, weather = 'snow') -> 422
/support/ask valid question -> 200, refused=False, sources=['ZPOL-RF-02', 'ZPOL-PY-01', 'ZPOL-RF-03']
/support/ask injection attempt -> refused=True, answer="I don't have information about that. Please contact support."
ALL API CHECKS PASSED
exit status: 0
```

## 3. Release gates (Part E task 3)
### Passing run
```text
$ .venv/Scripts/python.exe mlops/pipeline_gates.py
DATA   gate: PASS
    - no NaN after imputation, 35 features as expected, binary target, no constant feature, minority share 0.0654 >= 0.05
MODEL  gate: PASS
    - ETA RMSE 5.570 <= 0.7 x baseline 14.750; cancel PR-AUC 0.3240 >= 2 x positive rate 0.1313; no NaN probabilities
OUTPUT gate: PASS
    - cancel labels in {0, 1}; all 2392 ETA predictions positive (min 22.06 min)
ALL GATES PASSED
exit status: 0
```

### Deliberately failing run (distance_km set to a constant in a copy of the training data)
```text
$ .venv/Scripts/python.exe mlops/pipeline_gates.py --constant-column distance_km
[demo] distance_km in the training copy set to the constant 3.56
DATA   gate: FAIL
    - constant feature(s): ['num__distance_km', 'cat__distance_band_long', 'cat__distance_band_medium', 'cat__distance_band_missing', 'cat__distance_band_short']
MODEL  gate: PASS
    - ETA RMSE 5.570 <= 0.7 x baseline 14.750; cancel PR-AUC 0.3240 >= 2 x positive rate 0.1313; no NaN probabilities
OUTPUT gate: PASS
    - cancel labels in {0, 1}; all 2392 ETA predictions positive (min 22.06 min)
RELEASE BLOCKED
exit status: 1
```

## 4. Monitoring: 200 simulated requests, latency and 20 sample log lines (Part E task 4)
`PYTHONPATH=. python scripts/partE_monitoring.py` (100 test orders x 2 endpoints, plus one invalid request counted as
an error). The log lines contain no request body, identifier or personal data.
```text
$ .venv/Scripts/python.exe scripts/partE_monitoring.py
requests logged: 200 | errors: 1 | flagged share of last 100 cancel predictions: 0.15
latency ms: P50=31.647 P95=55.897 P99=75.893 mean=35.046 max=203.040
{"timestamp": "2026-12-06T07:54:22.102+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 51.212, "confidence": 0.8912, "latency_ms": 203.04}
{"timestamp": "2026-12-06T07:54:22.163+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.089192, "confidence": 0.9108, "latency_ms": 45.611}
{"timestamp": "2026-12-06T07:54:22.211+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 57.366, "confidence": 0.9029, "latency_ms": 34.354}
{"timestamp": "2026-12-06T07:54:22.250+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.363905, "confidence": 0.6361, "latency_ms": 33.157}
{"timestamp": "2026-12-06T07:54:22.296+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 45.155, "confidence": 0.8766, "latency_ms": 36.746}
{"timestamp": "2026-12-06T07:54:22.331+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.065231, "confidence": 0.9348, "latency_ms": 28.25}
{"timestamp": "2026-12-06T07:54:22.365+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 37.351, "confidence": 0.8509, "latency_ms": 25.788}
{"timestamp": "2026-12-06T07:54:22.404+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.50696, "confidence": 0.507, "latency_ms": 27.651}
{"timestamp": "2026-12-06T07:54:22.440+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 48.441, "confidence": 0.885, "latency_ms": 27.755}
{"timestamp": "2026-12-06T07:54:22.483+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.063608, "confidence": 0.9364, "latency_ms": 34.693}
{"timestamp": "2026-12-06T07:54:22.526+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 59.938, "confidence": 0.9071, "latency_ms": 32.851}
{"timestamp": "2026-12-06T07:54:22.567+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.42929, "confidence": 0.5707, "latency_ms": 33.715}
{"timestamp": "2026-12-06T07:54:22.608+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 81.628, "confidence": 0.9318, "latency_ms": 32.243}
{"timestamp": "2026-12-06T07:54:22.644+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.60609, "confidence": 0.6061, "latency_ms": 29.082}
{"timestamp": "2026-12-06T07:54:22.681+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 63.293, "confidence": 0.912, "latency_ms": 31.217}
{"timestamp": "2026-12-06T07:54:22.737+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.418232, "confidence": 0.5818, "latency_ms": 46.768}
{"timestamp": "2026-12-06T07:54:22.773+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 59.701, "confidence": 0.9067, "latency_ms": 26.403}
{"timestamp": "2026-12-06T07:54:22.808+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.288414, "confidence": 0.7116, "latency_ms": 28.548}
{"timestamp": "2026-12-06T07:54:22.844+00:00", "endpoint": "/predict/eta", "model_version": "eta-0c727b95f256", "prediction": 36.476, "confidence": 0.8473, "latency_ms": 29.33}
{"timestamp": "2026-12-06T07:54:22.877+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-5a288607a900", "prediction": 0.451192, "confidence": 0.5488, "latency_ms": 27.103}
no request-body field appears in any log line (asserted)
exit status: 0
```

## 5. Docker (Part E task 2)
Commands that build and run the image:
```text
docker build -t order-intelligence .
docker run --rm -p 8000:8000 order-intelligence
curl localhost:8000/health
```
Result on this machine: **the image build could not be executed.** The Docker Desktop engine did not respond
(`docker info` returned `Request returned 500 Internal Server Error ... dockerDesktopLinuxEngine`), and the machine
has under 1 GB of free memory for a multi-gigabyte image build. As the brief allows, the Dockerfile is committed and
graded by reading it, and the same API was run locally with Uvicorn:
```text
$ PYTHONPATH=. uvicorn app.main:app --port 8000
$ curl localhost:8000/health
{"status":"ok"}
```
Inside a container, `/support/ask` would return the refusal string with `refused: true`, because the Chroma store
(git-ignored) and the Hugging Face models are not part of the image.

## 6. Frontend smoke test (extra, not graded)
With the API on port 8000 and `npm run dev` on port 3000, through the `/api` rewrite:
```text
GET  /api/health                 -> {"status":"ok"}
POST /api/predict/eta            -> {"eta_minutes":63.24392105143387,"model_version":"eta-0c727b95f256"}
POST /api/predict/eta {items:0}  -> 422
POST /api/support/ask "Do you deliver to London?" -> answered from ZPOL-PY-02 (top similarity 0.379 >= 0.30)
pages /, /eta, /cancel-risk, /support, /info -> 200
```
The London question is one of the two out-of-scope questions the 0.30 threshold lets through (see the Part D sweep:
6 of 8 refused). `npm run build` and `npm run lint` both pass.
