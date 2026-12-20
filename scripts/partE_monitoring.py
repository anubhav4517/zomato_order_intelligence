"""Part E task 4: send 200 simulated prediction requests through the test client and report latency.

Run from the repository root:  PYTHONPATH=. python scripts/partE_monitoring.py
Writes experiments/partE_monitoring.json (read by scripts/partE_report.py).
"""
import json
import os

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from mlops.monitoring import LOG_PATH
from src.features import INPUT_COLUMNS

if os.path.exists(LOG_PATH):
    os.remove(LOG_PATH)                   # start from an empty log for this run

from app.main import app, monitor  # noqa: E402  (imported after the log reset)
from tests.api_checks import row_to_body  # noqa: E402

test = pd.read_csv("data/test.csv").dropna(subset=INPUT_COLUMNS)
sample = test.sample(100, random_state=42)
with TestClient(app) as client:
    for _, row in sample.iterrows():      # 100 orders x 2 endpoints = 200 requests
        body = row_to_body(row)
        assert client.post("/predict/eta", json=body).status_code == 200
        assert client.post("/predict/cancel-risk", json=body).status_code == 200
    client.post("/predict/eta", json=row_to_body(sample.iloc[0]) | {"items": 0})   # one invalid request
    snap = monitor.snapshot()

lines = open(LOG_PATH, encoding="utf-8").read().splitlines()
lat = monitor.latencies_ms
print(f"requests logged: {len(lines)} | errors: {snap['total_errors']} | flagged share of last 100 cancel predictions: "
      f"{snap['flagged_share_last_100']:.2f}")
print(f"latency ms: P50={snap['latency_ms']['p50']:.3f} P95={snap['latency_ms']['p95']:.3f} "
      f"P99={snap['latency_ms']['p99']:.3f} mean={np.mean(lat):.3f} max={np.max(lat):.3f}")
for line in lines[:20]:
    print(line)
banned = ["customer_id", "order_ts", "restaurant_id", "order_value_inr", "distance_km", "city"]
assert not any(b in line for line in lines for b in banned), "a log line contains request data"
print("no request-body field appears in any log line (asserted)")
json.dump({"snapshot": snap, "mean_ms": float(np.mean(lat)), "max_ms": float(np.max(lat)), "n_lines": len(lines),
           "sample_lines": lines[:20]}, open("experiments/partE_monitoring.json", "w"), indent=1)
