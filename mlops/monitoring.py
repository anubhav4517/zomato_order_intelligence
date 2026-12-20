"""Structured prediction logging and in-memory metrics: a counter, a gauge and a latency distribution."""
import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"


class Monitor:
    def __init__(self, log_path=LOG_PATH):
        self.log_path = log_path
        self.lock = threading.Lock()
        self.total_predictions = 0               # counter
        self.total_errors = 0                    # counter
        self.recent_flags = deque(maxlen=100)    # for the gauge: last 100 cancel-risk flags
        self.latencies_ms = []                   # latency distribution
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def record(self, endpoint, model_version, prediction, confidence, latency_ms, flag=None):
        """Write one JSON line. Only derived values are logged: never the request body or personal data."""
        line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "endpoint": endpoint, "model_version": model_version, "prediction": prediction,
                "confidence": confidence, "latency_ms": round(latency_ms, 3)}
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if flag is not None:
                self.recent_flags.append(int(flag))
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")

    def record_error(self):
        with self.lock:
            self.total_errors += 1

    def flagged_share(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {"p50": None, "p95": None, "p99": None}
        p50, p95, p99 = np.percentile(self.latencies_ms, [50, 95, 99])
        return {"p50": float(p50), "p95": float(p95), "p99": float(p99)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share(), "latency_ms": self.latency_percentiles(),
                "latency_samples": len(self.latencies_ms)}
