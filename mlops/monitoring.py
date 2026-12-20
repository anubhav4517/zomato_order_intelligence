"""Structured prediction logging and in-memory metrics: a counter, a gauge and a latency distribution."""
import json
import logging
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"
LATENCY_WINDOW = 10_000   # latency percentiles use the most recent N predictions (bounded memory)
FLAG_WINDOW = 100         # gauge: last 100 cancel-risk flags

log = logging.getLogger(__name__)


def _to_builtin(value):
    """Convert numpy scalars to plain Python types so json.dumps can handle them."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class Monitor:
    def __init__(self, log_path=LOG_PATH):
        self.log_path = log_path
        self.lock = threading.Lock()
        self.total_predictions = 0                          # counter
        self.total_errors = 0                               # counter
        self.recent_flags = deque(maxlen=FLAG_WINDOW)       # gauge window
        self.latencies_ms = deque(maxlen=LATENCY_WINDOW)    # bounded latency window
        log_dir = os.path.dirname(log_path)
        if log_dir:  # os.makedirs("") raises, so only create a directory when the path has one
            os.makedirs(log_dir, exist_ok=True)

    def record(self, endpoint, model_version, prediction, confidence, latency_ms, flag=None):
        """Write one JSON line. Only derived values are logged: never the request body or personal data."""
        line = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "endpoint": endpoint,
            "model_version": model_version,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(float(latency_ms), 3),
        }
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))
            if flag is not None:
                self.recent_flags.append(int(flag))
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(line, default=_to_builtin) + "\n")
            except (OSError, TypeError, ValueError):
                # A logging failure should not make the prediction fail. The counters above are still updated.
                log.exception("Could not write prediction log to %s", self.log_path)

    def record_error(self):
        with self.lock:
            self.total_errors += 1

    def flagged_share(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        with self.lock:
            flags = list(self.recent_flags)
        return float(np.mean(flags)) if flags else 0.0

    def latency_percentiles(self):
        with self.lock:
            latencies = list(self.latencies_ms)
        if not latencies:
            return {"p50": None, "p95": None, "p99": None}
        p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
        return {"p50": float(p50), "p95": float(p95), "p99": float(p99)}

    def snapshot(self):
        # Read everything under one lock so the numbers in a snapshot describe the same moment.
        with self.lock:
            flags = list(self.recent_flags)
            latencies = list(self.latencies_ms)
            total_predictions = self.total_predictions
            total_errors = self.total_errors
        if latencies:
            p50, p95, p99 = (float(x) for x in np.percentile(latencies, [50, 95, 99]))
            latency = {"p50": p50, "p95": p95, "p99": p99}
        else:
            latency = {"p50": None, "p95": None, "p99": None}
        return {
            "total_predictions": total_predictions,
            "total_errors": total_errors,
            "flagged_share_last_100": float(np.mean(flags)) if flags else 0.0,
            "latency_ms": latency,
            "latency_samples": len(latencies),
        }


if __name__ == "__main__":
    # Quick self-checks. Run with: python monitor.py
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        m = Monitor(os.path.join(tmp, "sub", "predictions.jsonl"))
        assert m.snapshot()["latency_ms"] == {"p50": None, "p95": None, "p99": None}
        m.record("/predict/cancel-risk", "v1", np.float64(0.42), np.float32(0.42), 12.3456, flag=np.int64(1))
        m.record("/predict/eta", "v1", 31.5, None, 8.0)
        m.record_error()
        snap = m.snapshot()
        assert snap["total_predictions"] == 2 and snap["total_errors"] == 1
        assert snap["flagged_share_last_100"] == 1.0
        assert snap["latency_samples"] == 2
        with open(m.log_path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        assert rows[0]["prediction"] == 0.42 and rows[0]["latency_ms"] == 12.346
    print("all monitor checks passed")