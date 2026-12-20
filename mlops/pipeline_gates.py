"""Release gates: data quality, model quality and output sanity. Exits with status 1 if any gate fails.

Run from the repository root:
    PYTHONPATH=. python mlops/pipeline_gates.py                                # normal run
    PYTHONPATH=. python mlops/pipeline_gates.py --constant-column distance_km  # deliberate failure demo
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

# The minimum minority-class share is configurable: cancellations are naturally rare (about 6.5%),
# so a stricter default such as 20% would block every release of a perfectly valid model.
MIN_MINORITY_SHARE = 0.05


def data_gate(train, pipeline, min_minority):
    reasons = []
    X = pipeline.named_steps["prep"].transform(pipeline.named_steps["features"].transform(train))
    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)
    expected = len(pipeline.named_steps["prep"].get_feature_names_out())
    if np.isnan(X).any():
        reasons.append("missing values remain after the pipeline's imputation")
    if X.shape[1] != expected:
        reasons.append(f"feature count {X.shape[1]} != expected {expected}")
    if set(train["cancelled"].unique()) != {0, 1}:
        reasons.append(f"cancelled is not binary: {sorted(train['cancelled'].unique())}")
    names = pipeline.named_steps["prep"].get_feature_names_out()
    constant = [n for n, s in zip(names, X.std(axis=0)) if s < 1e-9]  # tolerance for float rounding
    if constant:
        reasons.append(f"constant feature(s): {constant}")
    share = min(train["cancelled"].mean(), 1 - train["cancelled"].mean())
    if share < min_minority:
        reasons.append(f"minority share {share:.4f} < {min_minority}")
    return {"gate": "data", "passed": not reasons, "reasons": reasons or [
        f"no NaN after imputation, {X.shape[1]} features as expected, binary target, no constant feature, "
        f"minority share {share:.4f} >= {min_minority}"]}


def model_gate(train, test, eta, cancel):
    reasons = []
    base = float(np.sqrt(mean_squared_error(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))))
    rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], eta.predict(test))))
    if rmse > 0.7 * base:
        reasons.append(f"ETA RMSE {rmse:.3f} is not 30% below baseline {base:.3f}")
    prob = cancel.predict_proba(test)[:, 1]
    if np.isnan(prob).any():
        reasons.append("cancel probabilities contain NaN")
        pr_auc = float("nan")
    else:
        pr_auc = average_precision_score(test["cancelled"], prob)
        pos = test["cancelled"].mean()
        if pr_auc < 2 * pos:
            reasons.append(f"cancel PR-AUC {pr_auc:.4f} < 2 x positive rate {2 * pos:.4f}")
    return {"gate": "model", "passed": not reasons, "reasons": reasons or [
        f"ETA RMSE {rmse:.3f} <= 0.7 x baseline {base:.3f}; cancel PR-AUC {pr_auc:.4f} >= 2 x positive rate "
        f"{2 * test['cancelled'].mean():.4f}; no NaN probabilities"]}


def output_gate(test, eta, cancel, threshold):
    reasons = []
    labels = (cancel.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel labels outside {0, 1}")
    preds = eta.predict(test)
    if not (preds > 0).all():
        reasons.append(f"{int((preds <= 0).sum())} ETA predictions are not positive")
    return {"gate": "output", "passed": not reasons, "reasons": reasons or [
        f"cancel labels in {{0, 1}}; all {len(preds)} ETA predictions positive (min {preds.min():.2f} min)"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority", type=float, default=MIN_MINORITY_SHARE)
    ap.add_argument("--constant-column", default=None, help="demo: overwrite this column with a constant")
    args = ap.parse_args()
    train, test = pd.read_csv(args.train), pd.read_csv(args.test)
    if args.constant_column:
        train[args.constant_column] = float(train[args.constant_column].median())
        print(f"[demo] {args.constant_column} in the training copy set to the constant {train[args.constant_column].iloc[0]}")
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
    results = [data_gate(train, cancel, args.min_minority), model_gate(train, test, eta, cancel),
               output_gate(test, eta, cancel, threshold)]
    for r in results:
        print(f"{r['gate'].upper():<6} gate: {'PASS' if r['passed'] else 'FAIL'}")
        for reason in r["reasons"]:
            print(f"    - {reason}")
    ok = all(r["passed"] for r in results)
    print("ALL GATES PASSED" if ok else "RELEASE BLOCKED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
