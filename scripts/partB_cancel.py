"""Part B Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel.py
No choice (approach, pruning, threshold) uses the test set; test figures are reported after the choice.
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features, compute_freq_counts,
                          feature_names, make_pipeline, make_preprocessor)
from src.utils import SEED, md_table, set_seed, sha256_file, write_report

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*zero_division.*")
set_seed()
TARGET = "cancelled"
COST_FN, COST_FP = 120, 15          # INR: missed cancellation, needless confirmation call
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq = compute_freq_counts(train)
report = ["# Part B Stage 2 - Cancellation-risk classifier", "All numbers are printed by `scripts/partB_cancel.py`."]


def cost_per_1000(y, flag):
    """Expected cost in INR per 1,000 orders."""
    fn = int(((y == 1) & (flag == 0)).sum())
    fp = int(((y == 0) & (flag == 1)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


def metrics_at(y, prob, thr):
    flag = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {"threshold": thr, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": precision_score(y, flag, zero_division=0), "recall": recall_score(y, flag),
            "f1": f1_score(y, flag), "cost_inr_per_1000": cost_per_1000(y, flag)}


# ------------------------------------------------------------ task 9: framing and imbalance
counts = pd.DataFrame({"set": ["train", "test"],
                       "completed (0)": [int((y_tr == 0).sum()), int((y_te == 0).sum())],
                       "cancelled (1)": [int((y_tr == 1).sum()), int((y_te == 1).sum())],
                       "positive rate": [y_tr.mean(), y_te.mean()]})
dummy = DummyClassifier(strategy="constant", constant=0).fit(train, y_tr)
dummy_acc = accuracy_score(y_te, dummy.predict(test))
noskill = y_te.mean()
print(counts.to_string(index=False))
print(f"dummy 'never cancelled' test accuracy = {dummy_acc:.4f} | no-skill PR-AUC = {noskill:.4f}")
report += ["## 9. Framing and imbalance",
           "Positive class: `cancelled = 1` (the order is cancelled before delivery). A false negative costs "
           "INR 120 (wasted rider dispatch), a false positive INR 15 (a confirmation call).",
           md_table(counts),
           f"A dummy that always says *not cancelled* scores **{dummy_acc:.4f}** test accuracy while catching "
           f"zero cancellations. The no-skill precision-recall AUC equals the positive rate, **{noskill:.4f}**.",
           "Accuracy is dominated by the 93% majority class, so a useless model looks excellent; ROC-AUC is "
           "also flattering because the huge number of true negatives keeps the false-positive rate tiny. "
           "Precision-recall AUC focuses on the rare cancelled orders and on how many flags are wrong, which "
           "is exactly what drives the business cost."]

# ------------------------------------------------------------ task 10: leakage demonstration
LEAK = ["refund_issued", "delivery_time_min"]


def leaky_features(df, freq_counts):
    """build_features plus the two leaking columns (for the demonstration only)."""
    out = build_features(df, freq_counts)
    out[LEAK] = df[LEAK].to_numpy()
    return out


leaky_prep = make_preprocessor(linear=True)
leaky_prep.transformers[0] = ("num", leaky_prep.transformers[0][1], NUMERIC_FEATURES + LEAK)
leaky = Pipeline([("features", FunctionTransformer(leaky_features, kw_args={"freq_counts": freq})),
                  ("prep", leaky_prep), ("model", LogisticRegression(max_iter=1000))]).fit(train, y_tr)
leak_auc = roc_auc_score(y_te, leaky.predict_proba(test)[:, 1])
print(f"LEAKY logistic regression (refund_issued + delivery_time_min) test ROC-AUC = {leak_auc:.4f}")
report += ["## 10. Leakage audit",
           f"A plain logistic regression trained **with** refund_issued and delivery_time_min reaches a test "
           f"ROC-AUC of **{leak_auc:.4f}** (reporting figure). That is too good to be true: refund_issued is "
           "written after the order outcome (it is 1 for every cancelled order) and delivery_time_min is only "
           "known once the food arrives. Neither exists when the order is placed, so both are removed and the "
           "leak-free Stage 1 feature set is used from here on.",
           md_table(pd.DataFrame([
               ("refund_issued", "excluded", "recorded after the outcome; equals 1 for every cancellation"),
               ("delivery_time_min", "excluded", "only known after delivery (and undefined for a cancelled order)"),
               ("prep_time_min", "excluded", "same decision as Stage 1: actual kitchen time is not known at order time"),
               ("rider_load", "kept", "same decision as Stage 1: known by dispatch when the order is placed"),
               ("order_id, customer_id", "excluded", "identifiers (see Stage 1 register)"),
           ], columns=["column", "decision", "reason at order time"]))]

# ------------------------------------------------------------ task 11: logistic regression
lr = make_pipeline(LogisticRegression(max_iter=1000), freq, linear=True).fit(train, y_tr)
prob_lr = lr.predict_proba(test)[:, 1]
pred_lr = lr.predict(test)
tn, fp, fn, tp = confusion_matrix(y_te, pred_lr).ravel()
hand_p = tp / (tp + fp) if tp + fp else 0.0
hand_r = tp / (tp + fn)
hand_f1 = 2 * hand_p * hand_r / (hand_p + hand_r) if hand_p + hand_r else 0.0
lib_p, lib_r, lib_f1 = precision_score(y_te, pred_lr, zero_division=0), recall_score(y_te, pred_lr), f1_score(y_te, pred_lr)
assert abs(hand_p - lib_p) < 1e-12 and abs(hand_r - lib_r) < 1e-12 and abs(hand_f1 - lib_f1) < 1e-12
print(f"LR default @0.5: TN={tn} FP={fp} FN={fn} TP={tp} | P={lib_p:.4f} R={lib_r:.4f} F1={lib_f1:.4f}")
print(f"hand-computed P={hand_p:.4f} R={hand_r:.4f} F1={hand_f1:.4f} -> equal to library values (asserted)")
five = pd.DataFrame({"order_id": test.order_id.head(5), "predicted class (0.5)": pred_lr[:5],
                     "predicted probability": prob_lr[:5], "actual": y_te[:5]})
lrw = make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, linear=True).fit(train, y_tr)
w = metrics_at(y_te, lrw.predict_proba(test)[:, 1], 0.5)
print(f"LR class-weighted @0.5: TN={w['TN']} FP={w['FP']} FN={w['FN']} TP={w['TP']} | P={w['precision']:.4f} "
      f"R={w['recall']:.4f} F1={w['f1']:.4f}")
d = metrics_at(y_te, prob_lr, 0.5)
report += ["## 11. Logistic regression (test set, threshold 0.5)",
           md_table(pd.DataFrame([{"model": "default", **d}, {"model": "class_weight='balanced'", **w}]).drop(
               columns=["threshold", "cost_inr_per_1000"])),
           "Class predictions versus probabilities for five test orders: the class is just the probability "
           "cut at 0.5, so it throws away how risky an order is.", md_table(five),
           f"Hand check from the confusion-matrix cells: precision = TP/(TP+FP) = {hand_p:.4f}, recall = "
           f"TP/(TP+FN) = {hand_r:.4f}, F1 = {hand_f1:.4f}; all equal the scikit-learn values (asserted).",
           "With default weights the model almost never reaches 0.5 for a rare class, so recall is very low; "
           "class weights move the probabilities up for cancellations and raise recall at the cost of precision."]

# ------------------------------------------------------------ task 12: five approaches, same folds
ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
smote_pipe = ImbPipeline([       # SMOTE runs only when the pipeline is FIT, i.e. only on training folds
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
    ("prep", make_preprocessor(linear=True)),
    ("smote", SMOTE(random_state=SEED)),
    ("model", LogisticRegression(max_iter=1000)),
])
APPROACHES = {
    "a_logreg_default": make_pipeline(LogisticRegression(max_iter=1000), freq, True),
    "b_logreg_class_weight": make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, True),
    "c_logreg_smote": smote_pipe,
    "d_rf_class_weight": make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                              class_weight="balanced", random_state=SEED,
                                                              n_jobs=-1), freq, False),
    "e_xgb_scale_pos_weight": make_pipeline(XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                                          scale_pos_weight=ratio, random_state=SEED, n_jobs=-1,
                                                          eval_metric="logloss"), freq, False),
}
SCORING = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, pipe in APPROACHES.items():
    res = cross_validate(pipe, train, y_tr, cv=SKF, scoring=SCORING)
    rows.append({"approach": name, **{m: res[f"test_{m}"].mean() for m in SCORING},
                 "pr_auc_fold_std": res["test_pr_auc"].std()})
    print(f"{name:<24} " + " ".join(f"{m}={rows[-1][m]:.4f}" for m in list(SCORING) + ["pr_auc_fold_std"]))
cmp = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
best_name = cmp.loc[0, "approach"]
gap = cmp.loc[0, "pr_auc"] - cmp.loc[1, "pr_auc"]
near_tie = gap < cmp.loc[0, "pr_auc_fold_std"]
print(f"best by mean CV PR-AUC: {best_name} (gap to 2nd {gap:.4f}, fold std {cmp.loc[0, 'pr_auc_fold_std']:.4f}, near tie: {near_tie})")
report += ["## 12. Five approaches, stratified 5-fold CV (shuffle, seed 42, same folds for all)",
           f"XGBoost uses scale_pos_weight = negatives/positives = {ratio:.3f}. SMOTE sits inside an "
           "`imblearn.pipeline.Pipeline` (features -> prep -> SMOTE -> model), so it is applied only when the "
           "pipeline is fitted on a training fold; validation folds and the test set are never oversampled.",
           md_table(cmp),
           f"Chosen approach: **{best_name}** (highest mean CV PR-AUC). "
           + (f"The gap to the runner-up ({cmp.loc[1, 'approach']}) is only {gap:.4f}, smaller than one fold "
              f"standard deviation ({cmp.loc[0, 'pr_auc_fold_std']:.4f}), so this is a statistical near-tie; "
              "the stated criterion still picks the top mean." if near_tie else
              f"It leads the runner-up by {gap:.4f}, more than one fold standard deviation.")]

# ------------------------------------------------------------ task 13: decision tree and pruning
tree_full = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq, False).fit(train, y_tr)
tree_pruned = make_pipeline(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50,
                                                   random_state=SEED), freq, False).fit(train, y_tr)
tree_rows = []
for name, t in [("unpruned", tree_full), ("pruned (max_depth=4, min_samples_leaf=50)", tree_pruned)]:
    tr_ap = average_precision_score(y_tr, t.predict_proba(train)[:, 1])
    te_ap = average_precision_score(y_te, t.predict_proba(test)[:, 1])
    tree_rows.append({"tree": name, "train PR-AUC": tr_ap, "test PR-AUC": te_ap, "gap": tr_ap - te_ap,
                      "depth": t.named_steps["model"].get_depth()})
tree_df = pd.DataFrame(tree_rows)
p1 = y_tr.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = tree_pruned.named_steps["model"].tree_.impurity[0]
assert abs(gini_hand - gini_lib) < 1e-9
rules = export_text(tree_pruned.named_steps["model"], feature_names=feature_names(tree_pruned), max_depth=4)
print(tree_df.round(4).to_string(index=False))
print(f"root Gini by hand = {gini_hand:.10f} | library = {gini_lib:.10f} (asserted within 1e-9)")
report += ["## 13. Interpretable tree and pruning", md_table(tree_df),
           "The unpruned tree memorises the training set (train PR-AUC near 1) and generalises poorly; pruning "
           "shrinks the train-test gap sharply.",
           f"Root Gini impurity by hand: 1 - (p0^2 + p1^2) with p1 = {p1:.6f} gives **{gini_hand:.10f}**; the "
           f"library's root impurity is {gini_lib:.10f} (equal within 1e-9, asserted).",
           "Pruned tree rules (depth <= 4):", "```text\n" + rules.strip() + "\n```"]

# ------------------------------------------------------------ task 14: threshold by business cost
best_pipe = APPROACHES[best_name]
oof = cross_val_predict(best_pipe, train, y_tr, cv=SKF, method="predict_proba")[:, 1]
sweep = pd.DataFrame([metrics_at(y_tr, oof, round(t, 2)) for t in np.arange(0.05, 0.951, 0.01)])
best_thr = float(sweep.loc[sweep.cost_inr_per_1000.idxmin(), "threshold"])
sweep.to_csv("experiments/cancel_cost_sweep.csv", index=False)
best_pipe.fit(train, y_tr)
prob_te = best_pipe.predict_proba(test)[:, 1]
at_best, at_half = metrics_at(y_te, prob_te, best_thr), metrics_at(y_te, prob_te, 0.5)
test_pr_auc = average_precision_score(y_te, prob_te)
print(f"cost sweep 0.05..0.95 on training OOF probabilities -> threshold {best_thr:.2f} "
      f"(OOF cost {sweep.cost_inr_per_1000.min():.2f} INR/1000)")
print(f"TEST @ {best_thr:.2f}: cost={at_best['cost_inr_per_1000']:.2f} recall={at_best['recall']:.4f} "
      f"precision={at_best['precision']:.4f} | @0.50: cost={at_half['cost_inr_per_1000']:.2f} "
      f"recall={at_half['recall']:.4f} precision={at_half['precision']:.4f}")
print(f"chosen model test PR-AUC = {test_pr_auc:.4f}")
os.makedirs("models", exist_ok=True)
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": best_thr, "model": best_name, "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP,
               "chosen_on": "training out-of-fold probabilities (stratified 5-fold, seed 42)"}, f, indent=2)
shown = sweep[sweep.threshold.isin([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 0.9]) | (sweep.threshold == best_thr)]
report += ["## 14. Threshold tuning by business cost",
           "Expected cost = (120 x FN + 15 x FP) / orders x 1,000, swept over 0.05 to 0.95 in steps of 0.01 "
           "on **out-of-fold training probabilities** (full sweep: `experiments/cancel_cost_sweep.csv`).",
           md_table(shown.drop(columns=["f1"]), 3),
           f"Chosen threshold: **{best_thr:.2f}** (saved to `models/cancel_threshold.json`). Applied unchanged to the test set:",
           md_table(pd.DataFrame([{"rule": f"cost-optimal {best_thr:.2f}", **at_best}, {"rule": "default 0.50", **at_half}]).drop(columns=["threshold"]), 3),
           f"Test PR-AUC of the chosen model: {test_pr_auc:.4f}. A flag costs eight times less than a miss, so "
           "the cost-optimal threshold sits well below 0.5 and trades many cheap calls for fewer expensive misses."]

# ------------------------------------------------------------ task 15: SHAP on the XGBoost model
xgb_pipe = APPROACHES["e_xgb_scale_pos_weight"]
if best_name != "e_xgb_scale_pos_weight":
    xgb_pipe.fit(train, y_tr)
X_te = xgb_pipe[:-1].transform(test)
names = feature_names(xgb_pipe)
xgb = xgb_pipe.named_steps["model"]
import shap  # imported here because it is slow to import
explainer = shap.TreeExplainer(xgb)
sv = explainer.shap_values(X_te)
base = float(np.ravel(explainer.expected_value)[0])
margin = xgb.predict(X_te, output_margin=True)
glob = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False).head(5)
p_xgb = xgb.predict_proba(X_te)[:, 1]
order = np.argsort(p_xgb)
picks = {"highest risk": order[-1], "median risk": order[len(order) // 2], "lowest risk": order[0]}
local_rows, sentences = [], []
for label, i in picks.items():
    assert abs(base + sv[i].sum() - margin[i]) < 1e-4, "SHAP additivity failed"
    top = pd.Series(sv[i], index=names).reindex(pd.Series(sv[i], index=names).abs().sort_values(ascending=False).index).head(3)
    local_rows.append({"order": f"{label} (order_id {test.order_id.iloc[i]})", "probability": p_xgb[i],
                       "base value": base, "raw margin": margin[i],
                       **{f"contribution {k + 1}": f"{n} {v:+.3f}" for k, (n, v) in enumerate(top.items())}})
    drivers = " and ".join(f"{n.split('__')[1]} {'raises' if v > 0 else 'lowers'} it" for n, v in top.head(2).items())
    sentences.append(f"- **{label}** (order {test.order_id.iloc[i]}, risk {p_xgb[i]:.1%}): {drivers} the most "
                     f"compared with an average order.")
    print(f"{label}: base={base:.4f} + sum(shap)={sv[i].sum():.4f} = {base + sv[i].sum():.4f} vs margin {margin[i]:.4f} OK")
print("SHAP global top5 (mean |SHAP|):", glob.round(4).to_dict())
report += ["## 15. SHAP explanation (XGBoost, TreeExplainer, test set)",
           "### Global importance (mean absolute SHAP value, log-odds)",
           md_table(pd.DataFrame({"feature": glob.index, "mean |SHAP|": glob.values})),
           "### Three test orders", md_table(pd.DataFrame(local_rows)),
           "For every order base value + sum of SHAP values equals the raw log-odds margin "
           "(`predict(X, output_margin=True)`) within 1e-4 (asserted).",
           "Plain-language reading for an operations manager:", "\n".join(sentences)]

# ------------------------------------------------------------ task 16: save the chosen pipeline
path = "models/cancel_pipeline.joblib"
joblib.dump(best_pipe, path, compress=3)
size_mb = os.path.getsize(path) / 1e6
assert size_mb < 25 and type(best_pipe.steps[0][1]).__name__ == "FunctionTransformer"
print(f"saved {path}: {size_mb:.3f} MB, sha256 {sha256_file(path)}")
report += ["## 16. Artefact",
           f"`models/cancel_pipeline.joblib` ({best_name}, {size_mb:.3f} MB, SHA-256 `{sha256_file(path)}`), "
           "first step `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`; threshold in "
           "`models/cancel_threshold.json`. Never load a model file from an untrusted source."]
write_report("reports/partB_cancel_risk.md", report)
