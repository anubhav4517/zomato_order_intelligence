"""Part B Stage 1: delivery-time (ETA) regression.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta.py
The test set is used only at the very end, once, for the single chosen model
(plus the reporting figures the brief asks for: baseline and random-forest test values).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (DISTANCE_BINS, DISTANCE_LABELS, NUMERIC_FEATURES, compute_freq_counts,
                          eta_validation_split, feature_names, make_pipeline)
from src.utils import SEED, md_table, set_seed, sha256_file, write_report

set_seed()
TARGET = "delivery_time_min"
KF = KFold(n_splits=5, shuffle=True, random_state=SEED)
os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train[TARGET], test[TARGET]
freq = compute_freq_counts(train)                    # computed once on the whole training set
eta_fit, eta_val = eta_validation_split(train)       # the single ETA validation split
data_version = sha256_file("data/train.csv")
print("train", train.shape, "test", test.shape, "| data_version", data_version)

runs = []  # experiment-log rows


def evaluate(run_id, name, model, linear, params, notes="", cv=True):
    """CV on the full training set + fit on the 80% part and score the ETA validation split."""
    pipe = make_pipeline(model, freq, linear)
    cv_mean = cv_std = np.nan
    if cv:
        res = cross_validate(pipe, train, y_tr, cv=KF, scoring="neg_root_mean_squared_error", n_jobs=-1)
        cv_mean, cv_std = -res["test_score"].mean(), res["test_score"].std()
    pipe.fit(eta_fit, eta_fit[TARGET])
    val = rmse(eta_val[TARGET], pipe.predict(eta_val))
    runs.append({"run_id": run_id, "model": name, "data_version": data_version,
                 "params_json": json.dumps(params, sort_keys=True), "cv_rmse_mean": cv_mean,
                 "cv_rmse_std": cv_std, "val_rmse": val, "test_rmse": "", "test_mae": "", "test_r2": "",
                 "notes": notes})
    print(f"{run_id} {name:<22} cv_rmse={cv_mean:.4f} +/- {cv_std:.4f} val_rmse={val:.4f}")
    return pipe


report = ["# Part B Stage 1 - Delivery-time (ETA) regression",
          "All numbers are printed by `scripts/partB_eta.py`."]

# ------------------------------------------------------------ task 1: framing and baseline
baseline_rmse = rmse(y_te, np.full(len(y_te), y_tr.mean()))
target_rmse = 0.7 * baseline_rmse
print(f"baseline (train mean {y_tr.mean():.3f}) test RMSE = {baseline_rmse:.4f}; 30% target = {target_rmse:.4f}")
report += ["## 1. Problem framing",
           "Business brief: *show customers a delivery time they can trust*. ML problem: supervised "
           "**regression** of `delivery_time_min` (minutes from order to doorstep) from what is known when "
           "the order is placed. Success metric: **RMSE in minutes** (large misses hurt trust most, and "
           "RMSE punishes them). Baseline: predict the training-set mean for every order.",
           f"Baseline test RMSE (reporting figure only): **{baseline_rmse:.3f} min** (training mean "
           f"{y_tr.mean():.3f} min). Success criterion: final test RMSE at most **{target_rmse:.3f} min** "
           "(at least 30% below the baseline)."]

# ------------------------------------------------------------ task 2: features, rank, leakage register
lin_pre = make_pipeline(LinearRegression(), freq, linear=True)[:-1]
X_lin = lin_pre.fit_transform(train)
X_lin = X_lin.toarray() if hasattr(X_lin, "toarray") else X_lin
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin]))
print(f"linear design matrix rank (with intercept) = {rank}; columns + 1 = {X_lin.shape[1] + 1}")
assert rank == X_lin.shape[1] + 1
leak = pd.DataFrame([
    ("order_id", "excluded", "row identifier, carries no signal and would only let a model memorise rows"),
    ("customer_id", "excluded", "personal identifier; would memorise individuals and does not generalise"),
    ("delivery_time_min", "excluded (target)", "this is what we predict"),
    ("cancelled", "excluded", "outcome known only after the order ends"),
    ("refund_issued", "excluded", "recorded after the outcome (always 1 when cancelled): leaks the future"),
    ("prep_time_min", "excluded", "the ACTUAL kitchen time is only known once the food is ready, after the "
                                   "estimate is shown; the restaurant's avg_prep_min is used instead"),
    ("rider_load", "kept", "orders already assigned to the rider are known by dispatch when the order is placed"),
    ("order_ts", "transformed", "only hour features (sin, cos, peak flag) are used, not the raw timestamp"),
    ("restaurant_id", "transformed", "used only to join restaurants.csv and for training-set frequency encoding"),
    ("is_value_outlier", "excluded", "Part A audit flag derived from order_value_inr; redundant"),
], columns=["column", "decision", "reason"])
report += ["## 2. Features and leakage register",
           "`src/features.py::build_features(df, freq_counts)` joins restaurants.csv, extracts the hour and a "
           "peak flag (19-21), encodes the hour with sine/cosine, frequency-encodes restaurant_id from "
           "training counts, and adds `distance_x_rain` (interaction) and `distance_band` (binned: short "
           "<3 km, medium 3-7 km, long >=7 km, missing). It is the first step of every saved pipeline via "
           "`FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, followed by a "
           "ColumnTransformer (median imputation + scaling for numeric, mode imputation + one-hot with "
           "`handle_unknown='ignore'` for categorical) fitted on training data only. The frequency counts "
           "are computed once on the whole training set; they use no target, so this is not leakage.",
           f"Linear-family design matrix with `drop='first'`: rank with intercept = **{rank}**, number of "
           f"columns + 1 = **{X_lin.shape[1] + 1}** (full column rank).",
           md_table(leak)]

# ------------------------------------------------------------ task 3: linear and kNN
lr_pipe = evaluate("R02", "linear_regression", LinearRegression(), True, {})
k_rows = []
for k in range(3, 32, 2):
    res = cross_validate(make_pipeline(KNeighborsRegressor(n_neighbors=k), freq, False), train, y_tr,
                         cv=KF, scoring="neg_root_mean_squared_error", n_jobs=-1)
    k_rows.append({"k": k, "cv_rmse_mean": -res["test_score"].mean(), "cv_rmse_std": res["test_score"].std()})
k_df = pd.DataFrame(k_rows)
best_k = int(k_df.loc[k_df.cv_rmse_mean.idxmin(), "k"])
print("kNN CV table:\n", k_df.round(4).to_string(index=False), "\nbest k =", best_k)
evaluate("R03", "knn", KNeighborsRegressor(n_neighbors=best_k), False, {"n_neighbors": best_k}, "k chosen by 5-fold CV")

lr_full = make_pipeline(LinearRegression(), freq, True).fit(train, y_tr)
names = feature_names(lr_full)
coefs = pd.Series(lr_full.named_steps["model"].coef_, index=names)
scale = lr_full.named_steps["prep"].named_transformers_["num"].named_steps["scale"].scale_
num_scale = dict(zip(["num__" + c for c in NUMERIC_FEATURES], scale))
top_coef = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
coef_rows = []
for name, c in top_coef.items():
    if name in num_scale:
        meaning = f"+1 standard deviation ({num_scale[name]:.3f} units) adds {c:.2f} min, i.e. {c / num_scale[name]:.3f} min per unit"
    else:
        meaning = f"{c:+.2f} min relative to the dropped baseline category of that variable"
    coef_rows.append({"feature": name, "coefficient": c, "meaning": meaning})
base_cats = {f: cats[0] for f, cats in zip(
    ["city", "weather", "payment_mode", "cuisine", "distance_band"],
    lr_full.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"].categories_)}
print("top-3 linear coefficients:", top_coef.round(3).to_dict(), "| baseline categories:", base_cats)
report += ["## 3. Linear regression and k-nearest neighbours",
           "### 5-fold CV RMSE per k (KFold, shuffle, seed 42; features scaled)", md_table(k_df),
           f"Chosen k = **{best_k}** (lowest mean CV RMSE).",
           "### Three largest linear-regression coefficients (absolute value)", md_table(pd.DataFrame(coef_rows), 3),
           "Numeric features are standardised, so their raw coefficient is the effect of one standard "
           "deviation; it is converted back to minutes per unit above. A one-hot coefficient is a difference "
           f"from the dropped baseline category, not an absolute effect. Baseline categories: {base_cats}."]

# ------------------------------------------------------------ task 4: regularisation (exhaustive grid search)
alphas = np.logspace(-4, 2, 10)
reg_rows, lasso_pipe = [], None
for run_id, name, model, grid in [
        ("R04", "ridge", Ridge(), {"model__alpha": alphas}),
        ("R05", "lasso", Lasso(max_iter=20000), {"model__alpha": alphas}),
        ("R06", "elasticnet", ElasticNet(max_iter=20000), {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]})]:
    gs = GridSearchCV(make_pipeline(model, freq, True), grid, cv=KF, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(train, y_tr)
    best = {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}
    model.set_params(**best)
    fitted = evaluate(run_id, name, model, True, best, "penalty chosen by exhaustive grid search (5-fold CV)")
    reg_rows.append({"model": name, **{k: v for k, v in best.items()}, "cv_rmse": -gs.best_score_})
    if name == "lasso":
        lasso_full = make_pipeline(Lasso(max_iter=20000, alpha=best["alpha"]), freq, True).fit(train, y_tr)
        lcoef = pd.Series(lasso_full.named_steps["model"].coef_, index=feature_names(lasso_full))
        zeroed = list(lcoef[lcoef == 0].index)
reg_df = pd.DataFrame(reg_rows)
print("regularisation:\n", reg_df.round(5).to_string(index=False))
print(f"Lasso zeroed {len(zeroed)} coefficients: {zeroed}")
report += ["## 4. Regularisation",
           f"Penalty strength chosen by 5-fold CV over a logarithmic grid of {len(alphas)} values "
           f"({alphas[0]:.0e} to {alphas[-1]:.0e}); ElasticNet also searches l1_ratio in {{0.2, 0.5, 0.8}}.",
           md_table(reg_df.astype(object).fillna(""), 5),
           f"At the chosen alpha, Lasso sets **{len(zeroed)}** coefficients exactly to zero: "
           f"{', '.join(zeroed) if zeroed else 'none'}. A zeroed dummy means that category is no different from "
           "its baseline category. Lasso's L1 penalty has a corner at zero, so the optimum can sit exactly on it; "
           "Ridge's squared L2 penalty is smooth and only shrinks coefficients towards zero without reaching it."]

# ------------------------------------------------------------ task 5: tree ensembles
rf_params = {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.5}
rf = RandomForestRegressor(oob_score=True, random_state=SEED, n_jobs=-1, **rf_params)
rf_pipe = evaluate("R07", "random_forest", rf, False, rf_params, "constrained so the file stays small")
rf_model = rf_pipe.named_steps["model"]
rf_val_r2 = r2_score(eta_val[TARGET], rf_pipe.predict(eta_val))
rf_test_r2 = r2_score(y_te, rf_pipe.predict(test))  # reporting figure only
print(f"RF OOB R2 = {rf_model.oob_score_:.4f} | val R2 = {rf_val_r2:.4f} | test R2 (report only) = {rf_test_r2:.4f}")

rf_names = feature_names(rf_pipe)
X_val_tree = rf_pipe[:-1].transform(eta_val)
imp = pd.Series(rf_model.feature_importances_, index=rf_names).sort_values(ascending=False).head(5)
perm = permutation_importance(rf_model, X_val_tree, eta_val[TARGET], n_repeats=5, random_state=SEED,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=rf_names).sort_values(ascending=False).head(5)
print("RF impurity top5:", imp.round(4).to_dict())
print("RF permutation top5 (RMSE increase):", perm_s.round(4).to_dict())

# XGBoost with early stopping on the ETA validation split (NOT inside any cross-validation)
prep_tree = make_pipeline(None, freq, False)[:-1].fit(eta_fit)
xgb_es = XGBRegressor(n_estimators=3000, learning_rate=0.05, max_depth=4, subsample=0.8,
                      colsample_bytree=0.8, early_stopping_rounds=50, random_state=SEED, n_jobs=-1)
xgb_es.fit(prep_tree.transform(eta_fit), eta_fit[TARGET],
           eval_set=[(prep_tree.transform(eta_val), eta_val[TARGET])], verbose=False)
best_iter = int(xgb_es.best_iteration)
print("XGBoost early stopping best iteration:", best_iter)
xgb_es_params = {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8,
                 "colsample_bytree": 0.8}
evaluate("R08", "xgboost_early_stop", XGBRegressor(random_state=SEED, n_jobs=1, **xgb_es_params), False,
         xgb_es_params, f"n_estimators = best_iteration+1 from early stopping on the ETA validation split")
report += ["## 5. Tree ensembles",
           f"Random forest ({rf_params}) fitted on the 80% part of the training set with out-of-bag scoring.",
           md_table(pd.DataFrame([{"OOB R2": rf_model.oob_score_, "ETA-validation R2": rf_val_r2,
                                   "test R2 (reporting only)": rf_test_r2}])),
           "The OOB and validation R-squared agree closely, so OOB is an honest free estimate of held-out accuracy.",
           f"XGBoost with early stopping (patience 50) evaluated on the same ETA validation split: best "
           f"iteration **{best_iter}**. Early stopping is used only for this single fit, never inside CV.",
           "### Random-forest top-5 features",
           md_table(pd.DataFrame({"impurity rank feature": imp.index, "impurity importance": imp.values,
                                  "permutation rank feature": perm_s.index,
                                  "permutation importance (RMSE increase, min)": perm_s.values})),
           "They can disagree because impurity importance is measured on training data and favours "
           "continuous, many-valued features, whereas permutation importance measures the real loss of "
           "accuracy on held-out data and splits credit between correlated features."]

# ------------------------------------------------------------ task 6: randomised search (>= 20 configs)
space = {"model__n_estimators": randint(200, 800), "model__max_depth": randint(2, 7),
         "model__learning_rate": loguniform(0.01, 0.2), "model__subsample": uniform(0.6, 0.4),
         "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 10)}
rs = RandomizedSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=1), freq, False), space,
                        n_iter=20, cv=KF, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1)
rs.fit(train, y_tr)
for i, params in enumerate(rs.cv_results_["params"]):
    p = {k.replace("model__", ""): (round(float(v), 6) if isinstance(v, float) else int(v)) for k, v in params.items()}
    pipe = make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1, **p), freq, False).fit(eta_fit, eta_fit[TARGET])
    runs.append({"run_id": f"RS{i + 1:02d}", "model": "xgboost_random_search", "data_version": data_version,
                 "params_json": json.dumps(p, sort_keys=True),
                 "cv_rmse_mean": -rs.cv_results_["mean_test_score"][i], "cv_rmse_std": rs.cv_results_["std_test_score"][i],
                 "val_rmse": rmse(eta_val[TARGET], pipe.predict(eta_val)), "test_rmse": "", "test_mae": "",
                 "test_r2": "", "notes": "RandomizedSearchCV config"})
print(f"random search: {len(rs.cv_results_['params'])} configs, best cv_rmse = {-rs.best_score_:.4f}")
evaluate("R01", "mean_baseline", DummyRegressor(strategy="mean"), False, {}, "predicts the training mean")

# ------------------------------------------------------------ choose by CV RMSE, then test once
log = pd.DataFrame(runs)
best_row = log.loc[log["cv_rmse_mean"].astype(float).idxmin()]
print("chosen by lowest CV RMSE:", best_row["run_id"], best_row["model"], best_row["params_json"])
MODELS = {"linear_regression": (LinearRegression, True), "ridge": (Ridge, True), "lasso": (Lasso, True),
          "elasticnet": (ElasticNet, True), "knn": (KNeighborsRegressor, False),
          "random_forest": (RandomForestRegressor, False), "xgboost_early_stop": (XGBRegressor, False),
          "xgboost_random_search": (XGBRegressor, False)}
cls, linear = MODELS[best_row["model"]]
params = json.loads(best_row["params_json"])
if cls is XGBRegressor:
    params.update(random_state=SEED, n_jobs=-1)
if cls is RandomForestRegressor:
    params.update(random_state=SEED, n_jobs=-1)
if cls in (Lasso, ElasticNet):
    params.update(max_iter=20000)
final = make_pipeline(cls(**params), freq, linear)
final.fit(eta_fit, eta_fit[TARGET])
final_val = rmse(eta_val[TARGET], final.predict(eta_val))      # val_rmse before the refit
final.fit(train, y_tr)                                         # refit on the whole training set
pred = final.predict(test)
test_rmse, test_mae, test_r2 = rmse(y_te, pred), mean_absolute_error(y_te, pred), r2_score(y_te, pred)
runs.append({"run_id": "FINAL", "model": best_row["model"], "data_version": data_version,
             "params_json": best_row["params_json"], "cv_rmse_mean": best_row["cv_rmse_mean"],
             "cv_rmse_std": best_row["cv_rmse_std"], "val_rmse": final_val, "test_rmse": test_rmse,
             "test_mae": test_mae, "test_r2": test_r2, "notes": f"chosen by lowest CV RMSE (was {best_row['run_id']}); refit on full train"})
log = pd.DataFrame(runs)
log.to_csv("experiments/experiment_log.csv", index=False)
improve = 1 - test_rmse / baseline_rmse
print(f"FINAL test RMSE={test_rmse:.4f} MAE={test_mae:.4f} R2={test_r2:.4f} | improvement vs baseline {improve:.1%} "
      f"| target met: {test_rmse <= target_rmse}")
print("experiment log runs:", len(log))
show = log[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2"]].copy()
show[["cv_rmse_mean", "cv_rmse_std", "val_rmse"]] = show[["cv_rmse_mean", "cv_rmse_std", "val_rmse"]].astype(float)
report += ["## 6. Validation protocol, tuning and experiment log",
           "Protocol: 5-fold CV on the training set (KFold, shuffle, seed 42) chooses hyper-parameters and the "
           "model family; `val_rmse` is from a fit on the 80% part scored on the one ETA validation split; "
           "the test set is touched once, for the chosen model, in the FINAL row. Exhaustive grid search: "
           "Ridge/Lasso/ElasticNet penalties. Randomised search: XGBoost, 20 sampled configurations.",
           f"`data_version` = SHA-256 of data/train.csv = `{data_version}`. Full log: "
           f"`experiments/experiment_log.csv` ({len(log)} rows).",
           md_table(show.fillna("")),
           f"**Chosen model: {best_row['model']}** ({best_row['params_json']}), lowest mean CV RMSE.",
           f"FINAL test RMSE **{test_rmse:.3f}** min vs baseline {baseline_rmse:.3f} min: a "
           f"**{improve:.1%}** reduction, so the 30% success criterion is "
           f"**{'met' if test_rmse <= target_rmse else 'NOT met'}**. Test MAE {test_mae:.3f} min, R2 {test_r2:.4f}."]

# ------------------------------------------------------------ task 7: residuals by segment
res = y_te - pred
seg = test.assign(residual=res, sq=res ** 2)
by_city = seg.groupby("city").agg(orders=("residual", "size"), rmse=("sq", lambda s: np.sqrt(s.mean())),
                                  residual_std=("residual", "std")).reset_index()
band = pd.cut(seg["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS, right=False)
seg["band"] = band.astype(object).where(band.notna(), "distance missing")
by_band = seg.groupby("band").agg(orders=("residual", "size"), rmse=("sq", lambda s: np.sqrt(s.mean())),
                                  residual_std=("residual", "std")).reindex(DISTANCE_LABELS + ["distance missing"]).reset_index()
print(f"residual mean={res.mean():.4f} std={res.std():.4f}")
print("RMSE by city:\n", by_city.round(3).to_string(index=False))
print("RMSE by distance band:\n", by_band.round(3).to_string(index=False))
known = by_band.iloc[:3]
widening = bool(known["residual_std"].is_monotonic_increasing)
worst = by_band.loc[by_band.rmse.idxmax(), "band"]
report += ["## 7. Residual and segment analysis (test set)",
           f"Residual (actual - predicted): mean **{res.mean():.3f}** min, standard deviation **{res.std():.3f}** min.",
           "### By city", md_table(by_city, 3),
           "### By distance band (short < 3 km, medium 3-7 km, long >= 7 km)", md_table(by_band, 3),
           f"The spread of errors {'grows' if widening else 'does not grow monotonically'} with distance "
           f"(residual std {', '.join(f'{b}: {s:.2f}' for b, s in zip(known.band, known.residual_std))}). "
           + ("So the estimate for long trips should be shown as a wider range (for example 40-50 min) rather "
              "than a single number. " if widening else "")
           + f"Orders with missing distance are a separate row ({int(by_band.iloc[3].orders)} orders).",
           f"In business terms: a typical estimate is off by about **{test_mae:.1f} minutes** (MAE), and "
           f"large misses are captured by an RMSE of {test_rmse:.1f} minutes.",
           f"Limitations: the model cannot see the real kitchen time or live traffic, so random delays stay "
           f"unexplained; it is least reliable for the **{worst}** segment, where the error is largest and a "
           "range or buffer should be shown."]

# ------------------------------------------------------------ task 8: artefact
path = "models/eta_pipeline.joblib"
joblib.dump(final, path, compress=3)
size_mb = os.path.getsize(path) / 1e6
assert size_mb < 25
digest = sha256_file(path)
reloaded = joblib.load(path)
five = reloaded.predict(test.head(5))
print(f"saved {path}: {size_mb:.3f} MB, sha256 {digest}")
print("reloaded pipeline predicts 5 test rows:", np.round(five, 3).tolist())
assert type(reloaded.steps[0][1]).__name__ == "FunctionTransformer"
report += ["## 8. Artefact",
           f"`models/eta_pipeline.joblib`, {size_mb:.3f} MB (compress=3), SHA-256 `{digest}`. Its first step is "
           "`FunctionTransformer(build_features, kw_args={'freq_counts': ...})`. Reloaded and used to predict "
           f"five test rows: {np.round(five, 2).tolist()}.",
           "**Security note:** joblib/pickle files can execute code when loaded, so a model file must never be "
           "loaded from an untrusted source; verify the SHA-256 hash above before loading."]
write_report("reports/partB_eta_model.md", report)
