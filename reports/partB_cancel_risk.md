# Part B Stage 2 - Cancellation-risk classifier

All numbers are printed by `scripts/partB_cancel.py`.

## 9. Framing and imbalance

Positive class: `cancelled = 1` (the order is cancelled before delivery). A false negative costs INR 120 (wasted rider dispatch), a false positive INR 15 (a confirmation call).

| set | completed (0) | cancelled (1) | positive rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

A dummy that always says *not cancelled* scores **0.9344** test accuracy while catching zero cancellations. The no-skill precision-recall AUC equals the positive rate, **0.0656**.

Accuracy is dominated by the 93% majority class, so a useless model looks excellent; ROC-AUC is also flattering because the huge number of true negatives keeps the false-positive rate tiny. Precision-recall AUC focuses on the rare cancelled orders and on how many flags are wrong, which is exactly what drives the business cost.

## 10. Leakage audit

A plain logistic regression trained **with** refund_issued and delivery_time_min reaches a test ROC-AUC of **0.9978** (reporting figure). That is too good to be true: refund_issued is written after the order outcome (it is 1 for every cancelled order) and delivery_time_min is only known once the food arrives. Neither exists when the order is placed, so both are removed and the leak-free Stage 1 feature set is used from here on.

| column | decision | reason at order time |
|---|---|---|
| refund_issued | excluded | recorded after the outcome; equals 1 for every cancellation |
| delivery_time_min | excluded | only known after delivery (and undefined for a cancelled order) |
| prep_time_min | excluded | same decision as Stage 1: actual kitchen time is not known at order time |
| rider_load | kept | same decision as Stage 1: known by dispatch when the order is placed |
| order_id, customer_id | excluded | identifiers (see Stage 1 register) |

## 11. Logistic regression (test set, threshold 0.5)

| model | TN | FP | FN | TP | precision | recall | f1 |
|---|---|---|---|---|---|---|---|
| default | 2229 | 6 | 142 | 15 | 0.7143 | 0.0955 | 0.1685 |
| class_weight='balanced' | 1660 | 575 | 42 | 115 | 0.1667 | 0.7325 | 0.2715 |

Class predictions versus probabilities for five test orders: the class is just the probability cut at 0.5, so it throws away how risky an order is.

| order_id | predicted class (0.5) | predicted probability | actual |
|---|---|---|---|
| 100376 | 0 | 0.0216 | 0 |
| 105045 | 0 | 0.2260 | 0 |
| 105272 | 0 | 0.0097 | 0 |
| 104708 | 0 | 0.0075 | 0 |
| 101619 | 1 | 0.5334 | 1 |

Hand check from the confusion-matrix cells: precision = TP/(TP+FP) = 0.7143, recall = TP/(TP+FN) = 0.0955, F1 = 0.1685; all equal the scikit-learn values (asserted).

With default weights the model almost never reaches 0.5 for a rare class, so recall is very low; class weights move the probabilities up for cancellations and raise recall at the cost of precision.

## 12. Five approaches, stratified 5-fold CV (shuffle, seed 42, same folds for all)

XGBoost uses scale_pos_weight = negatives/positives = 14.284. SMOTE sits inside an `imblearn.pipeline.Pipeline` (features -> prep -> SMOTE -> model), so it is applied only when the pipeline is fitted on a training fold; validation folds and the test set are never oversampled.

| approach | precision | recall | f1 | pr_auc | roc_auc | pr_auc_fold_std |
|---|---|---|---|---|---|---|
| e_xgb_scale_pos_weight | 0.1726 | 0.6246 | 0.2702 | 0.2617 | 0.7755 | 0.0308 |
| a_logreg_default | 0.5164 | 0.0527 | 0.0950 | 0.2603 | 0.7790 | 0.0349 |
| d_rf_class_weight | 0.2406 | 0.4218 | 0.3059 | 0.2512 | 0.7709 | 0.0335 |
| c_logreg_smote | 0.1526 | 0.6822 | 0.2494 | 0.2482 | 0.7740 | 0.0311 |
| b_logreg_class_weight | 0.1507 | 0.6806 | 0.2467 | 0.2469 | 0.7763 | 0.0301 |

Chosen approach: **e_xgb_scale_pos_weight** (highest mean CV PR-AUC). The gap to the runner-up (a_logreg_default) is only 0.0013, smaller than one fold standard deviation (0.0308), so this is a statistical near-tie; the stated criterion still picks the top mean.

## 13. Interpretable tree and pruning

| tree | train PR-AUC | test PR-AUC | gap | depth |
|---|---|---|---|---|
| unpruned | 1.0000 | 0.0772 | 0.9228 | 21 |
| pruned (max_depth=4, min_samples_leaf=50) | 0.2033 | 0.2041 | -0.0008 | 4 |

The unpruned tree memorises the training set (train PR-AUC near 1) and generalises poorly; pruning shrinks the train-test gap sharply.

Root Gini impurity by hand: 1 - (p0^2 + p1^2) with p1 = 0.065426 gives **0.1222916096**; the library's root impurity is 0.1222916096 (equal within 1e-9, asserted).

Pruned tree rules (depth <= 4):

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0
```

## 14. Threshold tuning by business cost

Expected cost = (120 x FN + 15 x FP) / orders x 1,000, swept over 0.05 to 0.95 in steps of 0.01 on **out-of-fold training probabilities** (full sweep: `experiments/cancel_cost_sweep.csv`).

| threshold | TN | FP | FN | TP | precision | recall | cost_inr_per_1000 |
|---|---|---|---|---|---|---|---|
| 0.050 | 491 | 8451 | 10 | 616 | 0.068 | 0.984 | 13374.268 |
| 0.100 | 1410 | 7532 | 26 | 600 | 0.074 | 0.958 | 12134.197 |
| 0.150 | 2470 | 6472 | 39 | 587 | 0.083 | 0.938 | 10635.452 |
| 0.200 | 3469 | 5473 | 60 | 566 | 0.094 | 0.904 | 9332.671 |
| 0.250 | 4305 | 4637 | 88 | 538 | 0.104 | 0.859 | 8373.223 |
| 0.300 | 5061 | 3881 | 116 | 510 | 0.116 | 0.815 | 7539.193 |
| 0.400 | 6182 | 2760 | 175 | 451 | 0.140 | 0.720 | 6521.739 |
| 0.500 | 7066 | 1876 | 235 | 391 | 0.172 | 0.625 | 5888.378 |
| 0.610 | 7850 | 1092 | 318 | 308 | 0.220 | 0.492 | 5700.251 |
| 0.700 | 8315 | 627 | 399 | 227 | 0.266 | 0.363 | 5987.145 |
| 0.900 | 8914 | 28 | 591 | 35 | 0.556 | 0.056 | 7456.104 |

Chosen threshold: **0.61** (saved to `models/cancel_threshold.json`). Applied unchanged to the test set:

| rule | TN | FP | FN | TP | precision | recall | f1 | cost_inr_per_1000 |
|---|---|---|---|---|---|---|---|---|
| cost-optimal 0.61 | 1943 | 292 | 70 | 87 | 0.230 | 0.554 | 0.325 | 5342.809 |
| default 0.50 | 1758 | 477 | 51 | 106 | 0.182 | 0.675 | 0.286 | 5549.749 |

Test PR-AUC of the chosen model: 0.3240. A flag costs eight times less than a miss, so the cost-optimal threshold sits well below 0.5 and trades many cheap calls for fewer expensive misses.

## 15. SHAP explanation (XGBoost, TreeExplainer, test set)

### Global importance (mean absolute SHAP value, log-odds)

| feature | mean |SHAP| |
|---|---|
| num__rider_load | 0.4865 |
| num__distance_km | 0.4591 |
| num__order_value_inr | 0.4394 |
| cat__payment_mode_cod | 0.4233 |
| num__promo_used | 0.2600 |

### Three test orders

| order | probability | base value | raw margin | contribution 1 | contribution 2 | contribution 3 |
|---|---|---|---|---|---|---|
| highest risk (order_id 107570) | 0.9523 | -0.0003 | 2.9932 | cat__weather_heavy_rain +0.851 | num__distance_km +0.850 | cat__payment_mode_cod +0.553 |
| median risk (order_id 110492) | 0.2771 | -0.0003 | -0.9590 | num__order_value_inr -0.973 | num__distance_km +0.413 | cat__payment_mode_cod -0.333 |
| lowest risk (order_id 104266) | 0.0016 | -0.0003 | -6.4173 | num__avg_prep_min -1.662 | num__rider_load -1.301 | num__promo_used -1.110 |

For every order base value + sum of SHAP values equals the raw log-odds margin (`predict(X, output_margin=True)`) within 1e-4 (asserted).

Plain-language reading for an operations manager:

- **highest risk** (order 107570, risk 95.2%): weather_heavy_rain raises it and distance_km raises it the most compared with an average order.
- **median risk** (order 110492, risk 27.7%): order_value_inr lowers it and distance_km raises it the most compared with an average order.
- **lowest risk** (order 104266, risk 0.2%): avg_prep_min lowers it and rider_load lowers it the most compared with an average order.

## 16. Artefact

`models/cancel_pipeline.joblib` (e_xgb_scale_pos_weight, 0.069 MB, SHA-256 `5a288607a900c36388be5e0d4880233d2f05d72091908dc41aaf248c88c64da8`), first step `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`; threshold in `models/cancel_threshold.json`. Never load a model file from an untrusted source.
