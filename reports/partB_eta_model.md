# Part B Stage 1 - Delivery-time (ETA) regression

All numbers are printed by `scripts/partB_eta.py`.

## 1. Problem framing

Business brief: *show customers a delivery time they can trust*. ML problem: supervised **regression** of `delivery_time_min` (minutes from order to doorstep) from what is known when the order is placed. Success metric: **RMSE in minutes** (large misses hurt trust most, and RMSE punishes them). Baseline: predict the training-set mean for every order.

Baseline test RMSE (reporting figure only): **14.750 min** (training mean 53.917 min). Success criterion: final test RMSE at most **10.325 min** (at least 30% below the baseline).

## 2. Features and leakage register

`src/features.py::build_features(df, freq_counts)` joins restaurants.csv, extracts the hour and a peak flag (19-21), encodes the hour with sine/cosine, frequency-encodes restaurant_id from training counts, and adds `distance_x_rain` (interaction) and `distance_band` (binned: short <3 km, medium 3-7 km, long >=7 km, missing). It is the first step of every saved pipeline via `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, followed by a ColumnTransformer (median imputation + scaling for numeric, mode imputation + one-hot with `handle_unknown='ignore'` for categorical) fitted on training data only. The frequency counts are computed once on the whole training set; they use no target, so this is not leakage.

Linear-family design matrix with `drop='first'`: rank with intercept = **31**, number of columns + 1 = **31** (full column rank).

| column | decision | reason |
|---|---|---|
| order_id | excluded | row identifier, carries no signal and would only let a model memorise rows |
| customer_id | excluded | personal identifier; would memorise individuals and does not generalise |
| delivery_time_min | excluded (target) | this is what we predict |
| cancelled | excluded | outcome known only after the order ends |
| refund_issued | excluded | recorded after the outcome (always 1 when cancelled): leaks the future |
| prep_time_min | excluded | the ACTUAL kitchen time is only known once the food is ready, after the estimate is shown; the restaurant's avg_prep_min is used instead |
| rider_load | kept | orders already assigned to the rider are known by dispatch when the order is placed |
| order_ts | transformed | only hour features (sin, cos, peak flag) are used, not the raw timestamp |
| restaurant_id | transformed | used only to join restaurants.csv and for training-set frequency encoding |
| is_value_outlier | excluded | Part A audit flag derived from order_value_inr; redundant |

## 3. Linear regression and k-nearest neighbours

### 5-fold CV RMSE per k (KFold, shuffle, seed 42; features scaled)

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.0724 | 0.1421 |
| 5 | 7.6379 | 0.2034 |
| 7 | 7.4467 | 0.2357 |
| 9 | 7.3564 | 0.2354 |
| 11 | 7.3110 | 0.2411 |
| 13 | 7.3024 | 0.2516 |
| 15 | 7.2965 | 0.2516 |
| 17 | 7.3022 | 0.2352 |
| 19 | 7.3175 | 0.2309 |
| 21 | 7.3364 | 0.2267 |
| 23 | 7.3479 | 0.2336 |
| 25 | 7.3519 | 0.2308 |
| 27 | 7.3642 | 0.2319 |
| 29 | 7.3762 | 0.2304 |
| 31 | 7.3847 | 0.2211 |

Chosen k = **15** (lowest mean CV RMSE).

### Three largest linear-regression coefficients (absolute value)

| feature | coefficient | meaning |
|---|---|---|
| cat__weather_heavy_rain | 13.901 | +13.90 min relative to the dropped baseline category of that variable |
| num__distance_km | 11.114 | +1 standard deviation (2.711 units) adds 11.11 min, i.e. 4.099 min per unit |
| cat__weather_rain | 5.827 | +5.83 min relative to the dropped baseline category of that variable |

Numeric features are standardised, so their raw coefficient is the effect of one standard deviation; it is converted back to minutes per unit above. A one-hot coefficient is a difference from the dropped baseline category, not an absolute effect. Baseline categories: {'city': 'Bengaluru', 'weather': 'clear', 'payment_mode': 'card', 'cuisine': 'Biryani', 'distance_band': 'long'}.

## 4. Regularisation

Penalty strength chosen by 5-fold CV over a logarithmic grid of 10 values (1e-04 to 1e+02); ElasticNet also searches l1_ratio in {0.2, 0.5, 0.8}.

| model | alpha | cv_rmse | l1_ratio |
|---|---|---|---|
| ridge | 1.00000 | 5.40950 |  |
| lasso | 0.01000 | 5.40660 |  |
| elasticnet | 0.00215 | 5.40873 | 0.80000 |

At the chosen alpha, Lasso sets **10** coefficients exactly to zero: num__items, num__rating, num__hour_sin, num__restaurant_freq, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Pizza. A zeroed dummy means that category is no different from its baseline category. Lasso's L1 penalty has a corner at zero, so the optimum can sit exactly on it; Ridge's squared L2 penalty is smooth and only shrinks coefficients towards zero without reaching it.

## 5. Tree ensembles

Random forest ({'n_estimators': 200, 'min_samples_leaf': 5, 'max_features': 0.5}) fitted on the 80% part of the training set with out-of-bag scoring.

| OOB R2 | ETA-validation R2 | test R2 (reporting only) |
|---|---|---|
| 0.8387 | 0.8370 | 0.8355 |

The OOB and validation R-squared agree closely, so OOB is an honest free estimate of held-out accuracy.

XGBoost with early stopping (patience 50) evaluated on the same ETA validation split: best iteration **198**. Early stopping is used only for this single fit, never inside CV.

### Random-forest top-5 features

| impurity rank feature | impurity importance | permutation rank feature | permutation importance (RMSE increase, min) |
|---|---|---|---|
| num__distance_km | 0.4269 | num__distance_km | 6.0890 |
| cat__distance_band_long | 0.1303 | num__avg_prep_min | 2.8168 |
| num__avg_prep_min | 0.1251 | num__distance_x_rain | 0.9534 |
| num__distance_x_rain | 0.0722 | num__rider_load | 0.6592 |
| cat__distance_band_short | 0.0686 | cat__distance_band_long | 0.6315 |

They can disagree because impurity importance is measured on training data and favours continuous, many-valued features, whereas permutation importance measures the real loss of accuracy on held-out data and splits credit between correlated features.

## 6. Validation protocol, tuning and experiment log

Protocol: 5-fold CV on the training set (KFold, shuffle, seed 42) chooses hyper-parameters and the model family; `val_rmse` is from a fit on the 80% part scored on the one ETA validation split; the test set is touched once, for the chosen model, in the FINAL row. Exhaustive grid search: Ridge/Lasso/ElasticNet penalties. Randomised search: XGBoost, 20 sampled configurations.

`data_version` = SHA-256 of data/train.csv = `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Full log: `experiments/experiment_log.csv` (29 rows).

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 |
|---|---|---|---|---|---|---|---|
| R02 | linear_regression | 5.4095 | 0.1649 | 5.4208 |  |  |  |
| R03 | knn | 7.2965 | 0.2516 | 7.2195 |  |  |  |
| R04 | ridge | 5.4095 | 0.1649 | 5.4203 |  |  |  |
| R05 | lasso | 5.4066 | 0.1650 | 5.4110 |  |  |  |
| R06 | elasticnet | 5.4087 | 0.1649 | 5.4174 |  |  |  |
| R07 | random_forest | 5.8362 | 0.1665 | 5.7760 |  |  |  |
| R08 | xgboost_early_stop | 5.5253 | 0.1816 | 5.5326 |  |  |  |
| RS01 | xgboost_random_search | 5.7784 | 0.2078 | 5.7426 |  |  |  |
| RS02 | xgboost_random_search | 5.6551 | 0.1808 | 5.6520 |  |  |  |
| RS03 | xgboost_random_search | 5.6416 | 0.2018 | 5.6334 |  |  |  |
| RS04 | xgboost_random_search | 5.5041 | 0.1788 | 5.4991 |  |  |  |
| RS05 | xgboost_random_search | 6.0084 | 0.1598 | 5.9650 |  |  |  |
| RS06 | xgboost_random_search | 5.5766 | 0.1950 | 5.5541 |  |  |  |
| RS07 | xgboost_random_search | 5.5722 | 0.1750 | 5.5455 |  |  |  |
| RS08 | xgboost_random_search | 5.6379 | 0.2039 | 5.6297 |  |  |  |
| RS09 | xgboost_random_search | 5.7064 | 0.1987 | 5.6711 |  |  |  |
| RS10 | xgboost_random_search | 6.0233 | 0.1882 | 6.0576 |  |  |  |
| RS11 | xgboost_random_search | 5.5330 | 0.1860 | 5.5210 |  |  |  |
| RS12 | xgboost_random_search | 5.5605 | 0.2096 | 5.5700 |  |  |  |
| RS13 | xgboost_random_search | 5.5354 | 0.1796 | 5.5332 |  |  |  |
| RS14 | xgboost_random_search | 5.5282 | 0.1807 | 5.5289 |  |  |  |
| RS15 | xgboost_random_search | 5.4973 | 0.1824 | 5.4970 |  |  |  |
| RS16 | xgboost_random_search | 5.6758 | 0.2021 | 5.6802 |  |  |  |
| RS17 | xgboost_random_search | 5.5321 | 0.1838 | 5.5120 |  |  |  |
| RS18 | xgboost_random_search | 6.6983 | 0.2174 | 6.6153 |  |  |  |
| RS19 | xgboost_random_search | 5.6918 | 0.1990 | 5.6950 |  |  |  |
| RS20 | xgboost_random_search | 6.1336 | 0.2013 | 6.0807 |  |  |  |
| R01 | mean_baseline | 14.5551 | 0.2913 | 14.3093 |  |  |  |
| FINAL | lasso | 5.4066 | 0.1650 | 5.4110 | 5.5700 | 4.1532 | 0.8574 |

**Chosen model: lasso** ({"alpha": 0.01}), lowest mean CV RMSE.

FINAL test RMSE **5.570** min vs baseline 14.750 min: a **62.2%** reduction, so the 30% success criterion is **met**. Test MAE 4.153 min, R2 0.8574.

## 7. Residual and segment analysis (test set)

Residual (actual - predicted): mean **0.012** min, standard deviation **5.571** min.

### By city

| city | orders | rmse | residual_std |
|---|---|---|---|
| Bengaluru | 518 | 5.322 | 5.327 |
| Delhi | 450 | 5.418 | 5.420 |
| Hyderabad | 426 | 5.421 | 5.427 |
| Mumbai | 525 | 5.414 | 5.416 |
| Pune | 473 | 6.240 | 6.239 |

### By distance band (short < 3 km, medium 3-7 km, long >= 7 km)

| band | orders | rmse | residual_std |
|---|---|---|---|
| short | 943 | 4.349 | 4.350 |
| medium | 1027 | 4.957 | 4.957 |
| long | 331 | 6.295 | 6.301 |
| distance missing | 91 | 14.076 | 14.152 |

The spread of errors grows with distance (residual std short: 4.35, medium: 4.96, long: 6.30). So the estimate for long trips should be shown as a wider range (for example 40-50 min) rather than a single number. Orders with missing distance are a separate row (91 orders).

In business terms: a typical estimate is off by about **4.2 minutes** (MAE), and large misses are captured by an RMSE of 5.6 minutes.

Limitations: the model cannot see the real kitchen time or live traffic, so random delays stay unexplained; it is least reliable for the **distance missing** segment, where the error is largest and a range or buffer should be shown.

## 8. Artefact

`models/eta_pipeline.joblib`, 0.003 MB (compress=3), SHA-256 `0c727b95f256a25b79ac730a69bd1eecbcc75b0fbc4d9ea479bdf44a2d484480`. Its first step is `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`. Reloaded and used to predict five test rows: [49.99, 59.0, 57.41, 37.45, 58.15].

**Security note:** joblib/pickle files can execute code when loaded, so a model file must never be loaded from an untrusted source; verify the SHA-256 hash above before loading.
