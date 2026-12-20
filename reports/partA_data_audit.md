# Part A - Data foundation and statistical audit

All numbers below are printed by `scripts/partA_clean_and_audit.py`. Every statistic after the split (fences, medians, mode, skewness, correlations, tests) is computed on the **training set only**; the test set is only transformed.

## 1. Cleaning-step log

Rows and missing cells (distance_km, prep_time_min, rider_load, weather) after each step. Steps 5 and 6 cover train + test together.

| step | rows | missing_cells |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove exact duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| 5 flag value outliers (train fences, rows kept) | 11960 | 1437 |
| 6 impute (train medians / mode) | 11960 | 0 |

Cleaned row count: **11960**. All assertions passed (no duplicates, five cities, items >= 1, positive distance where present, every timestamp parsed and inside 2026-01-01 00:00 to 2026-04-30 23:59, numeric order value).

## 2. Split, outlier flags and imputation

Stratified 80/20 split on `cancelled`, seed 42: train 9568 rows, test 2392 rows. Cancel rate train 0.0654, test 0.0656.

IQR fences learned on the training order values: lower -589.00, upper 2059.00. Flagged (kept, not removed or capped): train **124**, test **30**.

| column | fill value (train only) |
|---|---|
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |
| weather | clear |

After imputation both imputed files have 0 missing values (asserted). `data/train.csv` and `data/test.csv` keep their missing values because the Part B pipelines impute inside cross-validation.

## 3. Merged training table

Left joins on restaurant_id (indicator `_merge_restaurant`) and customer_id (indicator `_merge_customer`, customers.city dropped first). No row is `left_only` in either indicator.

### Mean delivery time, order count and cancel rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |
| Pune | rain | 57.215 | 428 | 0.056 |

### Share of orders slower than 60 minutes by city

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.285 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.020 |

## 4. NumPy recomputation

Boolean masks of shape (5, n) and (3, n) and a (5, 3, n) broadcast, summed over the row axis.

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683 | 57.988 | 65.616 |
| Delhi | 51.388 | 57.213 | 64.714 |
| Hyderabad | 51.418 | 56.650 | 65.839 |
| Mumbai | 51.495 | 58.150 | 64.611 |
| Pune | 51.621 | 57.215 | 67.694 |

Maximum absolute difference against pandas: per-city percentage 0.00e+00, 5 x 3 matrix 1.42e-14 (both asserted below 1e-6).

## 5. Exploratory analysis (training set)

### Skewness before and after log1p

| column | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

Both columns are right-skewed; order_value_inr is extremely skewed because of the injected baskets, and the log transform pulls it much closer to symmetric.

### Three features most correlated with delivery_time_min (Pearson)

| feature | correlation |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

### Data-quality table (counts on the de-duplicated raw rows)

| dimension | defect found | rows affected | fixed by |
|---|---|---|---|
| accuracy | items == 0 and negative distance_km | 40 | step 4 (rows removed) |
| completeness | empty distance/prep/rider_load cells and weather text NA | 1405 | step 2 (NA -> missing); imputed after the split |
| consistency | DD/MM/YYYY dates, city case/space/Bangalore, 'INR 1,240' values | 5038 | step 2 (city) and step 3 (dates, values) |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future | 0 | none found, 0 rows (checked by assertion after step 3) |

## 6. Hypothesis tests (imputed training set, significance level 0.05)

### Test 1 - clear vs rain delivery time

Normality check on 500 random rows per group (seed 42), Shapiro-Wilk: clear W = 0.9658, p = 2.17e-09; rain W = 0.9823, p = 9.23e-06. At least one sample rejects normality (p < 0.05), so the rank-based Mann-Whitney U test is used instead of the t-test, because it does not assume normal data.

| H0 | H1 | test | statistic | p-value | alpha | decision |
|---|---|---|---|---|---|---|
| clear and rain delivery times have the same distribution/mean | they differ | Mann-Whitney U | 160871.5000 | 4e-15 | 0.0500 | reject H0 |

Business decision: rain orders really are slower than clear-weather orders, so the ETA should account for rain (median clear 48.5 min vs rain 56.8 min).

### Test 2 - delivery time across the five cities

| H0 | H1 | test | statistic | p-value | alpha | decision |
|---|---|---|---|---|---|---|
| all five cities have the same delivery-time distribution | at least one city differs | Kruskal-Wallis | 2.9936 | 0.559 | 0.0500 | fail to reject H0 |

Kruskal-Wallis is used because the normality check of test 1 argued against ANOVA. A non-significant result means one national ETA model needs no city-specific correction: city is not where delivery times differ, so operations should look at distance, kitchen time and weather instead.

### Test 3 - payment mode vs cancellation (chi-square test of independence)

Observed frequencies:

| payment_mode | completed (0) | cancelled (1) |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | completed (0) | cancelled (1) |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

| H0 | H1 | test | statistic | p-value | alpha | decision |
|---|---|---|---|---|---|---|
| payment_mode and cancelled are independent | they are associated | chi-square (dof 3) | 182.2249 | 2.92e-39 | 0.0500 | reject H0 |

Business decision: cancellation rates differ by payment mode (highest for cod, 13.6%), so payment mode belongs in the cancel-risk model. An association does not prove causation: COD customers may differ in other ways (order size, distance, customer type) that drive cancellation, and this observational data cannot separate those effects.

### Test 4 - 95% confidence interval of mean delivery time

| n | mean | std | CI low | CI high |
|---|---|---|---|---|
| 9568 | 53.917 | 14.557 | 53.625 | 54.208 |

Interpretation: if we repeated the sampling many times, about 95% of intervals built this way would contain the true mean delivery time; it is not a 95% probability statement about this one interval.

Type I error for test 1: concluding rain changes delivery time when it really does not (we would add a needless rain buffer). Type II error: missing a real rain effect (customers in rain would see estimates that are too optimistic).
