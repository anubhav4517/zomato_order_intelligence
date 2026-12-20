"""Part A: clean, audit, split, impute, merge and test the order data.

Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, check_clean, clean_orders, flag_outliers, impute_train_test,
                          load_raw, missing_count)
from src.utils import SEED, md_table, set_seed, write_report

set_seed()
ALPHA = 0.05
WEATHERS = ["clear", "rain", "heavy_rain"]
report = ["# Part A - Data foundation and statistical audit",
          "All numbers below are printed by `scripts/partA_clean_and_audit.py`. "
          "Every statistic after the split (fences, medians, mode, skewness, correlations, tests) "
          "is computed on the **training set only**; the test set is only transformed."]

# ---------------------------------------------------------------- 1. load and clean
raw = load_raw()
dedup = raw.drop_duplicates()  # used only to count defects for the data-quality table
clean, log = clean_orders(raw.copy())
check_clean(clean)
print("raw rows:", len(raw), "| cleaned rows:", len(clean))
print("all cleaning assertions passed")

# ---------------------------------------------------------------- 2. split, outliers, imputation
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, (lo, hi) = flag_outliers(train, test)
n_out_train, n_out_test = int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum())
log.append({"step": "5 flag value outliers (train fences, rows kept)", "rows": len(train) + len(test),
            "missing_cells": missing_count(train) + missing_count(test)})
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

train_i, test_i, fill = impute_train_test(train, test)
log.append({"step": "6 impute (train medians / mode)", "rows": len(train_i) + len(test_i),
            "missing_cells": missing_count(train_i) + missing_count(test_i)})
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)
print("train rows:", len(train), "| test rows:", len(test))
print(f"IQR fences on order_value_inr (train): [{lo:.2f}, {hi:.2f}] | outliers train: {n_out_train} | test: {n_out_test}")
print("imputation values (train only):", fill)
print("missing after imputation:", int(train_i.isna().sum().sum() + test_i.isna().sum().sum()))

log_df = pd.DataFrame(log)
print(log_df.to_string(index=False))
report += ["## 1. Cleaning-step log",
           "Rows and missing cells (distance_km, prep_time_min, rider_load, weather) after each step. "
           "Steps 5 and 6 cover train + test together.",
           md_table(log_df),
           f"Cleaned row count: **{len(clean)}**. All assertions passed (no duplicates, five cities, "
           "items >= 1, positive distance where present, every timestamp parsed and inside "
           "2026-01-01 00:00 to 2026-04-30 23:59, numeric order value).",
           "## 2. Split, outlier flags and imputation",
           f"Stratified 80/20 split on `cancelled`, seed 42: train {len(train)} rows, test {len(test)} rows. "
           f"Cancel rate train {train.cancelled.mean():.4f}, test {test.cancelled.mean():.4f}.",
           f"IQR fences learned on the training order values: lower {lo:.2f}, upper {hi:.2f}. "
           f"Flagged (kept, not removed or capped): train **{n_out_train}**, test **{n_out_test}**.",
           md_table(pd.DataFrame({"column": list(fill), "fill value (train only)": [str(v) for v in fill.values()]})),
           "After imputation both imputed files have 0 missing values (asserted). `data/train.csv` and "
           "`data/test.csv` keep their missing values because the Part B pipelines impute inside cross-validation."]

# ---------------------------------------------------------------- 3. merge and pandas tables
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])   # avoid a duplicate city column
merged = train_i.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (merged["_merge_restaurant"] == "left_only").sum() == 0
assert (merged["_merge_customer"] == "left_only").sum() == 0
print("merge: no left_only rows in either indicator; merged shape", merged.shape)

by_cw = (merged.groupby(["city", "weather"])
         .agg(mean_delivery_min=("delivery_time_min", "mean"), orders=("order_id", "count"),
              cancel_rate=("cancelled", "mean")).reset_index())
pct60 = (merged.groupby("city")["delivery_time_min"].apply(lambda s: (s > 60).mean() * 100)
         .rename("pct_over_60_min").reset_index())
report += ["## 3. Merged training table",
           "Left joins on restaurant_id (indicator `_merge_restaurant`) and customer_id (indicator "
           "`_merge_customer`, customers.city dropped first). No row is `left_only` in either indicator.",
           "### Mean delivery time, order count and cancel rate by city and weather", md_table(by_cw, 3),
           "### Share of orders slower than 60 minutes by city", md_table(pct60, 3)]

# ---------------------------------------------------------------- 4. NumPy exercise (no row loops)
eta = merged["delivery_time_min"].to_numpy()
city_arr = merged["city"].to_numpy()
weather_arr = merged["weather"].to_numpy()
cities = np.array(sorted(CITIES))
city_mask = city_arr[None, :] == cities[:, None]                    # 5 x n Boolean
pct_np = (city_mask & (eta > 60)[None, :]).sum(axis=1) / city_mask.sum(axis=1) * 100
w_mask = weather_arr[None, :] == np.array(WEATHERS)[:, None]       # 3 x n Boolean
both = city_mask[:, None, :] & w_mask[None, :, :]                  # 5 x 3 x n Boolean
mean_np = (both * eta).sum(axis=2) / both.sum(axis=2)              # 5 x 3 matrix
pd_pct = pct60.set_index("city").loc[cities, "pct_over_60_min"].to_numpy()
pd_mat = by_cw.pivot(index="city", columns="weather", values="mean_delivery_min").loc[cities, WEATHERS].to_numpy()
diff_pct, diff_mat = np.abs(pct_np - pd_pct).max(), np.abs(mean_np - pd_mat).max()
assert diff_pct < 1e-6 and diff_mat < 1e-6
print(f"NumPy vs pandas max abs diff: pct>60 {diff_pct:.2e} | 5x3 matrix {diff_mat:.2e}")
mat_df = pd.DataFrame(mean_np, columns=WEATHERS)
mat_df.insert(0, "city", cities)
report += ["## 4. NumPy recomputation",
           "Boolean masks of shape (5, n) and (3, n) and a (5, 3, n) broadcast, summed over the row axis.",
           md_table(mat_df, 3),
           f"Maximum absolute difference against pandas: per-city percentage {diff_pct:.2e}, "
           f"5 x 3 matrix {diff_mat:.2e} (both asserted below 1e-6)."]

# ---------------------------------------------------------------- 5. exploratory analysis (train only)
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append({"column": col, "skew_raw": stats.skew(train_i[col]),
                      "skew_log1p": stats.skew(np.log1p(train_i[col]))})
skew_df = pd.DataFrame(skew_rows)
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
corr = train_i[num_cols + ["delivery_time_min"]].corr()["delivery_time_min"].drop("delivery_time_min")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
print("skewness:\n", skew_df.to_string(index=False))
print("top-3 correlations with delivery_time_min:", top3.round(4).to_dict())

ts_text = dedup["order_ts"].astype(str)
city_variant = ~dedup["city"].astype(str).isin(CITIES)
quality = pd.DataFrame([
    {"dimension": "accuracy", "defect found": "items == 0 and negative distance_km",
     "rows affected": int((dedup["items"] == 0).sum() + (dedup["distance_km"] < 0).sum()),
     "fixed by": "step 4 (rows removed)"},
    {"dimension": "completeness", "defect found": "empty distance/prep/rider_load cells and weather text NA",
     "rows affected": int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1).sum()
                          + (dedup["weather"] == "NA").sum()),
     "fixed by": "step 2 (NA -> missing); imputed after the split"},
    {"dimension": "consistency", "defect found": "DD/MM/YYYY dates, city case/space/Bangalore, 'INR 1,240' values",
     "rows affected": int(ts_text.str.contains("/").sum() + city_variant.sum()
                          + dedup["order_value_inr"].astype(str).str.contains("INR").sum()),
     "fixed by": "step 2 (city) and step 3 (dates, values)"},
    {"dimension": "timeliness", "defect found": "timestamps outside 2026-01-01..2026-04-30 or in the future",
     "rows affected": int((~clean["order_ts"].between("2026-01-01", "2026-04-30 23:59")).sum()),
     "fixed by": "none found, 0 rows (checked by assertion after step 3)"},
])
print(quality[["dimension", "rows affected"]].to_string(index=False))
report += ["## 5. Exploratory analysis (training set)",
           "### Skewness before and after log1p", md_table(skew_df),
           "Both columns are right-skewed; order_value_inr is extremely skewed because of the injected "
           "baskets, and the log transform pulls it much closer to symmetric.",
           "### Three features most correlated with delivery_time_min (Pearson)",
           md_table(pd.DataFrame({"feature": top3.index, "correlation": top3.values})),
           "### Data-quality table (counts on the de-duplicated raw rows)", md_table(quality)]

# ---------------------------------------------------------------- 6. hypothesis tests (train only)
clear = train_i.loc[train_i.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain = train_i.loc[train_i.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
normal = sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA
if normal:
    t1 = stats.ttest_ind(rain, clear, equal_var=False)
    t1_name = "Welch two-sample t-test"
else:
    t1 = stats.mannwhitneyu(rain, clear, alternative="two-sided")
    t1_name = "Mann-Whitney U"
groups = [train_i.loc[train_i.city == c, "delivery_time_min"] for c in sorted(CITIES)]
t2 = stats.f_oneway(*groups) if normal else stats.kruskal(*groups)
t2_name = "one-way ANOVA" if normal else "Kruskal-Wallis"
obs = pd.crosstab(train_i["payment_mode"], train_i["cancelled"])
chi = stats.chi2_contingency(obs)
expected = pd.DataFrame(chi.expected_freq, index=obs.index, columns=obs.columns)
mode_rates = train_i.groupby("payment_mode")["cancelled"].mean()
top_mode, top_rate = mode_rates.idxmax(), mode_rates.max()
x = train_i["delivery_time_min"]
mean, s, n = x.mean(), x.std(ddof=1), len(x)
ci = (mean - 1.96 * s / np.sqrt(n), mean + 1.96 * s / np.sqrt(n))
print(f"Shapiro clear p={sw_c.pvalue:.3g} rain p={sw_r.pvalue:.3g} -> {t1_name}: stat={t1.statistic:.4f} p={t1.pvalue:.3g}")
print(f"{t2_name}: stat={t2.statistic:.4f} p={t2.pvalue:.3g}")
print(f"chi-square payment_mode x cancelled: stat={chi.statistic:.4f} dof={chi.dof} p={chi.pvalue:.3g}")
print(f"95% CI mean delivery_time_min: {mean:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] n={n}")


def decide(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"


obs_t = obs.copy(); obs_t.columns = ["completed (0)", "cancelled (1)"]
exp_t = expected.copy(); exp_t.columns = ["completed (0)", "cancelled (1)"]
report += [
    "## 6. Hypothesis tests (imputed training set, significance level 0.05)",
    "### Test 1 - clear vs rain delivery time",
    f"Normality check on 500 random rows per group (seed 42), Shapiro-Wilk: clear W = {sw_c.statistic:.4f}, "
    f"p = {sw_c.pvalue:.3g}; rain W = {sw_r.statistic:.4f}, p = {sw_r.pvalue:.3g}. "
    + ("Both samples look normal, so a t-test is used." if normal else
       "At least one sample rejects normality (p < 0.05), so the rank-based Mann-Whitney U test is used "
       "instead of the t-test, because it does not assume normal data."),
    md_table(pd.DataFrame([{"H0": "clear and rain delivery times have the same distribution/mean",
                            "H1": "they differ", "test": t1_name, "statistic": t1.statistic,
                            "p-value": f"{t1.pvalue:.3g}", "alpha": ALPHA, "decision": decide(t1.pvalue)}])),
    f"Business decision: {'rain orders really are slower than clear-weather orders, so the ETA should account for rain' if t1.pvalue < ALPHA else 'we found no evidence that rain changes delivery time'} "
    f"(median clear {clear.median():.1f} min vs rain {rain.median():.1f} min).",
    "### Test 2 - delivery time across the five cities",
    md_table(pd.DataFrame([{"H0": "all five cities have the same delivery-time distribution",
                            "H1": "at least one city differs", "test": t2_name, "statistic": t2.statistic,
                            "p-value": f"{t2.pvalue:.3g}", "alpha": ALPHA, "decision": decide(t2.pvalue)}])),
    f"{t2_name} is used because the normality check of test 1 " + ("passed." if normal else "argued against ANOVA. ")
    + ("A significant result means at least one city needs its own ETA adjustment." if t2.pvalue < ALPHA else
       "A non-significant result means one national ETA model needs no city-specific correction: city is not "
       "where delivery times differ, so operations should look at distance, kitchen time and weather instead."),
    "### Test 3 - payment mode vs cancellation (chi-square test of independence)",
    "Observed frequencies:", md_table(obs_t, 1, index=True),
    "Expected frequencies under independence:", md_table(exp_t, 1, index=True),
    md_table(pd.DataFrame([{"H0": "payment_mode and cancelled are independent", "H1": "they are associated",
                            "test": f"chi-square (dof {chi.dof})", "statistic": chi.statistic,
                            "p-value": f"{chi.pvalue:.3g}", "alpha": ALPHA, "decision": decide(chi.pvalue)}])),
    f"Business decision: {f'cancellation rates differ by payment mode (highest for {top_mode}, {top_rate:.1%}), so payment mode belongs in the cancel-risk model' if chi.pvalue < ALPHA else 'no association found'}. "
    "An association does not prove causation: COD customers may differ in other ways (order size, distance, "
    "customer type) that drive cancellation, and this observational data cannot separate those effects.",
    "### Test 4 - 95% confidence interval of mean delivery time",
    md_table(pd.DataFrame([{"n": n, "mean": mean, "std": s, "CI low": ci[0], "CI high": ci[1]}]), 3),
    "Interpretation: if we repeated the sampling many times, about 95% of intervals built this way would contain "
    "the true mean delivery time; it is not a 95% probability statement about this one interval.",
    "Type I error for test 1: concluding rain changes delivery time when it really does not (we would add a "
    "needless rain buffer). Type II error: missing a real rain effect (customers in rain would see estimates "
    "that are too optimistic).",
]
write_report("reports/partA_data_audit.md", report)
print("cleaned row count:", len(clean))
