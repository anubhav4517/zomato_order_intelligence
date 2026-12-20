"""Part C: segmentation (K-Means + PCA), anomaly detection and item-based recommendation.

Run from the repository root:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.cleaning import iqr_fences
from src.recommender import ItemCF
from src.utils import SEED, md_table, set_seed, write_report

set_seed()
report = ["# Part C - Customer intelligence", "All numbers are printed by `scripts/partC_customer_intelligence.py`."]

# ------------------------------------------------------------ 1. segmentation
cust = pd.read_csv("data/customers.csv")
COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(cust[COLS])


def dunn_index(X, labels):
    """min distance between points of different clusters / max distance between two points of one cluster."""
    groups = [X[labels == c] for c in np.unique(labels)]
    max_intra = max(pdist(g).max() for g in groups if len(g) > 1)
    min_inter = min(cdist(a, b).min() for i, a in enumerate(groups) for b in groups[i + 1:])
    return min_inter / max_intra


k_rows, fits = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    fits[k] = km
    k_rows.append({"K": k, "WCSS": km.inertia_, "Dunn index": dunn_index(Z, km.labels_)})
k_df = pd.DataFrame(k_rows)
k_df["WCSS drop vs K-1 (%)"] = (-k_df["WCSS"].pct_change() * 100)
# elbow: the K after which the relative drop in WCSS falls the most
drops = k_df["WCSS drop vs K-1 (%)"].to_numpy()
elbow_k = int(k_df.K.iloc[int(np.nanargmax(drops[1:-1] - drops[2:])) + 1])
dunn_k = int(k_df.loc[k_df["Dunn index"].idxmax(), "K"])
chosen_k = elbow_k
print(k_df.round(4).to_string(index=False))
print(f"elbow at K={elbow_k}; highest Dunn at K={dunn_k}; chosen K={chosen_k}")
report += ["## 1. Segmentation (K-Means, 10 initialisations, seed 42, standardised features)",
           md_table(k_df.astype(object).fillna(""), 4),
           f"Elbow: the WCSS drop is large up to K = {elbow_k} and then flattens sharply, so K = {elbow_k} is "
           f"the elbow. The Dunn index (higher = compact, well separated clusters) is highest at K = {dunn_k}. "
           + (f"Both columns agree, so **K = {chosen_k}** is chosen." if dunn_k == elbow_k else
              f"The two columns disagree; **K = {chosen_k}** (the elbow) is chosen because the Dunn index uses only "
              "the single closest pair and the single widest cluster, so it is sensitive to a few boundary "
              "customers, while the elbow summarises every customer.")]

# ------------------------------------------------------------ 2. profiles and PCA
km = fits[chosen_k]
cust["segment"] = km.labels_
prof = cust.groupby("segment")[COLS].mean()
prof.insert(0, "customers", cust.groupby("segment").size())


def name_segment(row):
    """Business name from the unscaled means (relative to the overall means)."""
    if row.late_night_share == prof.late_night_share.max() and row.late_night_share > 0.25:
        return ("Late-night premium", "Run late-night delivery-slot capacity and premium late-night bundles; "
                "keep enough riders after 11 pm.")
    if row.promo_share == prof.promo_share.max() and row.promo_share > 0.3:
        return ("Frequent deal-seekers", "Move them from one-off coupons to a subscription (Gold) that rewards "
                "frequency instead of discount depth.")
    return ("Occasional regulars", "Send re-activation nudges at lunch and dinner time with free-delivery "
            "thresholds to raise order frequency.")


named = prof.apply(name_segment, axis=1, result_type="expand")
prof["business name"], prof["recommended action"] = named[0], named[1]
pca = PCA(random_state=SEED).fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
cent2d = pca.transform(km.cluster_centers_)[:, :2]
print(prof.drop(columns=["recommended action"]).round(3).to_string())
print("PCA explained variance ratio:", np.round(evr, 4).tolist(), "| sum", round(evr.sum(), 8), "| components for 95%:", n95)
report += [f"## 2. Segment profiles (K = {chosen_k}, unscaled means)", md_table(prof, 3, index=True),
           "### PCA on the four standardised features",
           md_table(pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr,
                                  "cumulative": np.cumsum(evr)})),
           f"The ratios sum to {evr.sum():.6f}. **{n95}** components are needed to keep 95% of the variance.",
           md_table(pd.DataFrame({"segment": range(chosen_k), "business name": prof["business name"].values,
                                  "PC1": cent2d[:, 0], "PC2": cent2d[:, 1]})),
           "Limitation: PCA only finds linear directions of maximum variance, so it says nothing about which "
           "direction separates the segments and its components mix all four behaviours, which makes them hard "
           "to name. With only four features it compresses little, and it is sensitive to the scaling choice."]

# ------------------------------------------------------------ 3. anomaly detection
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
FEATS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[FEATS] = orders[FEATS].fillna(orders[FEATS].median())
truth = set(pd.read_csv("data/anomaly_truth.csv").order_id)
is_true = orders.order_id.isin(truth).to_numpy()
print(f"orders for anomaly detection: {len(orders)} | true anomalies present: {is_true.sum()} of {len(truth)}")


def score(name, flags):
    tp = int((flags & is_true).sum())
    p = tp / flags.sum() if flags.sum() else 0.0
    r = tp / is_true.sum()
    return {"method": name, "flagged": int(flags.sum()), "true positives": tp, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0}


v = orders["order_value_inr"]
z = (v - v.mean()) / v.std()
lo, hi = iqr_fences(v)


def iso(cont):
    return IsolationForest(contamination=cont, random_state=SEED).fit_predict(orders[FEATS]) == -1


anom = pd.DataFrame([score("z-score |z| > 3 (order_value_inr)", (z.abs() > 3).to_numpy()),
                     score(f"IQR rule [{lo:.0f}, {hi:.0f}] (order_value_inr)", ((v < lo) | (v > hi)).to_numpy()),
                     score("isolation forest (0.01, 5 features)", iso(0.01))])
sens = pd.DataFrame([score(f"isolation forest contamination {c}", iso(c)) for c in [0.005, 0.01, 0.02]])
print(anom.round(4).to_string(index=False))
print(sens.round(4).to_string(index=False))
skew_v = stats.skew(pd.read_csv("data/train_imputed.csv")["order_value_inr"])
best = anom.loc[anom.f1.idxmax()]
z_row = anom.iloc[0]
report += ["## 3. Anomaly detection (cleaned orders, train + test, median-imputed)",
           f"{len(orders)} orders, of which {is_true.sum()} carry an injected abnormal basket.",
           md_table(anom), "### Isolation-forest sensitivity", md_table(sens),
           f"**Deployment choice: {best.method}** - it has the best F1 ({best.f1:.3f}) in the table above. "
           f"A z-score rule fails when data are strongly skewed and when many extreme values inflate the mean "
           f"and standard deviation, masking the outliers. Skew is clearly present (order_value_inr skewness "
           f"{skew_v:.2f} in the Part A training set), and the 120 huge baskets do inflate the standard deviation, "
           f"but here they are so far from normal baskets that masking does not bite: the z-rule flags "
           f"{int(z_row.flagged)} orders with recall {z_row.recall:.3f}. If abnormal baskets became more frequent "
           "or less extreme, the z-rule would degrade first, so the isolation forest should run beside it as a "
           "check."]

# ------------------------------------------------------------ 4. item-based collaborative filtering
ratings = pd.read_csv("data/interactions.csv")
n_users, n_items = ratings.user_id.nunique(), ratings.restaurant_id.nunique()
sparsity = 1 - len(ratings) / (n_users * n_items)
tr, te = train_test_split(ratings, test_size=0.2, random_state=SEED)
cf = ItemCF().fit(tr)
global_rmse = float(np.sqrt(((te.rating - tr.rating.mean()) ** 2).mean()))
preds = np.array([cf.predict(u, i) for u, i in zip(te.user_id, te.restaurant_id)])
item_rmse = float(np.sqrt(((te.rating.to_numpy() - preds) ** 2).mean()))
print(f"interactions: {len(ratings)} ratings, {n_users} users x {n_items} restaurants, sparsity {sparsity:.4f}")
print(f"test RMSE global-mean = {global_rmse:.4f} | item-based CF = {item_rmse:.4f}")
assert item_rmse < global_rmse

cf_all = ItemCF().fit(ratings)       # refit on all ratings for the final lists
all_items = np.sort(ratings.restaurant_id.unique())
rec_rows = []
for u in [1, 2, 3]:
    seen = set(ratings.loc[ratings.user_id == u, "restaurant_id"])
    top = cf_all.recommend(u, all_items, seen)
    assert not seen & {i for _, i in top}
    rec_rows.append({"user": u, "ratings given": len(seen), "user mean": cf_all.user_mean[u],
                     "top-5 restaurants": ", ".join(str(i) for _, i in top),
                     "predicted ratings": ", ".join(f"{p:.3f}" for p, _ in top)})
    print(f"user {u}: {[int(i) for _, i in top]} preds {[round(float(p), 3) for p, _ in top]}")
report += ["## 4. Item-based collaborative filtering",
           f"interactions.csv: {len(ratings)} ratings from {n_users} users on {n_items} restaurants -> sparsity "
           f"**{sparsity:.4f}**. 20% of ratings held out at random (seed 42).",
           "Rule: centre each user's training ratings on that user's training mean; cosine similarity between the "
           "centred restaurant columns (unrated = 0); for user u and restaurant i keep the at most 10 restaurants u "
           "rated with positive similarity to i (ties -> smaller id) and predict mean_u + sum(sim x centred rating) "
           "/ sum(|sim|); no positive neighbour -> mean_u; unknown user -> global training mean.",
           md_table(pd.DataFrame([{"predictor": "global training mean", "test RMSE": global_rmse},
                                  {"predictor": "item-based CF", "test RMSE": item_rmse}])),
           f"Item-based CF is lower by {global_rmse - item_rmse:.3f}. Even at {sparsity:.1%} sparsity each user has "
           "rated several restaurants, and restaurants of the same taste group are rated alike, so the similarities "
           "carry real signal; the residual error comes from users with very few ratings, whose predictions fall "
           "back to their own mean.",
           "### Top-5 recommendations (refit on all ratings; already-rated restaurants excluded)",
           md_table(pd.DataFrame(rec_rows), 3)]
write_report("reports/partC_customer_intelligence.md", report)
