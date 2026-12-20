# Part C - Customer intelligence

All numbers are printed by `scripts/partC_customer_intelligence.py`.

## 1. Segmentation (K-Means, 10 initialisations, seed 42, standardised features)

| K | WCSS | Dunn index | WCSS drop vs K-1 (%) |
|---|---|---|---|
| 2 | 3587.0425 | 0.1740 |  |
| 3 | 900.6426 | 0.3342 | 74.8918 |
| 4 | 811.7905 | 0.0108 | 9.8654 |
| 5 | 741.7513 | 0.0138 | 8.6277 |
| 6 | 702.1487 | 0.0282 | 5.3391 |
| 7 | 667.2131 | 0.0282 | 4.9755 |

Elbow: the WCSS drop is large up to K = 3 and then flattens sharply, so K = 3 is the elbow. The Dunn index (higher = compact, well separated clusters) is highest at K = 3. Both columns agree, so **K = 3** is chosen.

## 2. Segment profiles (K = 3, unscaled means)

| segment | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | business name | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Late-night premium | Run late-night delivery-slot capacity and premium late-night bundles; keep enough riders after 11 pm. |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Occasional regulars | Send re-activation nudges at lunch and dinner time with free-delivery thresholds to raise order frequency. |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Frequent deal-seekers | Move them from one-off coupons to a subscription (Gold) that rewards frequency instead of discount depth. |

### PCA on the four standardised features

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios sum to 1.000000. **3** components are needed to keep 95% of the variance.

| segment | business name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night premium | 1.4340 | 2.2305 |
| 1 | Occasional regulars | -1.5106 | 0.0398 |
| 2 | Frequent deal-seekers | 1.2697 | -1.2700 |

Limitation: PCA only finds linear directions of maximum variance, so it says nothing about which direction separates the segments and its components mix all four behaviours, which makes them hard to name. With only four features it compresses little, and it is sensitive to the scaling choice.

## 3. Anomaly detection (cleaned orders, train + test, median-imputed)

11960 orders, of which 120 carry an injected abnormal basket.

| method | flagged | true positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score |z| > 3 (order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule [-584, 2052] (order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest (0.01, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

### Isolation-forest sensitivity

| method | flagged | true positives | precision | recall | f1 |
|---|---|---|---|---|---|
| isolation forest contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| isolation forest contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| isolation forest contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment choice: z-score |z| > 3 (order_value_inr)** - it has the best F1 (1.000) in the table above. A z-score rule fails when data are strongly skewed and when many extreme values inflate the mean and standard deviation, masking the outliers. Skew is clearly present (order_value_inr skewness 10.58 in the Part A training set), and the 120 huge baskets do inflate the standard deviation, but here they are so far from normal baskets that masking does not bite: the z-rule flags 120 orders with recall 1.000. If abnormal baskets became more frequent or less extreme, the z-rule would degrade first, so the isolation forest should run beside it as a check.

## 4. Item-based collaborative filtering

interactions.csv: 19694 ratings from 2996 users on 80 restaurants -> sparsity **0.9178**. 20% of ratings held out at random (seed 42).

Rule: centre each user's training ratings on that user's training mean; cosine similarity between the centred restaurant columns (unrated = 0); for user u and restaurant i keep the at most 10 restaurants u rated with positive similarity to i (ties -> smaller id) and predict mean_u + sum(sim x centred rating) / sum(|sim|); no positive neighbour -> mean_u; unknown user -> global training mean.

| predictor | test RMSE |
|---|---|
| global training mean | 1.1751 |
| item-based CF | 1.0055 |

Item-based CF is lower by 0.170. Even at 91.8% sparsity each user has rated several restaurants, and restaurants of the same taste group are rated alike, so the similarities carry real signal; the residual error comes from users with very few ratings, whose predictions fall back to their own mean.

### Top-5 recommendations (refit on all ratings; already-rated restaurants excluded)

| user | ratings given | user mean | top-5 restaurants | predicted ratings |
|---|---|---|---|---|
| 1 | 7 | 2.143 | 71, 58, 56, 46, 6 | 2.469, 2.344, 2.289, 2.282, 2.279 |
| 2 | 6 | 3.000 | 42, 68, 10, 8, 59 | 4.782, 4.724, 4.699, 4.680, 4.645 |
| 3 | 3 | 2.667 | 1, 11, 12, 13, 14 | 4.000, 4.000, 4.000, 4.000, 4.000 |
