# Model card - Delivery-time (ETA) model

All figures are printed by `scripts/partB_eta.py` (see `reports/partB_eta_model.md` and the FINAL row of `experiments/experiment_log.csv`).

## Intended use
- Show a customer the expected minutes from order to doorstep when the order is placed.
- Served by `POST /predict/eta`; artefact `models/eta_pipeline.joblib` (Lasso regression, alpha 0.01, chosen by lowest 5-fold CV RMSE among 29 runs).
- Not intended for: rider pay, rider performance ratings, or any decision about an individual person.

## Training data
- `data/train.csv`: 9,568 cleaned synthetic orders (Part A, stratified 80/20 split, seed 42), January to April 2026, five cities.
- Inputs: order time (hour features), city, items, order value, distance, rider load, weather, payment mode, promo flag, plus restaurant cuisine, rating, average prep time and price tier joined from `restaurants.csv`.
- Excluded: identifiers, the actual kitchen time `prep_time_min` (unknown when the estimate is shown), `cancelled`, `refund_issued`.

## Metrics (test set, 2,392 orders)
| metric | value |
|---|---|
| baseline RMSE (training mean) | 14.750 min |
| RMSE | 5.570 min (62.2% below baseline; target was 30%) |
| MAE | 4.153 min |
| R-squared | 0.857 |

By segment (test RMSE, minutes):

| segment | RMSE |
|---|---|
| Bengaluru / Delhi / Hyderabad / Mumbai / Pune | 5.32 / 5.42 / 5.42 / 5.41 / 6.24 |
| short (< 3 km) / medium (3-7 km) / long (>= 7 km) | 4.35 / 4.96 / 6.30 |
| distance missing (91 orders) | 14.08 |

## Limitations
- Errors widen with distance; long trips should be shown as a range.
- When distance is missing the model falls back to the median distance and is off by about 14 minutes; the API therefore requires a distance.
- The data is synthetic and only covers January-April and five cities; traffic, rider skill and restaurant backlog are not observed.

## Ethical considerations
- A systematically optimistic estimate shifts the cost of delay onto customers; the residual mean is about 0 overall, but Pune has the largest error and should be watched.
- The model must not be reused to judge riders: its errors are dominated by things riders do not control.
- No personal data is used; prediction logs store no identifiers.
