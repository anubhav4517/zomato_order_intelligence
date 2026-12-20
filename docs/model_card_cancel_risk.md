# Model card - Cancellation-risk model

All figures are printed by `scripts/partB_cancel.py`, `scripts/partB_neural.py` and `scripts/partE_report.py`.

## Intended use
- Estimate, at order time, the probability that an order will be cancelled, so operations can confirm risky orders proactively.
- Served by `POST /predict/cancel-risk`; artefact `models/cancel_pipeline.joblib` (XGBoost with `scale_pos_weight` = 14.284) and the threshold 0.61 in `models/cancel_threshold.json`.
- Action policy: below 0.61 no action; 0.61-0.89 a confirmation message; 0.89 and above a human support call (see the Part E report).
- Not intended for: refusing service, changing prices, or blocking payment methods for a customer.

## Training data
- `data/train.csv`: 9,568 orders, 626 cancelled (6.54%). Same leak-free features as the ETA model; `refund_issued` and `delivery_time_min` are excluded because they are only known after the outcome (a leaky model reached test ROC-AUC 0.998).

## Metrics
| metric | value |
|---|---|
| 5-fold CV PR-AUC (chosen approach) | 0.262 (fold std 0.031; near-tie with logistic regression 0.260) |
| test PR-AUC | 0.324 (no-skill 0.066) |
| test at threshold 0.61: recall / precision | 0.554 / 0.230 |
| test cost at 0.61 vs 0.50 | INR 5,343 vs 5,550 per 1,000 orders |
| neural challenger test PR-AUC / cost | 0.291 / INR 5,493 per 1,000 orders (not served) |

By segment (test, threshold 0.61): selection rate by city 0.127-0.181, true-positive rate 0.463-0.655; selection ratio 0.70 (below the 0.80 rule of thumb), equal-opportunity difference 0.19.

## Limitations
- Precision is low (about one flag in four is a real cancellation) because the event is rare and the signal is weak; this is acceptable only because a confirmation message is cheap.
- Each city has only 25-41 cancelled test orders, so per-city rates are noisy.
- Probabilities are inflated by class weighting; they rank risk but are not calibrated frequencies.

## Ethical considerations
- Cash-on-delivery is one of the strongest drivers (SHAP). Treating COD users worse (for example refusing COD) would hit customers without cards hardest; the model may only trigger supportive actions.
- The city selection ratio is flagged; it must be re-checked monthly on more data before any per-city change.
- Prediction logs keep no identifiers.
