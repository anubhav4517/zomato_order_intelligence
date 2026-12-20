# Decision records and risk register

## DR-1: Exclude `prep_time_min`, keep `rider_load`
- **Context:** The ETA is shown when the order is placed. `prep_time_min` is the real kitchen time, recorded once the food is ready; `rider_load` is the number of orders already assigned to the rider, which dispatch knows at that moment.
- **Decision:** Exclude `prep_time_min` from every model and use the restaurant's `avg_prep_min` instead; keep `rider_load`. The API request schema follows the same list.
- **Consequence:** Slightly higher ETA error than a model that peeks at the real kitchen time, but no training-serving gap. `prep_time_min` is still monitored for drift as "not a model feature".

## DR-2: Choose the cancellation threshold by business cost, not at 0.5
- **Context:** A missed cancellation costs INR 120, a needless confirmation INR 15.
- **Decision:** Sweep 0.05-0.95 on training out-of-fold probabilities and take the cheapest threshold (0.61, with class-weighted XGBoost probabilities).
- **Consequence:** Test cost INR 5,343 per 1,000 orders versus INR 5,550 at 0.5. The threshold must be re-derived after every retrain, because it depends on the probability scale.

## DR-3: Serve the XGBoost model, not the neural challenger
- **Context:** The MLP reached test PR-AUC 0.291 and cost INR 5,493 per 1,000 orders; the XGBoost model 0.324 and INR 5,343.
- **Decision:** Serve XGBoost; keep the MLP code and weights as a documented challenger.
- **Consequence:** One scikit-learn-compatible artefact, explanations through SHAP, no PyTorch needed for predictions.

## DR-4: Build `build_features` into every saved pipeline
- **Context:** The API and training must compute features identically, including the training-set restaurant frequency counts.
- **Decision:** `FunctionTransformer(build_features, kw_args={"freq_counts": ...})` is the first step of both pipelines.
- **Consequence:** `tests/api_checks.py` shows API and offline predictions equal within 1e-9; the pipelines need `data/restaurants.csv` at serving time (copied into the Docker image).

## DR-5: Local Qwen2.5-0.5B with an automatic stub fallback
- **Context:** No paid API is allowed; the development machine has under 1 GB of free memory, but the model still loads (about 40 s) and generates in a few seconds.
- **Decision:** `app/llm.py` loads Qwen when it can (`ZOMATO_LLM=auto`) and falls back to the deterministic stub otherwise.
- **Consequence:** Part D numbers in the report were produced with Qwen; inside the Docker image (no models, no Chroma store) `/support/ask` refuses safely.

## Risk register
| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Data drift (new cities, longer distances, monsoon) | medium | ETA errors grow, wrong flags | weekly PSI/KS checks; retrain rule in the Part E report |
| Leakage re-introduced by a new feature | low | inflated offline metrics, poor live results | leakage register; data gate checks the exact feature count |
| Unequal flag rates by city | medium | some customers contacted more often | monthly fairness table; per-city thresholds only with more data |
| Prompt injection or harmful requests to the assistant | medium | policy leaks, unsafe replies | two-level input guard, harmful-content policy, output guard |
| Assistant answers outside the policy corpus | medium | invented promises to customers | similarity threshold 0.30 refusal; grounded prompt; judge evaluation |
| Loading a tampered model file | low | arbitrary code execution | load only from this repository; SHA-256 hashes in the reports |
