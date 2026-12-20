# Zomato Order Intelligence Platform - Capstone (1-20 Dec 2026)

One reproducible system for a fictional food-delivery platform, built on synthetic data:

- **Part A** - cleaned, audited, split and documented order data, plus hypothesis tests.
- **Part B** - a delivery-time (ETA) regression model, a cost-sensitive cancellation-risk classifier and a PyTorch challenger.
- **Part C** - customer segments (K-Means + PCA), abnormal-basket detection and an item-based restaurant recommender.
- **Part D** - a support assistant: ticket triage, retrieval-augmented policy answers, guardrails and evaluation.
- **Part E** - a FastAPI service around the models and the assistant, with release gates, monitoring, drift checks,
  fairness, privacy and model cards.
- **Frontend** (extra, not graded) - a Next.js dashboard that talks to the API over HTTP.

The brief is in `docs/brief.md`. Every number in `reports/` is printed by a script in `scripts/`.
**New machine? Start with `SETUP.md`** (environment, run order, troubleshooting).

## Stack and free-path choices

| item | choice |
|---|---|
| Python | 3.12.10 (Windows 11, CPU only); exact versions pinned in `requirements.txt` |
| Core libraries | numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 3.4.1, shap 0.54.1, torch 2.15.0 (CPU), joblib 1.6.0 |
| API | FastAPI 0.165.2, Starlette 1.10.0, Uvicorn 0.55.0, Pydantic 2.14.4, httpx / httpx2 for the test client |
| Language model | Qwen2.5-0.5B-Instruct through transformers 5.26.0 on CPU (`app/llm.py`). **The reported Part D numbers use the deterministic stub** (keyword triage, top policy text as the answer, overlap-based judge): the model loads on the development machine, but less than 1 GB of RAM was free and the full evaluation was stopped by the OS. Select the backend with `ZOMATO_LLM=qwen`, `stub` or `auto` (the default: try Qwen, fall back to the stub). |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 (384-d), sentence-transformers 6.3.0 |
| Cross-encoder re-ranker | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Vector store | ChromaDB 1.5.9, in-process, persisted to `chroma_store/` (git-ignored, rebuilt by `scripts/partD_build_index.py`) |
| BM25 | rank-bm25 0.2.2 |
| Text splitter | a short recursive character splitter in `scripts/partD_build_index.py` |
| Docker | the Dockerfile is committed; the image build **could not be executed** on the development machine (Docker engine not responding, under 1 GB free RAM), see `docs/verification_log.md`. The API was run locally with Uvicorn instead. |

## Repository layout

```text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/          generate_data.py and its 8 outputs; train/test(.csv, _imputed.csv) from Part A;
               oos_questions.json (Part D); human_grades.json (Part D, 8 accuracy grades)
src/           cleaning.py  features.py  recommender.py  neural.py  utils.py
scripts/       partA_clean_and_audit.py
               partB_eta.py  partB_cancel.py  partB_neural.py
               partC_customer_intelligence.py
               partD_build_index.py  partD_triage.py  partD_retrieval.py  partD_guardrails.py
               partD_evaluate.py  partD_report.py
               partE_monitoring.py  partE_report.py
reports/       partA_data_audit.md  partB_eta_model.md  partB_cancel_risk.md  partB_neural_challenger.md
               partC_customer_intelligence.md  partD_support_assistant.md  partE_serving_and_responsible_ai.md
experiments/   experiment_log.csv (ETA runs)  cancel_cost_sweep.csv  partD_*.json  partE_monitoring.json
models/        eta_pipeline.joblib  cancel_pipeline.joblib  cancel_threshold.json  cancel_mlp.pt  (all < 25 MB)
prompts/       triage_zero_shot.txt  triage_few_shot.txt  rag_answer.txt  judge_rubric.txt
app/           main.py (FastAPI)  llm.py  retrieval.py  assistant.py
guardrails/    input_guard.py  output_guard.py
mlops/         pipeline_gates.py  monitoring.py  drift.py
tests/         api_checks.py
docs/          brief.md  verification_log.md  model_card_eta.md  model_card_cancel_risk.md  decisions.md
frontend/      Next.js app (extra)
logs/          predictions.jsonl - written by the API, git-ignored
chroma_store/  persisted Chroma collection - git-ignored
```

## Data dictionary

`python data/generate_data.py` (seed 2026) writes eight files into `data/`.

### orders.csv (raw, deliberately dirty; 12,400 rows)

| column | meaning |
|---|---|
| order_id | order identifier (12,000 unique; 400 rows are exact duplicates) |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time as text in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| city | Bengaluru, Mumbai, Delhi, Hyderabad, Pune - with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items (25 rows have the impossible value 0) |
| order_value_inr | basket value in Indian Rupees; some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance (some missing; 15 rows negative) |
| prep_time_min | kitchen preparation time (some missing) |
| rider_load | orders already assigned to the rider (some missing) |
| weather | clear, rain, heavy_rain, or the text `NA` |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaks the target) |

### Other files

| file | contents |
|---|---|
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1-3); 240 restaurants |
| customers.csv | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share; 1,800 customers in three hidden segments (Part C) |
| interactions.csv | user_id, restaurant_id, rating (1-5); a separate rating panel of 19,694 ratings (user_id is not customers.csv's id) |
| tickets.csv | ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account); 600 tickets |
| help_center.json | 18 policy documents (doc_id, text) |
| golden_set.json | 16 questions with the expected_doc_id that answers each |
| anomaly_truth.csv | order_id of the 120 orders with an injected abnormal basket; used only to score Part C detectors |

## Reproduce everything

Run from the repository root. In Git Bash or Linux/macOS use `PYTHONPATH=.` as shown; in PowerShell run
`$env:PYTHONPATH="."` once and drop the prefix.

```bash
python -m venv .venv && source .venv/Scripts/activate      # Windows Git Bash (Linux/macOS: .venv/bin/activate)
pip install -r requirements.txt
export ZOMATO_LLM=stub                                       # the backend used for the reported numbers
```

| # | command | one-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `cleaned row count: 11960` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` (about 7 min) | `FINAL test RMSE=5.5700 MAE=4.1532 R2=0.8574 \| improvement vs baseline 62.2% \| target met: True` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `cost sweep 0.05..0.95 on training OOF probabilities -> threshold 0.61 (OOF cost 5700.25 INR/1000)` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `early stopping at epoch 14; best epoch 6 val PR-AUC 0.2993` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `test RMSE global-mean = 1.1751 \| item-based CF = 1.0055` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` (downloads the embedding model once) | `collection 'help_center' count: 18 \| space: cosine \| path: chroma_store/` |
| 8 | `PYTHONPATH=. python scripts/partD_triage.py` | `few_shot: accuracy=1.000 invalid_rate=0.000` (stub) |
| 9 | `PYTHONPATH=. python scripts/partD_retrieval.py` | `best retriever by MRR (then Hit@3): reranked` and `chosen threshold: 0.3` |
| 10 | `PYTHONPATH=. python scripts/partD_guardrails.py` | `blocked: precision=0.800 recall=0.800 (tp=8 fp=2 fn=2)` |
| 11 | `PYTHONPATH=. python scripts/partD_evaluate.py` | `human vs judge accuracy on 8 answers: mean \|diff\| = 1.500, within one point = 0.500` |
| 12 | `PYTHONPATH=. python scripts/partD_report.py` | `report written: reports/partD_support_assistant.md` |
| 13 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 14 | `PYTHONPATH=. python mlops/pipeline_gates.py` | `ALL GATES PASSED` (exit status 0) |
| 15 | `PYTHONPATH=. python mlops/pipeline_gates.py --constant-column distance_km` | `RELEASE BLOCKED` (exit status 1, deliberate) |
| 16 | `PYTHONPATH=. python scripts/partE_monitoring.py` | `latency ms: P50=... P95=... P99=...` (machine-dependent) |
| 17 | `PYTHONPATH=. python scripts/partE_report.py` | `demographic parity diff=0.0543 \| equal opportunity diff=0.1918 \| selection ratio=0.7000 (flag < 0.80: True)` |

All seeds are 42 (the generator keeps its own seed 2026).

## Running the API (for a new engineer)

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/partD_build_index.py          # once: builds chroma_store/ for /support/ask
PYTHONPATH=. uvicorn app.main:app --reload --port 8000     # interactive docs at /docs
```

Endpoints: `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk`,
`POST /support/ask`. Example body for the two prediction endpoints:

```json
{"order_ts": "2026-03-14 20:15", "restaurant_id": 42, "city": "Bengaluru", "items": 3,
 "order_value_inr": 780, "distance_km": 4.2, "rider_load": 2, "weather": "rain",
 "payment_mode": "upi", "promo_used": 0}
```

Docker: `docker build -t order-intelligence .` then `docker run --rm -p 8000:8000 order-intelligence`.
Inside the container `/support/ask` refuses (no Chroma store or Hugging Face models in the image).

Never load a `.joblib` or `.pt` file from an untrusted source: unpickling can run code. The SHA-256 of each model is in
the Part B reports.

## Frontend (extra)

```bash
cd frontend && npm install && npm run dev     # port 3000; needs the API on port 8000
```

`next.config.ts` rewrites `/api/:path*` to the FastAPI server, so the backend needs no CORS changes.
Pages: dashboard, ETA predictor, cancel-risk checker, support chat and model info.
