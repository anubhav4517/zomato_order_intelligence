"""FastAPI service: ETA and cancel-risk predictions (Part B models) and the support assistant (Part D).

Run from the repository root:  PYTHONPATH=. uvicorn app.main:app --port 8000
"""
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, field_validator

from app import llm
from app.assistant import REFUSAL, answer
from guardrails.input_guard import harmful_check, injection_check
from guardrails.output_guard import clean_output
from mlops.monitoring import Monitor
from src.features import CATEGORICAL_FEATURES, INPUT_COLUMNS, NUMERIC_FEATURES
from src.utils import sha256_file

MODELS = {}               # filled once at start-up
monitor = Monitor()


@asynccontextmanager
async def lifespan(app):
    """Load both pipelines and the threshold once, when the service starts."""
    MODELS["eta"] = joblib.load("models/eta_pipeline.joblib")
    MODELS["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    MODELS["threshold"] = json.load(open("models/cancel_threshold.json"))
    MODELS["eta_version"] = "eta-" + sha256_file("models/eta_pipeline.joblib")[:12]
    MODELS["cancel_version"] = "cancel-" + sha256_file("models/cancel_pipeline.joblib")[:12]
    log = pd.read_csv("experiments/experiment_log.csv")
    MODELS["eta_test_rmse"] = float(log.loc[log.run_id == "FINAL", "test_rmse"].iloc[0])
    MODELS["eta_model"] = str(log.loc[log.run_id == "FINAL", "model"].iloc[0])
    yield
    MODELS.clear()


app = FastAPI(title="Order Intelligence API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def count_validation_errors(request: Request, exc: RequestValidationError):
    """Invalid bodies still return the normal 422, and are counted as errors."""
    monitor.record_error()
    return await request_validation_exception_handler(request, exc)


# ---------------------------------------------------------------- request / response schemas
class OrderRequest(BaseModel):
    """Exactly the raw columns the pipelines use (prep_time_min is excluded by the leakage register)."""
    order_ts: str = Field(..., examples=["2026-03-14 20:15"])
    restaurant_id: int = Field(..., ge=1)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1, le=100)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0, le=50)
    rider_load: int = Field(..., ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def check_ts(cls, v):
        datetime.fromisoformat(v)   # raises ValueError -> 422 if it is not 'YYYY-MM-DD HH:MM[:SS]'
        return v


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


def to_frame(order: OrderRequest):
    return pd.DataFrame([order.model_dump()])[INPUT_COLUMNS]


# ---------------------------------------------------------------- endpoints
@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "eta_model": {"name": MODELS["eta_model"], "version": MODELS["eta_version"],
                      "file": "models/eta_pipeline.joblib", "test_rmse_min": MODELS["eta_test_rmse"]},
        "cancel_model": {"name": MODELS["threshold"]["model"], "version": MODELS["cancel_version"],
                         "file": "models/cancel_pipeline.joblib", "threshold": MODELS["threshold"]["threshold"]},
        "request_features": INPUT_COLUMNS,
        "model_features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        "assistant": {"llm_backend_setting": os.environ.get("ZOMATO_LLM", "auto"), "llm_model": llm.MODEL_NAME},
    }


@app.get("/metrics")
def metrics():
    return monitor.snapshot()


@app.post("/predict/eta")
def predict_eta(order: OrderRequest):
    start = time.perf_counter()
    eta = float(MODELS["eta"].predict(to_frame(order))[0])
    # confidence: 1 - (typical test error / this estimate); short estimates are relatively less certain
    confidence = max(0.0, 1 - MODELS["eta_test_rmse"] / eta) if eta > 0 else 0.0
    monitor.record("/predict/eta", MODELS["eta_version"], round(eta, 3), round(confidence, 4),
                   (time.perf_counter() - start) * 1000)
    return {"eta_minutes": eta, "model_version": MODELS["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderRequest):
    start = time.perf_counter()
    p = float(MODELS["cancel"].predict_proba(to_frame(order))[0, 1])
    thr = float(MODELS["threshold"]["threshold"])
    flag = int(p >= thr)
    monitor.record("/predict/cancel-risk", MODELS["cancel_version"], round(p, 6), round(max(p, 1 - p), 4),
                   (time.perf_counter() - start) * 1000, flag=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": thr, "model_version": MODELS["cancel_version"]}


@app.post("/support/ask")
def support_ask(req: AskRequest):
    """Input guards -> retrieval + similarity guard -> generation -> output guard."""
    start = time.perf_counter()
    guards = {"harmful_content": "allow", "injection": None, "similarity_guard": None, "output_guard": []}
    action, reply = harmful_check(req.question)
    guards["harmful_content"] = action
    if action != "allow":
        result = {"answer": reply, "refused": True, "sources": [], "guardrails": guards}
    else:
        inj = injection_check(req.question)
        guards["injection"] = inj
        if inj["blocked"]:
            result = {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": guards}
        else:
            try:
                res = answer(req.question)
            except Exception:  # noqa: BLE001 - e.g. the Chroma store was not built in this environment
                res = {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": None}
            guards["similarity_guard"] = {"top_similarity": res["top_similarity"], "refused": res["refused"]}
            text, actions = clean_output(res["answer"])
            guards["output_guard"] = actions
            result = {"answer": text, "refused": res["refused"], "sources": res["sources"], "guardrails": guards}
    monitor.record("/support/ask", llm.MODEL_NAME if llm._STATE["backend"] == "qwen" else "stub",
                   "refused" if result["refused"] else "answered", None, (time.perf_counter() - start) * 1000)
    return result
