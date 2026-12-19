"""FastAPI scoring service.

Run (from the project root):
    uvicorn app.api:app --reload --port 8000
Docs: http://localhost:8000/docs

Endpoints
  GET  /health        liveness + model loaded
  GET  /model-info    model version, features, tiers, lead time
  POST /predict       readings for one or more engines (all cycles so far) -> RUL, risk, tier, action, drivers
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.ingestion import COLUMNS
from src.monitoring import log_event
from src.scoring import InputValidationError, Scorer

SUBSET = os.getenv("RUL_SUBSET", "FD001")
LOG_PATH = Path(__file__).resolve().parents[1] / "reports" / "monitoring" / "api_log.jsonl"

app = FastAPI(title="Turbofan RUL scoring API", version="1.0.0",
              description="Predicts remaining useful life (cycles), failure-within-30-cycles risk, anomaly status "
                          "and a maintenance recommendation from C-MAPSS-style sensor readings.")
_scorer: Optional[Scorer] = None


def scorer() -> Scorer:
    global _scorer
    if _scorer is None:
        _scorer = Scorer.load(SUBSET)
    return _scorer


class Reading(BaseModel):
    unit: int = Field(..., ge=1, description="engine id")
    cycle: int = Field(..., ge=1, description="operating cycle, starting at 1")
    setting_1: float
    setting_2: float
    setting_3: float
    sensors: List[float] = Field(..., description="21 sensor values s1..s21 in NASA column order")

    @field_validator("sensors")
    @classmethod
    def _21_sensors(cls, v):
        if len(v) != 21:
            raise ValueError(f"expected 21 sensor values, got {len(v)}")
        return v


class PredictRequest(BaseModel):
    readings: List[Reading] = Field(..., min_length=1)
    explain: bool = True


class Driver(BaseModel):
    feature: str
    contribution_cycles: float


class EnginePrediction(BaseModel):
    unit: int
    last_cycle: int
    predicted_rul: float
    predicted_rul_smoothed: float
    failure_prob_30: float
    anomaly_score: float
    anomaly_alarm: bool
    risk_tier: str
    recommendation: str
    top_drivers: Optional[List[Driver]] = None


class PredictResponse(BaseModel):
    model_version: str
    predictions: List[EnginePrediction]
    warnings: List[str] = []


@app.get("/health")
def health():
    try:
        s = scorer()
        return {"status": "ok", "model_version": s.model_version}
    except Exception as e:  # model files missing
        raise HTTPException(503, f"model not available: {e}")


@app.get("/model-info")
def model_info():
    return scorer().info()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    rows = [[r.unit, r.cycle, r.setting_1, r.setting_2, r.setting_3, *r.sensors] for r in req.readings]
    df = pd.DataFrame(rows, columns=COLUMNS)
    s = scorer()
    try:
        latest, _ = s.score(df, explain=req.explain)
    except InputValidationError as e:
        log_event(LOG_PATH, {"event": "rejected", "errors": e.report["errors"], "n_rows": len(df)})
        raise HTTPException(422, {"errors": e.report["errors"], "warnings": e.report["warnings"]})
    preds = [EnginePrediction(
        unit=int(r.unit), last_cycle=int(r.cycle), predicted_rul=round(float(r.pred), 2),
        predicted_rul_smoothed=round(float(r.pred_smooth), 2), failure_prob_30=round(float(r.fail_prob), 4),
        anomaly_score=round(float(r.anomaly_score), 4), anomaly_alarm=bool(r.anomaly_alarm),
        risk_tier=r.tier_name, recommendation=r.recommendation,
        top_drivers=r.top_drivers if req.explain else None) for r in latest.itertuples()]
    log_event(LOG_PATH, {"event": "predict", "model_version": s.model_version, "n_engines": len(preds),
                         "n_rows": len(df), "mean_pred": float(latest.pred.mean()),
                         "tiers": latest.tier_name.value_counts().to_dict(), "warnings": latest.attrs.get("warnings", [])})
    return PredictResponse(model_version=s.model_version, predictions=preds, warnings=latest.attrs.get("warnings", []))
