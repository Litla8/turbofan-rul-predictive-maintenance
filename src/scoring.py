"""Score engines end-to-end: raw C-MAPSS rows -> features -> RUL, failure risk, anomaly,
risk tier, recommendation and top SHAP drivers. Shared by the FastAPI service and the dashboard.

    from src.scoring import Scorer
    scorer = Scorer.load("FD001")
    latest, history = scorer.score(raw_df)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import load_config
from src.features import FeaturePipeline
from src.monitoring import validate_input
from src.policy import TIER_NAMES, TierConfig, assign_tiers, recommendation


class InputValidationError(ValueError):
    def __init__(self, report):
        super().__init__("; ".join(report["errors"]))
        self.report = report


@dataclass
class Scorer:
    subset: str
    pipe: FeaturePipeline
    reg: dict
    clf: dict
    anomaly: dict
    reference: dict
    tier_cfg: TierConfig
    lead_time: float
    model_version: str
    _explainer: object = None

    @classmethod
    def load(cls, subset: str = "FD001", cfg: dict | None = None) -> "Scorer":
        cfg = cfg or load_config()
        m, p = cfg["paths"]["models_dir"], cfg["paths"]["processed_dir"]
        d = cfg["decision"]
        pipe_path = m / f"feature_pipeline_{subset}.json"
        if not pipe_path.exists():                      # fall back to the build_features output
            pipe_path = p / f"{subset}_feature_pipeline.json"
        reg_path = m / f"lgbm_rul_{subset}.joblib"
        for f in (pipe_path, reg_path, m / f"logreg_fail_{subset}.joblib", m / f"anomaly_{subset}.joblib", m / f"reference_{subset}.json"):
            if not Path(f).exists():
                raise FileNotFoundError(f"{f} missing. Run: python -m src.export_artifacts {subset}")
        tier = TierConfig(critical=d["risk_tiers"]["critical"], high=d["risk_tiers"]["high"], medium=d["risk_tiers"]["medium"],
                          hysteresis=d.get("tier_hysteresis", 5), smooth_window=d.get("smooth_window", 5))
        version = f"lgbm_rul_{subset}@{pd.Timestamp(Path(reg_path).stat().st_mtime, unit='s'):%Y-%m-%d}"
        return cls(subset, FeaturePipeline.load(pipe_path), joblib.load(reg_path),
                   joblib.load(m / f"logreg_fail_{subset}.joblib"), joblib.load(m / f"anomaly_{subset}.joblib"),
                   json.loads((m / f"reference_{subset}.json").read_text()), tier, d["maintenance_lead_time_cycles"], version)

    def explainer(self):
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.reg["model"])
        return self._explainer

    def score(self, raw: pd.DataFrame, explain: bool = True, top_k: int = 5):
        report = validate_input(raw, self.reference)
        if not report["ok"]:
            raise InputValidationError(report)
        raw = raw.copy()
        raw[["unit", "cycle"]] = raw[["unit", "cycle"]].astype(int)
        X = self.pipe.transform(raw)
        feats = self.reg["features"]
        hist = X[["unit", "cycle"]].copy()
        hist["pred"] = np.clip(self.reg["model"].predict(X[feats]), 0, None)
        hist["fail_prob"] = self.clf["model"].predict_proba(X[self.clf["features"]])[:, 1]
        hist["anomaly_score"] = -self.anomaly["model"].score_samples(X[self.anomaly["features"]])
        hist["anomaly_flag"] = hist["anomaly_score"] > self.anomaly["threshold"]
        hist["anomaly_alarm"] = hist.groupby("unit")["anomaly_flag"].transform(lambda s: s.rolling(3, min_periods=3).sum() >= 3)
        hist = assign_tiers(hist, self.tier_cfg)

        latest = hist.groupby("unit").tail(1).reset_index(drop=True)
        latest["recommendation"] = [recommendation(p, t, self.lead_time) for p, t in zip(latest.pred_smooth, latest.tier)]
        if explain:
            last_rows = X.groupby("unit").tail(1)
            sv = self.explainer().shap_values(last_rows[feats])
            drivers = []
            for row in sv:
                s = pd.Series(row, index=feats)
                top = s.reindex(s.abs().sort_values(ascending=False).index)[:top_k]
                drivers.append([{"feature": k, "contribution_cycles": round(float(v), 2)} for k, v in top.items()])
            latest["top_drivers"] = drivers
        latest.attrs["warnings"] = report["warnings"]
        return latest, hist

    def info(self) -> dict:
        return {"subset": self.subset, "model_version": self.model_version, "n_features": len(self.reg["features"]),
                "sensors": self.pipe.sensors_, "rul_cap": self.reg.get("rul_cap"), "tiers": self.tier_cfg.__dict__,
                "lead_time_cycles": self.lead_time, "tier_names": TIER_NAMES}
