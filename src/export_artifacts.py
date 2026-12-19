"""Package everything the app/API needs into models/:
   - feature_pipeline_<subset>.json  (copy of the fitted pipeline)
   - logreg_fail_<subset>.joblib     (failure-within-N classifier, logistic regression, all training engines)
   - reference_<subset>.json         (training reference stats for validation and drift monitoring)
Requires build_features + train_models (+ maintenance_analysis for the anomaly model) to have been run.

    python -m src.export_artifacts FD001
"""
from __future__ import annotations

import json
import shutil
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.data import load_processed
from src.ingestion import load_subset
from src.monitoring import build_reference


def export(subset: str, cfg: dict):
    m, p = cfg["paths"]["models_dir"], cfg["paths"]["processed_dir"]
    shutil.copy(p / f"{subset}_feature_pipeline.json", m / f"feature_pipeline_{subset}.json")
    train_all, _, features, _ = load_processed(subset, p)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, random_state=cfg["split"]["random_seed"]))
    clf.fit(train_all[features], train_all["fail_within"])
    joblib.dump({"model": clf, "features": features, "window": cfg["decision"]["failure_window_cycles"]},
                m / f"logreg_fail_{subset}.joblib")
    raw_train, _, _ = load_subset(subset, cfg["paths"]["raw_dir"])
    reg = joblib.load(m / f"lgbm_rul_{subset}.joblib")
    preds = np.clip(reg["model"].predict(train_all[reg["features"]]), 0, None)
    (m / f"reference_{subset}.json").write_text(json.dumps(build_reference(raw_train, preds)), encoding="utf-8")
    print(f"{subset}: exported pipeline, logistic classifier and reference stats to {m}")


if __name__ == "__main__":
    cfg = load_config()
    for s in sys.argv[1:] or cfg["datasets"]:
        export(s, cfg)
