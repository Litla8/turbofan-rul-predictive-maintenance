"""Produce sample monitoring evidence: validation + drift + prediction summary for
(a) the NASA test fleet as delivered and (b) the same fleet with a simulated sensor fault
(s11 calibration offset of +0.5 psia and 2% missing s4 readings).

    python -m src.monitoring_demo FD001
Writes reports/monitoring/sample_monitoring_<subset>.json and appends to sample_log.jsonl.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from src.config import load_config
from src.ingestion import load_subset
from src.monitoring import drift_report, log_event, validate_input
from src.scoring import InputValidationError, Scorer


def main(subset="FD001"):
    cfg = load_config()
    out = cfg["paths"]["reports_dir"] / "monitoring"; out.mkdir(parents=True, exist_ok=True)
    scorer = Scorer.load(subset, cfg)
    _, test, _ = load_subset(subset, cfg["paths"]["raw_dir"])
    results = {}

    scenarios = {"as_delivered": test.copy()}
    faulty = test.copy(); faulty["s11"] += 0.5
    scenarios["s11_offset"] = faulty
    missing = test.copy(); idx = missing.sample(frac=0.02, random_state=0).index; missing.loc[idx, "s4"] = np.nan
    scenarios["s4_missing"] = missing

    for name, df in scenarios.items():
        val = validate_input(df, scorer.reference)
        entry = {"scenario": name, "validation_ok": val["ok"], "errors": val["errors"], "warnings": val["warnings"][:5]}
        if val["ok"]:
            d = drift_report(df, scorer.reference, scorer.pipe.sensors_)
            latest, _ = scorer.score(df, explain=False)
            entry.update({"max_psi": float(d.psi.max()), "major_drift_sensors": d[d.status == "major"].column.tolist(),
                          "moderate_drift_sensors": d[d.status == "moderate"].column.tolist(),
                          "mean_pred_rul": float(latest.pred.mean()),
                          "tiers": latest.tier_name.value_counts().to_dict(),
                          "action": "retraining review" if (d.status == "major").sum() >= 3 else
                                    ("investigate sensor" if (d.status == "major").any() else "none")})
        else:
            entry["action"] = "batch rejected; fix data feed"
        results[name] = entry
        log_event(out / "sample_log.jsonl", {"event": "monitoring_check", "subset": subset, **entry})
    (out / f"sample_monitoring_{subset}.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["FD001"]))
