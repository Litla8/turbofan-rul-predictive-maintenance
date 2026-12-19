"""Input validation, drift detection and prediction logging for the deployed model.

Reference statistics are computed from TRAINING data once (`build_reference`) and stored in
models/reference_<subset>.json. At scoring time `validate_input` and `drift_report` compare
incoming data with that reference.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion import COLUMNS, SENSOR_COLS, SETTING_COLS

PSI_BINS = 10


EARLY_LIFE_CYCLES = 30


def _column_stats(x: np.ndarray) -> dict:
    edges = np.unique(np.quantile(x, np.linspace(0, 1, PSI_BINS + 1)))
    counts = np.histogram(x, bins=np.r_[-np.inf, edges[1:-1], np.inf])[0] if len(edges) > 2 else np.array([len(x)])
    return {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()), "std": float(x.std()),
            "edges": edges[1:-1].tolist(), "share": (counts / counts.sum()).tolist()}


def build_reference(train: pd.DataFrame, preds: np.ndarray | None = None) -> dict:
    """Training reference for monitoring.
    - `columns`: all training rows -> ranges used by input validation.
    - `early_columns`: only each engine's first 30 cycles (healthy period) -> used for drift.
      Wear legitimately shifts sensors late in life, so comparing a fleet at a different life stage
      against ALL training rows would raise false drift alarms. Comparing early-life readings
      isolates real data changes (sensor recalibration, new operating regime, new engine variant)."""
    ref = {"columns": {}, "early_columns": {}, "early_life_cycles": EARLY_LIFE_CYCLES,
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    early = train[train["cycle"] <= EARLY_LIFE_CYCLES]
    for c in SETTING_COLS + SENSOR_COLS:
        ref["columns"][c] = _column_stats(train[c].to_numpy(float))
        ref["early_columns"][c] = _column_stats(early[c].to_numpy(float))
    if preds is not None:
        ref["prediction_mean"] = float(np.mean(preds))
        ref["prediction_quantiles"] = np.quantile(preds, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
    return ref


def validate_input(df: pd.DataFrame, ref: dict, range_tolerance: float = 0.25) -> dict:
    """Schema, types, missing values, duplicates, cycle order and range checks.
    Returns {'ok': bool, 'errors': [...], 'warnings': [...]}. Errors block scoring; warnings don't."""
    errors, warnings = [], []
    missing_cols = [c for c in COLUMNS if c not in df.columns]
    if missing_cols:
        return {"ok": False, "errors": [f"missing columns: {missing_cols}"], "warnings": []}
    if len(df) == 0:
        return {"ok": False, "errors": ["no rows"], "warnings": []}
    num = df[COLUMNS].apply(pd.to_numeric, errors="coerce")
    bad = num.isna().sum()
    if bad.any():
        errors.append(f"missing or non-numeric values: {bad[bad > 0].to_dict()}")
    if df.duplicated(["unit", "cycle"]).any():
        errors.append(f"{int(df.duplicated(['unit', 'cycle']).sum())} duplicated (unit, cycle) rows")
    for unit, g in num.groupby("unit"):
        c = g["cycle"].to_numpy()
        if len(c) and (c[0] != 1 or np.any(np.diff(np.sort(c)) != 1)):
            warnings.append(f"unit {int(unit)}: cycles are not contiguous from 1")
    for c, r in ref["columns"].items():
        span = max(r["max"] - r["min"], 1e-9)
        lo, hi = r["min"] - range_tolerance * span, r["max"] + range_tolerance * span
        out = ((num[c] < lo) | (num[c] > hi)).mean()
        if out > 0:
            warnings.append(f"{c}: {out:.1%} of values outside the training range [{lo:.4g}, {hi:.4g}]")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def psi(expected_share, actual_share, eps=1e-4) -> float:
    e = np.clip(np.asarray(expected_share, float), eps, None); a = np.clip(np.asarray(actual_share, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(df: pd.DataFrame, ref: dict, columns: list[str] | None = None, scope: str = "early") -> pd.DataFrame:
    """Population Stability Index per column vs training. <0.1 stable, 0.1-0.25 moderate, >0.25 major drift.
    scope="early" (default) compares each engine's first 30 cycles with the training engines' first 30 cycles;
    scope="all" compares every row (sensitive to fleet age, use with care)."""
    key = "early_columns" if scope == "early" and "early_columns" in ref else "columns"
    if key == "early_columns":
        df = df[df["cycle"] <= ref.get("early_life_cycles", EARLY_LIFE_CYCLES)]
    rows = []
    for c in columns or list(ref[key]):
        r = ref[key][c]
        if not r["edges"]:
            continue
        counts = np.histogram(df[c].to_numpy(float), bins=np.r_[-np.inf, r["edges"], np.inf])[0]
        v = psi(r["share"], counts / max(counts.sum(), 1))
        rows.append({"column": c, "psi": round(v, 4), "mean_shift_sd": round((df[c].mean() - r["mean"]) / (r["std"] or 1), 3),
                     "status": "stable" if v < 0.1 else ("moderate" if v < 0.25 else "major")})
    return pd.DataFrame(rows)


def log_event(path: str | Path, event: dict) -> None:
    """Append one JSON line (prediction batch summary, drift status, validation result)."""
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    event = {"ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **event}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, default=float) + "\n")
