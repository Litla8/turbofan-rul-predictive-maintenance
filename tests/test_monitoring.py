import numpy as np
import pandas as pd

from src.ingestion import COLUMNS
from src.monitoring import build_reference, drift_report, log_event, psi, validate_input


def _frame(n=200, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(COLUMNS))), columns=COLUMNS)
    df["unit"] = 1; df["cycle"] = np.arange(1, n + 1)
    df["s2"] += shift
    return df


def test_psi_identical_is_zero():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0


def test_drift_detects_shift():
    ref = build_reference(_frame())
    stable = drift_report(_frame(seed=1), ref, scope="all").set_index("column")
    shifted = drift_report(_frame(seed=1, shift=2.0), ref, scope="all").set_index("column")
    assert stable.loc["s2", "status"] == "stable"
    assert shifted.loc["s2", "status"] == "major"


def test_validation_flags_missing_and_columns():
    ref = build_reference(_frame())
    df = _frame(); df.loc[3, "s5"] = np.nan
    assert not validate_input(df, ref)["ok"]
    assert not validate_input(df.drop(columns="s7"), ref)["ok"]
    assert validate_input(_frame(), ref)["ok"]


def test_log_event_appends(tmp_path):
    p = tmp_path / "log.jsonl"
    log_event(p, {"event": "a"}); log_event(p, {"event": "b"})
    assert len(p.read_text().splitlines()) == 2


def _fleet(units=20, cycles=60, seed=0):
    parts = []
    for u in range(1, units + 1):
        f = _frame(n=cycles, seed=seed * 1000 + u); f["unit"] = u
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def test_early_life_scope_ignores_late_wear():
    ref = build_reference(_fleet())
    worn = _fleet(seed=1)
    worn.loc[worn.cycle > 30, "s2"] += 3.0          # wear late in life only
    early = drift_report(worn, ref, scope="early").set_index("column")
    assert early.loc["s2", "status"] != "major"
    allrows = drift_report(worn, ref, scope="all").set_index("column")
    assert allrows.loc["s2", "status"] == "major"
