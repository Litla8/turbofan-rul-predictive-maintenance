"""Automated data-quality checks for C-MAPSS data.

Run from the project root:
    python -m src.validation            # validates every subset in the config
    python -m src.validation FD001 FD003
Writes a JSON report per subset to reports/data_validation_<subset>.json.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.ingestion import COLUMNS, SENSOR_COLS, SETTING_COLS, load_subset


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class ValidationReport:
    subset: str
    split: str
    n_rows: int
    n_units: int
    checks: list[CheckResult] = field(default_factory=list)
    constant_columns: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        return d


def check_schema(df: pd.DataFrame) -> CheckResult:
    ok = list(df.columns[: len(COLUMNS)]) == COLUMNS
    return CheckResult("schema", ok, "26 expected columns in order" if ok else f"got {list(df.columns)}")


def check_missing(df: pd.DataFrame) -> CheckResult:
    n = int(df[COLUMNS].isna().sum().sum())
    return CheckResult("no_missing_values", n == 0, f"{n} missing cells")


def check_duplicates(df: pd.DataFrame) -> CheckResult:
    n = int(df.duplicated(subset=["unit", "cycle"]).sum())
    return CheckResult("no_duplicate_unit_cycle", n == 0, f"{n} duplicated (unit, cycle) pairs")


def check_cycles_contiguous(df: pd.DataFrame) -> CheckResult:
    """Each engine's cycles must start at 1 and increase by exactly 1 in file order."""
    bad = []
    for unit, g in df.groupby("unit", sort=False):
        c = g["cycle"].to_numpy()
        if c[0] != 1 or not np.all(np.diff(c) == 1):
            bad.append(int(unit))
    return CheckResult("cycles_start_at_1_and_contiguous", not bad, f"bad units: {bad[:10]}" if bad else "all units ok")


def check_units_contiguous(df: pd.DataFrame) -> CheckResult:
    units = np.sort(df["unit"].unique())
    ok = units[0] == 1 and np.array_equal(units, np.arange(1, len(units) + 1))
    return CheckResult("unit_ids_1_to_n", bool(ok), f"{len(units)} units, ids {units.min()}..{units.max()}")


def check_finite(df: pd.DataFrame) -> CheckResult:
    vals = df[SETTING_COLS + SENSOR_COLS].to_numpy()
    n = int((~np.isfinite(vals)).sum())
    return CheckResult("all_values_finite", n == 0, f"{n} non-finite values")


def check_rul_alignment(test: pd.DataFrame, rul: pd.DataFrame) -> CheckResult:
    n_test, n_rul = test["unit"].nunique(), len(rul)
    ok = n_test == n_rul and (rul["rul_true"] >= 0).all()
    return CheckResult("rul_file_matches_test_units", bool(ok), f"{n_test} test units, {n_rul} RUL rows")


def constant_columns(df: pd.DataFrame, tol: float = 1e-8) -> list[str]:
    """Columns with (near) zero variance carry no information for this subset."""
    std = df[SETTING_COLS + SENSOR_COLS].std()
    return sorted(std[std <= tol].index.tolist(), key=(SETTING_COLS + SENSOR_COLS).index)


def validate_frame(df: pd.DataFrame, subset: str, split: str) -> ValidationReport:
    rep = ValidationReport(subset, split, len(df), int(df["unit"].nunique()))
    rep.checks = [
        check_schema(df),
        check_missing(df),
        check_duplicates(df),
        check_cycles_contiguous(df),
        check_units_contiguous(df),
        check_finite(df),
    ]
    rep.constant_columns = constant_columns(df)
    return rep


def validate_subset(subset: str, raw_dir=None) -> dict:
    train, test, rul = load_subset(subset, raw_dir)
    tr = validate_frame(train, subset, "train")
    te = validate_frame(test, subset, "test")
    te.checks.append(check_rul_alignment(test, rul))
    return {
        "subset": subset,
        "passed": tr.passed and te.passed,
        "train": tr.to_dict(),
        "test": te.to_dict(),
        "train_cycles_per_unit": train.groupby("unit")["cycle"].max().describe().round(1).to_dict(),
        "test_cycles_per_unit": test.groupby("unit")["cycle"].max().describe().round(1).to_dict(),
        "test_true_rul": rul["rul_true"].describe().round(1).to_dict(),
    }


def main(argv: list[str]) -> int:
    from src.config import load_config

    cfg = load_config()
    subsets = argv or cfg["datasets"]
    out_dir = cfg["paths"]["reports_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for s in subsets:
        res = validate_subset(s, cfg["paths"]["raw_dir"])
        (out_dir / f"data_validation_{s}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        all_ok &= res["passed"]
        print(f"\n=== {s}: {'PASS' if res['passed'] else 'FAIL'} ===")
        for split in ("train", "test"):
            r = res[split]
            print(f"  [{split}] rows={r['n_rows']:,} units={r['n_units']}")
            for c in r["checks"]:
                print(f"    {'ok ' if c['passed'] else 'BAD'} {c['name']}: {c['detail']}")
            print(f"    constant columns: {r['constant_columns']}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
