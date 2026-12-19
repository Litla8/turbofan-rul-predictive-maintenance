"""Load the NASA C-MAPSS turbofan files into tidy pandas DataFrames.

Usage:
    from src.ingestion import load_subset
    train, test, rul = load_subset("FD001")
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["unit", "cycle"]
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ID_COLS + SETTING_COLS + SENSOR_COLS  # 26 columns

VALID_SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def _check_subset(subset: str) -> str:
    subset = subset.upper()
    if subset not in VALID_SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}; expected one of {VALID_SUBSETS}")
    return subset


def read_cmapss_file(path: str | Path) -> pd.DataFrame:
    """Read one train_/test_ file. Rows end with trailing spaces, so we split on
    whitespace and keep exactly the 26 documented columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, found {df.shape[1]}")
    df.columns = COLUMNS
    df[ID_COLS] = df[ID_COLS].astype(int)
    df[SETTING_COLS + SENSOR_COLS] = df[SETTING_COLS + SENSOR_COLS].astype(float)
    return df


def read_rul_file(path: str | Path) -> pd.DataFrame:
    """Read RUL_FDxxx.txt: one true RUL per test engine, in unit order 1..N."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    values = pd.read_csv(path, sep=r"\s+", header=None, engine="python").dropna(axis=1, how="all")
    rul = values.iloc[:, 0].astype(int).to_numpy()
    return pd.DataFrame({"unit": np.arange(1, len(rul) + 1), "rul_true": rul})


def add_train_rul(train: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """RUL for run-to-failure data: cycles left until this engine's last cycle.
    Optionally cap it (piece-wise linear target)."""
    out = train.copy()
    out["rul"] = out.groupby("unit")["cycle"].transform("max") - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def add_test_rul(test: pd.DataFrame, rul: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """RUL for every test row = true RUL at the last cycle + cycles until that last cycle."""
    out = test.merge(rul, on="unit", how="left", validate="many_to_one")
    if out["rul_true"].isna().any():
        missing = sorted(out.loc[out["rul_true"].isna(), "unit"].unique())
        raise ValueError(f"No true RUL for test units: {missing[:10]}")
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = out["rul_true"] + (last - out["cycle"])
    out = out.drop(columns="rul_true")
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def load_subset(subset: str, raw_dir: str | Path | None = None):
    """Return (train, test, rul) DataFrames for one C-MAPSS subset."""
    subset = _check_subset(subset)
    if raw_dir is None:
        from src.config import load_config
        raw_dir = load_config()["paths"]["raw_dir"]
    raw_dir = Path(raw_dir)
    train = read_cmapss_file(raw_dir / f"train_{subset}.txt")
    test = read_cmapss_file(raw_dir / f"test_{subset}.txt")
    rul = read_rul_file(raw_dir / f"RUL_{subset}.txt")
    return train, test, rul
