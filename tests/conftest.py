import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion import COLUMNS  # noqa: E402


def _make_rows(units_cycles, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for unit, n in units_cycles:
        for c in range(1, n + 1):
            rows.append([unit, c] + list(rng.normal(size=len(COLUMNS) - 2)))
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture
def tiny_raw_dir(tmp_path):
    """A miniature C-MAPSS folder: 3 train engines, 2 test engines, trailing spaces like NASA's files."""
    train = _make_rows([(1, 5), (2, 7), (3, 4)])
    test = _make_rows([(1, 3), (2, 2)], seed=1)
    for name, df in (("train_FD001.txt", train), ("test_FD001.txt", test)):
        lines = [" ".join(f"{v:g}" for v in row) + "  " for row in df.itertuples(index=False)]
        (tmp_path / name).write_text("\n".join(lines) + "\n")
    (tmp_path / "RUL_FD001.txt").write_text("10 \n20 \n")
    return tmp_path


@pytest.fixture
def real_raw_dir():
    d = ROOT / "data" / "raw" / "CMaps"
    if not (d / "train_FD001.txt").exists():
        pytest.skip("real C-MAPSS data not present")
    return d
