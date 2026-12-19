"""Load the processed feature tables written by src.build_features."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LABEL_COLS = ["unit", "cycle", "rul", "rul_capped", "fail_within", "split"]


def load_processed(subset: str, processed_dir: str | Path):
    d = Path(processed_dir)
    f = d / f"{subset}_train_features.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found. Run: python -m src.build_features {subset}")
    train = pd.read_parquet(f)
    test_last = pd.read_parquet(d / f"{subset}_test_last.parquet")
    pipe = json.loads((d / f"{subset}_feature_pipeline.json").read_text(encoding="utf-8"))
    features = [c for c in train.columns if c not in LABEL_COLS + ["condition"]]
    return train, test_last, features, pipe
