"""Build model-ready feature tables for one or more subsets.

    python -m src.build_features            # subsets from configs/config.yaml
    python -m src.build_features FD001 FD002

Writes to data/processed/:
    <subset>_train_features.parquet   all training rows, with rul (uncapped), rul_capped, fail_within, split (train/val)
    <subset>_test_features.parquet    all test rows, with true rul
    <subset>_test_last.parquet        last cycle of each test engine (the official evaluation rows)
    <subset>_feature_pipeline.json fitted pipeline (sensors kept, conditions, normalisation stats)

The pipeline is fitted on the TRAIN split engines only, so validation engines are truly unseen.
"""
from __future__ import annotations

import sys

from src.config import load_config
from src.features import FeaturePipeline, add_failure_label, split_units
from src.ingestion import add_test_rul, add_train_rul, load_subset


def build(subset: str, cfg: dict) -> dict:
    raw, out_dir = cfg["paths"]["raw_dir"], cfg["paths"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fcfg = cfg.get("features", {})
    cap = cfg["target"]["rul_cap"]
    horizon = cfg["decision"]["failure_window_cycles"]

    train, test, rul = load_subset(subset, raw)
    train, test = add_train_rul(train), add_test_rul(test, rul)

    tr_units, val_units = split_units(train["unit"], cfg["split"]["validation_fraction"], cfg["split"]["random_seed"])
    pipe = FeaturePipeline(windows=tuple(fcfg.get("windows", (5, 10, 20))),
                           baseline_cycles=fcfg.get("baseline_cycles", 10),
                           random_state=cfg["split"]["random_seed"])
    pipe.fit(train[train["unit"].isin(tr_units)])

    Xtr = pipe.transform(train)
    Xtr["rul_capped"] = Xtr["rul"].clip(upper=cap)
    Xtr["fail_within"] = add_failure_label(Xtr, horizon)
    Xtr["split"] = Xtr["unit"].isin(val_units).map({True: "val", False: "train"})

    Xte = pipe.transform(test)
    Xte["rul_capped"] = Xte["rul"].clip(upper=cap)
    Xte["fail_within"] = add_failure_label(Xte, horizon)
    last = Xte.groupby("unit").tail(1).reset_index(drop=True)

    feats = pipe.feature_names
    for df in (Xtr, Xte, last):
        df[feats] = df[feats].astype("float32")   # halves file size; precision is ample for sensors
    Xtr.to_parquet(out_dir / f"{subset}_train_features.parquet", index=False)
    Xte.to_parquet(out_dir / f"{subset}_test_features.parquet", index=False)
    last.to_parquet(out_dir / f"{subset}_test_last.parquet", index=False)
    pipe.save(out_dir / f"{subset}_feature_pipeline.json")
    return {"subset": subset, "n_conditions": pipe.n_conditions_, "sensors": pipe.sensors_,
            "dropped": pipe.dropped_, "n_features": len(pipe.feature_names),
            "train_rows": len(Xtr), "train_engines": len(tr_units), "val_engines": len(val_units),
            "test_engines": len(last)}


def main(argv):
    cfg = load_config()
    for s in argv or cfg["datasets"]:
        info = build(s, cfg)
        print(f"\n=== {s} ===")
        for k, v in info.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main(sys.argv[1:])
