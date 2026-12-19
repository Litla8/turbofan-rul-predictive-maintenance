"""Step 4: simple, transparent baselines that every later model must beat.

    python -m src.train_baselines            # subsets from config
    python -m src.train_baselines FD001

RUL regression baselines
  - constant      : predict the mean capped RUL of the training engines
  - linear_raw    : ridge regression on the current (normalised) sensor values only
  - linear_feats  : ridge regression on all engineered features
Failure-within-30-cycles baselines
  - majority      : always predict the majority class ("no failure")
  - logistic      : logistic regression on all engineered features

All models are fitted on the TRAIN-split engines. Scores are reported on
  - val  : every cycle of the held-out validation engines (target capped at 125)
  - test : the last cycle of each official test engine (NASA's evaluation rows),
           against both the official uncapped RUL and the capped RUL
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.data import load_processed
from src.evaluate import classification_report, regression_report


def regression_models(sensors, features, seed):
    return {
        "constant": (DummyRegressor(strategy="mean"), features),
        "linear_raw": (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), sensors),
        "linear_feats": (make_pipeline(StandardScaler(), Ridge(alpha=10.0)), features),
    }


def classification_models(features, seed):
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=seed)),
    }


def run(subset: str, cfg: dict) -> dict:
    seed = cfg["split"]["random_seed"]
    low = cfg["decision"]["failure_window_cycles"]
    train_all, test, features, pipe = load_processed(subset, cfg["paths"]["processed_dir"])
    tr, va = train_all[train_all.split == "train"], train_all[train_all.split == "val"]
    sensors = pipe["sensors_"]

    results = {"subset": subset, "n_features": len(features), "regression": {}, "classification": {}}
    preds = {"unit": test["unit"].to_numpy(), "rul_true": test["rul"].to_numpy()}

    for name, (model, cols) in regression_models(sensors, features, seed).items():
        model.fit(tr[cols], tr["rul_capped"])
        p_val = np.clip(model.predict(va[cols]), 0, None)
        p_test = np.clip(model.predict(test[cols]), 0, None)
        preds[name] = p_test
        results["regression"][name] = {
            "val_capped": regression_report(va["rul_capped"], p_val, low),
            "test_official": regression_report(test["rul"], p_test, low),
            "test_capped": regression_report(test["rul_capped"], p_test, low),
        }

    for name, model in classification_models(features, seed).items():
        model.fit(tr[features], tr["fail_within"])
        results["classification"][name] = {
            "val": classification_report(va["fail_within"], model.predict_proba(va[features])[:, 1]),
            "test": classification_report(test["fail_within"], model.predict_proba(test[features])[:, 1]),
        }

    # Transparency: largest ridge coefficients of the feature-based linear model
    ridge = regression_models(sensors, features, seed)["linear_feats"][0].fit(tr[features], tr["rul_capped"])
    coefs = pd.Series(ridge[-1].coef_, index=features)
    results["linear_feats_top_coefficients"] = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:10].round(3).to_dict()

    out = cfg["paths"]["reports_dir"] / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"baselines_{subset}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(preds).to_csv(out / f"baseline_test_predictions_{subset}.csv", index=False)
    return results


def summary_table(res: dict) -> pd.DataFrame:
    rows = []
    for name, r in res["regression"].items():
        rows.append({"model": name,
                     "val RMSE": r["val_capped"]["rmse"], "val MAE": r["val_capped"]["mae"],
                     "test RMSE": r["test_official"]["rmse"], "test MAE": r["test_official"]["mae"],
                     "test NASA score": r["test_official"]["nasa_score"],
                     "test RMSE (RUL≤30)": r["test_official"]["rmse_rul_le_30"],
                     "test RMSE vs capped": r["test_capped"]["rmse"]})
    return pd.DataFrame(rows).set_index("model").round(2)


def class_table(res: dict) -> pd.DataFrame:
    rows = []
    for name, r in res["classification"].items():
        rows.append({"model": name, "val PR-AUC": r["val"]["pr_auc"], "test PR-AUC": r["test"]["pr_auc"],
                     "test precision": r["test"]["precision"], "test recall": r["test"]["recall"],
                     "test F1": r["test"]["f1"], "test Brier": r["test"]["brier"]})
    return pd.DataFrame(rows).set_index("model").round(3)


def main(argv):
    cfg = load_config()
    for s in argv or cfg["datasets"]:
        res = run(s, cfg)
        print(f"\n=== {s}: RUL regression baselines ===")
        print(summary_table(res).to_string())
        print(f"\n=== {s}: fail-within-{cfg['decision']['failure_window_cycles']} classification baselines ===")
        print(class_table(res).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
