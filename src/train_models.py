"""Step 5: train and compare candidate models on engineered features.

    python -m src.train_models                 # subsets from config
    python -m src.train_models FD001 --trials 30

Models (RUL regression, target = RUL capped at 125):
  random_forest, hist_gradient_boosting, lightgbm (Optuna-tuned on validation engines), xgboost
Failure within 30 cycles: lightgbm classifier (vs. logistic baseline)

Protocol (same as the baselines, so numbers are comparable):
  fit on train-split engines -> tune on validation engines -> report on official test engines.
The final LightGBM model is then refit on ALL training engines and saved to models/ for deployment.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.data import load_processed
from src.evaluate import classification_report, regression_report

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_lightgbm(tr, va, features, seed, n_trials):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 1200, step=100),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 8, 64, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 200, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 0.9),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            random_state=seed, verbose=-1, n_jobs=-1,
        )
        m = lgb.LGBMRegressor(**params).fit(tr[features], tr["rul_capped"])
        p = np.clip(m.predict(va[features]), 0, None)
        return float(np.sqrt(np.mean((p - va["rul_capped"]) ** 2)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params, subsample_freq=1, random_state=seed, verbose=-1, n_jobs=-1)
    return best, study.best_value


def candidate_models(seed, lgb_params):
    return {
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.3,
                                               n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                                                min_samples_leaf=40, random_state=seed),
        "lightgbm": lgb.LGBMRegressor(**lgb_params),
        "xgboost": xgb.XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.8,
                                    colsample_bytree=0.5, min_child_weight=10, random_state=seed, n_jobs=-1),
    }


def error_by_rul_bin(y_true, y_pred, bins=(0, 15, 30, 60, 90, 125, 500)) -> dict:
    df = pd.DataFrame({"t": y_true, "e": np.asarray(y_pred) - np.asarray(y_true)})
    df["bin"] = pd.cut(df.t, bins, right=True, include_lowest=True)
    g = df.groupby("bin", observed=True)["e"]
    return pd.DataFrame({"n": g.size(), "rmse": g.apply(lambda e: np.sqrt(np.mean(e ** 2))),
                         "bias": g.mean()}).round(2).reset_index().astype({"bin": str}).to_dict("records")


def prediction_stability(units, cycles, preds, tiers=(15, 30, 60)) -> dict:
    """How erratic are predictions as new cycles arrive? (validation engines, every cycle)"""
    df = pd.DataFrame({"unit": units, "cycle": cycles, "p": preds}).sort_values(["unit", "cycle"])
    df["dp"] = df.groupby("unit")["p"].diff()
    df["tier"] = np.digitize(df["p"], tiers)
    df["flip"] = df.groupby("unit")["tier"].diff().fillna(0) != 0
    flips = df.groupby("unit")["flip"].sum()
    return {"mean_abs_change_per_cycle": float(df["dp"].abs().mean()),
            "tier_changes_per_engine_mean": float(flips.mean()),
            "tier_changes_per_engine_max": int(flips.max())}


def ablation(tr, va, test, features, sensors, lgb_params):
    fam = lambda key: [f for f in features if key in f]
    raw = [f for f in features if f in sensors]
    groups = {
        "raw sensors only": raw,
        "+ rolling means": raw + fam("_mean_"),
        "+ rolling std": raw + fam("_mean_") + fam("_std_"),
        "+ slopes": raw + fam("_mean_") + fam("_std_") + fam("_slope_"),
        "+ baseline delta & lag (all, no age)": [f for f in features if f != "cycle_feat"],
        "all features (with age)": features,
        "all minus baseline delta": [f for f in features if "_delta_base" not in f],
    }
    rows = []
    for name, cols in groups.items():
        m = lgb.LGBMRegressor(**lgb_params).fit(tr[cols], tr["rul_capped"])
        pv = np.clip(m.predict(va[cols]), 0, None); pt = np.clip(m.predict(test[cols]), 0, None)
        rows.append({"features": name, "n": len(cols),
                     "val_rmse": regression_report(va["rul_capped"], pv)["rmse"],
                     "test_rmse": regression_report(test["rul"], pt)["rmse"],
                     "test_nasa": regression_report(test["rul"], pt)["nasa_score"]})
    return rows


def run(subset: str, cfg: dict, n_trials: int, do_ablation: bool = True) -> dict:
    seed = cfg["split"]["random_seed"]
    low = cfg["decision"]["failure_window_cycles"]
    train_all, test, features, pipe = load_processed(subset, cfg["paths"]["processed_dir"])
    tr, va = train_all[train_all.split == "train"], train_all[train_all.split == "val"]
    res = {"subset": subset, "regression": {}, "classification": {}}

    t0 = time.time()
    lgb_params, best_val = tune_lightgbm(tr, va, features, seed, n_trials)
    res["lightgbm_best_params"] = lgb_params
    res["lightgbm_tuning"] = {"trials": n_trials, "best_val_rmse": best_val, "seconds": round(time.time() - t0, 1)}

    preds = {"unit": test["unit"].to_numpy(), "rul_true": test["rul"].to_numpy()}
    val_preds = {}
    for name, model in candidate_models(seed, lgb_params).items():
        t0 = time.time()
        model.fit(tr[features], tr["rul_capped"])
        pv = np.clip(model.predict(va[features]), 0, None)
        pt = np.clip(model.predict(test[features]), 0, None)
        preds[name], val_preds[name] = pt, pv
        res["regression"][name] = {
            "val_capped": regression_report(va["rul_capped"], pv, low),
            "test_official": regression_report(test["rul"], pt, low),
            "test_capped": regression_report(test["rul_capped"], pt, low),
            "test_error_by_rul": error_by_rul_bin(test["rul"], pt),
            "val_stability": prediction_stability(va["unit"], va["cycle"], pv),
            "fit_seconds": round(time.time() - t0, 1),
        }

    # ensemble of the two strongest boosting models (simple average)
    pt = (preds["lightgbm"] + preds["xgboost"]) / 2
    pv = (val_preds["lightgbm"] + val_preds["xgboost"]) / 2
    preds["ensemble_lgb_xgb"] = pt
    res["regression"]["ensemble_lgb_xgb"] = {
        "val_capped": regression_report(va["rul_capped"], pv, low),
        "test_official": regression_report(test["rul"], pt, low),
        "test_capped": regression_report(test["rul_capped"], pt, low),
        "test_error_by_rul": error_by_rul_bin(test["rul"], pt),
        "val_stability": prediction_stability(va["unit"], va["cycle"], pv),
    }

    # failure-within-N classification; also scored on the hard borderline rows (true RUL 20-45)
    border = va[(va.rul >= 20) & (va.rul <= 45)]
    clfs = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=seed)),
        "lightgbm": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=16, min_child_samples=50,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                                       random_state=seed, verbose=-1),
    }
    for name, clf in clfs.items():
        clf.fit(tr[features], tr["fail_within"])
        pv = clf.predict_proba(va[features])[:, 1]
        res["classification"][name] = {
            "val": classification_report(va["fail_within"], pv),
            "val_borderline_pr_auc": float(average_precision_score(border["fail_within"], clf.predict_proba(border[features])[:, 1])),
            "val_calibration": calibration_table(va["fail_within"], pv),
            "test": classification_report(test["fail_within"], clf.predict_proba(test[features])[:, 1]),
        }

    if do_ablation:
        res["ablation"] = ablation(tr, va, test, features, pipe["sensors_"], lgb_params)

    # refit the deployable models on ALL training engines
    models_dir = cfg["paths"]["models_dir"]; models_dir.mkdir(parents=True, exist_ok=True)
    final_reg = lgb.LGBMRegressor(**lgb_params).fit(train_all[features], train_all["rul_capped"])
    final_clf = clfs["lightgbm"].fit(train_all[features], train_all["fail_within"])
    pt_final = np.clip(final_reg.predict(test[features]), 0, None)
    res["final_lightgbm_all_engines"] = {"test_official": regression_report(test["rul"], pt_final, low),
                                         "test_capped": regression_report(test["rul_capped"], pt_final, low)}
    joblib.dump({"model": final_reg, "features": features, "target": "rul_capped",
                 "rul_cap": cfg["target"]["rul_cap"]}, models_dir / f"lgbm_rul_{subset}.joblib")
    joblib.dump({"model": final_clf, "features": features, "target": "fail_within",
                 "window": low}, models_dir / f"lgbm_fail_{subset}.joblib")
    preds["lightgbm_final"] = pt_final

    out = cfg["paths"]["reports_dir"] / "metrics"; out.mkdir(parents=True, exist_ok=True)
    (out / f"models_{subset}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(preds).to_csv(out / f"model_test_predictions_{subset}.csv", index=False)
    pd.DataFrame({"unit": va["unit"].to_numpy(), "cycle": va["cycle"].to_numpy(), "rul": va["rul"].to_numpy(),
                  **val_preds}).to_csv(out / f"model_val_predictions_{subset}.csv", index=False)
    return res


def calibration_table(y, p, bins=5):
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.cut(df.p, np.linspace(0, 1, bins + 1), include_lowest=True)
    g = df.groupby("bin", observed=True)
    return pd.DataFrame({"n": g.size(), "mean_pred": g.p.mean(), "observed": g.y.mean()}).round(3)\
        .reset_index().astype({"bin": str}).to_dict("records")


def print_summary(res, baseline_path=None):
    rows = []
    if baseline_path and baseline_path.exists():
        b = json.loads(baseline_path.read_text())
        for n in ("constant", "linear_feats"):
            r = b["regression"][n]
            rows.append({"model": f"[baseline] {n}", "val RMSE": r["val_capped"]["rmse"], "test RMSE": r["test_official"]["rmse"],
                         "test MAE": r["test_official"]["mae"], "NASA": r["test_official"]["nasa_score"],
                         "RMSE RUL≤30": r["test_official"]["rmse_rul_le_30"], "bias RUL≤30": None})
    for n, r in res["regression"].items():
        low_bias = [x for x in r["test_error_by_rul"] if x["bin"] in ("(-0.001, 15.0]", "(15.0, 30.0]")]
        rows.append({"model": n, "val RMSE": r["val_capped"]["rmse"], "test RMSE": r["test_official"]["rmse"],
                     "test MAE": r["test_official"]["mae"], "NASA": r["test_official"]["nasa_score"],
                     "RMSE RUL≤30": r["test_official"]["rmse_rul_le_30"],
                     "bias RUL≤30": np.average([x["bias"] for x in low_bias], weights=[x["n"] for x in low_bias]) if low_bias else None})
    print(pd.DataFrame(rows).set_index("model").round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subsets", nargs="*")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    for s in a.subsets or cfg["datasets"]:
        res = run(s, cfg, a.trials, not a.no_ablation)
        print(f"\n=== {s} ===")
        print_summary(res, cfg["paths"]["reports_dir"] / "metrics" / f"baselines_{s}.json")
        print("final LightGBM refit on all engines:", {k: round(v, 2) for k, v in res["final_lightgbm_all_engines"]["test_official"].items() if isinstance(v, float)})
        if "ablation" in res:
            print(pd.DataFrame(res["ablation"]).round(2).to_string(index=False))
        print(pd.DataFrame({k: {"val PR-AUC": v["val"]["pr_auc"], "borderline PR-AUC": v["val_borderline_pr_auc"],
                                "test PR-AUC": v["test"]["pr_auc"], "test recall": v["test"]["recall"],
                                "val Brier": v["val"]["brier"]} for k, v in res["classification"].items()}).T.round(3))


if __name__ == "__main__":
    main()
