"""Step 6: explanations, anomaly detection, risk tiers and maintenance cost policy (FD001 by default).

    python -m src.maintenance_analysis FD001

1. Out-of-fold predictions: 5-fold engine-grouped CV with the tuned LightGBM gives an honest
   prediction for every cycle of all 100 run-to-failure training engines (needed to simulate policies).
2. SHAP (TreeExplainer) on the deployed model: global importance, by sensor, and per-engine explanations.
3. Anomaly detector: Isolation Forest fitted on healthy early-life data (first 30 cycles of each engine).
4. Risk tiers: smoothing + hysteresis, compared with raw tiers.
5. Maintenance policy: threshold sweep, cost-ratio sensitivity, comparison with a fixed-age schedule.
"""
from __future__ import annotations

import json
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold

from src.config import load_config
from src.data import load_processed
from src.policy import (CostConfig, TierConfig, assign_tiers, count_tier_changes, raw_tier,
                        simulate_fixed_age_policy, simulate_threshold_policy)


def oof_predictions(train_all, features, params, n_splits=5):
    oof = np.zeros(len(train_all))
    for tr_idx, te_idx in GroupKFold(n_splits).split(train_all, groups=train_all["unit"]):
        m = lgb.LGBMRegressor(**params).fit(train_all.iloc[tr_idx][features], train_all.iloc[tr_idx]["rul_capped"])
        oof[te_idx] = np.clip(m.predict(train_all.iloc[te_idx][features]), 0, None)
    return oof


def sensor_of(feature: str) -> str:
    if feature.startswith("cond_"):
        return "operating condition"
    if feature == "cycle_feat":
        return "engine age"
    return feature.split("_")[0]


def family_of(feature: str) -> str:
    for key, name in (("_mean_", "rolling mean"), ("_std_", "rolling std"), ("_slope_", "slope"),
                      ("_delta_base", "change from baseline"), ("_lag_diff", "lag difference")):
        if key in feature:
            return name
    if feature == "cycle_feat":
        return "engine age"
    return "current value"


def run(subset: str, cfg: dict) -> dict:
    R = cfg["paths"]["reports_dir"]; metrics = R / "metrics"; metrics.mkdir(parents=True, exist_ok=True)
    train_all, test, features, pipe = load_processed(subset, cfg["paths"]["processed_dir"])
    params = json.loads((metrics / f"models_{subset}.json").read_text())["lightgbm_best_params"]
    bundle = joblib.load(cfg["paths"]["models_dir"] / f"lgbm_rul_{subset}.joblib")
    model = bundle["model"]
    d = cfg["decision"]
    res = {"subset": subset}

    # 1. out-of-fold predictions for all training engines
    df = train_all[["unit", "cycle", "rul", "rul_capped"]].copy()
    df["pred"] = oof_predictions(train_all, features, params)
    res["oof_rmse_capped"] = float(np.sqrt(np.mean((df.pred - df.rul_capped) ** 2)))

    # 2. SHAP on the deployed model (test engines' last cycle + a sample of training rows)
    explainer = shap.TreeExplainer(model)
    sample = train_all.sample(3000, random_state=cfg["split"]["random_seed"])
    sv = explainer.shap_values(sample[features])
    imp = pd.Series(np.abs(sv).mean(axis=0), index=features).sort_values(ascending=False)
    by_sensor = imp.groupby(imp.index.map(sensor_of)).sum().sort_values(ascending=False)
    by_family = imp.groupby(imp.index.map(family_of)).sum().sort_values(ascending=False)
    sv_test = explainer.shap_values(test[features])
    res["shap"] = {"top_features": imp.head(15).round(3).to_dict(), "by_sensor": by_sensor.round(3).to_dict(),
                   "by_family": by_family.round(3).to_dict(), "expected_value": float(explainer.expected_value)}
    np.save(metrics / f"shap_test_{subset}.npy", sv_test)
    pd.DataFrame(sv, columns=features).to_parquet(metrics / f"shap_sample_{subset}.parquet")
    sample[features].to_parquet(metrics / f"shap_sample_X_{subset}.parquet")

    # 3. anomaly detector on healthy early life
    sensors = pipe["sensors_"]
    a_cols = [f"{s}_mean_10" for s in sensors]
    healthy = train_all[(train_all.split == "train") & (train_all.cycle <= 30)]
    iso = IsolationForest(n_estimators=300, random_state=cfg["split"]["random_seed"]).fit(healthy[a_cols])
    thr = float(np.quantile(-iso.score_samples(healthy[a_cols]), 0.99))
    va = train_all[train_all.split == "val"].copy()
    va["anomaly_score"] = -iso.score_samples(va[a_cols])
    va["alarm"] = va["anomaly_score"] > thr
    va["alarm3"] = va.groupby("unit")["alarm"].transform(lambda s: s.rolling(3).sum() >= 3)   # 3 in a row
    lead = va[va.alarm3].groupby("unit")["rul"].max().reindex(va.unit.unique())
    res["anomaly"] = {
        "features": a_cols, "threshold": thr,
        "false_alarm_rate_rul_gt_150": float(va.loc[va.rul > 150, "alarm3"].mean()),
        "alarm_rate_rul_le_30": float(va.loc[va.rul <= 30, "alarm3"].mean()),
        "engines_detected": int(lead.notna().sum()), "engines": int(len(lead)),
        "detection_lead_cycles_median": float(lead.median()),
        "detection_lead_cycles_min": float(lead.min()), "detection_lead_cycles_max": float(lead.max()),
    }
    joblib.dump({"model": iso, "features": a_cols, "threshold": thr}, cfg["paths"]["models_dir"] / f"anomaly_{subset}.joblib")
    va[["unit", "cycle", "rul", "anomaly_score", "alarm3"]].to_csv(metrics / f"anomaly_val_{subset}.csv", index=False)

    # 4. risk tiers: raw vs smoothed + hysteresis
    tcfg = TierConfig(critical=d["risk_tiers"]["critical"], high=d["risk_tiers"]["high"], medium=d["risk_tiers"]["medium"],
                      hysteresis=d.get("tier_hysteresis", 5), smooth_window=d.get("smooth_window", 5))
    df["tier_raw"] = [raw_tier(p, tcfg) for p in df["pred"]]
    tiered = assign_tiers(df, tcfg)
    raw_changes = count_tier_changes(tiered, "tier_raw"); new_changes = count_tier_changes(tiered, "tier")
    true_tier = pd.cut(tiered.rul, [-1, 15, 30, 60, 1e9], labels=["≤15", "16-30", "31-60", ">60"])
    conf = pd.crosstab(tiered.tier_name, true_tier, normalize="index").reindex(["Critical", "High", "Medium", "Low"]).round(3)
    res["tiers"] = {"config": tcfg.__dict__, "changes_per_engine_raw": float(raw_changes.mean()),
                    "changes_per_engine_smoothed": float(new_changes.mean()),
                    "min_changes_possible": 3.0,
                    "tier_vs_true_rul_row_share": conf.to_dict(orient="index")}
    tiered.to_csv(metrics / f"oof_tiers_{subset}.csv", index=False)

    # 5. maintenance policy
    cost = CostConfig(lead_time=d["maintenance_lead_time_cycles"], missed_failure=d["cost"]["missed_failure"],
                      planned_maintenance=d["cost"]["unnecessary_inspection"],
                      wasted_life_per_cycle=d["cost"].get("wasted_life_per_cycle", 0.01))
    sweep = pd.DataFrame([simulate_threshold_policy(tiered, T, cost) for T in range(10, 81, 2)])
    best = sweep.loc[sweep.cost_per_engine.idxmin()]
    life = train_all.groupby("unit")["cycle"].max()
    fixed = pd.DataFrame([simulate_fixed_age_policy(life, a, cost) for a in range(80, 361, 2)])
    best_fixed = fixed.loc[fixed.cost_per_engine.idxmin()]
    sens = []
    for ratio in (5, 10, 20, 50):
        c2 = CostConfig(cost.lead_time, ratio, cost.planned_maintenance, cost.wasted_life_per_cycle)
        s2 = pd.DataFrame([simulate_threshold_policy(tiered, T, c2) for T in range(10, 81, 2)])
        b2 = s2.loc[s2.cost_per_engine.idxmin()]
        f2 = pd.DataFrame([simulate_fixed_age_policy(life, a, c2) for a in range(80, 361, 2)])
        bf2 = f2.loc[f2.cost_per_engine.idxmin()]
        sens.append({"missed_failure_cost": ratio, "best_threshold": float(b2.threshold),
                     "missed_rate": float(b2.missed_rate), "mean_wasted_cycles": float(b2.mean_wasted_cycles),
                     "cost_per_engine": float(b2.cost_per_engine), "fixed_age_best_cost": float(bf2.cost_per_engine),
                     "fixed_age_best_age": float(bf2.age)})
    res["policy"] = {"cost_config": cost.__dict__, "best": best.to_dict(), "fixed_age_best": best_fixed.to_dict(),
                     "sensitivity": sens}
    sweep.to_csv(metrics / f"policy_sweep_{subset}.csv", index=False)
    fixed.to_csv(metrics / f"policy_fixed_age_{subset}.csv", index=False)

    (metrics / f"maintenance_{subset}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


def main(argv):
    cfg = load_config()
    for s in argv or cfg["datasets"]:
        r = run(s, cfg)
        print(json.dumps({k: v for k, v in r.items() if k != "shap"}, indent=1, default=float)[:4000])
        print("SHAP by sensor:", r["shap"]["by_sensor"]); print("SHAP by family:", r["shap"]["by_family"])
        print("top:", list(r["shap"]["top_features"].items())[:10])


if __name__ == "__main__":
    main(sys.argv[1:])
