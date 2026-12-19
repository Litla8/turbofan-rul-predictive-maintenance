import numpy as np
import pandas as pd

from src.policy import (CostConfig, TierConfig, assign_tiers, count_tier_changes, raw_tier, recommendation,
                        simulate_fixed_age_policy, simulate_threshold_policy, tiers_with_hysteresis)

CFG = TierConfig(critical=15, high=30, medium=60, hysteresis=5, smooth_window=3)


def test_raw_tier_boundaries():
    assert [raw_tier(x, CFG) for x in (0, 15, 16, 30, 31, 60, 61, 200)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_hysteresis_blocks_flicker_and_escalates_immediately():
    preds = np.array([62, 59, 61, 63, 58, 64, 70, 29])
    t = tiers_with_hysteresis(preds, CFG)
    assert t[0] == 3 and t[1] == 2        # escalate to Medium at once
    assert list(t[2:6]) == [2, 2, 2, 2]   # 61-64 not > 60+5: stay Medium
    assert t[6] == 3                      # 70 clears the margin: back to Low
    assert t[7] == 1                      # straight to High


def test_smoothing_reduces_tier_changes():
    rng = np.random.default_rng(0)
    cyc = np.arange(1, 201)
    true = np.clip(200 - cyc, 0, 125).astype(float)
    df = pd.DataFrame({"unit": 1, "cycle": cyc, "pred": true + rng.normal(0, 6, len(cyc))})
    df["tier_raw"] = [raw_tier(p, CFG) for p in df.pred]
    out = assign_tiers(df, CFG)
    assert count_tier_changes(out, "tier").iloc[0] < count_tier_changes(out, "tier_raw").iloc[0]
    assert out.tier.is_monotonic_decreasing or count_tier_changes(out, "tier").iloc[0] <= 4


def _engines():
    rows = []
    for u, life in ((1, 100), (2, 150)):
        for c in range(1, life + 1):
            rows.append({"unit": u, "cycle": c, "rul": life - c, "pred_smooth": float(life - c)})
    return pd.DataFrame(rows)


def test_threshold_policy_perfect_predictions():
    cost = CostConfig(lead_time=15, missed_failure=10, planned_maintenance=1, wasted_life_per_cycle=0.01)
    r = simulate_threshold_policy(_engines(), 25, cost)
    assert r["missed_failures"] == 0
    assert r["mean_wasted_cycles"] == 10
    assert abs(r["cost_per_engine"] - 1.1) < 1e-9
    late = simulate_threshold_policy(_engines(), 10, cost)
    assert late["missed_rate"] == 1.0 and late["cost_per_engine"] == 10


def test_fixed_age_policy():
    cost = CostConfig(15, 10, 1, 0.01)
    r = simulate_fixed_age_policy(pd.Series([100, 150]), 90, cost)
    assert r["missed_rate"] == 0.5        # engine with life 100 has only 10 cycles left at age 90


def test_recommendation_text():
    assert recommendation(10, 0, 15).startswith("Inspect now")
    assert "within 10 cycles" in recommendation(25, 1, 15)
