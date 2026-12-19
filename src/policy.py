"""Turn RUL predictions into stable risk tiers and maintenance recommendations.

Used by the evaluation scripts and (later) the dashboard / API.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TIER_NAMES = ["Critical", "High", "Medium", "Low"]


@dataclass
class TierConfig:
    critical: float = 15
    high: float = 30
    medium: float = 60
    hysteresis: float = 5        # cycles above a boundary needed before de-escalating
    smooth_window: int = 5       # rolling median over the last N predictions

    @property
    def bounds(self):
        return [self.critical, self.high, self.medium]


def smooth_predictions(df: pd.DataFrame, col: str = "pred", window: int = 5) -> pd.Series:
    """Trailing rolling median per engine (past predictions only)."""
    df = df.sort_values(["unit", "cycle"])
    return df.groupby("unit")[col].transform(lambda s: s.rolling(window, min_periods=1).median())


def raw_tier(rul: float, cfg: TierConfig) -> int:
    """0 = Critical, 1 = High, 2 = Medium, 3 = Low."""
    return int(np.searchsorted(cfg.bounds, rul, side="left"))


def tiers_with_hysteresis(preds: np.ndarray, cfg: TierConfig) -> np.ndarray:
    """Escalate immediately; de-escalate only when the prediction clears the boundary by `hysteresis`.
    Avoids an engine flickering between tiers when its prediction hovers near a threshold."""
    out = np.empty(len(preds), dtype=int)
    current = None
    for i, p in enumerate(preds):
        t = raw_tier(p, cfg)
        if current is None or t < current:
            current = t
        elif t > current:
            # boundary between current tier and the next safer tier
            boundary = cfg.bounds[current]
            if p > boundary + cfg.hysteresis:
                current = raw_tier(p - cfg.hysteresis, cfg)
        out[i] = current
    return out


def assign_tiers(df: pd.DataFrame, cfg: TierConfig, pred_col: str = "pred") -> pd.DataFrame:
    """Adds `pred_smooth`, `tier` (int) and `tier_name` per engine and cycle."""
    out = df.sort_values(["unit", "cycle"]).copy()
    out["pred_smooth"] = smooth_predictions(out, pred_col, cfg.smooth_window)
    out["tier"] = out.groupby("unit")["pred_smooth"].transform(
        lambda s: pd.Series(tiers_with_hysteresis(s.to_numpy(), cfg), index=s.index))
    out["tier_name"] = out["tier"].map(dict(enumerate(TIER_NAMES)))
    return out


def count_tier_changes(df: pd.DataFrame, tier_col: str = "tier") -> pd.Series:
    d = df.sort_values(["unit", "cycle"])
    return d.groupby("unit")[tier_col].apply(lambda s: int((s.diff().fillna(0) != 0).sum()))


def recommendation(pred_smooth: float, tier: int, lead_time: float) -> str:
    """Plain-language action for the maintenance queue."""
    window = max(0.0, pred_smooth - lead_time)
    if tier == 0:
        return "Inspect now: predicted RUL is within the maintenance lead time"
    if tier == 1:
        n = int(round(window))
        return f"Schedule inspection within {n} cycle{'s' if n != 1 else ''}"
    if tier == 2:
        return "Plan inspection at next maintenance window; monitor trend"
    return "No action; routine monitoring"


# ---------- maintenance cost simulation ----------
@dataclass
class CostConfig:
    lead_time: float = 15            # cycles needed to carry out maintenance after the trigger
    missed_failure: float = 10.0     # cost if the engine fails before maintenance can happen
    planned_maintenance: float = 1.0 # cost of a planned intervention
    wasted_life_per_cycle: float = 0.01  # value of unused life (100 cycles wasted = one intervention)


def simulate_threshold_policy(df: pd.DataFrame, threshold: float, cost: CostConfig,
                              pred_col: str = "pred_smooth") -> dict:
    """Trigger maintenance at the first cycle where the (smoothed) predicted RUL <= threshold.
    df must hold run-to-failure engines with the true `rul` at every cycle."""
    rows = []
    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit"):
        hit = g[g[pred_col] <= threshold]
        r = float(hit["rul"].iloc[0]) if len(hit) else 0.0     # never triggered -> runs to failure
        late = r < cost.lead_time
        c = cost.missed_failure if late else cost.planned_maintenance + cost.wasted_life_per_cycle * (r - cost.lead_time)
        rows.append({"unit": unit, "rul_at_trigger": r, "missed": late, "cost": c,
                     "wasted_cycles": 0.0 if late else r - cost.lead_time})
    t = pd.DataFrame(rows)
    return {"threshold": threshold, "engines": len(t), "missed_failures": int(t.missed.sum()),
            "missed_rate": float(t.missed.mean()), "mean_wasted_cycles": float(t.wasted_cycles.mean()),
            "cost_per_engine": float(t.cost.mean())}


def simulate_fixed_age_policy(life: pd.Series, age: float, cost: CostConfig) -> dict:
    """Baseline: maintain every engine at a fixed age, ignoring sensors."""
    r = life - age                                   # remaining life when the fixed age is reached
    late = r < cost.lead_time
    c = np.where(late, cost.missed_failure, cost.planned_maintenance + cost.wasted_life_per_cycle * (r - cost.lead_time))
    return {"age": age, "missed_rate": float(late.mean()),
            "mean_wasted_cycles": float(np.where(late, 0, r - cost.lead_time).mean()),
            "cost_per_engine": float(c.mean())}
