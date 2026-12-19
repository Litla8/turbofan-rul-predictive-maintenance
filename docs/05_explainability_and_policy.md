# 05 · Explainability, Anomaly Detection and Maintenance Policy

Code: `src/maintenance_analysis.py` (analysis) and `src/policy.py` (reusable tier and policy logic, used by the dashboard later).
Run: `python -m src.maintenance_analysis FD001` (~1 minute). Results: `reports/metrics/maintenance_FD001.json`.

To simulate policies we need predictions for every cycle of engines that ran to failure. These come from
**5-fold engine-grouped cross-validation** on all 100 training engines (out-of-fold RMSE 9.4 vs capped RUL),
so no engine is scored by a model that saw it.

## 1. What drives the predictions (SHAP)
SHAP TreeExplainer on the deployed LightGBM (`figures/13`, `14`, `15`).

| By sensor (mean abs SHAP, cycles) | | By feature type | |
|---|---|---|---|
| s11 HPC static pressure | 14.0 | change from engine's baseline | 38.0 |
| s4 LPT outlet temperature | 9.3 | rolling mean | 13.0 |
| s15 bypass ratio | 4.7 | engine age | 4.4 |
| engine age | 4.4 | slope | 3.2 |
| s9 core speed | 4.0 | rolling std | 2.4 |

- The model relies mainly on **how far each sensor has drifted from that engine's own early-life level**, led by HPC pressure (s11) and LPT temperature (s4).
  That fits the documented fault mode (HPC degradation), but SHAP shows **association, not physical cause**.
- **Per-engine explanations** (figure 15): for test engine 34 (true RUL 7, predicted 5), s11 drift alone lowers the prediction by about 25 cycles.
  For the healthy engine 9 (true 111, predicted 122), small drifts push the prediction up. These per-engine breakdowns will appear in the dashboard.

## 2. Anomaly detection (healthy-behaviour model)
Isolation Forest fitted only on the **first 30 cycles** of each training engine (assumed healthy), using 10-cycle rolling means of the 14 sensors.
Alarm threshold: 99th percentile of healthy scores. An alarm fires after **3 abnormal cycles in a row**.

| Metric (20 validation engines) | Value |
|---|---|
| False-alarm rate while far from failure (RUL > 150) | **0%** |
| Alarm rate in the last 30 cycles | 99% |
| Engines detected before failure | 20 / 20 |
| Detection lead time (cycles before failure): median / min / max | **55** / 24 / 149 |

The anomaly detector needs **no failure labels**, so it's a useful independent check that keeps working when RUL labels are unavailable (for example, a new engine type).

## 3. Stable risk tiers
Tiers on predicted RUL: **Critical ≤ 15 · High ≤ 30 · Medium ≤ 60 · Low > 60** (configurable).
Raw predictions jitter, so tiers use a **5-cycle rolling median** plus **5-cycle hysteresis**: escalate immediately, but de-escalate only once the prediction clears the boundary by 5 cycles.

| | Tier changes per engine over its life |
|---|---|
| Raw predictions | 5.7 |
| **Smoothed + hysteresis** | **3.0** (the minimum possible is 3: Low → Medium → High → Critical) |

**Do tiers match reality?** Share of engine-cycles in each tier, by true remaining life:

| Assigned tier | true ≤ 15 | 16 to 30 | 31 to 60 | > 60 |
|---|---|---|---|---|
| Critical | **97.8%** | 2.2% | 0% | 0% |
| High | 21.2% | **74.4%** | 4.4% | 0% |
| Medium | 0% | 13.5% | **81.1%** | 5.3% |
| Low | 0% | 0% | 4.1% | **95.9%** |

No engine labelled Low or Medium was within 15 cycles of failure.

## 4. Maintenance policy and cost
**Policy:** schedule maintenance when the smoothed predicted RUL falls to a threshold *T*.
**Cost model** (scenario assumptions in `configs/config.yaml`, not real figures): the engine fails before maintenance (true RUL < 15-cycle lead time) = **10**;
a planned intervention = **1**; plus **0.01 per cycle of unused life** after the lead time.

| Threshold T | Missed failures | Mean wasted cycles | Cost per engine |
|---|---|---|---|
| 16 | 72% | 0.4 | 7.48 |
| 20 | 27% | 2.1 | 3.45 |
| 22 | 9% | 3.9 | 1.85 |
| **26 (cost-optimal)** | **0%** | 8.1 | **1.08** |
| **30 (recommended)** | **0%** | 11.8 | **1.12** |
| 40 | 0% | 21.4 | 1.21 |
| 60 | 0% | 40.6 | 1.41 |
| *Best fixed-age schedule (every engine at age 112)* | 0% | 79.3 | 1.79 |

- **The predictive policy costs about 38% less than the best fixed-age schedule** (1.12 vs 1.79 per engine) and wastes about 12 cycles of life per engine instead of about 79.
- Missed failures rise steeply below T ≈ 24, because the lead time is 15 and predictions carry a few cycles of error.
  We recommend **T = 30** (trigger = the engine enters the High tier). It costs only 0.04 more than the optimum and keeps an 11-cycle safety margin, since 100 simulated engines is a small sample.
- **Sensitivity:** with the missed-failure cost at 5, 10, 20 or 50, the best threshold stays at 26 with zero misses. The decision doesn't depend on the exact cost ratio.

## Limitations
- C-MAPSS is simulated. The costs are scenario assumptions and the savings are **not** operational evidence.
- The policy was simulated on FD001 training engines (out-of-fold). The tuned hyper-parameters and normalisation stats came from the earlier train split, a mild optimism.
- Engine age is the third most important input. A fleet with a different life distribution needs re-validation (see the model card in Step 7).
