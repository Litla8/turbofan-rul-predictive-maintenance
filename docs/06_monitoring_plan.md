# 06 · Monitoring Plan

Code: `src/monitoring.py` (checks), used by `app/api.py` and `app/dashboard.py`. Demo: `python -m src.monitoring_demo FD001`.
Logs: `reports/monitoring/*.jsonl` (one JSON line per scoring batch or check).

## What is monitored
| Layer | Check | Where | Threshold / action |
|---|---|---|---|
| **Schema** | 26 columns present, numeric | every request | Missing column or non-numeric value → **reject batch** (HTTP 422) |
| **Completeness** | missing values, duplicated (unit, cycle) | every request | Any → **reject batch** and fix the data feed |
| **Sequence** | cycles contiguous from 1 per engine | every request | Warning (scored, but flagged) |
| **Ranges** | each column within training range ± 25% of span | every request | Warning shown in the API response and dashboard |
| **Data drift** | PSI per sensor on each engine's **first 30 cycles** vs training engines' first 30 cycles | daily batch / dashboard | PSI > 0.25 on 1 sensor → inspect that sensor. On ≥ 3 sensors → retraining review |
| **Prediction drift** | distribution of predicted RUL vs training reference quantiles; tier counts | daily | Median shifts > 20 cycles with no fleet change → investigate |
| **Delayed outcomes** | when an engine is maintained or fails, compare the prediction made 15/30/60 cycles earlier with the true RUL | on each event | Rolling RMSE (RUL ≤ 30) above 1.5× the offline value (3.5 → 5.3 cycles) → retraining review |
| **Policy outcome** | missed failures, inspections per engine, wasted life | monthly | Any missed failure → root-cause review |
| **Service health** | `/health`, latency, error rate | continuous | Standard alerting |

### Why drift is measured on early-life readings
Wear legitimately moves sensors late in life. A fleet that's younger or older than the training fleet would show
"drift" on all wear-sensitive sensors if every row were compared. Early-life readings (the healthy period) are
comparable across fleets, so changes there point to real data problems: recalibrated sensors, a new operating regime, or a new engine variant.

## Evidence (`reports/monitoring/sample_monitoring_FD001.json`)
| Scenario | Validation | Max PSI | Drifted sensors | Action |
|---|---|---|---|---|
| NASA test fleet as delivered | pass | 0.04 | none | none |
| Simulated s11 calibration offset (+0.5 psia) | pass | 6.08 | **s11** (major) | investigate sensor |
| 2% of s4 readings missing | **rejected** | n/a | n/a | fix data feed |

The s11 offset also moves engines into higher risk tiers (Critical 7 → 10), which shows why drift checks must gate the maintenance queue.

## Retraining triggers
1. Major drift on ≥ 3 sensors for 7 consecutive days.
2. Delayed-outcome RMSE (RUL ≤ 30) > 5.3 cycles over the last 20 maintained engines.
3. A new engine variant, fault mode or operating regime (for example, moving from FD001-like to FD002-like operation).
4. Any missed failure under the recommended policy.

Retraining = rerun `run_pipeline.ps1` on the extended dataset, then compare with the current model on the same held-out engines. Promote only if test RMSE and low-RUL RMSE don't get worse, and record the new version in the model card.
