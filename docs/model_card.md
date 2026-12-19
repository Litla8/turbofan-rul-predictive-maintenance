# Model Card: Turbofan RUL Regressor (LightGBM, FD001)

| | |
|---|---|
| **Model** | LightGBM gradient-boosted trees, Optuna-tuned (30 trials), refit on all 100 FD001 training engines |
| **Artifact** | `models/lgbm_rul_FD001.joblib` (+ `feature_pipeline_FD001.json`, `logreg_fail_FD001.joblib`, `anomaly_FD001.joblib`) |
| **Output** | Remaining useful life in operating cycles, trained on RUL capped at 125 (piece-wise linear target) |
| **Companion models** | Logistic regression: P(failure within 30 cycles). Isolation Forest: anomaly score vs healthy early life |
| **Intended use** | **Advisory** ranking of engines for maintenance planning. A human planner makes the decision |
| **Not intended for** | Automatic grounding or airworthiness decisions. Real aircraft without validation on real operational data |

## Data
NASA C-MAPSS FD001 (simulated turbofan run-to-failure; 1 operating condition; HPC degradation). 100 training engines, 100 test engines.
Other subsets (FD002 to FD004) have their own models trained with the same pipeline.

## Inputs
14 informative sensors (7 constant ones dropped automatically), standardised per operating condition with training statistics.
169 features: trailing rolling mean, std and slope (5/10/20 cycles), change from the engine's own first 10 cycles, 5-cycle difference, and engine age. Past data only; leakage tests in `tests/test_features.py`.

## Performance (official test engines, last cycle, uncapped true RUL)
| Metric | Value | Baseline (linear) |
|---|---|---|
| RMSE | **12.2 cycles** | 18.1 |
| MAE | 8.8 | 14.5 |
| NASA PHM08 score | 200 | 487 |
| RMSE, true RUL ≤ 30 | **3.5** | 15.8 |
| RMSE, true RUL > 125 | ~22 (cap effect) | n/a |

Failure-within-30 classifier: validation PR-AUC 0.99; PR-AUC 0.94 on borderline cases (true RUL 20 to 45); Brier 0.012.
Anomaly detector: 0% false alarms when RUL > 150; detects all 20 validation engines, median 55 cycles before failure.

## Explainability
SHAP: the largest drivers are drift of s11 (HPC static pressure) and s4 (LPT temperature) from the engine's own baseline, followed by engine age.
These are associations, not proof of physical cause.

## Limitations and risks
- **Simulated data.** Real engines have maintenance history, sensor faults and censoring that C-MAPSS doesn't capture.
- **RUL cap.** Predictions saturate near 125 cycles, so the model can't tell "125 left" from "200 left". That's acceptable for maintenance planning, but must be understood.
- **Engine age dependence.** Age is the third strongest input. A fleet with a different life distribution needs re-validation (the no-age variant reaches test RMSE 16.2).
- **Small sample.** 100 training engines; the policy simulation used 100 out-of-fold engines.
- **Costs** in the policy analysis are scenario assumptions, not operational figures.

## Monitoring
See `docs/06_monitoring_plan.md`. Input validation on every request, early-life PSI drift, delayed-outcome RMSE, and explicit retraining triggers.

## Version
`lgbm_rul_FD001`, trained 2026-12-19, random seed 42, config `configs/config.yaml`.
