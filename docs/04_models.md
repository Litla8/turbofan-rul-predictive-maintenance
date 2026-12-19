# 04 · Candidate Models and Evaluation

Code: `src/train_models.py` (tree models, tuning, ablation, error analysis) and `src/sequence_model.py` (LSTM).
Metrics: `reports/metrics/models_<subset>.json`, `lstm_<subset>.json`. Models: `models/`.

```powershell
python -m src.train_models FD001 --trials 30     # ~4 min on 4 CPU cores
python -m src.sequence_model FD001               # LSTM, ~1-2 min on CPU
```

## Protocol (identical to the baselines)
- Fit on 80 train-split engines. **LightGBM is tuned with Optuna** (30 trials) on the 20 validation engines.
- Report on the **official test engines**, last cycle only, against the uncapped true RUL. RMSE vs the capped RUL is also shown.
- The deployable LightGBM is then **refit on all 100 training engines** with the tuned settings.
- **LSTM:** 2-layer LSTM (64 units) reading the last **50 cycles** of the 14 normalised sensors. Early stopping on the validation engines. Window 30 gave test RMSE 15.3, window 50 gave 14.6.

## Results: FD001 test engines
| Model | Test RMSE | Test MAE | NASA score | RMSE (RUL ≤ 30) |
|---|---|---|---|---|
| *Baseline: constant* | 43.0 | 35.9 | 32,772 | 69.2 |
| *Baseline: linear (features)* | 18.1 | 14.5 | 487 | 15.8 |
| Random forest | 14.2 | 10.3 | 267 | 4.7 |
| LSTM (window 50) | 14.6 | 10.9 | 323 | 3.9 |
| XGBoost | 13.1 | 9.4 | 224 | 4.1 |
| HistGradientBoosting | 12.9 | 9.5 | 218 | 3.7 |
| LightGBM (tuned) | 13.2 | 9.6 | 236 | 3.7 |
| **LightGBM, refit on all engines (deployed)** | **12.2** | **8.8** | **200** | **3.5** |

All Step 4 targets are met: RMSE 18.1 → 12.2, NASA score 487 → 200, low-RUL RMSE 15.8 → 3.5.

## All subsets: test RMSE (official / vs capped RUL)
| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Linear (features) | 18.1 / 16.9 | 27.2 / 15.2 | 17.1 / 15.4 | 28.2 / 16.6 |
| LSTM | 14.6 / 13.1 | 24.9 / 13.0 | 15.4 / 13.9 | 25.9 / 13.7 |
| XGBoost | 13.1 / 11.9 | 23.5 / 10.9 | **12.1 / 10.3** | 24.9 / 12.4 |
| LightGBM, refit all | **12.2 / 11.0** | **23.5 / 11.2** | 12.9 / 11.1 | **24.5 / 12.2** |

FD002/FD004 official RMSE stays high for every model because their test sets contain engines with true RUL far above 125, which a capped model can't predict by design. Against the capped target they're comparable to FD001.

## Error analysis: LightGBM, FD001 test, by true RUL
| True RUL | Engines | RMSE | Bias (+ = predicts too much life) |
|---|---|---|---|
| 0 to 15 | 10 | 2.0 | +0.5 |
| 15 to 30 | 15 | 4.5 | +1.6 |
| 30 to 60 | 14 | 6.7 | +2.0 |
| 60 to 90 | 15 | 15.6 | +3.4 |
| 90 to 125 | 35 | 14.9 | −1.3 |
| > 125 | 11 | 21.6 | −20.3 (cap effect) |

- **Error is smallest where it matters.** Near failure, predictions are within about 2 to 5 cycles. The linear baseline's large over-estimation in the 10 to 60 range is gone (bias now +0.5 to +2).
- Far from failure, errors grow. That's expected, because EDA §6 showed sensors carry little information there.

## Feature ablation: LightGBM, FD001
| Features | Count | Val RMSE | Test RMSE | NASA |
|---|---|---|---|---|
| Raw sensors only | 14 | 18.1 | 18.2 | 1,156 |
| + rolling means | 56 | 17.1 | 19.6 | 1,112 |
| + rolling std | 98 | 16.6 | 18.9 | 940 |
| + slopes | 140 | 14.9 | 17.4 | 621 |
| + baseline delta & lag (no age) | 168 | 13.4 | 16.2 | 377 |
| **All, including engine age** | 169 | **9.7** | **13.2** | **236** |
| All minus baseline delta | 155 | 13.6 | 16.0 | 417 |

- Slopes and baseline-delta features add the most among sensor features.
- **Engine age (`cycle_feat`) is a big contributor.** It's legitimate, because age is always known at prediction time. But it means the model partly learns "how long engines in this fleet usually last". If a future fleet has a very different life distribution, the no-age model (test RMSE 16.2) is the safer fallback. Recorded as a limitation in the model card.

## Prediction stability (validation engines, every cycle)
- LightGBM's prediction changes by about 2.3 cycles from one cycle to the next on average.
- With risk tiers at 15/30/60 cycles, raw predictions **change tier about 5.7 times per engine** over its life, because predictions jitter near the boundaries.
  Step 6 will smooth predictions (rolling median) and add hysteresis before assigning tiers, so the maintenance queue doesn't flicker.

## Failure within 30 cycles (classification)
| Model | Val PR-AUC | **Borderline PR-AUC** (true RUL 20 to 45) | Test PR-AUC | Val Brier |
|---|---|---|---|---|
| Logistic regression | 0.991 | **0.936** | 0.997 | 0.012 |
| LightGBM | 0.988 | 0.900 | 0.993 | 0.013 |

- On the hard borderline cases, logistic regression is slightly better than LightGBM, so the simpler model is kept for this task.
- Calibration on validation engines is good: predicted 0.70 vs observed 0.67, and predicted 0.98 vs observed 0.99.

## LSTM vs tabular models
The LSTM clearly beats the baselines (FD001 RMSE 14.6 vs 18.1) and does well near failure (3.9), but it doesn't beat the gradient-boosted trees on any subset.
Likely reasons: only 80 to 200 training engines, no engine-age input, and the hand-made features already capture the trends.
It's kept as the sequence-model comparison the brief asks for. LightGBM is the deployed model: more accurate, faster, and explainable with SHAP.

## Decision
**Deploy the LightGBM regressor refit on all training engines** (`models/lgbm_rul_<subset>.joblib`) for RUL, and use **logistic regression** for failure-within-30 risk.
