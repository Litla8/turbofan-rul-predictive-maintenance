# 03 · Baselines

Code: `src/train_baselines.py`, metrics in `src/evaluate.py`. Run with `python -m src.train_baselines FD001 FD002 FD003 FD004`.
Full results: `reports/metrics/baselines_<subset>.json`. Test predictions: `reports/metrics/baseline_test_predictions_<subset>.csv`.

## Setup
- **Fit on** the 80% train-split engines (target: RUL capped at 125).
- **Validation:** every cycle of the 20% held-out engines (capped target).
- **Test (official):** the last cycle of each NASA test engine vs the official **uncapped** true RUL. We also report RMSE vs the capped RUL.
- **Metrics:** RMSE, MAE, the PHM08 asymmetric **NASA score** (late predictions penalised more; lower is better), and RMSE on engines with true RUL ≤ 30, the range where maintenance decisions happen.

## RUL regression: FD001 (primary)
| Model | Val RMSE | Test RMSE | Test MAE | NASA score | Test RMSE (RUL ≤ 30) |
|---|---|---|---|---|---|
| Constant (mean) | 41.6 | 43.0 | 35.9 | 32,772 | 69.2 |
| Linear, raw sensors | 21.1 | 21.9 | 17.6 | 1,304 | 24.5 |
| **Linear, all features** | **18.6** | **18.1** | **14.5** | **487** | **15.8** |

## All subsets: test RMSE (official, uncapped)
| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Constant | 43.0 | 54.1 | 45.1 | 54.9 |
| Linear, raw sensors | 21.9 | 32.4 | 21.4 | 36.4 |
| Linear, all features | 18.1 | 27.2 | 17.1 | 28.2 |
| *Linear, all features, vs capped RUL* | *16.9* | *15.2* | *15.4* | *16.6* |

## Failure within 30 cycles: classification
| Model | FD001 test PR-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|
| Majority class | 0.25 | 0 | 0 | 0 | 0.250 |
| Logistic regression | 0.997 | 1.00 | 0.96 | 0.98 | 0.015 |

## What we learned
1. **Feature engineering pays off even for a linear model.** Going from raw sensors to engineered features cuts FD001 test RMSE from 21.9 to 18.1 and the NASA score from 1,304 to 487.
2. **The linear model is biased in the risky zone.** For engines with true RUL between about 10 and 60 it mostly **over-estimates** remaining life (see figure 09). That's the expensive error. Degradation is curved (EDA §6), and a straight line can't follow the bend. Non-linear models in Step 5 should fix this.
3. **For FD002/FD004, the official RMSE is dominated by the cap.** Their test sets contain engines with true RUL well above 125. Against the capped target, the error (15 to 17) matches FD001. We'll keep reporting both numbers.
4. **The 30-cycle classifier looks almost perfect, but that's partly because the test is easy.** At the last test cycle most engines are far from the 30-cycle line. The honest test is near the boundary (true RUL 20 to 45). In Step 5 we'll evaluate on every cycle of the validation engines and check calibration.

## Targets for Step 5 (set now that a baseline exists)
On FD001 held-out test engines, beat the linear-features baseline on **test RMSE < 18.1**, **NASA score < 487**, and **RMSE for RUL ≤ 30 < 15.8**, with less late (over-estimating) bias in the low-RUL range.
