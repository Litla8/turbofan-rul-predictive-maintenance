# 02 · Feature Engineering

Code: `src/features.py` (the `FeaturePipeline` class) and `src/build_features.py` (the command-line builder).
Tests: `tests/test_features.py`.

## Leakage rules (enforced by tests)
| Rule | How | Test |
|---|---|---|
| Learned statistics come from training engines only | `fit()` sees only the train-split engines. Validation and test engines are only `transform()`ed | `test_statistics_come_from_fit_data_only` |
| No look-ahead in time | Only trailing windows and expanding baselines. A feature at cycle *t* uses cycles 1..*t* of that engine | `test_no_future_leakage` (truncate after cycle 25 → identical features) |
| Engines never mix | Rolling features are computed per engine | `test_engines_do_not_mix` |
| Split by engine, not by row | `split_units()` holds out 20% of training **engines** for validation | `test_split_units_disjoint` |

## What `fit()` learns
1. **Operating conditions:** counts distinct regimes from the settings (FD001/FD003 → 1, FD002/FD004 → 6) and fits K-means centroids. New data maps to the nearest centroid.
2. **Sensors to drop:** any sensor with fewer than 10 distinct values or zero spread *within* an operating condition.
   FD001/FD002/FD004 drop `s1, s5, s6, s10, s16, s18, s19`. FD003 keeps `s6`, which varies there.
3. **Normalisation:** mean and SD of each sensor *per operating condition*. Every sensor becomes a z-score relative to its regime.

## Features per kept sensor (14 sensors in FD001)
| Feature | Meaning | Why (EDA) |
|---|---|---|
| `s*` | current normalised value | raw level |
| `s*_mean_{5,10,20}` | trailing rolling mean | cycle-to-cycle noise is large (EDA §8) |
| `s*_std_{5,10,20}` | trailing rolling SD | instability increases near failure |
| `s*_slope_{5,10,20}` | least-squares slope over the window | degradation is a trend (EDA §3) |
| `s*_delta_base` | 5-cycle mean minus the engine's own mean over its first 10 cycles | engines start at different baselines (EDA §3) |
| `s*_lag_diff` | change vs 5 cycles ago | short-term momentum |
| `cycle_feat` | engine age in cycles | known at prediction time |
| `cond_k`, `cond_k_share` | current regime and share of history in each regime (multi-condition only) | operating-condition summaries |

Totals: 169 features for FD001/FD003-like subsets (FD003: 181 with `s6`), and 181 for FD002/FD004.

## Labels
- `rul`: true remaining cycles (uncapped)
- `rul_capped`: `min(rul, 125)`, the training target (EDA §6)
- `fail_within`: 1 if `rul ≤ 30` (failure-risk classification target; ~15% of FD001 rows)
- `split`: `train` / `val` (engine-level)

## First evidence the features help (FD001 train, Spearman |ρ| with capped RUL)
| Feature | ρ |
|---|---|
| raw `s11` | 0.72 |
| `s11_mean_20` | 0.73 |
| **`s11_delta_base`** | **0.85** |
| `s4_delta_base` | 0.84 |
| `s12_delta_base` | 0.82 |

Comparing each engine with its own early-life baseline is the strongest single idea, which matches the EDA finding about manufacturing variation.
Note: `cycle_feat` also correlates strongly (0.78). That's legitimate, because age is known at prediction time,
but the models must not lean on it alone. Ablation in Step 5 will check this.

## Outputs (`python -m src.build_features`)
`data/processed/<subset>_train_features.parquet`, `_test_features.parquet`, `_test_last.parquet` (one row per test engine, used for official scoring), and `_feature_pipeline.json` (the fitted pipeline, reused by the app later).
These files are git-ignored. Re-create them with the command above (~1 minute for all four subsets).
