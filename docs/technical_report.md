# Technical Report: Turbofan Remaining Useful Life Prediction

| Section | Document |
|---|---|
| Problem definition, costs, success criteria | [01_problem_brief.md](01_problem_brief.md) |
| Data source, dictionary, validation | [../data/README.md](../data/README.md), `src/validation.py` |
| Exploratory analysis | [../notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb) |
| Feature engineering and leakage controls | [02_feature_engineering.md](02_feature_engineering.md) |
| Baselines | [03_baselines.md](03_baselines.md) |
| Candidate models, LSTM, ablation, error analysis | [04_models.md](04_models.md) |
| Explainability, anomaly detection, risk tiers, cost policy | [05_explainability_and_policy.md](05_explainability_and_policy.md) |
| Monitoring | [06_monitoring_plan.md](06_monitoring_plan.md) |
| Model card | [model_card.md](model_card.md) |
| Business summary | [business_summary.md](business_summary.md) |
| Deployment (Streamlit Cloud) | [07_deploy_streamlit_cloud.md](07_deploy_streamlit_cloud.md) |

## Summary of method
1. **Validation:** schema, missingness, duplicates, contiguous cycles, RUL alignment. All four subsets pass. NASA's readme has the FD004 engine counts swapped.
2. **EDA:** 7 constant sensors plus 1 near-constant; 12 sensors trend the same way in every engine; degradation becomes visible about 125 to 150 cycles before failure, which justifies the RUL cap of 125; FD002/FD004 need per-condition normalisation.
3. **Features:** `FeaturePipeline` fitted on training engines only. Trailing windows plus engine-baseline deltas. Tests prove no look-ahead and no cross-engine mixing.
4. **Validation design:** engine-level 80/20 split for model selection. The official test set is used only for reporting. 5-fold engine-grouped CV for policy simulation.
5. **Models:** linear baselines → RF, HistGB, LightGBM (Optuna), XGBoost, LSTM. LightGBM refit on all engines is deployed (FD001 test RMSE 12.2, NASA score 200).
6. **Explainability:** SHAP shows engine-baseline drift of s11/s4 dominates.
7. **Decision layer:** smoothed tiers with hysteresis; threshold policy at 30 cycles; ~38% cheaper than a fixed-age schedule under the stated costs.
8. **Deployment:** FastAPI `/predict` with validation; Streamlit dashboard (fleet, engine detail, queue, model health); Docker.
9. **Monitoring:** early-life PSI drift, range checks, delayed-outcome RMSE, retraining triggers.

## Results across subsets (test RMSE, official / vs capped)
| | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Linear baseline | 18.1 / 16.9 | 27.2 / 15.2 | 17.1 / 15.4 | 28.2 / 16.6 |
| LSTM | 14.6 / 13.1 | 24.9 / 13.0 | 15.4 / 13.9 | 25.9 / 13.7 |
| LightGBM (deployed) | 12.2 / 11.0 | 23.5 / 11.2 | 12.9 / 11.1 | 24.5 / 12.2 |

## Limitations
Simulated data; scenario costs; cap at 125; dependence on engine age; small number of engines. See the model card.
