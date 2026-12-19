# Turbofan Engine Remaining Useful Life (RUL) Prediction

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://turbofan-rul-predictive-maintenance.streamlit.app/)

An end-to-end predictive-maintenance system built on NASA's C-MAPSS turbofan degradation data.
It estimates how many operating cycles each engine has left, flags abnormal sensor behaviour,
and turns those estimates into a **stable, ranked maintenance queue**. A Streamlit dashboard and a FastAPI endpoint serve it.

| | FD001 held-out test engines |
|---|---|
| **RUL error (RMSE)** | **12.2 cycles** (linear baseline 18.1, constant 43.0) |
| **Error near failure (true RUL ≤ 30)** | **3.5 cycles** (baseline 15.8) |
| **NASA PHM08 score** | **200** (baseline 487) |
| **Maintenance policy (simulated)** | 0 missed failures in 100 engines, **~38% lower cost** than the best fixed-age schedule* |

*Simulated data and scenario cost assumptions. This shows what the method can do, not realised savings.

**Live demo:** [turbofan-rul-predictive-maintenance.streamlit.app](https://turbofan-rul-predictive-maintenance.streamlit.app/) · deployment guide: [docs/07_deploy_streamlit_cloud.md](docs/07_deploy_streamlit_cloud.md)

## Dashboard
**Fleet overview**: engines by risk tier, predicted RUL per engine, recent alerts
![Fleet overview](docs/images/dashboard_fleet_overview.png)

**Engine detail**: RUL trend with error band, SHAP drivers of the prediction, sensor trends
![Engine detail](docs/images/dashboard_engine_detail.png)

**Maintenance queue**: ranked engines with inspection window, main driver, editable status, CSV export
![Maintenance queue](docs/images/dashboard_maintenance_queue.png)

**Model health**: data-quality checks, early-life drift (PSI), prediction distribution, delayed-outcome error
![Model health](docs/images/dashboard_model_health.png)

## Model comparison
![Model comparison](reports/figures/10_model_comparison_FD001.png)

## Architecture
```mermaid
flowchart LR
    A[NASA C-MAPSS raw files] --> B[ingestion + validation<br/>src/ingestion.py, validation.py]
    B --> C[FeaturePipeline<br/>per-condition normalisation,<br/>trailing windows, baseline deltas]
    C --> D[Models<br/>LightGBM RUL · logistic fail≤30 ·<br/>Isolation Forest anomaly]
    D --> E[Decision layer<br/>smoothing + hysteresis tiers,<br/>threshold policy, SHAP drivers]
    E --> F[FastAPI /predict]
    E --> G[Streamlit dashboard]
    F --> H[(monitoring logs)]
    G --> H
    H --> I[validation · early-life PSI drift ·<br/>delayed-outcome RMSE → retraining triggers]
```

## What's inside
| Step | Highlights | Docs |
|---|---|---|
| 1. Problem & data | Advisory decision, asymmetric error costs, automated data validation (all 4 subsets pass) | [problem brief](docs/01_problem_brief.md), [data dictionary](data/README.md) |
| 2. EDA | Degradation visible ~125 to 150 cycles before failure → RUL cap 125; 8 uninformative columns; 6 operating regimes in FD002/FD004 | [notebook](notebooks/01_eda.ipynb) |
| 3. Features | 169 leakage-safe features; tests prove no look-ahead and no cross-engine mixing | [features](docs/02_feature_engineering.md) |
| 4. Baselines | Constant, linear (raw), linear (features), logistic | [baselines](docs/03_baselines.md) |
| 5. Models | Random Forest, HistGB, **LightGBM (Optuna)**, XGBoost, **LSTM**; ablation; error by RUL range; prediction stability | [models](docs/04_models.md) |
| 6. Explain & decide | SHAP, anomaly detector (55-cycle median early warning, 0% false alarms when healthy), tier flips 5.7 → 3.0, cost policy | [policy](docs/05_explainability_and_policy.md) |
| 7. Deploy & monitor | FastAPI, Streamlit (fleet / engine / queue / model health), Docker, drift + validation + logs | [monitoring](docs/06_monitoring_plan.md), [model card](docs/model_card.md) |

Also: [technical report](docs/technical_report.md) · [business summary](docs/business_summary.md)

## Results across all subsets (test RMSE: official / vs capped RUL)
| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Linear (features) | 18.1 / 16.9 | 27.2 / 15.2 | 17.1 / 15.4 | 28.2 / 16.6 |
| LSTM (50-cycle window) | 14.6 / 13.1 | 24.9 / 13.0 | 15.4 / 13.9 | 25.9 / 13.7 |
| **LightGBM (deployed)** | **12.2 / 11.0** | **23.5 / 11.2** | 12.9 / 11.1 | **24.5 / 12.2** |

FD002/FD004 test sets include engines with true RUL far above 125, which a capped model can't reach by design. Against the capped target, all subsets are comparable.

## Quick start (Windows PowerShell)
```powershell
cd C:\Projects\turbofan-rul-predictive-maintenance
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# PyTorch CPU build (for the LSTM only):
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Put the NASA files in data\raw\CMaps (see data/README.md), then reproduce everything:
.\run_pipeline.ps1 FD001

# Dashboard and API
streamlit run app/dashboard.py              # http://localhost:8501
uvicorn app.api:app --reload --port 8000    # http://localhost:8000/docs
```
If PowerShell blocks scripts: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Docker
```powershell
docker compose up --build     # dashboard :8501, API :8000 (mounts data/raw read-only)
```

### Streamlit Community Cloud
Main file `app/dashboard.py`. The app falls back to the committed `demo/` bundle (FD001 models plus test fleet) and installs the slim, pinned `app/requirements.txt`.
Step-by-step guide: [docs/07_deploy_streamlit_cloud.md](docs/07_deploy_streamlit_cloud.md).

### API example
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "readings": [{"unit": 1, "cycle": 1, "setting_1": -0.0007, "setting_2": -0.0004, "setting_3": 100.0,
                "sensors": [518.67, 641.82, 1589.70, 1400.60, 14.62, 21.61, 554.36, 2388.06, 9046.19, 1.30,
                            47.47, 521.66, 2388.02, 8138.62, 8.4195, 0.03, 392, 2388, 100.00, 39.06, 23.4190]}]}'
```
Returns predicted RUL (raw and smoothed), failure-within-30 probability, anomaly score/alarm, risk tier, recommendation and the top 5 SHAP drivers per engine. Invalid input gets HTTP 422 with reasons.

## Repository structure
```
├── app/
│   ├── api.py                 # FastAPI service
│   └── dashboard.py           # Streamlit dashboard
├── configs/config.yaml        # paths, decision parameters, tiers, costs, features, seeds
├── data/README.md             # source, terms, data dictionary (raw data not committed)
├── demo/                      # small committed bundle (FD001 models + test fleet) for the hosted dashboard
├── docs/                      # problem brief, step write-ups, monitoring plan, model card, reports
├── models/                    # trained artifacts (git-ignored; rebuilt by run_pipeline.ps1)
├── notebooks/01_eda.ipynb
├── reports/
│   ├── figures/               # all charts
│   ├── metrics/               # JSON/CSV metrics and predictions per step
│   └── monitoring/            # sample monitoring report and logs
├── src/
│   ├── ingestion.py · validation.py
│   ├── features.py · build_features.py · data.py
│   ├── evaluate.py · train_baselines.py · train_models.py · sequence_model.py
│   ├── policy.py · maintenance_analysis.py
│   ├── scoring.py · monitoring.py · export_artifacts.py · monitoring_demo.py · make_demo_bundle.py
│   └── config.py
├── tests/                     # 54 pytest tests (data, features/leakage, metrics, models, policy, monitoring, API, dashboard)
├── Dockerfile · docker-compose.yml · requirements.txt · requirements-app.txt · run_pipeline.ps1
├── app/requirements.txt · packages.txt   # Streamlit Cloud dependencies (pinned) and system libs
```

## Engineering standards
Fixed seeds (42) · engine-level splits (never random rows) · preprocessing fitted on training engines only · leakage tests ·
config-driven thresholds · raw data and model binaries kept out of Git · reproducible pipeline script · input validation at serving time.

## Limitations
Simulated data; scenario cost assumptions; RUL cap at 125 saturates long-life predictions; the model partly relies on engine age
(the no-age variant reaches test RMSE 16.2); 100 to 260 training engines per subset. See the [model card](docs/model_card.md).

## Resume bullet
> Built an end-to-end predictive-maintenance system on NASA C-MAPSS turbofan sensor data: engineered 169 leakage-safe degradation features and benchmarked linear, tree-based (LightGBM/XGBoost, Optuna-tuned) and LSTM models, cutting held-out RUL error from 18.1 to 12.2 cycles (3.5 cycles near failure). Converted predictions into a stable risk-tier maintenance policy (0 missed failures, ~38% lower simulated cost than fixed-interval maintenance) and deployed it as a FastAPI service and a Streamlit dashboard with SHAP explanations, anomaly detection, drift monitoring, Docker and 54 pytest tests.

## Data & citation
A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008. NASA Ames Prognostics Center of Excellence. See [data/README.md](data/README.md).
