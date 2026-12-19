# Reproduce the whole project end to end (Windows PowerShell, from the project root, venv activated)
# Usage:  .\run_pipeline.ps1            (FD001)
#         .\run_pipeline.ps1 FD002
param([string]$Subset = "FD001")
$ErrorActionPreference = "Stop"
python -m src.validation $Subset
python -m src.build_features $Subset
python -m src.train_baselines $Subset
python -m src.train_models $Subset --trials 30
python -m src.sequence_model $Subset
python -m src.maintenance_analysis $Subset
python -m src.export_artifacts $Subset
python -m src.monitoring_demo $Subset
python -m pytest -q
Write-Host "Done. Start the dashboard with: streamlit run app/dashboard.py"
