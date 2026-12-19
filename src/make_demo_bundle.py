"""Create the small, committed demo bundle used by Streamlit Community Cloud.

The full project keeps raw data and model binaries out of Git. A hosted dashboard still needs
a fleet to show and a model to score it, so this script copies just enough into demo/:

    demo/models/   feature_pipeline, lgbm_rul, logreg_fail, anomaly, reference  (per subset, ~7 MB for FD001)
    demo/data/     test_<subset>.txt and RUL_<subset>.txt (NASA public data, cited in data/README.md)

It also writes app/requirements.txt, pinned to the library versions installed right now, because
pickled scikit-learn / LightGBM models must be loaded with the same versions that saved them.
Streamlit Cloud uses the requirements file next to the entrypoint (app/) before the root one.

    python -m src.make_demo_bundle FD001
"""
from __future__ import annotations

import shutil
import sys
from importlib.metadata import version

from src.config import PROJECT_ROOT, load_config

APP_PACKAGES = ["streamlit", "altair", "pandas", "numpy", "scikit-learn", "lightgbm", "shap", "joblib", "pyyaml"]
ARTIFACTS = ["feature_pipeline_{s}.json", "lgbm_rul_{s}.joblib", "logreg_fail_{s}.joblib", "anomaly_{s}.joblib", "reference_{s}.json"]


def main(subsets):
    cfg = load_config()
    demo = PROJECT_ROOT / "demo"
    (demo / "models").mkdir(parents=True, exist_ok=True); (demo / "data").mkdir(parents=True, exist_ok=True)
    for s in subsets:
        for a in ARTIFACTS:
            src = cfg["paths"]["models_dir"] / a.format(s=s)
            if not src.exists():
                sys.exit(f"{src} missing: run the pipeline (run_pipeline.ps1 {s}) first")
            shutil.copy(src, demo / "models" / src.name)
        for f in (f"test_{s}.txt", f"RUL_{s}.txt"):
            shutil.copy(cfg["paths"]["raw_dir"] / f, demo / "data" / f)
    pins = [f"{p}=={version(p)}" for p in APP_PACKAGES]
    (PROJECT_ROOT / "app" / "requirements.txt").write_text(
        "# Streamlit Community Cloud dependencies (pinned by src/make_demo_bundle.py to match the bundled models)\n"
        + "\n".join(pins) + "\n", encoding="utf-8")
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    (demo / "README.md").write_text(
        f"# Demo bundle for the hosted dashboard\n\nCreated by `python -m src.make_demo_bundle {' '.join(subsets)}` with Python {py}.\n"
        f"Select **Python {py}** in Streamlit Cloud's advanced settings so the pinned packages in `app/requirements.txt` install cleanly.\n\n"
        "Data: NASA C-MAPSS test files (public NASA data; cite Saxena et al., PHM08; see `data/README.md`).\n", encoding="utf-8")
    size = sum(f.stat().st_size for f in demo.rglob("*") if f.is_file()) / 1e6
    print(f"demo bundle: {size:.1f} MB for {subsets}; app/requirements.txt pinned: {', '.join(pins)}; Python {py}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["FD001"])
