from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "models" / "reference_FD001.json").exists():
    pytest.skip("model artifacts not built", allow_module_level=True)


def test_dashboard_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=180).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Engines" in labels and "Critical" in labels
