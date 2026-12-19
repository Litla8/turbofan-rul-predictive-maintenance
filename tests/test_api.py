from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "models" / "reference_FD001.json").exists():
    pytest.skip("model artifacts not built (run src.export_artifacts)", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from app.api import app  # noqa: E402
from src.ingestion import load_subset  # noqa: E402

client = TestClient(app)


def _payload(units=(1, 2), real_raw_dir=ROOT / "data" / "raw" / "CMaps"):
    _, test, _ = load_subset("FD001", real_raw_dir)
    df = test[test.unit.isin(units)]
    return {"readings": [{"unit": int(r.unit), "cycle": int(r.cycle), "setting_1": r.setting_1, "setting_2": r.setting_2,
                          "setting_3": r.setting_3, "sensors": [getattr(r, f"s{i}") for i in range(1, 22)]}
                         for r in df.itertuples()]}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_model_info():
    info = client.get("/model-info").json()
    assert info["subset"] == "FD001" and len(info["sensors"]) == 14


def test_predict_two_engines():
    r = client.post("/predict", json=_payload())
    assert r.status_code == 200, r.text
    preds = r.json()["predictions"]
    assert [p["unit"] for p in preds] == [1, 2]
    for p in preds:
        assert 0 <= p["predicted_rul"] <= 200
        assert p["risk_tier"] in {"Critical", "High", "Medium", "Low"}
        assert len(p["top_drivers"]) == 5


def test_wrong_sensor_count_rejected():
    body = _payload(units=(1,))
    body["readings"][0]["sensors"] = body["readings"][0]["sensors"][:20]
    assert client.post("/predict", json=body).status_code == 422


def test_duplicate_cycles_rejected():
    body = _payload(units=(1,))
    body["readings"].append(body["readings"][0])
    r = client.post("/predict", json=body)
    assert r.status_code == 422 and "duplicated" in str(r.json())


def test_out_of_range_values_warn():
    body = _payload(units=(1,))
    body["readings"][-1]["sensors"][10] = 99.0      # s11 far above training range
    r = client.post("/predict", json=body)
    assert r.status_code == 200 and any("s11" in w for w in r.json()["warnings"])
