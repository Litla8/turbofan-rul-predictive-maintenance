import numpy as np
import pytest

from src.evaluate import classification_report, nasa_score, regression_report


def test_perfect_predictions():
    y = np.array([10, 50, 100])
    r = regression_report(y, y)
    assert r["rmse"] == 0 and r["mae"] == 0 and r["nasa_score"] == 0


def test_nasa_score_penalises_late_more_than_early():
    late = nasa_score([50], [60])    # predicted 10 cycles too much life
    early = nasa_score([50], [40])   # predicted 10 cycles too little
    assert late > early > 0
    assert late == pytest.approx(np.e - 1)


def test_low_rul_subset_and_bias():
    r = regression_report([10, 20, 100], [20, 30, 100], low_rul=30)
    assert r["n_rul_le_30"] == 2
    assert r["rmse_rul_le_30"] == pytest.approx(10.0)
    assert r["bias"] > 0 and r["share_late"] == pytest.approx(2 / 3)


def test_classification_report_basic():
    r = classification_report([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert r["pr_auc"] == 1.0 and r["precision"] == 1.0 and r["recall"] == 1.0
    assert 0 < r["brier"] < 0.25
