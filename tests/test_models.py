import numpy as np
import pandas as pd
import pytest

from src.train_models import error_by_rul_bin, prediction_stability

torch = pytest.importorskip("torch")
from src.sequence_model import LSTMRegressor, make_windows  # noqa: E402


def _norm(n=8, units=2):
    rows = []
    for u in range(1, units + 1):
        for c in range(1, n + 1):
            rows.append({"unit": u, "cycle": c, "a": float(c), "b": float(-c), "rul_capped": float(n - c)})
    return pd.DataFrame(rows)


def test_windows_shape_and_padding():
    X, y, keys = make_windows(_norm(), ["a", "b"], window=5, target="rul_capped")
    assert X.shape == (16, 5, 2) and len(y) == 16
    first = X[0, :, 0]                     # unit 1, cycle 1: padded with the first reading
    assert np.all(first == 1.0)
    third = X[2, :, 0]                     # cycle 3: [1,1,1,2,3]
    assert third.tolist() == [1, 1, 1, 2, 3]


def test_windows_use_only_past_cycles():
    X, _, keys = make_windows(_norm(), ["a", "b"], window=5, target="rul_capped")
    for i, (u, c) in keys.iterrows():
        assert X[i, :, 0].max() == c       # feature 'a' equals the cycle number; nothing beyond c


def test_last_only_one_window_per_engine():
    X, _, keys = make_windows(_norm(units=3), ["a", "b"], window=4, target=None, last_only=True)
    assert X.shape[0] == 3 and keys.cycle.tolist() == [8, 8, 8]


def test_lstm_forward_shape():
    m = LSTMRegressor(n_features=2, hidden=8)
    out = m(torch.zeros(4, 10, 2))
    assert out.shape == (4,)


def test_prediction_stability_counts_tier_flips():
    s = prediction_stability([1, 1, 1, 1], [1, 2, 3, 4], [70, 50, 70, 50], tiers=(15, 30, 60))
    assert s["tier_changes_per_engine_mean"] == 3


def test_error_by_rul_bin():
    rows = error_by_rul_bin([10, 20, 100], [12, 18, 100])
    assert rows[0]["n"] == 1 and rows[0]["bias"] == 2
