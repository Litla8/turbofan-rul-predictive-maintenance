import numpy as np
import pandas as pd
import pytest

from src.features import FeaturePipeline, _rolling_slope, add_failure_label, count_operating_conditions, split_units
from src.ingestion import COLUMNS, add_train_rul, load_subset


def _synthetic(n_units=6, n_cycles=40, conditions=1, seed=0):
    """Engines whose s2 drifts upward with wear; other sensors are noise; s1 is constant."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        for c in range(1, n_cycles + 1):
            k = rng.integers(conditions)
            settings = [10.0 * k, 0.1 * k, 100.0]
            sensors = list(rng.normal(size=21) + 5 * k)
            sensors[0] = 518.67                    # s1 constant
            sensors[1] += 0.05 * c                 # s2 degrades
            rows.append([u, c] + settings + sensors)
    return add_train_rul(pd.DataFrame(rows, columns=COLUMNS))


@pytest.fixture
def data():
    return _synthetic()


def test_no_future_leakage(data):
    """Features at cycle t must not change when cycles after t are removed."""
    pipe = FeaturePipeline().fit(data)
    full = pipe.transform(data)
    cut = data[data.cycle <= 25]
    part = pipe.transform(cut)
    cols = pipe.feature_names
    a = full[full.cycle <= 25].reset_index(drop=True)[cols]
    b = part.reset_index(drop=True)[cols]
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-9)


def test_engines_do_not_mix(data):
    """An engine's features must not depend on other engines' rows."""
    pipe = FeaturePipeline().fit(data)
    full = pipe.transform(data)
    alone = pipe.transform(data[data.unit == 3])
    a = full[full.unit == 3].reset_index(drop=True)[pipe.feature_names]
    pd.testing.assert_frame_equal(a, alone[pipe.feature_names], check_exact=False, atol=1e-9)


def test_statistics_come_from_fit_data_only(data):
    pipe = FeaturePipeline().fit(data[data.unit <= 3])
    before = dict(pipe.cond_mean_[0])
    pipe.transform(data)              # transforming other engines must not refit anything
    assert pipe.cond_mean_[0] == before


def test_constant_sensor_dropped(data):
    pipe = FeaturePipeline().fit(data)
    assert "s1" in pipe.dropped_
    assert "s2" in pipe.sensors_


def test_feature_names_match_output(data):
    pipe = FeaturePipeline().fit(data)
    X = pipe.transform(data)
    assert set(pipe.feature_names) <= set(X.columns)
    assert not X[pipe.feature_names].isna().any().any()
    assert len(X) == len(data)


def test_transform_requires_fit(data):
    with pytest.raises(RuntimeError):
        FeaturePipeline().transform(data)


def test_operating_conditions_detected():
    assert count_operating_conditions(_synthetic(conditions=1)) == 1
    multi = _synthetic(n_units=10, conditions=3)
    assert count_operating_conditions(multi) == 3
    pipe = FeaturePipeline().fit(multi)
    assert pipe.n_conditions_ == 3
    X = pipe.transform(multi)
    assert {"cond_0", "cond_0_share"} <= set(X.columns)


def test_condition_normalisation_removes_regime_offsets():
    multi = _synthetic(n_units=10, conditions=3)
    pipe = FeaturePipeline().fit(multi)
    norm = pipe.normalise(multi)
    by_cond = norm.groupby("condition")["s5"].mean()
    assert by_cond.abs().max() < 0.2      # raw offsets were 0, 5, 10


def test_rolling_slope_recovers_linear_trend():
    y = pd.Series(3.0 + 0.5 * np.arange(30))
    assert np.allclose(_rolling_slope(y, 10).iloc[10:], 0.5)


def test_degradation_slope_positive(data):
    pipe = FeaturePipeline().fit(data)
    X = pipe.transform(data)
    assert X.loc[X.cycle > 20, "s2_slope_20"].mean() > 0


def test_save_load_roundtrip(tmp_path, data):
    pipe = FeaturePipeline().fit(data)
    pipe.save(tmp_path / "p.json")
    again = FeaturePipeline.load(tmp_path / "p.json")
    pd.testing.assert_frame_equal(pipe.transform(data), again.transform(data))


def test_split_units_disjoint():
    tr, val = split_units(np.arange(1, 101), 0.2, 42)
    assert len(val) == 20 and len(tr) == 80
    assert not set(tr) & set(val)


def test_failure_label():
    df = pd.DataFrame({"rul": [0, 30, 31, 100]})
    assert add_failure_label(df, 30).tolist() == [1, 1, 0, 0]


def test_real_fd001_pipeline(real_raw_dir):
    train, _, _ = load_subset("FD001", real_raw_dir)
    pipe = FeaturePipeline().fit(train)
    assert pipe.n_conditions_ == 1
    assert set(pipe.dropped_) == {"s1", "s5", "s6", "s10", "s16", "s18", "s19"}
    assert len(pipe.sensors_) == 14
