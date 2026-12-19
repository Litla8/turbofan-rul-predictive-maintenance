import pytest

from src.ingestion import COLUMNS, add_test_rul, add_train_rul, load_subset


def test_load_subset_shapes_and_columns(tiny_raw_dir):
    train, test, rul = load_subset("FD001", tiny_raw_dir)
    assert list(train.columns) == COLUMNS
    assert len(train) == 5 + 7 + 4
    assert len(test) == 3 + 2
    assert rul["rul_true"].tolist() == [10, 20]
    assert train["unit"].dtype.kind == "i"


def test_unknown_subset_rejected(tiny_raw_dir):
    with pytest.raises(ValueError):
        load_subset("FD009", tiny_raw_dir)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_subset("FD001", tmp_path)


def test_train_rul_counts_down_to_zero(tiny_raw_dir):
    train, _, _ = load_subset("FD001", tiny_raw_dir)
    out = add_train_rul(train)
    u1 = out[out.unit == 1]["rul"].tolist()
    assert u1 == [4, 3, 2, 1, 0]
    assert (out.groupby("unit")["rul"].min() == 0).all()


def test_train_rul_cap(tiny_raw_dir):
    train, _, _ = load_subset("FD001", tiny_raw_dir)
    assert add_train_rul(train, cap=3)["rul"].max() == 3


def test_test_rul_ends_at_true_value(tiny_raw_dir):
    _, test, rul = load_subset("FD001", tiny_raw_dir)
    out = add_test_rul(test, rul)
    last = out.groupby("unit").tail(1).set_index("unit")["rul"]
    assert last.to_dict() == {1: 10, 2: 20}
    assert out[out.unit == 1]["rul"].tolist() == [12, 11, 10]


def test_real_fd001_counts(real_raw_dir):
    train, test, rul = load_subset("FD001", real_raw_dir)
    assert train["unit"].nunique() == 100
    assert test["unit"].nunique() == 100
    assert len(rul) == 100
