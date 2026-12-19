import pandas as pd

from src.ingestion import load_subset
from src.validation import check_cycles_contiguous, check_duplicates, validate_frame, validate_subset


def test_clean_data_passes(tiny_raw_dir):
    res = validate_subset("FD001", tiny_raw_dir)
    assert res["passed"], res


def test_duplicate_rows_detected(tiny_raw_dir):
    train, _, _ = load_subset("FD001", tiny_raw_dir)
    bad = pd.concat([train, train.iloc[[0]]], ignore_index=True)
    assert not check_duplicates(bad).passed


def test_cycle_gap_detected(tiny_raw_dir):
    train, _, _ = load_subset("FD001", tiny_raw_dir)
    bad = train.drop(index=2)  # remove unit 1, cycle 3
    assert not check_cycles_contiguous(bad).passed


def test_constant_column_reported(tiny_raw_dir):
    train, _, _ = load_subset("FD001", tiny_raw_dir)
    train["s1"] = 518.67
    assert "s1" in validate_frame(train, "FD001", "train").constant_columns


def test_real_subsets_pass(real_raw_dir):
    for s in ("FD001", "FD002", "FD003", "FD004"):
        assert validate_subset(s, real_raw_dir)["passed"], s
