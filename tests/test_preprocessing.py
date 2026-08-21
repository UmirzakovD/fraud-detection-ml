import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    add_engineered_features,
    apply_column_drops,
    apply_freq_encoders,
    apply_label_encoders,
    fit_freq_encoders,
    fit_label_encoders,
    get_columns_to_drop,
    reduce_mem_usage,
    time_based_split,
)


def test_reduce_mem_usage_downcasts_and_preserves_values():
    df = pd.DataFrame({
        "small_int": np.array([1, 2, 3], dtype=np.int64),
        "small_float": np.array([1.5, 2.5, 3.5], dtype=np.float64),
    })
    out = reduce_mem_usage(df.copy(), verbose=False)

    assert out["small_int"].dtype == np.int8
    assert out["small_float"].dtype == np.float32
    pd.testing.assert_series_equal(
        out["small_int"].astype(np.int64), df["small_int"], check_names=False
    )


def test_reduce_mem_usage_skips_non_numeric_and_all_nan_columns():
    df = pd.DataFrame({
        "cat": ["a", "b", "c"],
        "all_nan": [np.nan, np.nan, np.nan],
    })
    out = reduce_mem_usage(df.copy(), verbose=False)
    assert out["cat"].tolist() == ["a", "b", "c"]
    assert out["all_nan"].isna().all()


def test_time_based_split_is_chronological_and_covers_all_rows():
    df = pd.DataFrame({
        "TransactionDT": [50, 10, 40, 20, 30, 60, 70, 80, 90, 100],
        "value": range(10),
    })
    train, val, test = time_based_split(df, train_frac=0.7, val_frac=0.15)

    assert len(train) + len(val) + len(test) == len(df)
    assert train["TransactionDT"].max() <= val["TransactionDT"].min()
    assert val["TransactionDT"].max() <= test["TransactionDT"].min()
    assert list(train["TransactionDT"]) == sorted(train["TransactionDT"])


def test_add_engineered_features_computes_expected_columns():
    df = pd.DataFrame({
        "TransactionAmt": [0.0, 99.0],
        "TransactionDT": [3600 * 25, 3600 * 25 + 60],
        "card1": [111, 111],
    })
    out, freq_map = add_engineered_features(df)

    assert out["TransactionAmt_log"].tolist() == pytest.approx(
        [np.log1p(0.0), np.log1p(99.0)]
    )
    assert out["hour"].tolist() == [1, 1]
    assert (out["card1_freq"] == 1.0).all()
    assert freq_map == {111: 1.0}


def test_add_engineered_features_reuses_provided_freq_map_without_leakage():
    train = pd.DataFrame({
        "TransactionAmt": [10.0],
        "TransactionDT": [0],
        "card1": [1],
    })
    _, train_freq_map = add_engineered_features(train)

    val = pd.DataFrame({
        "TransactionAmt": [20.0],
        "TransactionDT": [0],
        "card1": [999],  # unseen in train
    })
    out, _ = add_engineered_features(val, card1_freq_map=train_freq_map)
    assert out["card1_freq"].iloc[0] == 0


def test_get_columns_to_drop_flags_constant_and_high_missing_columns():
    df = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4],
        "isFraud": [0, 1, 0, 1],
        "constant_col": [5, 5, 5, 5],
        "mostly_missing": [np.nan, np.nan, np.nan, 1.0],
        "card1": [1, 2, 3, 4],
        "useful": [1, 2, 3, 4],
    })
    reasons = get_columns_to_drop(df, missing_threshold=0.5)

    assert "constant_col" in reasons["constant"]
    assert "mostly_missing" in reasons["high_missing"]
    assert "TransactionID" in reasons["id_like"]
    all_flagged = {c for cols in reasons.values() for c in cols}
    assert "card1" not in all_flagged
    assert "useful" not in all_flagged


def test_apply_column_drops_removes_only_flagged_columns():
    df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
    reasons = {"constant": ["a"], "duplicate": ["b"]}
    out = apply_column_drops(df, reasons)
    assert list(out.columns) == ["c"]


def test_label_encoders_map_unseen_category_to_minus_one():
    train = pd.DataFrame({"device": ["ios", "android"]})
    encoders = fit_label_encoders(train, ["device"])

    test = pd.DataFrame({"device": ["ios", "windows"]})
    out = apply_label_encoders(test, encoders)

    assert out["device"].iloc[0] == encoders["device"]["ios"]
    assert out["device"].iloc[1] == -1


def test_freq_encoders_are_fit_on_train_only():
    train = pd.DataFrame({"browser": ["chrome", "chrome", "safari"]})
    freq_maps = fit_freq_encoders(train, ["browser"])

    test = pd.DataFrame({"browser": ["chrome", "firefox"]})
    out = apply_freq_encoders(test, freq_maps)

    assert out["browser_freq"].iloc[0] == pytest.approx(2 / 3)
    assert out["browser_freq"].iloc[1] == 0
