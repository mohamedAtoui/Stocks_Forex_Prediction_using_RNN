import numpy as np
import pandas as pd
import pytest

from forecast import evaluate, folds, load_prices, rmse, standardize


def test_rmse_does_not_cancel_opposite_errors():
    assert rmse(np.array([1.0, -1.0]), np.zeros(2)) == 1
    with pytest.raises(ValueError):
        rmse(np.ones((2, 1)), np.ones(2))


def test_scaler_ignores_future_prices():
    first = np.array([1.0, 2.0, 3.0, 4.0])
    changed = np.array([1.0, 2.0, 3.0, 100000.0])
    assert standardize(first, 3)[1:] == standardize(changed, 3)[1:]


def test_folds_cover_each_test_row_once():
    assert list(folds(14, 7, 3, 4)) == [(7, 10), (10, 13), (13, 14)]


def test_rejects_duplicate_dates(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("Date,Close\n2024-01-01,1\n2024-01-01,2\n")
    with pytest.raises(ValueError, match="Dates"):
        load_prices(path)


def test_tiny_walk_forward_run():
    data = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=24, tz="UTC"),
            "Close": 2 + np.sin(np.arange(24) / 10),
        }
    )
    rows, report = evaluate(data, initial=16, test_size=4, lookback=3, epochs=1)
    assert len(rows) == report["samples"] == 8
    assert all(f["last_training_date"] < f["first_test_date"] for f in report["folds"])
    assert np.isfinite(rows[["lstm", "previous_close"]].to_numpy()).all()
