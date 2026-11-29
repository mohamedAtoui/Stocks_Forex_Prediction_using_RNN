# Learning price forecasting with an LSTM

A small educational backtest: predict the next closing price, keep preprocessing
inside the training period, and compare with simply using the previous close.

## Run

Use Python 3.11 or 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest yfinance
python download.py
python forecast.py data/gbpusd.csv --initial 1400 --test-size 90 --lookback 30 --epochs 20 --units 'USD per GBP'
python -m pytest -q
```

The download defaults to `GBPUSD=X`, 2017-01-01 through 2024-01-01 (exclusive).
It saves the requested range, provider version and CSV checksum. You can instead
supply your own chronological `Date,Close` CSV and explicit units.

## Read the result

The [saved walk-forward run](examples/gbpusd/report.json) covers 422 held-out
observations, with 20 training epochs per expanding fold and seed 42:

| Predictor | RMSE, USD per GBP |
|---|---:|
| LSTM | 0.010283 |
| Previous close | **0.008115** |

The LSTM did not beat the baseline. These are price errors, not returns or a
trading strategy. [Per-date predictions](examples/gbpusd/predictions.csv) and
fold boundaries are included. Future provider revisions may change downloaded
prices; compare the recorded checksum before comparing runs.

## Follow the lesson

[`forecast.py`](forecast.py) contains the data checks, training-only standardizer,
LSTM and walk-forward evaluation. Every test date is predicted once. Each forecast
uses observed past prices; it is not a recursive multi-day forecast.

[`notebooks/walk_forward.ipynb`](notebooks/walk_forward.ipynb) explains the same
steps interactively. Tests cover RMSE cancellation, future-data leakage, temporal
folds and a tiny training run. Outputs go to ignored `outputs/`; downloaded prices
go to ignored `data/`.
