"""A walk-forward LSTM lesson on closing prices, with a previous-close baseline."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


def rmse(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Metrics need equally shaped, nonempty arrays")
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def load_prices(path):
    data = pd.read_csv(path, usecols=["Date", "Close"])
    data["Date"] = pd.to_datetime(data["Date"], utc=True, errors="raise")
    data["Close"] = pd.to_numeric(data["Close"], errors="raise")
    if (
        data.empty
        or data["Date"].isna().any()
        or not data["Date"].is_monotonic_increasing
        or data["Date"].duplicated().any()
    ):
        raise ValueError("Dates must be nonempty, unique and chronological")
    if not np.isfinite(data["Close"]).all() or (data["Close"] <= 0).any():
        raise ValueError("Closing prices must be finite and positive")
    return data


def folds(size, initial, test_size, lookback):
    if lookback < 1 or test_size < 1 or initial <= lookback or initial >= size:
        raise ValueError("Require 0 < lookback < initial < data size and positive test size")
    for end in range(initial, size, test_size):
        yield end, min(end + test_size, size)


def standardize(values, train_end):
    mean, scale = float(values[:train_end].mean()), float(values[:train_end].std())
    scale = scale if scale > 0 else 1.0
    return (values - mean) / scale, mean, scale


class PriceLSTM(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.recurrent = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        states, _ = self.recurrent(x)
        return self.head(states[:, -1]).squeeze(-1)


def evaluate(data, *, initial, test_size=30, lookback=30, epochs=20, seed=42):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.set_num_threads(1)
    values = data["Close"].to_numpy(dtype=float)
    rows, fold_reports = [], []
    for number, (start, stop) in enumerate(folds(len(values), initial, test_size, lookback)):
        torch.manual_seed(seed + number)
        scaled, mean, scale = standardize(values, start)
        windows = np.stack([scaled[t - lookback : t] for t in range(lookback, stop)])
        train_x = torch.tensor(windows[: start - lookback, :, None], dtype=torch.float32)
        train_y = torch.tensor(scaled[lookback:start], dtype=torch.float32)
        model = PriceLSTM()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        model.train()
        for _ in range(epochs):
            for batch in torch.randperm(len(train_x)).split(64):
                loss = nn.functional.mse_loss(model(train_x[batch]), train_y[batch])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            x = torch.tensor(windows[start - lookback :, :, None], dtype=torch.float32)
            predicted = model(x).numpy().astype(float) * scale + mean
        for t, prediction in zip(range(start, stop), predicted, strict=True):
            rows.append(
                {
                    "Date": data.iloc[t]["Date"].isoformat(),
                    "fold": number,
                    "actual": values[t],
                    "lstm": float(prediction),
                    "previous_close": values[t - 1],
                }
            )
        fold_reports.append(
            {
                "fold": number,
                "train_rows": start,
                "test_rows": stop - start,
                "last_training_date": data.iloc[start - 1]["Date"].isoformat(),
                "first_test_date": data.iloc[start]["Date"].isoformat(),
                "scaler_mean": mean,
                "scaler_std": scale,
                "lstm_rmse": rmse(values[start:stop], predicted),
                "previous_close_rmse": rmse(values[start:stop], values[start - 1 : stop - 1]),
            }
        )
    predictions = pd.DataFrame(rows)
    return predictions, {
        "samples": len(rows),
        "lstm_rmse": rmse(predictions.actual, predictions.lstm),
        "previous_close_rmse": rmse(predictions.actual, predictions.previous_close),
        "folds": fold_reports,
        "config": {
            "initial": initial,
            "test_size": test_size,
            "lookback": lookback,
            "epochs": epochs,
            "seed": seed,
        },
        "evaluation": "expanding-window refits; one-step forecasts using observed previous closes",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--units", required=True, help="For GBPUSD=X, use 'USD per GBP'")
    parser.add_argument("--initial", type=int, required=True)
    parser.add_argument("--test-size", type=int, default=30)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/backtest"))
    args = parser.parse_args()
    data = load_prices(args.csv)
    predictions, report = evaluate(
        data,
        initial=args.initial,
        test_size=args.test_size,
        lookback=args.lookback,
        epochs=args.epochs,
        seed=args.seed,
    )
    report.update(
        {
            "units": args.units,
            "source_file_sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
            "date_range": [data.Date.iloc[0].isoformat(), data.Date.iloc[-1].isoformat()],
            "torch_version": torch.__version__,
        }
    )
    args.output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output / "predictions.csv", index=False)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
