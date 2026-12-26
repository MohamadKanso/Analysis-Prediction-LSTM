"""Train the model on real prices and save the results the demo page shows.

    python scripts/build_demo_data.py

Writes docs/results.json. Each stock is trained RUNS times from different random
starting weights. The page charts the first run and shows the average error of all runs.
Takes a few minutes.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import keras
import numpy as np
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_lstm_stock_model as script

TICKERS = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "AMZN": "Amazon"}
LOOKBACK, EPOCHS, BATCH_SIZE, RUNS = 60, 10, 32, 4


def errors(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    gap = actual - predicted
    return {
        "rmse": round(float(np.sqrt(np.mean(gap**2))), 2),
        "mae": round(float(np.mean(np.abs(gap))), 2),
    }


def build_stock(ticker: str, name: str, start: str, end: str) -> dict:
    # yfinance leaves out the end date itself, so ask for one day more.
    last = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
    data = yf.download(ticker, start=start, end=last, progress=False)[["Close"]].dropna()
    if data.empty:
        raise SystemExit(f"No prices returned for {ticker}.")
    script.fetch_stock_data = lambda *_: data

    runs = []
    with tempfile.TemporaryDirectory() as plots:
        for seed in range(RUNS):
            keras.utils.set_random_seed(seed)
            runs.append(
                script.train_model(ticker, "", LOOKBACK, EPOCHS, BATCH_SIZE, Path(plots))
            )

    forecast = runs[0].forecast
    close = data["Close"].to_numpy().ravel()
    test_days = len(forecast)
    rmses = [run.rmse for run in runs]
    return {
        "name": name,
        "first_day": data.index[0].date().isoformat(),
        "train_days": len(close) - test_days,
        "dates": [day.date().isoformat() for day in forecast.index],
        "actual": forecast["actual"].astype(float).round(2).tolist(),
        "predicted": forecast["predicted"].astype(float).round(2).tolist(),
        "previous_close": round(float(close[-test_days - 1]), 2),
        "lstm": {
            "rmse": round(float(np.mean(rmses)), 2),
            "mae": round(float(np.mean([run.mae for run in runs])), 2),
            "rmse_low": round(min(rmses), 2),
            "rmse_high": round(max(rmses), 2),
            "charted_rmse": round(rmses[0], 2),
        },
        "same_as_today": errors(close[-test_days:], close[-test_days - 1 : -1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2021-12-27")
    parser.add_argument("--end", default="2026-12-24")
    parser.add_argument("--tickers", nargs="+", default=list(TICKERS), choices=list(TICKERS))
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "results.json")
    args = parser.parse_args()

    stocks = {t: build_stock(t, TICKERS[t], args.start, args.end) for t in args.tickers}
    settings = {"lookback": LOOKBACK, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "runs": RUNS}
    args.output.write_text(json.dumps({"settings": settings, "stocks": stocks}) + "\n")
    for ticker, stock in stocks.items():
        print(ticker, stock["lstm"], stock["same_as_today"])


if __name__ == "__main__":
    main()
