from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM


@dataclass
class TrainingArtifacts:
    rmse: float
    mae: float
    plot_path: Path
    forecast: pd.DataFrame  # one row per test day: actual and predicted close


def fetch_stock_data(ticker: str, period: str) -> pd.DataFrame:
    data = yf.download(ticker, period=period, progress=False)
    if data.empty:
        raise ValueError(f"No market data returned for ticker '{ticker}'.")
    return data[["Close"]].dropna()


def build_sequences(series: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    x_values = []
    y_values = []
    for index in range(lookback, len(series)):
        x_values.append(series[index - lookback:index, 0])
        y_values.append(series[index, 0])

    x_array = np.array(x_values).reshape(-1, lookback, 1)
    y_array = np.array(y_values)
    return x_array, y_array


def build_model(lookback: int) -> Sequential:
    model = Sequential(
        [
            LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
            Dropout(0.2),
            LSTM(32),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def train_model(
    ticker: str,
    period: str,
    lookback: int,
    epochs: int,
    batch_size: int,
    output_dir: Path,
) -> TrainingArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)

    data = fetch_stock_data(ticker, period)
    split_index = int(len(data) * 0.8)

    # Fit the scaler on the training period only. Fitting it on every price would
    # tell the model how high and low the test period goes before it is scored.
    scaler = MinMaxScaler()
    scaler.fit(data[["Close"]].iloc[:split_index])
    scaled_close = scaler.transform(data[["Close"]])

    train_series = scaled_close[:split_index]
    test_series = scaled_close[split_index - lookback:]

    x_train, y_train = build_sequences(train_series, lookback)
    x_test, y_test = build_sequences(test_series, lookback)

    model = build_model(lookback)
    model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    predictions = model.predict(x_test, verbose=0)
    predicted_prices = scaler.inverse_transform(predictions).flatten()
    actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    rmse = float(np.sqrt(np.mean((actual_prices - predicted_prices) ** 2)))
    mae = float(np.mean(np.abs(actual_prices - predicted_prices)))

    plot_path = output_dir / f"{ticker.lower()}_lstm_forecast.png"
    plt.figure(figsize=(12, 6))
    plt.plot(data.index[-len(actual_prices):], actual_prices, label="Actual close")
    plt.plot(data.index[-len(predicted_prices):], predicted_prices, label="Predicted close")
    plt.title(f"{ticker} closing price forecast")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=180)
    plt.close()

    forecast = pd.DataFrame(
        {"actual": actual_prices, "predicted": predicted_prices},
        index=data.index[-len(actual_prices):],
    )
    return TrainingArtifacts(rmse=rmse, mae=mae, plot_path=plot_path, forecast=forecast)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LSTM model on Yahoo Finance data.")
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol to model.")
    parser.add_argument("--period", default="5y", help="Yahoo Finance period, such as 1y or 5y.")
    parser.add_argument("--lookback", type=int, default=60, help="Sequence length for each sample.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where the forecast plot should be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = train_model(
        ticker=args.ticker,
        period=args.period,
        lookback=args.lookback,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=Path(args.output_dir),
    )
    print(f"RMSE: {artifacts.rmse:.2f}")
    print(f"MAE: {artifacts.mae:.2f}")
    print(f"Saved plot: {artifacts.plot_path}")


if __name__ == "__main__":
    main()
