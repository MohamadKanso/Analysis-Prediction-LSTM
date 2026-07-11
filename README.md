# Analysis Prediction LSTM

[Live Demo](https://mohamadkanso.github.io/Analysis-Prediction-LSTM/)

LSTM-based stock price forecasting project built around historical Yahoo Finance data. The repository now includes both the original exploratory notebook and a reproducible training script so the work is easier to review, rerun, and discuss in a portfolio setting.

## Portfolio highlights

- Uses sequence modeling with TensorFlow/Keras to learn temporal patterns in equity price data.
- Supports reproducible training on any Yahoo Finance ticker through `train_lstm_stock_model.py`.
- Saves a prediction chart automatically for portfolio screenshots or report material.
- Documents the full workflow from data collection to model evaluation.

## Repository contents

- `Analysis_+Prediction_LSTM.ipynb`: original notebook exploration.
- `train_lstm_stock_model.py`: reproducible training script with CLI options.
- `requirements.txt`: Python dependencies for local setup.

## Modeling workflow

1. Download historical close prices from Yahoo Finance.
2. Scale the series with `MinMaxScaler`.
3. Convert the time series into rolling lookback windows.
4. Train a stacked LSTM model with dropout regularization.
5. Evaluate the forecast with RMSE and MAE.
6. Save an actual-vs-predicted chart to `outputs/`.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_lstm_stock_model.py --ticker AAPL --period 5y --epochs 10
```

## Example output

```text
RMSE: 7.84
MAE: 5.91
Saved plot: outputs/aapl_lstm_forecast.png
```

## Why this is portfolio-ready

- The project has a runnable entrypoint instead of being notebook-only.
- Reviewers can evaluate both the experimental workflow and the reusable implementation.
- The code is structured so the same pipeline can be demonstrated on multiple equities.

## Next improvements

- Add multivariate features such as volume, RSI, MACD, or volatility bands.
- Compare LSTM performance against simpler baselines like linear regression or XGBoost.
- Add walk-forward validation for a stricter time-series evaluation setup.

## Disclaimer

This project is for educational and research use only. It is not financial advice.
