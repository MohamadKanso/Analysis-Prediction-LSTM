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
- `scripts/build_demo_data.py`: trains the four stocks and saves the results shown on the demo page.
- `docs/`: the demo page and its saved results.
- `requirements.txt`: Python dependencies for local setup.

## Modeling workflow

1. Download historical close prices from Yahoo Finance.
2. Split by date (first 80% for training) and scale with a `MinMaxScaler` fitted on the training period only.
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
RMSE: 13.41
MAE: 11.31
Saved plot: outputs/aapl_lstm_forecast.png
```

Results change a little on every run, because training starts from random weights.

## Results

Average RMSE in dollars over four runs per stock (5 years of prices up to 24 December 2026, 10 epochs, 60-day lookback). The last column is the error from simply guessing that tomorrow's price equals today's.

| Stock | LSTM | Guess "same as today" |
|---|---:|---:|
| AAPL | 11.15 | 4.82 |
| MSFT | 23.17 | 9.68 |
| NVDA | 11.72 | 5.77 |
| AMZN | 12.18 | 5.35 |

The LSTM does not beat the simple guess, so treat this project as a worked example of sequence modelling, not as a useful price forecast.

The [demo page](https://mohamadkanso.github.io/Analysis-Prediction-LSTM/) charts these results. To rebuild them:

```bash
python scripts/build_demo_data.py
```

## Tests

The tests check that prices from the test period never affect the training data, and that the scores here and on the demo page match the saved predictions.

```bash
pip install pytest
python -m pytest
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
