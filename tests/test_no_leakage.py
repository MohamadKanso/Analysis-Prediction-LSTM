"""The model must not learn anything from the test period before it is scored."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_lstm_stock_model as script

LOOKBACK = 10
DAYS = 200
SPLIT = 160  # the script trains on the first 80%


class RecordingModel:
    """Stands in for the LSTM: keeps what it was given and repeats the last price."""

    def fit(self, x, y, **kwargs):
        self.x_train, self.y_train = x, y

    def predict(self, x, **kwargs):
        self.x_test = x
        return x[:, -1, :]


@pytest.fixture
def run(monkeypatch, tmp_path):
    def _run(prices):
        model = RecordingModel()
        frame = pd.DataFrame({"Close": prices}, index=pd.bdate_range("2024-01-01", periods=DAYS))
        monkeypatch.setattr(script, "fetch_stock_data", lambda ticker, period: frame)
        monkeypatch.setattr(script, "build_model", lambda lookback: model)
        result = script.train_model("TEST", "1y", LOOKBACK, 1, 32, tmp_path)
        return model, result

    return _run


def test_test_period_prices_do_not_change_the_training_data(run):
    prices = np.linspace(100, 150, DAYS)
    changed = prices.copy()
    changed[SPLIT:] *= 3

    before, _ = run(prices)
    after, _ = run(changed)

    np.testing.assert_allclose(after.x_train, before.x_train)
    np.testing.assert_allclose(after.y_train, before.y_train)


def test_every_test_day_is_scored_in_dollars(run):
    prices = np.linspace(100, 299, DAYS)  # rises exactly $1 a day

    model, result = run(prices)

    assert len(model.x_test) == DAYS - SPLIT
    # Repeating the last price is always $1 behind, so both errors must be $1.
    assert result.rmse == pytest.approx(1.0)
    assert result.mae == pytest.approx(1.0)


def test_forecast_lines_up_with_the_scores(run):
    prices = np.linspace(100, 299, DAYS)

    _, result = run(prices)

    forecast = result.forecast
    np.testing.assert_allclose(forecast["actual"], prices[SPLIT:])
    np.testing.assert_allclose(forecast["predicted"], prices[SPLIT - 1 : -1])
    assert forecast.index[0] == pd.bdate_range("2024-01-01", periods=DAYS)[SPLIT]
