"""The numbers on the demo page and in the README must match the saved predictions."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STOCKS = json.loads((ROOT / "docs" / "results.json").read_text())["stocks"]


def rmse(actual, predicted):
    return np.sqrt(np.mean((np.array(actual) - np.array(predicted)) ** 2))


@pytest.mark.parametrize("ticker", STOCKS)
def test_scores_match_the_saved_prices(ticker):
    stock = STOCKS[ticker]
    actual = stock["actual"]

    assert len(stock["dates"]) == len(actual) == len(stock["predicted"])
    assert rmse(actual, stock["predicted"]) == pytest.approx(stock["lstm"]["charted_rmse"], abs=0.02)
    same_as_today = [stock["previous_close"], *actual[:-1]]
    assert rmse(actual, same_as_today) == pytest.approx(stock["same_as_today"]["rmse"], abs=0.02)


@pytest.mark.parametrize("ticker", STOCKS)
def test_readme_table_matches_the_demo(ticker):
    stock = STOCKS[ticker]
    row = f"| {ticker} | {stock['lstm']['rmse']:.2f} | {stock['same_as_today']['rmse']:.2f} |"
    assert row in (ROOT / "README.md").read_text()
