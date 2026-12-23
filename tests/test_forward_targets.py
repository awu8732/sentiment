"""Targets must be FUTURE returns, and splits must not share information.

All prices here are made up so the expected returns can be worked out by hand.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.tft.helpers import utility as u

HOURS = [9, 12, 15]


def make_prices(closes_by_symbol, start="2024-01-01"):
    """Three bars per business day. The last bar of the day is the daily close;
    earlier bars get unrelated prices, so using the wrong bar gives a wrong answer."""
    rows = []
    for symbol, closes in closes_by_symbol.items():
        for day, close in zip(pd.bdate_range(start, periods=len(closes)), closes):
            for hour, price in zip(HOURS, [close * 1.7, close * 0.6, close]):
                rows.append({"timestamp": day + pd.Timedelta(hours=hour), "symbol": symbol, "close": price})
    # Same order as DatabaseManager.get_stock_data: by timestamp, symbols interleaved
    return pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)


CLOSES = [100.0, 110.0, 99.0, 120.0, 90.0, 130.0, 80.0, 140.0]


@pytest.mark.parametrize("column,horizon", [("logret_1d", 1), ("logret_5d", 5)])
def test_targets_match_hand_calculated_future_returns(column, horizon):
    out = u.compute_log_returns(make_prices({"AAA": CLOSES})).sort_values("timestamp")
    for day in range(len(CLOSES)):
        got = out[column].to_numpy()[day * 3: day * 3 + 3]  # every bar of that day
        if day + horizon < len(CLOSES):
            np.testing.assert_allclose(got, np.log(CLOSES[day + horizon] / CLOSES[day]))
        else:
            assert np.isnan(got).all(), "no future data yet, so the target must be empty"


def test_target_ignores_past_prices_and_reacts_to_future_ones():
    day = 2
    base = u.compute_log_returns(make_prices({"AAA": CLOSES})).sort_values("timestamp")
    past = u.compute_log_returns(make_prices({"AAA": [1.0, 2.0] + CLOSES[2:]})).sort_values("timestamp")
    future = u.compute_log_returns(make_prices({"AAA": CLOSES[:3] + [500.0] + CLOSES[4:]})).sort_values("timestamp")
    rows = slice(day * 3, day * 3 + 3)
    cols = ["logret_1d", "logret_5d"]
    np.testing.assert_allclose(past[cols].to_numpy()[rows], base[cols].to_numpy()[rows])
    np.testing.assert_allclose(future["logret_1d"].to_numpy()[rows], np.log(500.0 / CLOSES[2]))


def test_symbols_do_not_mix():
    other = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
    both = u.compute_log_returns(make_prices({"AAA": CLOSES, "BBB": other}))
    for symbol, closes in (("AAA", CLOSES), ("BBB", other)):
        alone = u.compute_log_returns(make_prices({symbol: closes})).sort_values("timestamp")
        mixed = both[both["symbol"] == symbol].sort_values("timestamp")
        for col in ("logret_1d", "logret_5d"):
            np.testing.assert_allclose(mixed[col].to_numpy(), alone[col].to_numpy())


def test_label_end_is_when_the_5_day_target_is_known():
    out = u.compute_log_returns(make_prices({"AAA": CLOSES})).sort_values("timestamp")
    days = pd.bdate_range("2024-01-01", periods=len(CLOSES))
    assert (out["label_end"].iloc[:3] == days[5] + pd.Timedelta(hours=15)).all()


def test_purge_removes_labels_that_reach_into_the_next_split():
    out = u.compute_log_returns(make_prices({"AAA": np.linspace(100, 120, 20)})).dropna()
    split_end = pd.bdate_range("2024-01-01", periods=20)[9] + pd.Timedelta(hours=15)
    kept = u.purge_overlapping_labels(out, split_end)
    assert len(kept) == 5 * 3  # days 0-4; day 5's 5-day label needs day 10
    assert (kept["label_end"] <= split_end).all()


def test_windows_end_inside_their_split_but_may_look_back():
    frame = u.compute_log_returns(make_prices({"AAA": np.linspace(100, 120, 20), "BBB": np.linspace(50, 60, 20)})).dropna()
    days = pd.bdate_range("2024-01-01", periods=20)
    start, end = days[9] + pd.Timedelta(hours=15), days[11] + pd.Timedelta(hours=15)
    lookback = 12  # longer than the 6 rows per symbol inside the split
    starts = u.build_indices(frame, end, lookback, start_time=start)
    ordered = frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    assert len(starts) == 2 * 6
    for i in starts:
        window = ordered.iloc[i:i + lookback]
        assert window["symbol"].nunique() == 1
        assert start < window["timestamp"].iloc[-1] <= end


def test_leading_gaps_are_not_filled_from_the_future():
    ts = pd.date_range("2024-01-01", periods=30, freq="h")
    values = [np.nan] * 5 + list(np.arange(25.0))
    def first_rows(tail):
        df = pd.DataFrame({"timestamp": ts, "symbol": "AAA", "f": values[:25] + tail})
        return u.rolling_zscore_2(u.enhanced_ff_with_indicators(df, ["symbol"], ["f"]), "symbol", ["f"])["f"].iloc[:25]
    np.testing.assert_allclose(first_rows([1.0] * 5), first_rows([1e6] * 5))
