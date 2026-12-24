"""Regression tests for errors fixed alongside the forward-return targets. Made-up data only."""
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.data.database import DatabaseManager
from src.models import StockData
from src.tft.helpers.utility import build_feature_frames, compute_log_returns, merge_latest_features


@pytest.fixture
def db(tmp_path):
    return DatabaseManager(str(tmp_path / "test.db"))


def test_prices_are_read_as_eastern_time(db):
    db.insert_stock_data_batch([StockData(datetime(2024, 1, 2, h), "AAPL", 1, 1, 1, p, 1, 1)
                                for h, p in ((9, 1.0), (19, 2.0))])
    db.insert_stock_data_batch([StockData(datetime(2024, 1, 3, 19), "AAPL", 1, 1, 1, 4.0, 1, 1)])
    sp, *_ = build_feature_frames(db)
    assert sp["timestamp"].iloc[0] == pd.Timestamp("2024-01-02 14:00")
    # 19:00 Eastern is already Jan 3 in UTC but still belongs to the Jan 2 session
    np.testing.assert_allclose(compute_log_returns(sp)["logret_1d"].iloc[:2], np.log(4.0 / 2.0))


def test_half_past_bars_get_the_latest_feature_and_never_a_later_one():
    px = pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-02 14:30", "2024-01-02 18:30"]), "symbol": "AAPL"})
    feats = pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-02 14:00", "2024-01-02 15:00"]),
                          "symbol": "AAPL", "f": [1.0, 2.0]})
    got = merge_latest_features(px, feats, by="symbol")["f"]
    assert got.iloc[0] == 1.0 and np.isnan(got.iloc[1])
