"""Regression tests for errors fixed alongside the forward-return targets. Made-up data only."""
import copy
import logging
import os
import sys
from datetime import datetime, timezone
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from config.config import Config
from config.symbols import get_company_name, get_company_name_abbr, get_sector_peers, mentions_company
from src.data.database import DatabaseManager
from src.managers.market_sentiment_manager import MarketSentimentManager
from src.models import MarketFeatures, NewsArticle, SentimentFeatures, StockData
from src.sentiment.utils import NewsUtils
from src.tft.helpers.utility import build_feature_frames, compute_log_returns, merge_latest_features
from src.tft.modules.walk_forward_data_module import WalkForwardDataModule
from src.tft.modules.tft_data_module import TFTDataModule
from src.tft.modules.walk_forward_trainer import WalkForwardTrainer
from src.utils.helpers import calculate_returns


@pytest.fixture
def db(tmp_path):
    return DatabaseManager(str(tmp_path / "test.db"))


def test_company_lookup_and_sector_peers():
    assert get_company_name("aapl") == "Apple Inc"
    assert get_company_name_abbr("AAPL") != "AAPL"
    peers = get_sector_peers("AAPL")
    assert "MSFT" in peers and "AAPL" not in peers


def test_short_tickers_only_match_as_whole_words():
    assert not mentions_company("Stocks climb after all banks met targets", "ALL", "Allstate")
    assert not mentions_company("Stocks climb after all banks met targets", "C", "Citigroup")
    assert mentions_company("Citigroup beats estimates", "C", "Citigroup")
    assert mentions_company("Citi (NYSE: C) beats estimates", "C", "Citigroup")


def test_market_session_columns_are_not_swapped(db):
    db.insert_market_features_batch([MarketFeatures(timestamp=datetime(2024, 1, 2), pre_market_sentiment=0.1,
                                                    market_hours_sentiment=0.2, after_market_sentiment=0.3)])
    row = db.get_market_features_data().iloc[0]
    assert (row["pre_market_sentiment"], row["market_hours_sentiment"], row["after_market_sentiment"]) == (0.1, 0.2, 0.3)


def test_forward_return_helper_has_the_right_value():
    out = calculate_returns(pd.Series([100.0, 110.0, 99.0]), periods=[1])
    np.testing.assert_allclose(out["return_1d_forward"].iloc[:2], [0.10, -0.10])


def test_single_article_is_one_per_hour():
    assert NewsUtils.calculate_news_flow_intensity(pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-02")]})) == 1.0


def test_market_features_keep_mixed_timestamps_and_weight_newest_most():
    saved = []
    db = Mock()
    db.insert_market_features_batch.side_effect = lambda f: saved.extend(f) or len(f)
    manager = MarketSentimentManager(Config(), logging.getLogger("test"), db, Mock())
    # Newest first, as the database returns it; one source has a UTC offset and one has none
    news = pd.DataFrame({"timestamp": ["2024-01-02T15:30:00+00:00", "2024-01-02T14:10:00"],
                         "sentiment_score": [1.0, -1.0], "source": ["a", "b"]})
    manager._create_market_features(news, window_size=24)
    assert saved[-1].market_news_volume == 2
    assert saved[-1].market_sentiment_momentum > 0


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


def fill_db(db, days=40):
    rng = np.random.default_rng(0)
    prices, feats = [], []
    for symbol in ("AAPL", "JPM"):
        for day in pd.bdate_range("2024-01-02", periods=days):
            for hour in range(10, 16):
                price = float(100 + rng.normal())
                ts = (day + pd.Timedelta(hours=hour)).to_pydatetime()
                prices.append(StockData(ts, symbol, price, price, price, price, 1, price))
                feats.append(SentimentFeatures(ts.replace(tzinfo=timezone.utc), symbol, float(rng.normal())))
    db.insert_stock_data_batch(prices)
    db.insert_sentiment_features_batch(feats)


def small_config(db):
    cfg = Config()
    cfg.DATABASE_PATH = db.db_path
    cfg.MODEL_CONFIGS = copy.deepcopy(Config.MODEL_CONFIGS)
    cfg.MODEL_CONFIGS["data"]["lookback"] = 30
    return cfg


def last_rows(ds):
    return ds.df.iloc[[start + ds.L - 1 for start in ds.index]]


def test_splits_do_not_share_labels_and_short_windows_still_have_samples(db, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fill_db(db)
    dm = WalkForwardDataModule(small_config(db))
    dm.setup()
    dm.prepare_data()
    days = pd.to_datetime(np.sort(dm.df_processed["timestamp"].unique()))
    train_end, val_end, test_end = days[120], days[165], days[-1]  # val and test are ~7 days; lookback is 5 days
    dm.setup_splits(train_end, val_end, test_end)
    train, val, test = (last_rows(d) for d in (dm.ds_train, dm.ds_val, dm.ds_test))
    assert (train["label_end"] <= train_end).all()
    assert (val["timestamp"] > train_end).all() and (val["label_end"] <= val_end).all()
    assert (test["timestamp"] > val_end).all()
    assert len(test) == 2 * ((days > val_end) & (days <= test_end)).sum()  # every bar, both symbols


def test_missing_indicators_survive_in_base_data_module(db, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fill_db(db)
    dm = TFTDataModule(small_config(db))
    dm.setup()
    dm.prepare_data()
    # Only some price bars have a feature within the hour before them
    assert 0 < dm.ds_test.df["sentiment_score_is_missing"].mean() < 1


def test_fine_tune_config_does_not_change_the_base_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config()
    cfg.MODEL_CONFIGS = copy.deepcopy(Config.MODEL_CONFIGS)
    trainer = WalkForwardTrainer(cfg)
    before = copy.deepcopy(cfg.MODEL_CONFIGS)
    rates = [trainer.get_fine_tune_config(cfg).MODEL_CONFIGS["training"]["learning_rate"] for _ in range(3)]
    assert cfg.MODEL_CONFIGS == before
    assert rates == [before["training"]["learning_rate"] * 0.1] * 3
