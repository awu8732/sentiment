import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.config import Config
from config.symbols import get_symbol_sector
from src.utils.logger import setup_logging
from src.tft.modules.tft_data_module import TFTDataModule
from src.tft.data_loaders.tft_dataset import TFTDataset
from src.tft.helpers.utility import build_feature_frames, build_indices, compute_log_returns, merge_latest_features, purge_overlapping_labels, rolling_zscore_2, enhanced_ff_with_indicators
from src.data.database import DatabaseManager


class WalkForwardDataModule(TFTDataModule):
    """Extended DataModule for walk-forward training with custom time windows"""
    
    def __init__(self, config: Config, custom_start: str = None, custom_end: str = None):
        super().__init__(config)
        self.custom_start = custom_start
        self.custom_end = custom_end
        
    def prepare_data(self):
        """Prepare data with custom time windows for walk-forward"""
        # Use custom dates if provided, otherwise use config dates
        start_date = self.custom_start or self.cfg.MODEL_CONFIGS['data']['start_date']
        end_date = self.custom_end or self.cfg.MODEL_CONFIGS['data']['end_date']
        
        self.logger.info(f"Preparing data from {start_date} to {end_date}")
        
        # Load frames with custom time window
        sp, sf, mf, cf = build_feature_frames(
            db=self.db,
            start=start_date,
            end=end_date,
            exclude_cols={
                'sentiment': ['id', 'created_at'],
                'market': ['id', 'created_at'],
                'cross': ['id', 'created_at']
            },
        )
        
        # Compute targets from stock_prices
        sp = compute_log_returns(sp)
        
        # Merge engineered features
        df = sp[["timestamp", "symbol", "close", "logret_1d", "logret_5d", "label_end"]].copy()
        df = merge_latest_features(df, sf, by="symbol")
        df = merge_latest_features(df, cf, by="symbol")
        df = merge_latest_features(df, mf)

        # Feature selection: drop non-features
        drop_cols = ["id", "created_at", "close"]
        df = df.drop(columns=drop_cols, errors="ignore")
        
        # Static columns with embeddings
        static_cols = []
        if "sector" in df.columns:
            df["sector"] = df["symbol"].map(get_symbol_sector)  # fixed per symbol, so never missing
            df["sector_cat"] = df["sector"].astype("category").cat.codes.astype(np.int64)
            static_cols.append("sector_cat")
        if "market_sentiment_regime" in df.columns:
            df["market_regime_cat"] = df["market_sentiment_regime"].astype("category").cat.codes.astype(np.int64)
            static_cols.append("market_regime_cat")

        # Build missingness & time-since-last-seen
        engineered_cols = [c for c in df.columns if c not in (
            ["timestamp", "symbol", "logret_1d", "logret_5d", "label_end", "sector", "sector_cat", "market_sentiment_regime", "market_regime_cat"])]
        numeric_engineered = [c for c in engineered_cols if pd.api.types.is_numeric_dtype(df[c])]
        
        # Forward-fill by symbol
        df = df.sort_values(["symbol", "timestamp"]).copy()
        df = enhanced_ff_with_indicators(df, ["symbol"], numeric_engineered)

        # Normalization (rolling z-score) per symbol
        df = rolling_zscore_2(df, group_col="symbol", cols=numeric_engineered, win=252)

        # Build feature matrix
        feature_cols = numeric_engineered + [f"{c}_is_missing" for c in numeric_engineered] + [f"{c}_since_last" for c in numeric_engineered] + static_cols

        # Clean and prepare final dataset
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.dropna(subset=["logret_1d", "logret_5d"])
        
        # Store processed data
        self.df_processed = df
        self.feature_cols = feature_cols
        self.static_cols = static_cols
        self.numeric_engineered = numeric_engineered
        self.static_dim = len(static_cols)
        self.input_dim = len(feature_cols)
        self.horizons = [1, 5]
        self.target_map = {1: "logret_1d", 5: "logret_5d"}
        
        self.logger.info(f"Data prepared: {len(df)} samples, {len(feature_cols)} features")
        
    def setup_splits(self, train_end: pd.Timestamp, val_end: pd.Timestamp, test_end: pd.Timestamp):
        """Setup train/val/test splits with custom time boundaries"""
        df = self.df_processed
        
        # Time-based splits. Each frame keeps its earlier history so windows have a full lookback;
        # build_indices picks only the windows that END inside the split.
        df_train = purge_overlapping_labels(df, train_end).copy()
        df_val = purge_overlapping_labels(df, val_end).copy()
        df_test = df[df["timestamp"] <= test_end].copy()
        
        # Build datasets
        lookback = self.cfg.MODEL_CONFIGS["data"]["lookback"]
        
        train_indices = build_indices(df_train, train_end, lookback) if len(df_train) > 0 else []
        val_indices = build_indices(df_val, val_end, lookback, start_time=train_end) if len(df_val) > 0 else []
        test_indices = build_indices(df_test, test_end, lookback, start_time=val_end) if len(df_test) > 0 else []
        
        self.ds_train = TFTDataset(
            df_seq=df_train,
            lookback=lookback,
            horizons_steps={1: 1, 5: 5},
            feature_cols=self.feature_cols,
            static_cols=self.static_cols,
            target_map=self.target_map,
            index_map={i: i for i in train_indices}
        ) if train_indices else None
        
        self.ds_val = TFTDataset(
            df_seq=df_val,
            lookback=lookback,
            horizons_steps={1: 1, 5: 5},
            feature_cols=self.feature_cols,
            static_cols=self.static_cols,
            target_map=self.target_map,
            index_map={i: i for i in val_indices}
        ) if val_indices else None
        
        self.ds_test = TFTDataset(
            df_seq=df_test,
            lookback=lookback,
            horizons_steps={1: 1, 5: 5},
            feature_cols=self.feature_cols,
            static_cols=self.static_cols,
            target_map=self.target_map,
            index_map={i: i for i in test_indices}
        ) if test_indices else None
        
        # Store split info
        self.t_split = {
            "train_end": train_end, 
            "val_end": val_end, 
            "test_end": test_end
        }
        
        self.logger.info(f"Dataset indices: Train={len(train_indices)}, Val={len(val_indices)}, Test={len(test_indices)}")
