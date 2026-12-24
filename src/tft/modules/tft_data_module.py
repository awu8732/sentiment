import math
import numpy as np
import pandas as pd
import pytorch_lightning as pl
from typing import Dict, List, Optional
from torch.utils.data import  DataLoader

from config.config import Config
from config.symbols import get_symbol_sector
from src.utils.logger import setup_logging
from src.data.database import DatabaseManager
from src.tft.data_loaders.tft_dataset import TFTDataset
from src.tft.helpers.utility import build_feature_frames, build_indices, compute_log_returns, merge_latest_features, purge_overlapping_labels, rolling_zscore_2, enhanced_ff_with_indicators

class TFTDataModule(pl.LightningDataModule):
    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.db = None
        self.logger = None

    def setup(self, stage: Optional[str] = None):
        if self.db is None:
            self.db = DatabaseManager(self.cfg.DATABASE_PATH)
        if self.logger is None:
            self.logger = setup_logging(self.cfg)

    def prepare_data(self):
        # Load frames
        sp, sf, mf, cf = build_feature_frames(
            db=self.db,
            start=self.cfg.MODEL_CONFIGS['data']['start_date'],
            end=self.cfg.MODEL_CONFIGS['data']['end_date'],
            exclude_cols={
                'sentiment': ['id', 'created_at'],
                'market': ['id', 'created_at'],
                'cross': ['id', 'created_at']
            },
        )
        # Compute targets from stock_prices
        sp = compute_log_returns(sp)
        # Merge engineered features (left-join on timestamp & symbol where applicable)
        df = sp[["timestamp", "symbol", "close", "logret_1d", "logret_5d", "label_end"]].copy()
        df = merge_latest_features(df, sf, by="symbol")
        df = merge_latest_features(df, cf, by="symbol")
        df = merge_latest_features(df, mf)

        # Feature selection: drop non-features
        drop_cols = ["id", "created_at", "close"]
        df = df.drop(columns=drop_cols, errors="ignore")
        # Identify static columns (e.g., sector -> one-hot or category embedding)
        static_cols = []
        if "sector" in df.columns:
            df["sector"] = df["symbol"].map(get_symbol_sector)  # fixed per symbol, so never missing
            df["sector_cat"] = df["sector"].astype("category").cat.codes.astype(np.int64)
            static_cols.append("sector_cat")
        if "market_sentiment_regime" in df.columns:
            df["market_regime_cat"] = df["market_sentiment_regime"].astype("category").cat.codes.astype(np.int64)
            static_cols.append("market_regime_cat")

        # Build missingness & time-since-last-seen on engineered numeric columns
        engineered_cols = [c for c in df.columns if c not in (
            ["timestamp", "symbol", "logret_1d", "logret_5d", "label_end", "sector", "sector_cat"])]
        numeric_engineered = [c for c in engineered_cols if pd.api.types.is_numeric_dtype(df[c])]
        
        # Forward-fill by symbol
        df = df.sort_values(["symbol", "timestamp"]).copy()
        df = enhanced_ff_with_indicators(df, ["symbol"], numeric_engineered)

        # Add missing indicators
        for c in numeric_engineered:
            ind = df[c].isna().astype(np.float32)
            df[f"{c}_is_missing"] = ind
        # Fill remaining NaNs with 0 after indicators added
        df[numeric_engineered] = df[numeric_engineered].fillna(0.0)

        # Normalization (rolling z-score) per symbol on engineered features
        df = rolling_zscore_2(df, group_col="symbol", cols=numeric_engineered, win=252)

        # Build feature matrix
        feature_cols = numeric_engineered + [f"{c}_is_missing" for c in numeric_engineered] + static_cols

        # Indexable sequences per symbol
        df["timestamp"] = pd.to_datetime(df["timestamp"])  # ensure dtype
        df = df.dropna(subset=["logret_1d", "logret_5d"])  # need targets
        # Map horizons to target columns
        target_map = {1: "logret_1d", 5: "logret_5d"}

        # Get split configuration
        split_config = self.cfg.MODEL_CONFIGS['data']['split']
        train_frac = split_config['train']
        val_frac = split_config['val']
        test_frac = split_config['test']
        min_timestamps = split_config['min_timestamps']

        # Build rolling windows (L) indices for train/val/test based on 70/15/15 by time
        all_times = df["timestamp"].sort_values().unique()
        n = len(all_times)

        # Safety check
        if n < min_timestamps:
            raise ValueError(f"Insufficient data: only {n} timestamps available")
        
        if not math.isclose(train_frac + val_frac + test_frac, 1.0, rel_tol=1e-6):
            raise ValueError(
                f"Split config does not sum to 1: train={train_frac}, val={val_frac}, test={test_frac}"
            )
        
        # Compute split indices using config fractions
        train_end_idx = int(train_frac * n)
        val_end_idx = int((train_frac + val_frac) * n)

        # Determine timestamp boundaries
        t1 = all_times[train_end_idx]
        t2 = all_times[val_end_idx]
        t3 = all_times[-1]

        self.t_split = {"train_end": t1, "val_end": t2, "test_end": t3}

        # Split the dataframe. Each frame keeps its earlier history so windows have a full lookback;
        # build_indices picks only the windows that END inside the split.
        df_train = purge_overlapping_labels(df, t1).copy()
        df_val = purge_overlapping_labels(df, t2).copy()
        df_test = df.copy()

        self.logger.info(
            f"Data split: Train until {t1.date()}, Val until {t2.date()}, Test until {t3.date()}"
        )

        self.ds_train = TFTDataset(
            df_seq=df_train,
            lookback=self.cfg.MODEL_CONFIGS["data"]["lookback"],
            horizons_steps={1: 1, 5: 5},  # not used directly; targets are daily computed
            feature_cols=feature_cols,
            static_cols=static_cols,
            target_map=target_map,
            index_map={i: i for i in build_indices(df_train, t1, self.cfg.MODEL_CONFIGS["data"]["lookback"])}
        )
        self.ds_val = TFTDataset(
            df_seq=df_val,
            lookback=self.cfg.MODEL_CONFIGS["data"]["lookback"],
            horizons_steps={1: 1, 5: 5},
            feature_cols=feature_cols,
            static_cols=static_cols,
            target_map=target_map,
            index_map={i: i for i in build_indices(df_val, t2, self.cfg.MODEL_CONFIGS["data"]["lookback"], start_time=t1)}
        )
        self.ds_test = TFTDataset(
            df_seq=df_test,
            lookback=self.cfg.MODEL_CONFIGS["data"]["lookback"],
            horizons_steps={1: 1, 5: 5},
            feature_cols=feature_cols,
            static_cols=static_cols,
            target_map=target_map,
            index_map={i: i for i in build_indices(df_test, t3, self.cfg.MODEL_CONFIGS["data"]["lookback"], start_time=t2)}
        )

        self.feature_cols = feature_cols
        self.static_dim = len(static_cols)
        self.input_dim = len(feature_cols)
        self.horizons = [1, 5]

    # Lightning hooks
    def train_dataloader(self):
        return DataLoader(self.ds_train, 
                          batch_size=self.cfg.MODEL_CONFIGS['training']["batch_size"], 
                          #num_workers=self.cfg.MODEL_CONFIGS['training']["num_workers"],
                          persistent_workers=True, 
                          num_workers=3,
                          shuffle=True, 
                          pin_memory=True,
                          drop_last=True)

    def val_dataloader(self):
        return DataLoader(self.ds_val, 
                          batch_size=self.cfg.MODEL_CONFIGS['training']["batch_size"],  
                          #num_workers=self.cfg.MODEL_CONFIGS['training']["num_workers"], 
                          persistent_workers=True,
                          num_workers=2,
                          pin_memory=True,
                          shuffle=False)

    def test_dataloader(self):
        return DataLoader(self.ds_test, 
                          batch_size=self.cfg.MODEL_CONFIGS['training']["batch_size"],  
                          #num_workers=self.cfg.MODEL_CONFIGS['training']["num_workers"], 
                          persistent_workers=True,
                          num_workers=2,
                          pin_memory=True,
                          shuffle=False)
