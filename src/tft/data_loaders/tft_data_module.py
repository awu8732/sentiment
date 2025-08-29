import numpy as np
import pandas as pd
import pytorch_lightning as pl
from typing import Dict, List, Optional
from torch.utils.data import  DataLoader

from config.config import Config
from src.utils.logger import setup_logging
from src.data.database import DatabaseManager
from src.tft.data_loaders.tft_dataset import TFTDataset
from src.tft.utility import build_feature_frames, compute_log_returns, rolling_zscore

class TFTDataModule(pl.LightningDataModule):
    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.db = DatabaseManager(config.DATABASE_PATH)
        self.logger = setup_logging(config)

    def prepare_data(self):
        pass

    def setup(self, stage: Optional[str] = None):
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
        df = sp[["timestamp", "symbol", "close", "logret_1d", "logret_5d"]].copy()
        df = df.merge(sf, on=["timestamp", "symbol"], how="left")
        df = df.merge(cf, on=["timestamp", "symbol"], how="left")
        df = df.merge(mf, on=["timestamp"], how="left")

        # Feature selection: drop non-features
        drop_cols = ["id", "created_at", "close"]
        base_cols = [c for c in df.columns if c not in drop_cols]
        # Identify static columns (e.g., sector -> one-hot or category embedding)
        if "sector" in df.columns:
            df["sector_cat"] = df["sector"].astype("category").cat.codes.astype(np.int64)
            static_cols = ["sector_cat"]
        else:
            static_cols = []

        # Build missingness & time-since-last-seen on engineered numeric columns
        engineered_cols = [c for c in df.columns if c not in (
            ["timestamp", "symbol", "logret_1d", "logret_5d", "sector", "sector_cat"])]
        numeric_engineered = [c for c in engineered_cols if pd.api.types.is_numeric_dtype(df[c])]
        df = df.sort_values(["symbol", "timestamp"]).copy()
        # Forward-fill by symbol
        df[numeric_engineered] = df.groupby("symbol")[numeric_engineered].ffill()
        # Add missing indicators
        for c in numeric_engineered:
            ind = df[c].isna().astype(np.float32)
            df[f"{c}_is_missing"] = ind
        # Fill remaining NaNs with 0 after indicators added
        df[numeric_engineered] = df[numeric_engineered].fillna(0.0)

        # Normalization (rolling z-score) per symbol on engineered features
        df = rolling_zscore(df, group_col="symbol", cols=numeric_engineered, win=252)

        # Build feature matrix
        feature_cols = numeric_engineered + [f"{c}_is_missing" for c in numeric_engineered]

        # Indexable sequences per symbol
        df["timestamp"] = pd.to_datetime(df["timestamp"])  # ensure dtype
        df = df.dropna(subset=["logret_1d", "logret_5d"])  # need targets

        # Map horizons to target columns
        target_map = {1: "logret_1d", 5: "logret_5d"}

        # Build rolling windows (L) indices for train/val/test based on 70/15/15 by time
        all_times = df["timestamp"].sort_values().unique()
        n = len(all_times)
        t1 = all_times[int(0.70 * n)]
        t2 = all_times[int(0.85 * n)]
        self.t_split = {"train_end": t1, "val_end": t2, "test_end": all_times[-1]}

        # Helper to make indices where a full lookback exists within split
        def build_indices(frame: pd.DataFrame, end_time: pd.Timestamp) -> List[int]:
            frame = frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
            starts: List[int] = []
            L = self.cfg.MODEL_CONFIGS['data']["lookback"]
            for sym, grp in frame.groupby("symbol"):
                idxs = grp.index.values
                # only consider indices where end index < end_time
                valid = grp[grp["timestamp"] <= end_time].index.values
                valid = valid[valid - idxs.min() + 1 >= L]  # ensure we have L lookback
                # store window starts
                for i in valid:
                    starts.append(i - L + 1)
            return starts

        df_train = df[df["timestamp"] <= t1].copy()
        df_val = df[(df["timestamp"] > t1) & (df["timestamp"] <= t2)].copy()
        df_test = df[df["timestamp"] > t2].copy()

        print("////////// NaN & Inf Data Check ///////////////////")
        print(df[feature_cols + list(target_map.values())].isna().sum())
        print((df[feature_cols + list(target_map.values())] == np.inf).sum())

        self.ds_train = TFTDataset(
            df_seq=df_train,
            lookback=self.cfg.MODEL_CONFIGS["data"]["lookback"],
            horizons_steps={1: 1, 5: 5},  # not used directly; targets are daily computed
            feature_cols=feature_cols,
            static_cols=static_cols,
            target_map=target_map,
            index_map={i: i for i in build_indices(df_train, t1)}
        )
        self.ds_val = TFTDataset(
            df_seq=df_val,
            lookback=self.cfg.MODEL_CONFIGS["data"]["lookback"],
            horizons_steps={1: 1, 5: 5},
            feature_cols=feature_cols,
            static_cols=static_cols,
            target_map=target_map,
            index_map={i: i for i in build_indices(df_val, t2)}
        )
        self.ds_test = TFTDataset(
            df_seq=df_test,
            lookback=self.cfg.MODEL_CONFIGS["data"]["lookback"],
            horizons_steps={1: 1, 5: 5},
            feature_cols=feature_cols,
            static_cols=static_cols,
            target_map=target_map,
            index_map={i: i for i in build_indices(df_test, all_times[-1])}
        )

        self.feature_cols = feature_cols
        self.static_dim = len(static_cols)
        self.input_dim = len(feature_cols)
        self.horizons = [1, 5]

    # Lightning hooks
    def train_dataloader(self):
        return DataLoader(self.ds_train, 
                          batch_size=self.cfg.MODEL_CONFIGS['training']["batch_size"], 
                          num_workers=self.cfg.MODEL_CONFIGS['training']["num_workers"], 
                          shuffle=True, 
                          drop_last=True)

    def val_dataloader(self):
        return DataLoader(self.ds_val, 
                          batch_size=self.cfg.MODEL_CONFIGS['training']["batch_size"],  
                          num_workers=self.cfg.MODEL_CONFIGS['training']["num_workers"],
                          shuffle=False)

    def test_dataloader(self):
        return DataLoader(self.ds_test, 
                          batch_size=self.cfg.MODEL_CONFIGS['training']["batch_size"],  
                          num_workers=self.cfg.MODEL_CONFIGS['training']["num_workers"],
                          shuffle=False)
