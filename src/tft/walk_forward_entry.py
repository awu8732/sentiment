"""
Temporal Fusion Transformer (TFT) template
- DataModule (SQLite via DatabaseManager)
- Model skeleton (TFT-ish: variable selection, GRN blocks, temporal attention)
- Loss (MSE + optional Huber)
- Walk-forward loop (time-aware 70/15/15 + monthly refit/fine-tune)

Notes you confirmed:
1) Per-asset targets, log returns over 1d and 5d.
2) Hourly modeling cadence.
3) Use engineered features only for inputs: sentiment_features, market_features, cross_symbol_features.
   Exclude obvious non-features like: id, timestamp, symbol, url/title/etc.
4) Forward-fill with missingness indicators + time-since-last-seen.
5) Rolling z-score per symbol for features; do not normalize volumes/levels you care to keep (we exclude raw price-based inputs anyway).
6) Splits: 70/15/15; walk-forward with monthly step; default = refit (full retrain) with option to fine-tune.
7) Loss: choose MSE or Huber (configurable).
8) Evaluation adds correlation, directional accuracy, basic portfolio aggregation.

You will need your own Config class (from config.config import Config),
and logger setup (from logger import setup_logging), and DatabaseManager (database.DatabaseManager).
"""

from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd

import torch
import pytorch_lightning as pl
from pytorch_lightning.utilities.types import EVAL_DATALOADERS

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.config import Config
from src.utils.logger import setup_logging
from src.tft.arch.tft_model import TFTModel
from src.tft.data_loaders import TFTDataModule
from src.tft.helpers.debug_training import debug_training_data

from pytorch_lightning.callbacks import TQDMProgressBar

class MyProgressBar(TQDMProgressBar):
    def __init__(self, refresh_rate=50):
        super().__init__(refresh_rate=refresh_rate)

# -----------------------------
# Walk-forward training
# -----------------------------

def walk_forward_train(config: Config):
    logger = setup_logging(config)
    dm = TFTDataModule(config)
    dm.setup()
    dm.prepare_data()

    model = TFTModel(input_dim=dm.input_dim, static_dim=dm.static_dim, horizons=dm.horizons, config=config)
    callbacks = [
        pl.callbacks.ModelCheckpoint(monitor="val_loss", save_top_k=1, mode="min"),
        pl.callbacks.EarlyStopping(monitor="val_loss", patience=5, mode="min"),
    ]

    trainer = pl.Trainer(
        max_epochs = config.MODEL_CONFIGS.get("training", {}).get("epochs", 15),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        #accelerator="cpu",
        devices=1,
        precision=16 if config.MODEL_CONFIGS['training']["amp"] else 32,
        #callbacks=callbacks + [MyProgressBar(refresh_rate=50)],
        callbacks=callbacks,
        log_every_n_steps=50,
    )

    # Single 70/15/15 fit
    trainer.fit(model, dm)
    trainer.test(model, dataloaders=dm.test_dataloader())

    # Monthly walk-forward (refit by default)
    if getattr(config, "DO_WALK_FORWARD", True):
        all_months = pd.date_range(dm.t_split["val_end"], dm.t_split["test_end"], freq="M")
        for i, month_end in enumerate(all_months):
            logger.info(f"Walk-forward step {i+1}/{len(all_months)} up to {month_end.date()}")
            # In a full implementation, rebuild dm for [train..month_end] windows.
            # Here we simply fine-tune or refit as configured (placeholder).
            if config.MODEL_CONFIGS["training"]["refit"]:
                model = TFTModel(input_dim=dm.input_dim, static_dim=dm.static_dim, horizons=dm.horizons, config=config)
                trainer.fit(model, dm)
            else:
                trainer.fit(model, dm)
            trainer.validate(model, dataloaders=dm.val_dataloader())

    return model

# -----------------------------
# Entry point example
# -----------------------------
if __name__ == "__main__":
    cfg = Config()
    setup_logging(cfg)
    #print(debug_training_data(cfg))
    model = walk_forward_train(cfg)
