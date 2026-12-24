import copy
import os
import sys
import math
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import pickle

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.config import Config
from src.utils.logger import setup_logging
from src.tft.arch.tft_model import TFTModel
from src.tft.modules.walk_forward_data_module import WalkForwardDataModule

class WalkForwardTrainer:
    """Manages walk-forward training with proper time window management"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logging(config)
        self.results = []
        
    def evaluate_predictions(self, model: TFTModel, dataloader: DataLoader,
                            split_name: str) -> Dict:
        """Comprehensive evaluation including correlation and directional accuracy"""
        if dataloader is None or len(dataloader.dataset) == 0:
            return {}
            
        model.eval()
        device = next(model.parameters()).device
        all_preds = []
        all_targets = []

        with torch.inference_mode():
            for batch in dataloader:
                x, static, y = [t.to(device) for t in batch]
                yhat = model(x, static)
                all_preds.append(yhat)
                all_targets.append(y)

        if not all_preds:
            return {}

        preds = torch.cat(all_preds, dim=0)    # [N, H], still on GPU
        targets = torch.cat(all_targets, dim=0)

        results = {}
        horizon_names = ["1d", "5d"]

        for i, horizon in enumerate(horizon_names):
            pred_h = preds[:, i]
            target_h = targets[:, i]

            # Mask invalid values (NaN/inf)
            valid_mask = ~(torch.isnan(pred_h) | torch.isnan(target_h) |
                        torch.isinf(pred_h) | torch.isinf(target_h))
            if valid_mask.sum() == 0:
                continue

            pred_clean = pred_h[valid_mask]
            target_clean = target_h[valid_mask]

            # Correlation (Pearson)
            if pred_clean.numel() > 1:
                corr_matrix = torch.corrcoef(torch.stack([pred_clean, target_clean]))
                correlation = corr_matrix[0, 1].item()
            else:
                correlation = 0.0

            # Directional accuracy
            pred_sign = torch.sign(pred_clean)
            target_sign = torch.sign(target_clean)
            dir_accuracy = (pred_sign == target_sign).float().mean().item()

            # Loss metrics
            mse = torch.mean((pred_clean - target_clean) ** 2).item()
            mae = torch.mean(torch.abs(pred_clean - target_clean)).item()

            # Portfolio metrics (equal-weighted return)
            weights = torch.sign(pred_clean) 
            portfolio_return = (weights * target_clean).mean().item()

            simple_ret = np.exp(portfolio_return) - 1

            results[f"{split_name}_{horizon}_corr"] = correlation
            results[f"{split_name}_{horizon}_dir_acc"] = dir_accuracy
            # Baseline: accuracy of always predicting "up" on the same samples
            results[f"{split_name}_{horizon}_always_up_acc"] = (target_clean > 0).float().mean().item()
            results[f"{split_name}_{horizon}_n"] = int(target_clean.numel())
            results[f"{split_name}_{horizon}_mse"] = mse
            results[f"{split_name}_{horizon}_mae"] = mae
            results[f"{split_name}_{horizon}_portfolio_ret"] = portfolio_return
            results[f"{split_name}_{horizon}_simple_ret"] = simple_ret

        return results

    @staticmethod
    def _load_best_weights(model: TFTModel, trainer: pl.Trainer) -> None:
        """Use the checkpoint with the lowest val_loss, not whatever the last epoch left behind"""
        best_path = trainer.checkpoint_callback.best_model_path
        if best_path:
            checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["state_dict"])

    def create_fine_tuning_model(self, base_model: TFTModel, config: Config, 
                                 lr_scale: float = 0.1, n_unfreeze_blocks: int = 2) -> TFTModel:
        """Create model for fine-tuning with frozen layers and reduced LR"""
        # Create new model with same architecture
        new_model = TFTModel(
            input_dim=base_model.hparams.input_dim,
            static_dim=base_model.hparams.static_dim,
            horizons=base_model.hparams.horizons,
            config=config
        )
        
        # Load state dict from base model
        new_model.load_state_dict(base_model.state_dict())
        
        # # Freeze variable selection layers
        for param in new_model.var_select.parameters():
            param.requires_grad = False
            
        # Freeze all but last n_unfreeze_blocks
        n_blocks = len(new_model.temporal_blocks)
        for i, block in enumerate(new_model.temporal_blocks):
            if i < n_blocks - n_unfreeze_blocks:
                for param in block.parameters():
                    param.requires_grad = False
        
        # Keep static processing and heads trainable
        trainable_params = sum(p.numel() for p in new_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in new_model.parameters())
        
        self.logger.info(f"Fine-tuning mode: {trainable_params}/{total_params} parameters trainable "
                        f"({100*trainable_params/total_params:.1f}%)")
        return new_model
    
    def get_fine_tune_config(self, base_config: Config) -> Config:
        """Create config for fine-tuning with reduced learning rate"""
        # Create a copy of config for fine-tuning
        ft_config = Config()
        # Deep copy: a shallow one would shrink the shared base learning rate on every step
        ft_config.MODEL_CONFIGS = copy.deepcopy(base_config.MODEL_CONFIGS)
        ft_config.DATABASE_PATH = base_config.DATABASE_PATH
        
        # Reduce learning rate and epochs for fine-tuning
        ft_config.MODEL_CONFIGS["training"]["learning_rate"] *= 0.1
        ft_config.MODEL_CONFIGS["training"]["epochs"] = max(3, base_config.MODEL_CONFIGS["training"]["epochs"] // 3)
        
        return ft_config
    
    def walk_forward_train(self) -> Dict:
        """Main walk-forward training loop"""
        self.logger.info("Starting walk-forward training")
        
        # Initial data module for determining time ranges
        initial_dm = WalkForwardDataModule(self.config)
        initial_dm.setup()
        initial_dm.prepare_data()
        
        # Get split configuration
        split_config = self.config.MODEL_CONFIGS['data']['split']
        train_frac = split_config['train']
        val_frac = split_config['val']
        test_frac = split_config['test']
        min_timestamps = split_config['min_timestamps']

        # Get all unique timestamps
        all_times = pd.to_datetime(initial_dm.df_processed["timestamp"]).sort_values().unique()
        n_times = len(all_times)

        # Safety checks
        if n_times < min_timestamps:
            raise ValueError(f"Insufficient data: only {n_times} timestamps available")
        if not math.isclose(train_frac + val_frac + test_frac, 1.0, rel_tol=1e-6):
            raise ValueError(
                f"Split config does not sum to 1: train={train_frac}, val={val_frac}, test={test_frac}"
            )

        # Compute split indices
        train_end_idx = int(train_frac * n_times)
        val_end_idx = int((train_frac + val_frac) * n_times)

        # Determine split timestamps
        initial_train_end = all_times[train_end_idx]
        initial_val_end = all_times[val_end_idx]
        initial_test_end = all_times[-1]
        # Logging
        self.logger.info(
            f"Initial split: Train until {initial_train_end.date()}, "
            f"Val until {initial_val_end.date()}, Test until {initial_test_end.date()}"
        )
        # ========================
        # Initial Model Training
        # ========================
        self.logger.info(
            f"Training initial model on {int(train_frac * 100)}/{int(val_frac * 100)}/{int(test_frac * 100)} split"
        )
        
        # Setup initial data module
        initial_dm.setup_splits(initial_train_end, initial_val_end, initial_test_end)
        
        # Create and train initial model
        model = TFTModel(
            input_dim=initial_dm.input_dim,
            static_dim=initial_dm.static_dim,
            horizons=initial_dm.horizons,
            config=self.config
        )
        
        callbacks = [
            ModelCheckpoint(monitor="val_loss", save_top_k=1, mode="min", 
                          filename="initial-{epoch:02d}-{val_loss:.4f}"),
            EarlyStopping(monitor="val_loss", patience=5, mode="min"),
        ]
        
        trainer = pl.Trainer(
            max_epochs=self.config.MODEL_CONFIGS["training"]["epochs"],
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            precision=16 if self.config.MODEL_CONFIGS['training']["amp"] else 32,
            callbacks=callbacks,
            log_every_n_steps=self.config.MODEL_CONFIGS["training"]["log_interval"],
            enable_progress_bar=True,
        )
        
        # Initial training
        trainer.fit(model, initial_dm)
        self._load_best_weights(model, trainer)
        
        # Initial evaluation
        initial_results = self.evaluate_model(model, initial_dm, "initial")
        self.results.append({
            "step": 0,
            "type": "initial",
            "train_end": initial_train_end,
            "val_end": initial_val_end,
            "test_end": initial_test_end,
            **initial_results
        })
        
        # ========================
        # Walk-Forward Loop
        # ========================
        if not getattr(self.config, "DO_WALK_FORWARD", True):
            self.logger.info("Walk-forward disabled, returning initial model")
            return {"model": model, "results": self.results, "version": trainer.logger.version}
        
        # Generate monthly walk-forward windows
        walk_forward_dates = self.generate_walk_forward_dates(
            initial_val_end, initial_test_end
        )
        
        self.logger.info(f"Starting walk-forward with {len(walk_forward_dates)} steps")
        
        current_model = model
        
        for step, (wf_train_end, wf_val_end, wf_test_end) in enumerate(walk_forward_dates):
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"Walk-forward step {step+1}/{len(walk_forward_dates)}")
            self.logger.info(f"Train: {initial_dm.df_processed['timestamp'].min().date()} -> {wf_train_end.date()}")
            self.logger.info(f"Val: {wf_train_end.date()} -> {wf_val_end.date()}")
            self.logger.info(f"Test: {wf_val_end.date()} -> {wf_test_end.date()}")
            self.logger.info(f"{'='*60}")
            
            try:
                # Create new data module for this window. Load past wf_test_end so the last test
                # rows can get their forward returns; setup_splits keeps the splits apart.
                wf_dm = WalkForwardDataModule(
                    self.config,
                    custom_start=self.config.MODEL_CONFIGS['data']['start_date'],
                    custom_end=self.config.MODEL_CONFIGS['data']['end_date']
                )
                wf_dm.setup()
                wf_dm.prepare_data()
                wf_dm.setup_splits(wf_train_end, wf_val_end, wf_test_end)
                
                # Check if we have enough data
                if (wf_dm.ds_train is None or len(wf_dm.ds_train) == 0 or 
                    wf_dm.ds_val is None or len(wf_dm.ds_val) == 0):
                    self.logger.warning(f"Insufficient data for step {step+1}, skipping")
                    continue
                
                # DECIDE: Refit or Fine-tune
                if self.config.MODEL_CONFIGS["training"]["refit"]:
                    step_model = self._refit_model(wf_dm, step)
                    step_type = "refit"
                else:
                    step_model = self._fine_tune_model(current_model, wf_dm, step)
                    step_type = "fine_tune"
                
                # Evaluate on this window
                step_results = self.evaluate_model(step_model, wf_dm, f"step_{step+1}")
                
                # Store results
                self.results.append({
                    "step": step + 1,
                    "type": step_type,
                    "train_end": wf_train_end,
                    "val_end": wf_val_end,
                    "test_end": wf_test_end,
                    "train_samples": len(wf_dm.ds_train) if wf_dm.ds_train else 0,
                    "val_samples": len(wf_dm.ds_val) if wf_dm.ds_val else 0,
                    "test_samples": len(wf_dm.ds_test) if wf_dm.ds_test else 0,
                    **step_results
                })
                
                current_model = step_model
                
                # Log progress
                test_1d_corr = step_results.get('test_1d_corr', 0)
                test_5d_corr = step_results.get('test_5d_corr', 0)
                self.logger.info(f"Step {step+1} completed. Test correlations - 1d: {test_1d_corr:.4f}, 5d: {test_5d_corr:.4f}")
                
            except Exception as e:
                self.logger.exception(f"Error in walk-forward step {step+1}: {str(e)}")
                # Continue with next step rather than failing completely
                continue
            
        return {"model": current_model, "results": self.results, "version": trainer.logger.version}
    
    def _refit_model(self, dm: WalkForwardDataModule, step: int) -> TFTModel:
        """Refit model from scratch"""
        self.logger.info(f"Refitting model from scratch for step {step+1}")
        # Log dataset sizes
        train_samples = len(dm.train_dataloader().dataset)
        val_samples = len(dm.val_dataloader().dataset)
        test_samples = len(dm.test_dataloader().dataset)
        self.logger.info(f"Train samples: {train_samples}, Val samples: {val_samples}, Test samples: {test_samples}")

        # Adjust learning rate if dataset is small (on a copy, so it doesn't carry over to later steps)
        config = Config()
        config.MODEL_CONFIGS = copy.deepcopy(self.config.MODEL_CONFIGS)
        if train_samples < 5000:
            base_lr = config.MODEL_CONFIGS["training"]["learning_rate"]
            scaled_lr = base_lr * 0.25
            config.MODEL_CONFIGS["training"]["learning_rate"] = scaled_lr
            self.logger.info(f"Training dataset small, reducing LR: {base_lr} -> {scaled_lr}")

        model = TFTModel(
            input_dim=dm.input_dim,
            static_dim=dm.static_dim,
            horizons=dm.horizons,
            config=config
        )
        
        callbacks = [
            ModelCheckpoint(monitor="val_loss", save_top_k=1, mode="min",
                          filename=f"refit-step-{step+1}-{{epoch:02d}}-{{val_loss:.4f}}"),
            EarlyStopping(monitor="val_loss", patience=10, mode="min"),
        ]

        trainer = pl.Trainer(
            max_epochs=self.config.MODEL_CONFIGS["training"]["epochs"],
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            precision=32,   #16 if self.config.MODEL_CONFIGS['training']["amp"] else 32
            callbacks=callbacks,
            log_every_n_steps=self.config.MODEL_CONFIGS["training"]["log_interval"],
            enable_progress_bar=True,
        )
        
        trainer.fit(model, dm)
        self._load_best_weights(model, trainer)
        return model
    
    def _fine_tune_model(self, base_model: TFTModel, dm: WalkForwardDataModule, step: int) -> TFTModel:
        """Fine-tune existing model"""
        self.logger.info(f"Fine-tuning model for step {step+1}")
        
        # Create fine-tuning config
        ft_config = self.get_fine_tune_config(self.config)
        
        # Create fine-tuning model
        ft_model = self.create_fine_tuning_model(base_model, ft_config)
        
        callbacks = [
            ModelCheckpoint(monitor="val_loss", save_top_k=1, mode="min",
                          filename=f"finetune-step-{step+1}-{{epoch:02d}}-{{val_loss:.4f}}"),
            EarlyStopping(monitor="val_loss", patience=7, mode="min"),
        ]
        
        trainer = pl.Trainer(
            max_epochs=ft_config.MODEL_CONFIGS["training"]["epochs"],
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            precision=16 if ft_config.MODEL_CONFIGS['training']["amp"] else 32,
            callbacks=callbacks,
            log_every_n_steps=ft_config.MODEL_CONFIGS["training"]["log_interval"],
            enable_progress_bar=True,
        )
        
        trainer.fit(ft_model, dm)
        self._load_best_weights(ft_model, trainer)
        return ft_model
    
    def generate_walk_forward_dates(self, val_end: pd.Timestamp, 
                                  final_end: pd.Timestamp) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """Generate monthly walk-forward date ranges with growing windows"""
        dates = []
        current_date = val_end
        
        # Calculate step size (monthly)
        step_size = pd.DateOffset(months=1)
        val_duration = pd.DateOffset(days=15)  # 2-week validation window
        test_duration = pd.DateOffset(days=15)  # 2-week test window
        
        while current_date < final_end:
            # Growing window approach: train window keeps expanding
            wf_train_end = current_date
            wf_val_end = min(current_date + val_duration, final_end)
            wf_test_end = min(wf_val_end + test_duration, final_end)
            
            # Only add if we have meaningful test period
            if wf_test_end > wf_val_end and (wf_test_end - wf_val_end).days >= 7:
                dates.append((wf_train_end, wf_val_end, wf_test_end))
            
            # Move forward by step size
            current_date += step_size
            
        return dates
    
    def evaluate_model(self, model: TFTModel, dm: WalkForwardDataModule, prefix: str) -> Dict:
        """Evaluate model on all available splits"""
        results = {}
        # x.shape: torch.Size([512, 256, 80]), y.shape torch.Size([512, 2])

        # Evaluate on train set
        # if dm.ds_train is not None and len(dm.ds_train) > 0:
        #     train_results = self.evaluate_predictions(model, dm.train_dataloader(), "train")
        #     results.update(train_results)
        
        # Evaluate on validation set
        if dm.ds_val is not None and len(dm.ds_val) > 0:
            val_results = self.evaluate_predictions(model, dm.val_dataloader(), "val")
            results.update(val_results)
        
        # Evaluate on test set
        if dm.ds_test is not None and len(dm.ds_test) > 0:
            test_results = self.evaluate_predictions(model, dm.test_dataloader(), "test")
            results.update(test_results)
        
        return results
    
    def save_results(self, output_path: str = "walk_forward_results.pkl"):
        """Save walk-forward results"""
        results_df = pd.DataFrame(self.results)
        
        # Save as both pickle and CSV
        with open(output_path, 'wb') as f:
            pickle.dump(self.results, f)
        
        csv_path = output_path.replace('.pkl', '.csv')
        results_df.to_csv(csv_path, index=False)
        
        self.logger.info(f"Results saved to {output_path} and {csv_path}")
        
        # Log summary statistics
        self.print_results_summary(results_df)
        return results_df
    
    def print_results_summary(self, results_df: pd.DataFrame):
        """Print summary of walk-forward results"""
        self.logger.info("\n" + "="*80)
        self.logger.info("WALK-FORWARD RESULTS SUMMARY")
        self.logger.info("="*80)
        
        # Overall statistics
        for horizon in ["1d", "5d"]:
            self.logger.info(f"\n{horizon.upper()} HORIZON RESULTS:")
            for metric in ["corr", "dir_acc", "mse", "portfolio_ret", "simple_ret"]:
                col = f"test_{horizon}_{metric}"
                if col in results_df.columns:
                    values = results_df[col].dropna()
                    if len(values) > 0:
                        mean_val = values.mean()
                        std_val = values.std()
                        min_val = values.min()
                        max_val = values.max()
                        self.logger.info(f"  {metric:12}: {mean_val:7.4f} ± {std_val:6.4f} "
                                       f"[{min_val:7.4f}, {max_val:7.4f}]")
        
        # Performance over time trend
        if len(results_df) > 1:
            self.logger.info("\nPERFORMANCE TRENDS:")
            for horizon in ["1d", "5d"]:
                corr_col = f"test_{horizon}_corr"
                if corr_col in results_df.columns:
                    values = results_df[corr_col].dropna()
                    if len(values) >= 2:
                        first_val = values.iloc[0]
                        last_3_mean = values.tail(min(3, len(values))).mean()
                        trend = "improving" if last_3_mean > first_val else "declining"
                        self.logger.info(f"  {horizon} correlation: {first_val:.4f} -> {last_3_mean:.4f} ({trend})")
        
        # Model type breakdown
        refit_steps = len(results_df[results_df["type"] == "refit"])
        finetune_steps = len(results_df[results_df["type"] == "fine_tune"])
        self.logger.info(f"\nMODEL UPDATES: {refit_steps} refits, {finetune_steps} fine-tunes")