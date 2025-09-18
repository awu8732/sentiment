import os
import sys
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from typing import Sequence
from torch import nn, Tensor

from config.config import Config
from .grn import GatedResidualNetwork
from .temporal_attention import TemporalAttention
from .variable_selection import VariableSelection

class TFTModel(pl.LightningModule):
    def __init__(self, input_dim: int, static_dim: int, horizons: Sequence[int], config: Config = Config()):
        super().__init__()
        all_hparams = {
            "input_dim": input_dim,
            "static_dim": static_dim,
            "horizons": horizons,
            **config.MODEL_CONFIGS  # this flattens DO_WALK_FORWARD + MODEL_CONFIGS
        }
        self.save_hyperparameters(all_hparams)
        self.config = config

        D = config.MODEL_CONFIGS["architecture"]["d_model"]
        self.var_select = VariableSelection(input_dim, D)
        self.temporal_blocks = nn.ModuleList([TemporalAttention(D, 
                               config.MODEL_CONFIGS["architecture"]["n_heads"], 
                               config.MODEL_CONFIGS["architecture"]["dropout"]) for _ in range(config.MODEL_CONFIGS["architecture"]["n_layers"])])
        # Static context (optional)
        self.static_embed = nn.Embedding(512, D) if static_dim == 1 else (nn.Linear(static_dim, D) if static_dim > 0 else nn.Identity())
        self.static_gate = GatedResidualNetwork(D, D, D)
        # Output heads per horizon (point forecasts)
        self.heads = nn.ModuleDict({str(h): nn.Linear(D, 1) for h in horizons})
        self.loss_name = config.MODEL_CONFIGS["training"]["loss"]
        self.loss_ratio = config.MODEL_CONFIGS["training"]["loss_ratio"]
        self.log_interval = config.MODEL_CONFIGS["training"]["log_interval"]

        self.alpha = 0.2
        self.beta = 0.5
        self.gamma = 0.3

    def forward(self, x: Tensor, static: Tensor) -> Tensor:
        # x: [B, L, F]; static: [B, S]
        z = self.var_select(x)  # [B, L, D]
        for block in self.temporal_blocks:
            z = block(z)
        # use last time step for forecast context
        ctx = z[:, -1, :]  # [B, D]
        if isinstance(self.static_embed, nn.Embedding):
            if (static < 0).any():  # only warn if there are invalid indices
                print(f"Static min/max: {static.min().item()}/{static.max().item()}")
            static_safe = static.clone()
            static_safe[static_safe < 0] = 0
            static_ctx = self.static_embed(static_safe.long().squeeze(-1))
        elif isinstance(self.static_embed, nn.Linear):
            static_ctx = self.static_embed(static)
        else:
            static_ctx = torch.zeros_like(ctx)
        ctx = self.static_gate(ctx + static_ctx)
        outs = []
        for h, head in self.heads.items():
            outs.append(head(ctx))
        yhat = torch.cat(outs, dim=1)  # [B, H]
        return yhat
    
    def training_step(self, batch, batch_idx):
        x, static, y = batch
        if torch.isnan(x).any() or torch.isnan(y).any():
            print(f"\nNaNs detected in batch {batch_idx}")

        yhat = self(x, static)
        loss = self._loss(yhat, y)
        if torch.isnan(loss):
            print(f"NaN loss at batch {batch_idx}, yhat min/max: {yhat.min().item()}/{yhat.max().item()}, y min/max: {y.min().item()}/{y.max().item()}")
        
        # log every n batches
        if batch_idx % self.log_interval == 0:
            self.log("train_loss", loss, prog_bar=True)
            self.validate_batch_data(batch)
        return loss

    def validation_step(self, batch, batch_idx):
        x, static, y = batch
        yhat = self(x, static)
        loss = self._loss(yhat, y)
        self.log("val_loss", loss, prog_bar=True)
        # extra metrics
        with torch.no_grad():
            corr = self._corr(yhat, y)
            self.log("val_corr", corr)
        return {"val_loss": loss}

    def test_step(self, batch, batch_idx):
        x, static, y = batch
        yhat = self(x, static)
        loss = self._loss(yhat, y)
        self.log("test_loss", loss, prog_bar=True)
        with torch.no_grad():
            corr = self._corr(yhat, y)
            self.log("test_corr", corr)
        return {"test_loss": loss}

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), 
                                lr=self.config.MODEL_CONFIGS["training"]["learning_rate"],
                                weight_decay=self.config.MODEL_CONFIGS["training"]["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
        return {"optimizer": opt, "lr_scheduler": sched}

    def _loss(self, yhat: Tensor, y: Tensor) -> Tensor:
        if self.loss_name == "mse":
            return F.mse_loss(yhat, y)
        elif self.loss_name == "huber":
            return F.huber_loss(yhat, y, delta=1.0)
        
        # correlation loss
        yhat_c = yhat - yhat.mean(dim=0, keepdim=True)
        y_c = y - y.mean(dim=0, keepdim=True)
        num = (yhat_c * y_c).sum(dim=0)
        den = torch.sqrt(
            (yhat_c.pow(2).sum(dim=0) + 1e-9) * (y_c.pow(2).sum(dim=0) + 1e-9)
        )
        corr = num / den
        corr_loss = 1 - corr.mean()

        if self.loss_name == "corr":
            return corr_loss
        elif self.loss_name == "mse_corr":
            return self.loss_ratio * corr_loss + (1 - self.loss_ratio) * F.mse_loss(yhat, y)
        elif self.loss_name == "huber_corr":
            return self.loss_ratio * corr_loss + (1 - self.loss_ratio) * F.huber_loss(yhat, y, delta=1.0)
        elif self.loss_name == "portfolio_mix":
            # 1. Horizon-specific losses (separate 1d and 5d)
            # Assuming yhat and y have shape [batch_size, 2] where [:, 0] is 1d, [:, 1] is 5d
            yhat_1d, yhat_5d = yhat[:, 0], yhat[:, 1]
            y_1d, y_5d = y[:, 0], y[:, 1]
            
            # MSE loss for each horizon
            horizon_1d_loss = F.mse_loss(yhat_1d, y_1d)
            horizon_5d_loss = F.mse_loss(yhat_5d, y_5d)
            
            # Weighted combination of horizon losses (can adjust weights as needed)
            horizon_loss = 0.5 * horizon_1d_loss + 0.5 * horizon_5d_loss
            
            # 2. Directional accuracy loss (for both horizons)
            # Convert returns to directional targets (1 for positive, 0 for negative)
            target_1d_up = (y_1d > 0).float()
            target_5d_up = (y_5d > 0).float()
            
            # Use predictions as logits for binary classification
            # Apply sigmoid to get probabilities, then compute BCE
            dir_loss_1d = F.binary_cross_entropy_with_logits(yhat_1d, target_1d_up)
            dir_loss_5d = F.binary_cross_entropy_with_logits(yhat_5d, target_5d_up)
            
            # Combined directional loss
            dir_loss = 0.5 * dir_loss_1d + 0.5 * dir_loss_5d
            
            # 3. Alternative: Use sign-based directional loss (more direct)
            # This penalizes when prediction and actual have opposite signs
            sign_penalty_1d = torch.mean((torch.sign(yhat_1d) != torch.sign(y_1d)).float())
            sign_penalty_5d = torch.mean((torch.sign(yhat_5d) != torch.sign(y_5d)).float())
            sign_penalty = 0.5 * sign_penalty_1d + 0.5 * sign_penalty_5d
            
            # Choose between BCE directional loss or sign penalty
            # Using sign penalty as it's more interpretable for return prediction
            final_dir_loss = sign_penalty
            
            # Debug logging (optional, can be removed in production)
            if hasattr(self, 'global_step') and self.global_step % 100 == 0:
                print(f"Loss components - Corr: {corr_loss:.4f}, Horizon: {horizon_loss:.4f}, Dir: {final_dir_loss:.4f}")

            # Final weighted combination
            total_loss = (
                self.alpha * corr_loss +
                self.beta * horizon_loss +
                self.gamma * final_dir_loss
            )
            
            return total_loss
        else:
            raise ValueError(f"Unknown loss: {self.loss_name}")
    
    def validate_batch_data(self, batch):
        """Add this method to your TFTDataModule class"""
        x, static, y = batch

        if self.config.VERBOSE:
            print("\n" + "="*30)
            print("BATCH VALIDATION")
            print("="*30)
            print(f"Batch shapes: x={x.shape}, static={static.shape}, y={y.shape}")
        
        # Check for NaN/Inf
        x_nan = torch.isnan(x).sum().item()
        x_inf = torch.isinf(x).sum().item()
        static_nan = torch.isnan(static).sum().item() if static.numel() > 0 else 0
        y_nan = torch.isnan(y).sum().item()
        y_inf = torch.isinf(y).sum().item()
        
        if self.config.VERBOSE:
            print(f"NaN counts: x={x_nan}, static={static_nan}, y={y_nan}")
            print(f"Inf counts: x={x_inf}, y={y_inf}")
            
            if x.numel() > 0:
                print(f"X range: [{x.min().item():.4f}, {x.max().item():.4f}]")
            if y.numel() > 0:
                print(f"Y range: [{y.min().item():.4f}, {y.max().item():.4f}]")
            
            # Check for extreme values
            if x.numel() > 0:
                extreme_x = (torch.abs(x) > 100).sum().item()
                print(f"Extreme values (|x| > 100): {extreme_x}")
            
        return x_nan == 0 and x_inf == 0 and y_nan == 0 and y_inf == 0

    @staticmethod
    def _corr(yhat: Tensor, y: Tensor) -> Tensor:
        # mean over batch; average per-horizon Pearson corr (approx)
        yhat_c = yhat - yhat.mean(dim=0, keepdim=True)
        y_c = y - y.mean(dim=0, keepdim=True)
        num = (yhat_c * y_c).sum(dim=0)
        den = torch.sqrt((yhat_c.pow(2).sum(dim=0) + 1e-9) * (y_c.pow(2).sum(dim=0) + 1e-9))
        r = num / den
        return r.mean()
    
    def _compute_directional_accuracy(self, yhat: Tensor, y: Tensor) -> dict:
        """Compute directional accuracy metrics for monitoring"""
        with torch.no_grad():
            yhat_1d, yhat_5d = yhat[:, 0], yhat[:, 1]
            y_1d, y_5d = y[:, 0], y[:, 1]
            
            # Directional accuracy (percentage of correct direction predictions)
            correct_1d = (torch.sign(yhat_1d) == torch.sign(y_1d)).float().mean()
            correct_5d = (torch.sign(yhat_5d) == torch.sign(y_5d)).float().mean()
            
            # Only consider cases where actual return is non-zero
            nonzero_mask_1d = (y_1d != 0)
            nonzero_mask_5d = (y_5d != 0)
            
            if nonzero_mask_1d.sum() > 0:
                correct_1d_nonzero = (torch.sign(yhat_1d[nonzero_mask_1d]) == torch.sign(y_1d[nonzero_mask_1d])).float().mean()
            else:
                correct_1d_nonzero = torch.tensor(0.5)
                
            if nonzero_mask_5d.sum() > 0:
                correct_5d_nonzero = (torch.sign(yhat_5d[nonzero_mask_5d]) == torch.sign(y_5d[nonzero_mask_5d])).float().mean()
            else:
                correct_5d_nonzero = torch.tensor(0.5)
            
            return {
                "dir_acc_1d": correct_1d,
                "dir_acc_5d": correct_5d,
                "dir_acc_1d_nonzero": correct_1d_nonzero,
                "dir_acc_5d_nonzero": correct_5d_nonzero
            }
    
