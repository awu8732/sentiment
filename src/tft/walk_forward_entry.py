import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import warnings
import pickle

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.config import Config
from src.tft.modules.walk_forward_trainer import WalkForwardTrainer

# -----------------------------
# Main training function
# -----------------------------
def run_walk_forward_training(config: Config) -> Dict:
    """Main entry point for walk-forward training"""
    trainer = WalkForwardTrainer(config)
    results = trainer.walk_forward_train()
    version = results["version"]
    
    # Save results
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d")
    save_path = os.path.join("results", f"walk_forward_results_{version}_{timestamp}.pkl")
    results_df = trainer.save_results(save_path)
    
    return {
        "final_model": results["model"],
        "results_dataframe": results_df,
        "all_results": results["results"],
        "save_path": save_path
    }

# -----------------------------
# Additional utility functions
# -----------------------------
def analyze_walk_forward_results(results_path: str = "results/walk_forward_results.pkl", verbose: bool = False) -> pd.DataFrame:
    """Load and analyze walk-forward results with auto-shaping"""
    with open(results_path, "rb") as f:
        results = pickle.load(f)

    filename = os.path.basename(results_path)
    timestamp_str = filename.replace("walk_forward_results", "").replace(".pkl", "")
    df = pd.DataFrame(results)

    # --- Auto-fix for shape (1, N) with lists/arrays in cells ---
    if len(df) == 1 and any(isinstance(df.iloc[0][c], (list, tuple, np.ndarray)) for c in df.columns):
        df = pd.DataFrame({col: df.iloc[0][col] for col in df.columns})

    import matplotlib.pyplot as plt
    
    print("Walk-Forward Analysis")
    print("=" * 50)
    print("DataFrame shape after normalization:", df.shape)
    print("Columns:", df.columns.tolist())

    # --- Plotting ---
    if len(df) > 1:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Correlation trends
        for i, horizon in enumerate(["1d", "5d"]):
            ax = axes[0, i]
            corr_col = f"test_{horizon}_corr"
            if corr_col in df.columns:
                df.plot(x='step', y=corr_col, ax=ax, marker="o")
                ax.set_title(f"{horizon} Test Correlation")
                ax.set_ylabel("Correlation")
                ax.grid(True, alpha=0.3)

        # Directional accuracy trends
        for i, horizon in enumerate(["1d", "5d"]):
            ax = axes[1, i]
            dir_col = f"test_{horizon}_dir_acc"
            if dir_col in df.columns:
                df.plot(x='step', y=dir_col, ax=ax, marker="s", color="orange")
                ax.set_title(f"{horizon} Directional Accuracy")
                ax.set_ylabel("Accuracy")
                ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Random")
                ax.legend()
                ax.grid(True, alpha=0.3)

        for ax in axes.flatten():
            ax.set_xticks(df['step'])
        plt.tight_layout()

        if timestamp_str is not None and len(timestamp_str) != 0:
            plt.savefig(f"results/walk_forward_analysis{timestamp_str}.png", dpi=150, bbox_inches="tight")
        else:
            plt.savefig("results/walk_forward_analysis.png", dpi=150, bbox_inches="tight")

        plt.show()
        
    # Summary statistics
    summary_stats = {}
    for horizon in ["1d", "5d"]:
        for metric in ["corr", "dir_acc", "mse", "portfolio_ret", "simple_ret"]:
            col = f"test_{horizon}_{metric}"
            if col in df.columns:
                values = df[col].dropna()
                if len(values) > 0:
                    summary_stats[f"{horizon}_{metric}_mean"] = values.mean()
                    summary_stats[f"{horizon}_{metric}_std"] = values.std(ddof=0)
                    summary_stats[f"{horizon}_{metric}_best"] = values.max() if metric != "mse" else values.min()
    
    print("\nSummary Statistics:")
    for key, value in summary_stats.items():
        print(f"  {key}: {value:.4f}")
    
    return df

def compare_refit_vs_finetune(results_path: str = "walk_forward_results.pkl"):
    """Compare performance between refit and fine-tune strategies"""
    with open(results_path, "rb") as f:
        results = pickle.load(f)
    
    df = pd.DataFrame(results)
    
    if "type" not in df.columns:
        print("No model type information available")
        return
    
    refit_results = df[df["type"] == "refit"]
    finetune_results = df[df["type"] == "fine_tune"]
    
    print("Refit vs Fine-tune Comparison")
    print("=" * 50)
    
    for horizon in ["1d", "5d"]:
        print(f"\n{horizon.upper()} Horizon:")
        for metric in ["corr", "dir_acc"]:
            col = f"test_{horizon}_{metric}"
            if col in df.columns:
                refit_mean = refit_results[col].mean() if len(refit_results) > 0 else 0
                finetune_mean = finetune_results[col].mean() if len(finetune_results) > 0 else 0
                
                print(f"  {metric:12} - Refit: {refit_mean:.4f}, Fine-tune: {finetune_mean:.4f}")

if __name__ == "__main__":
    # Example usage
    cfg = Config()
    cfg.DO_WALK_FORWARD = True
    
    # Run walk-forward training
    results = run_walk_forward_training(cfg)
    
    print("\n" + "="*60)
    print("WALK-FORWARD TRAINING COMPLETED")
    print("="*60)
    print(f"Final model: {type(results['final_model'])}")
    print(f"Results shape: {results['results_dataframe'].shape}")
    print(f"Total steps: {len(results['all_results'])}")
    print(f"Save path: {results['save_path']}")
    
    # Analyze results
    print("\nAnalyzing results...")
    analyze_walk_forward_results(results['save_path'])