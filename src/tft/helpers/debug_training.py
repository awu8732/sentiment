import os
import sys
import torch
import numpy as np
import pandas as pd
from typing import List
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.config import Config
from tft.helpers.utility import build_feature_frames, compute_log_returns, rolling_zscore_2, enhanced_ff_with_indicators

def debug_data_pipeline(df_final: pd.DataFrame, target_cols: List[str], feature_cols: List[str]):
    """Comprehensive debugging for NaN issues in your pipeline"""
    
    print("="*50)
    print("DATA PIPELINE DEBUGGING")
    print("="*50)
    
    # 1. Basic data info
    print(f"Total rows: {len(df_final)}")
    print(f"Date range: {df_final['timestamp'].min()} to {df_final['timestamp'].max()}")
    print(f"Symbols: {df_final['symbol'].nunique()}")
    print()
    
    # 2. Target analysis
    print("TARGET ANALYSIS:")
    for col in target_cols:
        if col in df_final.columns:
            valid_count = df_final[col].notna().sum()
            total_count = len(df_final)
            print(f"  {col}: {valid_count}/{total_count} valid ({100*valid_count/total_count:.1f}%)")
            if valid_count > 0:
                print(f"    Range: [{df_final[col].min():.4f}, {df_final[col].max():.4f}]")
                print(f"    Mean: {df_final[col].mean():.4f}, Std: {df_final[col].std():.4f}")
        else:
            print(f"  {col}: MISSING COLUMN!")
    print()
    
    # 3. Feature analysis
    print("FEATURE ANALYSIS:")
    nan_features = []
    inf_features = []
    constant_features = []

    print("feature_cols: " + str(feature_cols))
    print("df_final columns: " + str(df_final.columns))

    for col in feature_cols:
        if col not in df_final.columns:
            print(f"  {col}: MISSING COLUMN!")
            continue
            
        values = df_final[col]
        nan_count = values.isna().sum()
        inf_count = np.isinf(values.fillna(0)).sum()
        unique_count = values.nunique()
        
        if nan_count > 0:
            nan_features.append((col, nan_count, 100*nan_count/len(values)))
        if inf_count > 0:
            inf_features.append((col, inf_count))
        if unique_count <= 1:
            constant_features.append((col, unique_count))
            
        if nan_count > len(values) * 0.1:  # >10% NaN
            print(f"  {col}: {nan_count}/{len(values)} NaN ({100*nan_count/len(values):.1f}%) - HIGH!")
    
    if nan_features:
        print(f"\nFeatures with NaNs: {len(nan_features)}")
        for col, count, pct in sorted(nan_features, key=lambda x: x[2], reverse=True)[:10]:
            print(f"  {col}: {pct:.1f}% NaN")
    
    if inf_features:
        print(f"\nFeatures with Inf values: {len(inf_features)}")
        for col, count in inf_features:
            print(f"  {col}: {count} inf values")
    
    if constant_features:
        print(f"\nConstant features (will cause NaN in z-score): {len(constant_features)}")
        for col, unique in constant_features:
            print(f"  {col}: {unique} unique values")
    
    print()
    
    # 4. Per-symbol completeness
    print("PER-SYMBOL COMPLETENESS:")
    symbol_stats = []
    for symbol in df_final['symbol'].unique()[:20]:  # Check first 20 symbols
        sym_data = df_final[df_final['symbol'] == symbol]
        target_complete = sym_data[target_cols].notna().all(axis=1).sum()
        feature_complete = sym_data[feature_cols].notna().all(axis=1).sum()
        total = len(sym_data)
        symbol_stats.append((symbol, target_complete, feature_complete, total))
        print(f"  {symbol}: {target_complete}/{total} complete targets, {feature_complete}/{total} complete features")
    
    return {
        'nan_features': nan_features,
        'inf_features': inf_features, 
        'constant_features': constant_features,
        'symbol_stats': symbol_stats
    }

# Usage in your training script:
def debug_training_data(config: Config):
    """Add this function to debug before training"""
    from src.data.database import DatabaseManager
    
    db = DatabaseManager(config.DATABASE_PATH)
    
    # Build your data
    sp, sf, mf, cf = build_feature_frames(db)
    
    # Compute targets
    sp_with_targets = compute_log_returns(sp)
    
    # Debug targets first
    target_cols = ['logret_1d', 'logret_5d']
    print("DEBUGGING TARGETS:")
    for col in target_cols:
        if col in sp_with_targets.columns:
            valid = sp_with_targets[col].notna().sum()
            total = len(sp_with_targets)
            print(f"{col}: {valid}/{total} valid ({100*valid/total:.1f}%)")
            if valid > 0:
                vals = sp_with_targets[col].dropna()
                print(f"  Range: [{vals.min():.6f}, {vals.max():.6f}]")
                print(f"  Extreme values: {(abs(vals) > 1).sum()} values with |return| > 100%")
        
    df = sp_with_targets[["timestamp", "symbol", "close", "logret_1d", "logret_5d"]].copy()
    df = df.merge(sf, on=["timestamp", "symbol"], how="left")
    df = df.merge(cf, on=["timestamp", "symbol"], how="left")
    df = df.merge(mf, on=["timestamp"], how="left")

    # Feature selection: drop non-features
    drop_cols = ["id", "created_at", "close"]
    df = df.drop(columns=drop_cols, errors="ignore")
    # Identify static columns (e.g., sector -> one-hot or category embedding)
    static_cols = []
    if "sector" in df.columns:
        df["sector_cat"] = df["sector"].astype("category").cat.codes.astype(np.int64)
        static_cols.append("sector_cat")
    if "market_sentiment_regime" in df.columns:
        df["market_regime_cat"] = df["market_sentiment_regime"].astype("category").cat.codes.astype(np.int64)
        static_cols.append("market_regime_cat")

    # Build missingness & time-since-last-seen on engineered numeric columns
    engineered_cols = [c for c in df.columns if c not in (
        ["timestamp", "symbol", "logret_1d", "logret_5d", "sector", "sector_cat"])]
    numeric_engineered = [c for c in engineered_cols if pd.api.types.is_numeric_dtype(df[c])]
    print("numeric engineered: " + str(numeric_engineered))
    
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
    
    debug_results = debug_data_pipeline(df, target_cols, feature_cols)
    
    return debug_results