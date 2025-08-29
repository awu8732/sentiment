import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Sequence

from src.data.database import DatabaseManager

def build_feature_frames(db: DatabaseManager,
                        symbols: Optional[List[str]] = None,
                        start: Optional[str] = None,
                        end: Optional[str] = None,
                        exclude_cols: Optional[Dict[str, List[str]]] = None
                        ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load engineered features & prices from SQLite via DatabaseManager.
    exclude_cols: per-table columns to drop (id, timestamp, symbol, etc.).
    """
    ex = exclude_cols or {}
    #sp = db.get_stock_data(symbol=None if not symbols else symbols[0], start_date=start, end_date=end)
    # We will pull ALL symbols if symbols is None. Better: query full tables and filter.
    sp = db.get_stock_data(start_date=start, end_date=end)
    sf = db.get_sentiment_features_data(start_date=start, end_date=end)
    mf = db.get_market_features_data(start_date=start, end_date=end)
    cf = db.get_cross_symbol_features_data(start_date=start, end_date=end)

    assert sp is not None
    assert sf is not None
    assert mf is not None
    assert cf is not None

    # Drop non-feature columns
    for name, frame in (('sentiment', sf), ('market', mf), ('cross', cf)):
        drop = set((ex.get(name) or []))
        for col in ["id", "url", "title", "description", "created_at"]:
            if col in frame.columns: drop.add(col)
        # Always keep timestamp/symbol/sector for joins; drop later if needed
        keep = [c for c in frame.columns if c not in drop]
        frame = frame[keep]
        if name == 'sentiment': sf = frame
        elif name == 'market': mf = frame
        else: cf = frame

    sp["timestamp"] = pd.to_datetime(sp["timestamp"], utc=True).dt.tz_convert(None)
    sf["timestamp"] = pd.to_datetime(sf["timestamp"], utc=True).dt.tz_convert(None)
    mf["timestamp"] = pd.to_datetime(mf["timestamp"], utc=True).dt.tz_convert(None)
    cf["timestamp"] = pd.to_datetime(cf["timestamp"], utc=True).dt.tz_convert(None)

    return sp, sf, mf, cf

def build_indices(frame: pd.DataFrame, end_time: pd.Timestamp, lookback: int) -> List[int]:
            frame = frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
            starts: List[int] = []
            L = lookback
            for sym, grp in frame.groupby("symbol"):
                idxs = grp.index.values
                # only consider indices where end index < end_time
                valid = grp[grp["timestamp"] <= end_time].index.values
                valid = valid[valid - idxs.min() + 1 >= L]  # ensure we have L lookback
                # store window starts
                for i in valid:
                    starts.append(i - L + 1)
            return starts

def compute_log_returns(df_px: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Compute per-symbol log returns from stock_prices without using merge_asof."""
    df = df_px.copy()
    
    # Ensure timestamp is datetime
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["log_price"] = np.log(df[price_col].clip(lower=1e-9))
    df["logret_1"] = df.groupby("symbol")["log_price"].diff(1)
    
    # Extract daily date
    df["date"] = df["timestamp"].dt.date
    
    # Compute daily close per symbol
    close_daily = (
        df.groupby(["symbol", "date"], as_index=False)
          .tail(1)
          .rename(columns={"log_price": "log_price_close"})
    )
    
    # Compute daily and 5-day returns
    close_daily["logret_1d"] = close_daily.groupby("symbol")["log_price_close"].diff(1)
    close_daily["logret_5d"] = close_daily.groupby("symbol")["log_price_close"].diff(5)
    
    # Map back to all timestamps using forward fill
    result_list = []
    for sym, group in df.groupby("symbol"):
        daily = close_daily[close_daily["symbol"] == sym].set_index("timestamp")
        group = group.set_index("timestamp")
        # Reindex the daily returns to the original timestamps using ffill
        group["log_price_close"] = daily["log_price_close"].reindex(group.index, method="ffill")
        group["logret_1d"] = daily["logret_1d"].reindex(group.index, method="ffill")
        group["logret_5d"] = daily["logret_5d"].reindex(group.index, method="ffill")
        result_list.append(group.reset_index())
    
    df_final = pd.concat(result_list, ignore_index=True)
    return df_final

def compute_log_returns_0(df_px: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Compute per-symbol log returns from stock_prices (for TARGETS only)."""
    df = df_px.sort_values(["symbol", "timestamp"]).copy()
    df["log_price"] = df.groupby("symbol")[price_col].transform(lambda s: np.log(s.clip(lower=1e-9)))
    df["logret_1"] = df.groupby("symbol")["log_price"].diff(1)
    # Daily (close-to-close) & 5d: we'll roll at daily close markers (approx via date).
    df["date"] = pd.to_datetime(df["timestamp"]).dt.date
    # Compute daily close per symbol
    close_daily = (df
        .groupby(["symbol", "date"], as_index=False)
        .tail(1)
        .loc[:, ["symbol", "timestamp", "date", "log_price"]]
        .rename(columns={"log_price": "log_price_close"}))
    close_daily["logret_1d"] = close_daily.groupby("symbol")["log_price_close"].diff(1)
    close_daily["logret_5d"] = close_daily.groupby("symbol")["log_price_close"].diff(5)
    # Map back to hourly rows by forward-fill from last close
    close_daily = close_daily.sort_values(["symbol", "timestamp"]).copy()
    close_daily[["logret_1d", "logret_5d"]] = close_daily.groupby("symbol")[
        ["logret_1d", "logret_5d"
    ]].transform(lambda s: s.shift(-1))  # next-period returns

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(None)
    close_daily["timestamp"] = pd.to_datetime(close_daily["timestamp"], utc=True).dt.tz_convert(None)

    # as-of merge
    df = pd.merge_asof(
        df.sort_values(["symbol", "timestamp"]),
        close_daily.sort_values(["symbol", "timestamp"]),
        by="symbol",
        on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta("7D")
    )
    return df

def ff_with_indicators(df: pd.DataFrame, group_cols: List[str], cols: List[str]) -> pd.DataFrame:
    """Forward-fill within groups, adding _is_missing and _since_last cols."""
    df = df.sort_values(group_cols + ["timestamp"]).copy()
    for c in cols:
        miss = df[c].isna().astype(np.float32)
        df[f"{c}_is_missing"] = miss
        # time since last seen in hours (approx)
        dt = pd.to_datetime(df["timestamp"]).astype("int64") // 10**9
        dt_diff = df.groupby(group_cols)["timestamp"].transform(
            lambda s: pd.to_datetime(s).diff().dt.total_seconds() / 3600.0
        )
        dt_diff = dt_diff.fillna(0.0)
        df[f"{c}_since_last"] = df.groupby(group_cols)[f"{c}_is_missing"].apply(
            lambda s: s.replace({0: np.nan, 1: 0}).groupby(level=0).cumsum()
        ).reset_index(level=0, drop=True)
        df[c] = df.groupby(group_cols)[c].ffill()
    return df

def enhanced_ff_with_indicators(df: pd.DataFrame, group_cols: List[str], cols: List[str]) -> pd.DataFrame:
    """Enhanced forward-fill with missing indicators and time-since-last, optimized."""
    df = df.sort_values(group_cols + ["timestamp"]).copy()
    df["_temp_dt"] = pd.to_datetime(df["timestamp"])

    for c in cols:
        if c not in df.columns:
            continue

        # Missingness indicator (fast, vectorized)
        df[f"{c}_is_missing"] = df[c].isna().astype(np.float32)

        # Forward-fill within groups
        df[c] = df.groupby(group_cols)[c].ffill()

        # Fill remaining NaNs with median (or 0 if all missing)
        fill_value = df[c].median(skipna=True)
        if np.isnan(fill_value):
            fill_value = 0.0
        df[c] = df[c].fillna(fill_value)

        # --- Time-since-last seen (vectorized) ---
        # Last timestamp when value was observed
        last_seen = (
            df[group_cols + ["_temp_dt", f"{c}_is_missing"]]
            .assign(last_valid=lambda x: x["_temp_dt"].where(x[f"{c}_is_missing"] == 0))
            .groupby(group_cols)["last_valid"]
            .ffill()
        )

        # Hours since last valid, capped at 168
        df[f"{c}_since_last"] = ((df["_temp_dt"] - last_seen).dt.total_seconds() / 3600).fillna(168)
        df[f"{c}_since_last"] = df[f"{c}_since_last"].clip(upper=168)

    return df.drop(columns=["_temp_dt"])

def rolling_zscore(df: pd.DataFrame, group_col: str, cols: List[str], win: int = 252) -> pd.DataFrame:
    df = df.sort_values([group_col, "timestamp"]).copy()
    for c in cols:
        m = df.groupby(group_col)[c].transform(lambda s: s.rolling(win, min_periods=20).mean())
        v = df.groupby(group_col)[c].transform(lambda s: s.rolling(win, min_periods=20).std())
        df[c] = (df[c] - m) / (v.replace(0, np.nan))
    return df

def rolling_zscore_2(df: pd.DataFrame, group_col: str, cols: List[str], win: int = 252) -> pd.DataFrame:
    """Fixed version of rolling_zscore that handles NaN/constant values properly"""
    df = df.sort_values([group_col, "timestamp"]).copy()
    
    for c in cols:
        if c not in df.columns:
            continue

        # Compute rolling stats
        grouped = df.groupby(group_col)[c]
        rolling_mean = grouped.transform(lambda s: s.rolling(win, min_periods=20).mean())
        rolling_std = grouped.transform(lambda s: s.rolling(win, min_periods=20).std())
        
        # Handle edge cases
        rolling_std = rolling_std.fillna(1.0)  # If std is NaN, use 1
        rolling_std = rolling_std.replace(0.0, 1.0)  # If std is 0, use 1
        rolling_std = np.clip(rolling_std, 1e-6, None)  # Ensure minimum std
        
        # Z-score normalization
        df[c] = (df[c] - rolling_mean) / rolling_std
        
        # Final cleanup
        df[c] = df[c].fillna(0.0)  # Replace any remaining NaNs with 0
        df[c] = np.clip(df[c], -10, 10)  # Clip extreme values
        
    return df