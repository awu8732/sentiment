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

    # Both stock collectors store US/Eastern wall-clock time without a timezone, while news
    # features are treated as UTC. (Alpha Vantage does not label its news times: if they are really
    # Eastern, convert them in its collector or they will look 4-5 hours too early.) Keep the Eastern date (late post-market bars are the next day in UTC).
    eastern = pd.to_datetime(sp["timestamp"])
    sp["trading_date"] = eastern.dt.date
    sp["timestamp"] = (eastern.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
                       .dt.tz_convert("UTC").dt.tz_localize(None))
    sf["timestamp"] = pd.to_datetime(sf["timestamp"], utc=True).dt.tz_convert(None)
    mf["timestamp"] = pd.to_datetime(mf["timestamp"], utc=True).dt.tz_convert(None)
    cf["timestamp"] = pd.to_datetime(cf["timestamp"], utc=True).dt.tz_convert(None)

    return sp, sf, mf, cf

def merge_latest_features(px: pd.DataFrame, features: pd.DataFrame, by: Optional[str] = None) -> pd.DataFrame:
    """Attach the most recent feature row from the hour up to each price bar, never a later one.

    Features sit on the hour but regular-session bars start at :30, so an exact timestamp join
    would leave those bars with no features.
    """
    px = px.assign(timestamp=px["timestamp"].astype("datetime64[ns]")).sort_values("timestamp")
    features = features.assign(timestamp=features["timestamp"].astype("datetime64[ns]")).sort_values("timestamp")
    if by is not None:
        features[by] = features[by].astype(px[by].dtype)  # an empty table has no string dtype
    return pd.merge_asof(px, features, on="timestamp", by=by, direction="backward",
                         tolerance=pd.Timedelta(minutes=59))

def build_indices(frame: pd.DataFrame, end_time: pd.Timestamp, lookback: int,
                  start_time: Optional[pd.Timestamp] = None) -> List[int]:
    """Start positions of every lookback window whose LAST row falls in (start_time, end_time].

    Only the last row (the one being predicted) has to be inside the split. Its lookback may
    reach into earlier history, which is already known at prediction time.
    Positions refer to `frame` sorted by symbol and timestamp.
    """
    frame = frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    starts: List[int] = []
    for _, grp in frame.groupby("symbol"):
        in_split = grp["timestamp"] <= end_time
        if start_time is not None:
            in_split &= grp["timestamp"] > start_time
        valid = grp.index.values[in_split.values]
        valid = valid[valid - grp.index.values.min() + 1 >= lookback]  # ensure we have full lookback
        starts.extend(int(i) - lookback + 1 for i in valid)
    return starts

def purge_overlapping_labels(frame: pd.DataFrame, end_time: pd.Timestamp) -> pd.DataFrame:
    """Drop rows whose target is only known after `end_time`.

    A 5-day label near the end of a split uses prices from the next split, so those rows
    must not be trained or validated on.
    """
    return frame[frame["label_end"] <= end_time]

def compute_log_returns(df_px: pd.DataFrame, price_col: str = "close",
                        horizons: Sequence[int] = (1, 5)) -> pd.DataFrame:
    """Add forward log returns (the prediction TARGETS) to hourly stock prices.

    The anchor for every row on day D is D's last close, and the h-day target is
        log(close of trading day D+h) - log(close of trading day D).
    The anchor is at or after every row on day D, so no part of the return has already
    happened when the prediction is made. Anchoring on the previous close instead would
    give the intraday rows a target that is partly in the past.

    Rows without enough future data get NaN, so callers can drop them.
    `label_end` is when the longest target is known; use it to separate the splits.
    """
    df = df_px.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    df["date"] = df["trading_date"] if "trading_date" in df.columns else df["timestamp"].dt.date

    # Last bar of each trading day, per symbol
    daily = df.groupby(["symbol", "date"], as_index=False).tail(1)[["symbol", "date", "timestamp", price_col]].copy()
    daily["log_price_close"] = np.log(daily[price_col].clip(lower=1e-9))
    by_symbol = daily.groupby("symbol")

    target_cols = []
    for h in horizons:
        # shift(-h) looks h trading days AHEAD
        daily[f"logret_{h}d"] = by_symbol["log_price_close"].shift(-h) - daily["log_price_close"]
        target_cols.append(f"logret_{h}d")
    daily["label_end"] = by_symbol["timestamp"].shift(-max(horizons))

    # Every row on day D shares day D's targets
    return df.merge(daily[["symbol", "date", "log_price_close", "label_end"] + target_cols],
                    on=["symbol", "date"], how="left", validate="many_to_one")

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

        # Values before the first observation stay NaN and become 0 (neutral) after z-scoring.
        # Filling them with the column median would use data from the future.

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