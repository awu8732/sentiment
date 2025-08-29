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

def rolling_zscore(df: pd.DataFrame, group_col: str, cols: List[str], win: int = 252) -> pd.DataFrame:
    df = df.sort_values([group_col, "timestamp"]).copy()
    for c in cols:
        m = df.groupby(group_col)[c].transform(lambda s: s.rolling(win, min_periods=20).mean())
        v = df.groupby(group_col)[c].transform(lambda s: s.rolling(win, min_periods=20).std())
        df[c] = (df[c] - m) / (v.replace(0, np.nan))
    return df