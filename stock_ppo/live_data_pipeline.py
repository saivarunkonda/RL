"""
live_data_pipeline.py - Build a latest-market feature tensor for PPO inference.

This module is intentionally separate from the historical training pipeline.
It does NOT modify existing cached train/test datasets.
"""

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from config import ALL_TICKERS, SCALER_PATH, TICKERS_CRYPTO, TICKERS_STOCKS
from data.preprocessor import FEATURE_NAMES, compute_all_features, extract_raw_prices

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def _normalise_yf_columns(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Return DataFrame with MultiIndex columns (Field, Ticker)."""
    if raw.empty:
        raise RuntimeError("yfinance returned empty data for live snapshot.")

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        if set(OHLCV_COLS).intersection(lvl0):
            out = raw.copy()
        else:
            out = raw.copy()
            out.columns = out.columns.swaplevel(0, 1)
    else:
        t = tickers[0]
        out = raw.copy()
        out.columns = pd.MultiIndex.from_product([out.columns, [t]])

    out = out.sort_index(axis=1)

    full_cols = pd.MultiIndex.from_product([OHLCV_COLS, tickers])
    out = out.reindex(columns=full_cols)
    out = out.ffill().bfill()
    return out


def _to_business_days(df: pd.DataFrame) -> pd.DataFrame:
    """Align to business days to match training calendar behavior."""
    b_index = pd.date_range(df.index.min(), df.index.max(), freq="B")
    out = df.reindex(b_index).ffill().bfill()
    out.index.name = "Date"
    return out


def _build_feature_matrix(feature_df: pd.DataFrame, tickers: list[str]) -> tuple[np.ndarray, list[str]]:
    """Convert feature DataFrame (feature, ticker) into (T, N_ASSETS, N_FEAT)."""
    feature_names = FEATURE_NAMES
    t_len = len(feature_df)
    a_len = len(tickers)
    f_len = len(feature_names)

    arr = np.zeros((t_len, a_len, f_len), dtype=np.float32)
    for a_idx, ticker in enumerate(tickers):
        for f_idx, feat in enumerate(feature_names):
            arr[:, a_idx, f_idx] = feature_df[(feat, ticker)].values.astype(np.float32)

    dates = [str(d.date()) for d in feature_df.index]
    return arr, dates


def _apply_saved_scalers(arr: np.ndarray) -> np.ndarray:
    """Apply stock/crypto scalers fitted during training prep."""
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Missing scaler parameters at '{SCALER_PATH}'. "
            "Run project preprocessing/training once to generate scaler_params.npz."
        )

    scaler = np.load(SCALER_PATH)
    stock_mean = scaler["stock_mean"].astype(np.float32)
    stock_std = scaler["stock_std"].astype(np.float32)
    crypto_mean = scaler["crypto_mean"].astype(np.float32)
    crypto_std = scaler["crypto_std"].astype(np.float32)

    n_stocks = len(TICKERS_STOCKS)

    arr = arr.copy()
    arr[:, :n_stocks, :] = (arr[:, :n_stocks, :] - stock_mean[None, None, :]) / stock_std[None, None, :]
    arr[:, n_stocks:, :] = (arr[:, n_stocks:, :] - crypto_mean[None, None, :]) / crypto_std[None, None, :]

    arr = np.clip(arr, -4.0, 4.0)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return arr


def build_live_arrays(history_days: int = 730) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Download recent market data and return arrays compatible with TradingEnv.

    Returns:
      feature_arr : (T, N_ASSETS, N_FEAT) normalized
      raw_prices  : (T, N_ASSETS) close prices
      dates       : list[str]
    """
    if history_days < 120:
        raise ValueError("history_days must be >= 120 for stable technical indicators.")

    end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=history_days)

    print(f"[LiveData] Downloading recent OHLCV for {len(ALL_TICKERS)} tickers …")
    raw = yf.download(
        ALL_TICKERS,
        start=str(start_dt),
        end=str(end_dt),
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    raw = _normalise_yf_columns(raw, ALL_TICKERS)
    raw = _to_business_days(raw)

    print("[LiveData] Computing features …")
    feature_df = compute_all_features(raw)

    feature_arr, dates = _build_feature_matrix(feature_df, ALL_TICKERS)
    raw_prices = extract_raw_prices(raw)

    min_len = min(len(feature_arr), len(raw_prices), len(dates))
    feature_arr = feature_arr[:min_len]
    raw_prices = raw_prices[:min_len]
    dates = dates[:min_len]

    feature_arr = _apply_saved_scalers(feature_arr)

    if len(feature_arr) < 60:
        raise RuntimeError(
            "Not enough processed rows for live inference. "
            "Try increasing history_days."
        )

    print(
        f"[LiveData] Ready: features={feature_arr.shape}, prices={raw_prices.shape}, "
        f"date_range={dates[0]} -> {dates[-1]}"
    )
    return feature_arr, raw_prices, dates
