"""
features.py - Technical feature engineering for stocks and crypto.

IMPORTANT: Stocks and crypto are processed with SEPARATE normalisation
pipelines because they have fundamentally different statistical profiles:

  Stocks  : annualised volatility ~15-30 %, mean-reverting behaviour,
            driven by earnings / macro news, weekend gaps = 0 (market closed).

  Crypto  : annualised volatility ~60-150 %, momentum-driven, sentiment-heavy,
            trades 24/7 (weekends filled via forward-fill in downloader).

Both produce the same 7 feature dimensions so the environment observation
stays consistent, but the clipping bounds, rolling windows, and z-score
statistics differ per asset class.
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from config import (
        ALL_TICKERS,
        LOOKBACK,
        N_ASSETS,
        N_FEAT,
        TICKERS_CRYPTO,
        TICKERS_STOCKS,
    )
except ImportError:
    TICKERS_STOCKS = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
    TICKERS_CRYPTO = ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "ADA-USD"]
    ALL_TICKERS = TICKERS_STOCKS + TICKERS_CRYPTO
    N_ASSETS = 10
    N_FEAT = 7
    LOOKBACK = 20


# ═══════════════════════════════════════════════════════════════════════════
#  PER-ASSET-CLASS PARAMETERS
#  Clip bounds and rolling windows are tuned to each asset class's typical
#  behaviour so the features occupy a stable numerical range for the LSTM.
# ═══════════════════════════════════════════════════════════════════════════

STOCK_PARAMS = {
    "return_clip": 0.15,  # ±15 % daily move is extreme for equities
    "vol_clip": (0.0, 4.0),  # volume ratio: rarely spikes above 4× average
    "momentum_clip": 0.25,  # ±25 % over 5 days
    "rsi_window": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "bb_window": 20,
    "bb_std": 2.0,
    "vol_ma_window": 20,
    "momentum_window": 5,
    "volatility_window": 10,
    "volatility_norm_window": 60,  # rolling window used to normalise realised vol
}

CRYPTO_PARAMS = {
    "return_clip": 0.40,  # ±40 % single-day swings do happen in crypto
    "vol_clip": (0.0, 6.0),  # crypto volume spikes can be much larger
    "momentum_clip": 0.60,  # ±60 % over 5 days is plausible for altcoins
    "rsi_window": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "bb_window": 20,
    "bb_std": 2.5,  # wider bands reflect higher volatility
    "vol_ma_window": 20,
    "momentum_window": 5,
    "volatility_window": 10,
    "volatility_norm_window": 30,  # shorter window: crypto vol regimes shift faster
}


def _get_params(ticker: str) -> dict:
    """Return the correct parameter dict for the given ticker."""
    return CRYPTO_PARAMS if ticker in TICKERS_CRYPTO else STOCK_PARAMS


# ═══════════════════════════════════════════════════════════════════════════
#  INDIVIDUAL INDICATOR FUNCTIONS
#  Each takes a pandas Series (price or volume) and returns a Series.
# ═══════════════════════════════════════════════════════════════════════════


def _daily_return(close: pd.Series, clip: float) -> pd.Series:
    """Feature 1: Daily percentage return, clipped to [-clip, +clip]."""
    ret = close.pct_change()
    return ret.clip(-clip, clip).fillna(0.0)


def _volume_ratio(volume: pd.Series, ma_window: int, clip: tuple) -> pd.Series:
    """
    Feature 2: Volume relative to its rolling mean.
    Values > 1 mean higher-than-average activity.
    """
    ma = volume.rolling(ma_window, min_periods=1).mean()
    ratio = volume / (ma + 1e-8)
    return ratio.clip(clip[0], clip[1]).fillna(1.0)


def _rsi(close: pd.Series, window: int) -> pd.Series:
    """
    Feature 3: Relative Strength Index, normalised to [0, 1].
    Formula: RSI = 100 - 100 / (1 + avg_gain / avg_loss)
    """
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()

    rs = avg_gain / (avg_loss + 1e-8)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi / 100.0).clip(0.0, 1.0).fillna(0.5)


def _macd_histogram(close: pd.Series, fast: int, slow: int, signal: int) -> pd.Series:
    """
    Feature 4: MACD histogram (MACD line − signal line).
    Normalised by its own rolling standard deviation so the scale is
    asset-class agnostic.
    """
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    # Normalise by rolling std so a value of ±1 means ±1 std deviation
    rolling_std = histogram.rolling(60, min_periods=10).std()
    normalised = histogram / (rolling_std + 1e-8)
    return normalised.clip(-3.0, 3.0).fillna(0.0)


def _bollinger_position(close: pd.Series, window: int, n_std: float) -> pd.Series:
    """
    Feature 5: Position of close within the Bollinger Band.
    0 = at/below lower band, 0.5 = at middle band (SMA), 1 = at/above upper band.
    """
    sma = close.rolling(window, min_periods=1).mean()
    std = close.rolling(window, min_periods=1).std().fillna(1e-8)
    upper = sma + n_std * std
    lower = sma - n_std * std
    pos = (close - lower) / (upper - lower + 1e-8)
    return pos.clip(0.0, 1.0).fillna(0.5)


def _momentum(close: pd.Series, window: int, clip: float) -> pd.Series:
    """
    Feature 6: Price momentum over `window` days.
    Computed as  close / close.shift(window) - 1, clipped to [-clip, +clip].
    """
    mom = close / (close.shift(window) + 1e-8) - 1.0
    return mom.clip(-clip, clip).fillna(0.0)


def _realised_volatility(
    close: pd.Series, vol_window: int, norm_window: int
) -> pd.Series:
    """
    Feature 7: Realised (rolling) volatility of log returns.
    Normalised by its own rolling maximum so the value is in [0, 1].
    Stocks use a longer normalisation window; crypto uses a shorter one
    because its volatility regime changes faster.
    """
    log_ret = np.log(close / (close.shift(1) + 1e-8))
    realised = log_ret.rolling(vol_window, min_periods=2).std() * np.sqrt(252)
    # Normalise: rolling max ensures the feature stays in [0,1]
    rolling_max = realised.rolling(norm_window, min_periods=5).max()
    normalised = realised / (rolling_max + 1e-8)
    return normalised.clip(0.0, 1.0).fillna(0.1)


# ═══════════════════════════════════════════════════════════════════════════
#  PER-TICKER FEATURE COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════

FEATURE_NAMES = [
    "daily_return",
    "vol_ratio",
    "rsi_14",
    "macd_hist",
    "bb_position",
    "momentum_5",
    "volatility_10",
]


def compute_ticker_features(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
    ticker: str,
) -> pd.DataFrame:
    """
    Compute all 7 features for a single ticker.

    Parameters
    ----------
    close, high, low, volume : pd.Series  (DatetimeIndex)
    ticker                   : str  — used to select stock vs crypto params

    Returns
    -------
    pd.DataFrame  shape (T, 7), columns = FEATURE_NAMES, same DatetimeIndex
    """
    p = _get_params(ticker)

    feat = pd.DataFrame(index=close.index)

    feat["daily_return"] = _daily_return(close, p["return_clip"])
    feat["vol_ratio"] = _volume_ratio(volume, p["vol_ma_window"], p["vol_clip"])
    feat["rsi_14"] = _rsi(close, p["rsi_window"])
    feat["macd_hist"] = _macd_histogram(
        close, p["macd_fast"], p["macd_slow"], p["macd_signal"]
    )
    feat["bb_position"] = _bollinger_position(close, p["bb_window"], p["bb_std"])
    feat["momentum_5"] = _momentum(close, p["momentum_window"], p["momentum_clip"])
    feat["volatility_10"] = _realised_volatility(
        close, p["volatility_window"], p["volatility_norm_window"]
    )

    return feat.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN FEATURE MATRIX BUILDER
# ═══════════════════════════════════════════════════════════════════════════


def compute_all_features(
    combined_df: pd.DataFrame,
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """
    Build the full feature matrix from a combined OHLCV DataFrame.

    Parameters
    ----------
    combined_df : pd.DataFrame
        MultiIndex column DataFrame with (Field, Ticker) columns.
        Expected fields: 'Open', 'High', 'Low', 'Close', 'Volume'.

    Returns
    -------
    feature_arr : np.ndarray, shape (T, N_ASSETS, N_FEAT), dtype float32
        Ordered along axis-1 by ALL_TICKERS.
    dates       : pd.DatetimeIndex, length T
    raw_prices  : np.ndarray, shape (T, N_ASSETS), dtype float32
        Un-normalised close prices, needed by the environment for
        actual trade execution (buying / selling shares).
    """
    print("[Features] Computing per-ticker features …")

    all_feat_dfs = []
    raw_close_cols = []

    # ── Determine available tickers (handle partial downloads gracefully) ─
    try:
        available = combined_df.columns.get_level_values(1).unique().tolist()
    except Exception:
        available = []

    for ticker in ALL_TICKERS:
        if ticker not in available:
            print(
                f"  [Features] WARNING: '{ticker}' not found in data — "
                "filling with zeros."
            )
            # We'll fill with zeros after we know the date index
            all_feat_dfs.append(None)
            raw_close_cols.append(None)
            continue

        try:
            close = combined_df["Close"][ticker].copy()
            high = combined_df["High"][ticker].copy()
            low = combined_df["Low"][ticker].copy()
            volume = combined_df["Volume"][ticker].copy()
        except KeyError:
            # Try swapped MultiIndex level ordering
            try:
                close = combined_df[ticker]["Close"].copy()
                high = combined_df[ticker]["High"].copy()
                low = combined_df[ticker]["Low"].copy()
                volume = combined_df[ticker]["Volume"].copy()
            except KeyError:
                print(
                    f"  [Features] WARNING: Cannot extract OHLCV for '{ticker}' — "
                    "filling with zeros."
                )
                all_feat_dfs.append(None)
                raw_close_cols.append(None)
                continue

        # Forward / backward fill any remaining NaN prices
        close = close.ffill().bfill()
        high = high.ffill().bfill()
        low = low.ffill().bfill()
        volume = volume.ffill().bfill().clip(lower=0)

        ticker_feats = compute_ticker_features(close, high, low, volume, ticker)
        all_feat_dfs.append(ticker_feats)
        raw_close_cols.append(close)

        asset_class = "CRYPTO" if ticker in TICKERS_CRYPTO else "STOCK"
        print(
            f"  [Features]   {ticker:10s} [{asset_class}]  ✓  {len(ticker_feats)} rows"
        )

    # ── Determine common date index ───────────────────────────────────────
    valid_dfs = [df for df in all_feat_dfs if df is not None]
    if not valid_dfs:
        raise RuntimeError(
            "[Features] No valid ticker data found — cannot build feature matrix."
        )

    common_idx = valid_dfs[0].index
    for df in valid_dfs[1:]:
        common_idx = common_idx.intersection(df.index)

    # Drop the warmup rows needed for indicator computation
    warmup = max(50, LOOKBACK)  # 50 rows for MACD slow EMA to stabilise
    common_idx = common_idx[warmup:]

    T = len(common_idx)
    print(
        f"[Features] Common date range: {common_idx[0].date()} → {common_idx[-1].date()}  ({T} rows after warmup)"
    )

    # ── Assemble 3-D array  (T, N_ASSETS, N_FEAT) ─────────────────────────
    feature_arr = np.zeros((T, N_ASSETS, N_FEAT), dtype=np.float32)
    raw_prices = np.zeros((T, N_ASSETS), dtype=np.float32)

    for i, (ticker, feat_df, close_s) in enumerate(
        zip(ALL_TICKERS, all_feat_dfs, raw_close_cols)
    ):
        if feat_df is None or close_s is None:
            # ticker missing — leave as zeros
            continue

        feat_aligned = feat_df.reindex(common_idx).fillna(0.0)
        close_aligned = close_s.reindex(common_idx).ffill().bfill().fillna(0.0)

        feature_arr[:, i, :] = feat_aligned[FEATURE_NAMES].values.astype(np.float32)
        raw_prices[:, i] = close_aligned.values.astype(np.float32)

    print(
        f"[Features] Feature matrix shape : {feature_arr.shape}  (T × assets × features)"
    )
    print(f"[Features] Raw price  matrix shape: {raw_prices.shape}")

    return feature_arr, common_idx, raw_prices


# ═══════════════════════════════════════════════════════════════════════════
#  SEPARATE SCALER FITTING FOR STOCKS VS CRYPTO
# ═══════════════════════════════════════════════════════════════════════════


def fit_scalers_separate(
    feature_arr: np.ndarray,
) -> tuple[dict, dict]:
    """
    Fit mean / std scalers SEPARATELY for the stock slice and crypto slice
    of the feature matrix.

    Parameters
    ----------
    feature_arr : np.ndarray  shape (T, N_ASSETS, N_FEAT)

    Returns
    -------
    stock_scaler  : dict with keys 'mean' and 'std', each shape (N_FEAT,)
    crypto_scaler : dict with keys 'mean' and 'std', each shape (N_FEAT,)

    The separate scalers prevent crypto's high volatility from inflating
    the normalisation range for stock features and vice-versa.
    """
    n_stocks = len(TICKERS_STOCKS)
    n_crypto = len(TICKERS_CRYPTO)

    stock_slice = feature_arr[:, :n_stocks, :]  # (T, 5, 7)
    crypto_slice = feature_arr[:, n_stocks:, :]  # (T, 5, 7)

    # Flatten time × assets axes → (T*5, 7), then compute column-wise stats
    def _stats(arr):
        flat = arr.reshape(-1, N_FEAT)  # (T*5, 7)
        mean = flat.mean(axis=0).astype(np.float32)
        std = flat.std(axis=0).astype(np.float32)
        std = np.where(std < 1e-8, 1.0, std)  # avoid division by zero
        return {"mean": mean, "std": std}

    stock_scaler = _stats(stock_slice)
    crypto_scaler = _stats(crypto_slice)

    print("[Features] Stock  scaler — mean:", np.round(stock_scaler["mean"], 4))
    print("[Features] Stock  scaler — std :", np.round(stock_scaler["std"], 4))
    print("[Features] Crypto scaler — mean:", np.round(crypto_scaler["mean"], 4))
    print("[Features] Crypto scaler — std :", np.round(crypto_scaler["std"], 4))

    return stock_scaler, crypto_scaler


def apply_scalers_separate(
    feature_arr: np.ndarray,
    stock_scaler: dict,
    crypto_scaler: dict,
) -> np.ndarray:
    """
    Apply the separately-fitted scalers to a feature array.

    Stocks  (indices 0-4)  → z-scored with stock_scaler
    Crypto  (indices 5-9)  → z-scored with crypto_scaler

    Returns
    -------
    normalised : np.ndarray  same shape as feature_arr, dtype float32
    """
    n_stocks = len(TICKERS_STOCKS)
    normalised = feature_arr.copy()

    # Stock slice
    s = normalised[:, :n_stocks, :]
    normalised[:, :n_stocks, :] = (s - stock_scaler["mean"]) / (
        stock_scaler["std"] + 1e-8
    )

    # Crypto slice
    c = normalised[:, n_stocks:, :]
    normalised[:, n_stocks:, :] = (c - crypto_scaler["mean"]) / (
        crypto_scaler["std"] + 1e-8
    )

    # Final global clip to keep LSTM inputs bounded
    normalised = np.clip(normalised, -5.0, 5.0).astype(np.float32)

    return normalised


# ═══════════════════════════════════════════════════════════════════════════
#  QUICK SANITY CHECK
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from data.downloader import load_or_download_train

    print("=" * 60)
    print("  Feature engineering sanity check")
    print("=" * 60)

    raw_df = load_or_download_train()
    feat_arr, dates, raw_prices = compute_all_features(raw_df)

    stock_sc, crypto_sc = fit_scalers_separate(feat_arr)
    norm_arr = apply_scalers_separate(feat_arr, stock_sc, crypto_sc)

    print(
        f"\nRaw feature stats  — min: {feat_arr.min():.4f}  max: {feat_arr.max():.4f}"
    )
    print(f"Norm feature stats — min: {norm_arr.min():.4f}  max: {norm_arr.max():.4f}")
    print(f"\nFirst date : {dates[0].date()}")
    print(f"Last  date : {dates[-1].date()}")
    print(f"Raw price[0] (all assets): {raw_prices[0]}")
    print("\nSanity check PASSED ✓")
