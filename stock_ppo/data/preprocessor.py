"""
preprocessor.py - Feature engineering and separate normalisation for stocks vs crypto.

Why separate scalers?
  Stocks  : low daily volatility (~1-2 %), moderate volume swings, bounded RSI behaviour.
  Crypto  : high daily volatility (~5-15 %), extreme volume spikes, wider MACD swings.
  Fitting one global scaler would let crypto statistics dominate and crush stock signals.
  Instead we fit independent (mean, std) parameters for each asset class, then z-score
  each group independently before concatenating into the final feature matrix.
"""

import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from config import (
        ALL_TICKERS,
        DATA_CACHE_DIR,
        LOOKBACK,
        N_ASSETS,
        N_FEAT,
        SCALER_PATH,
        TEST_CSV,
        TEST_END,
        TEST_START,
        TICKERS_CRYPTO,
        TICKERS_STOCKS,
        TRAIN_CSV,
        TRAIN_END,
        TRAIN_START,
    )
    from data.downloader import load_or_download_test, load_or_download_train
except ImportError as e:
    raise ImportError(f"Cannot import config or downloader: {e}")


# ═══════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

# Feature names in order (must match N_FEAT = 7)
FEATURE_NAMES = [
    "daily_return",  # 0
    "vol_ratio",  # 1
    "rsi_14",  # 2
    "macd_signal",  # 3
    "bb_position",  # 4
    "momentum_5",  # 5
    "volatility_10",  # 6
]
assert len(FEATURE_NAMES) == N_FEAT, (
    f"Expected {N_FEAT} features, got {len(FEATURE_NAMES)}"
)

# Warm-up rows to drop after computing rolling indicators
_WARMUP = 30


# ═══════════════════════════════════════════════════════════════════════════
#  SINGLE-TICKER FEATURE COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Standard RSI, returned as a fraction in [0, 1]."""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    rsi = 100.0 / (1.0 + rs)  # = 100 - 100/(1+RS)  when rewritten
    rsi = 100.0 - rsi  # flip back to standard formula
    return (rsi / 100.0).clip(0.0, 1.0)


def _macd_histogram(close: pd.Series) -> pd.Series:
    """MACD histogram (MACD line minus signal line), normalised by rolling std."""
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal = macd_line.ewm(span=9, adjust=False).mean()
    histogram = macd_line - signal
    roll_std = (
        histogram.rolling(50, min_periods=10).std().replace(0, np.nan).ffill().bfill()
    )
    return (histogram / (roll_std + 1e-9)).clip(-3.0, 3.0)


def _bb_position(close: pd.Series, period: int = 20) -> pd.Series:
    """
    Position of close within Bollinger Bands: 0 = at lower band, 1 = at upper band.
    Values outside [0, 1] are clipped (breakouts).
    """
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = sma + 2.0 * std
    lower = sma - 2.0 * std
    pos = (close - lower) / (upper - lower + 1e-9)
    return pos.clip(0.0, 1.0)


def _compute_single_ticker_features(
    close: pd.Series,
    volume: pd.Series,
) -> pd.DataFrame:
    """
    Compute all 7 features for one ticker.

    Returns a DataFrame with columns = FEATURE_NAMES aligned to the
    same DatetimeIndex as the inputs.
    """
    feats = pd.DataFrame(index=close.index)

    # 0. daily_return
    feats["daily_return"] = close.pct_change().clip(-0.5, 0.5)

    # 1. vol_ratio — volume relative to its 20-day average
    vol_ma = volume.rolling(20, min_periods=5).mean()
    feats["vol_ratio"] = (volume / (vol_ma + 1e-9)).clip(0.0, 10.0)

    # 2. rsi_14 (fraction in [0, 1])
    feats["rsi_14"] = _rsi(close, 14)

    # 3. macd_signal (normalised histogram)
    feats["macd_signal"] = _macd_histogram(close)

    # 4. bb_position
    feats["bb_position"] = _bb_position(close, 20)

    # 5. momentum_5 — 5-day price change
    feats["momentum_5"] = (close / close.shift(5) - 1.0).clip(-0.5, 0.5)

    # 6. volatility_10 — 10-day rolling std of returns, normalised
    ret_std = close.pct_change().rolling(10, min_periods=3).std()
    max_std = (
        ret_std.rolling(252, min_periods=20).max().replace(0, np.nan).ffill().bfill()
    )
    feats["volatility_10"] = (ret_std / (max_std + 1e-9)).clip(0.0, 1.0)

    return feats


# ═══════════════════════════════════════════════════════════════════════════
#  ASSET-CLASS-AWARE FEATURE COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════


def compute_all_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features for every ticker in ALL_TICKERS.

    raw_df : combined OHLCV DataFrame with 2-level columns (Field, Ticker).

    Returns a DataFrame with 2-level columns (feature_name, ticker)
    aligned on the same date index, with the first _WARMUP rows dropped.
    """
    ticker_frames = {}

    for ticker in ALL_TICKERS:
        try:
            close = raw_df["Close"][ticker].copy()
            volume = raw_df["Volume"][ticker].copy()
        except KeyError:
            # Try alternative column access patterns
            try:
                close = raw_df.xs(ticker, axis=1, level=1)["Close"]
                volume = raw_df.xs(ticker, axis=1, level=1)["Volume"]
            except Exception as exc:
                raise KeyError(
                    f"Cannot extract Close/Volume for ticker '{ticker}'. "
                    f"Available tickers: {raw_df.columns.get_level_values(1).unique().tolist()}. "
                    f"Error: {exc}"
                )

        close = close.ffill().bfill().astype(float)
        volume = volume.ffill().bfill().fillna(1.0).astype(float)

        feats = _compute_single_ticker_features(close, volume)
        ticker_frames[ticker] = feats

    # Stack into MultiIndex columns (feature, ticker)
    combined = pd.concat(ticker_frames, axis=1)  # level-0 = ticker, level-1 = feature
    combined.columns = combined.columns.swaplevel(0, 1)  # → (feature, ticker)
    combined = combined.sort_index(axis=1)

    # Drop warm-up rows
    combined = combined.iloc[_WARMUP:].copy()
    combined = combined.ffill().bfill()

    return combined


# ═══════════════════════════════════════════════════════════════════════════
#  SEPARATE SCALERS FOR STOCKS VS CRYPTO
# ═══════════════════════════════════════════════════════════════════════════


def _fit_scaler_for_group(
    feat_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit per-feature mean and std across (time × assets) for one asset group.

    feat_matrix : shape (T, n_group_assets, N_FEAT)

    Returns (mean, std) each of shape (N_FEAT,).
    """
    # Reshape to (T * n_assets, N_FEAT) and compute statistics
    flat = feat_matrix.reshape(-1, N_FEAT)
    mean = np.nanmean(flat, axis=0).astype(np.float32)
    std = np.nanstd(flat, axis=0).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std)  # avoid division by zero
    return mean, std


def _apply_scaler(
    feat_matrix: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Z-score normalise feat_matrix using pre-fitted mean/std. Clips to [-4, 4]."""
    normed = (feat_matrix - mean[np.newaxis, np.newaxis, :]) / std[
        np.newaxis, np.newaxis, :
    ]
    return np.clip(normed, -4.0, 4.0).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE MATRIX BUILDER
# ═══════════════════════════════════════════════════════════════════════════


def _build_matrix(feature_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """
    Convert the (feature, ticker) MultiIndex DataFrame into a 3-D numpy array.

    Returns:
        arr   : shape (T, N_ASSETS, N_FEAT), dtype float32
                Ticker order = ALL_TICKERS; Feature order = FEATURE_NAMES
        dates : list of date strings length T
    """
    T = len(feature_df)
    arr = np.zeros((T, N_ASSETS, N_FEAT), dtype=np.float32)

    for a_idx, ticker in enumerate(ALL_TICKERS):
        for f_idx, feat in enumerate(FEATURE_NAMES):
            try:
                col = feature_df[(feat, ticker)]
            except KeyError:
                print(
                    f"  [Preprocessor] WARNING: ({feat}, {ticker}) missing — filling 0"
                )
                col = pd.Series(0.0, index=feature_df.index)
            arr[:, a_idx, f_idx] = col.values.astype(np.float32)

    dates = [str(d.date()) for d in feature_df.index]
    return arr, dates


# ═══════════════════════════════════════════════════════════════════════════
#  RAW PRICE EXTRACTOR  (needed by TradingEnv for realistic order execution)
# ═══════════════════════════════════════════════════════════════════════════


def extract_raw_prices(raw_df: pd.DataFrame, warmup: int = _WARMUP) -> np.ndarray:
    """
    Extract Close prices for all tickers aligned to ALL_TICKERS order.

    Returns array of shape (T - warmup, N_ASSETS) dtype float32.
    """
    frames = []
    for ticker in ALL_TICKERS:
        try:
            col = raw_df["Close"][ticker].copy()
        except KeyError:
            col = raw_df.xs(ticker, axis=1, level=1)["Close"]
        frames.append(col.ffill().bfill().astype(np.float32))

    price_df = pd.concat(frames, axis=1)
    price_df.columns = ALL_TICKERS
    return price_df.iloc[warmup:].values.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN PUBLIC FUNCTION
# ═══════════════════════════════════════════════════════════════════════════


def prepare_datasets() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]
]:
    """
    Full pipeline: download → feature engineering → separate stock/crypto
    normalisation → save → return arrays.

    ┌─────────────────────────────────────────────────────────┐
    │  Stocks  → fit stock_scaler  on train → apply to both   │
    │  Crypto  → fit crypto_scaler on train → apply to both   │
    │  The two scaled groups are concatenated along asset dim  │
    └─────────────────────────────────────────────────────────┘

    Returns:
        train_arr     : (T_train, N_ASSETS, N_FEAT) float32  — normalised features
        test_arr      : (T_test,  N_ASSETS, N_FEAT) float32
        train_prices  : (T_train, N_ASSETS)          float32  — raw close prices
        test_prices   : (T_test,  N_ASSETS)           float32
        train_dates   : list[str]
        test_dates    : list[str]
    """
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)

    # ── Download raw data ────────────────────────────────────────────────
    print("[Preprocessor] Loading / downloading raw data …")
    train_raw = load_or_download_train()
    test_raw = load_or_download_test()

    # ── Compute features ─────────────────────────────────────────────────
    print("[Preprocessor] Computing features for train set …")
    train_feat_df = compute_all_features(train_raw)
    print("[Preprocessor] Computing features for test  set …")
    test_feat_df = compute_all_features(test_raw)

    # Align date indices (test uses train feature columns exactly)
    train_arr, train_dates = _build_matrix(train_feat_df)
    test_arr, test_dates = _build_matrix(test_feat_df)

    # ── Eliminate NaN / Inf at the source ────────────────────────────────
    # Technical indicators (RSI, MACD, Bollinger Bands) require a rolling
    # warmup window.  Even after dropping the first _WARMUP rows, edge cases
    # (e.g. zero-volume days, missing crypto weekends) can leave isolated
    # NaN or ±Inf values.  Replace them with 0.0 here so they never reach
    # the LSTM — a single NaN in the hidden state corrupts every subsequent
    # step in the sequence.
    def _sanitize(arr: np.ndarray, name: str) -> np.ndarray:
        n_bad = int(np.sum(~np.isfinite(arr)))
        if n_bad > 0:
            print(
                f"[Preprocessor] Replacing {n_bad} NaN/Inf values in {name} "
                f"({n_bad / arr.size:.2%} of all values) with 0.0"
            )
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    train_arr = _sanitize(train_arr, "train_arr")
    test_arr = _sanitize(test_arr, "test_arr")

    # ── Extract raw prices (for TradingEnv order execution) ───────────────
    train_prices = extract_raw_prices(train_raw, _WARMUP)
    test_prices = extract_raw_prices(test_raw, _WARMUP)

    # Align lengths (raw_prices may differ by 1 row due to pct_change)
    min_train = min(len(train_arr), len(train_prices))
    train_arr = train_arr[:min_train]
    train_prices = train_prices[:min_train]
    train_dates = train_dates[:min_train]

    min_test = min(len(test_arr), len(test_prices))
    test_arr = test_arr[:min_test]
    test_prices = test_prices[:min_test]
    test_dates = test_dates[:min_test]

    # ── Asset group indices ───────────────────────────────────────────────
    n_stocks = len(TICKERS_STOCKS)  # 5  → indices 0..4
    n_crypto = len(TICKERS_CRYPTO)  # 5  → indices 5..9

    # ── Fit SEPARATE scalers on train data only ───────────────────────────
    print("[Preprocessor] Fitting STOCK scaler on train data …")
    stock_mean, stock_std = _fit_scaler_for_group(train_arr[:, :n_stocks, :])

    print("[Preprocessor] Fitting CRYPTO scaler on train data …")
    crypto_mean, crypto_std = _fit_scaler_for_group(train_arr[:, n_stocks:, :])

    # ── Apply scalers ────────────────────────────────────────────────────
    # Train
    train_arr[:, :n_stocks, :] = _apply_scaler(
        train_arr[:, :n_stocks, :], stock_mean, stock_std
    )
    train_arr[:, n_stocks:, :] = _apply_scaler(
        train_arr[:, n_stocks:, :], crypto_mean, crypto_std
    )

    # Test (use train statistics — no data leakage)
    test_arr[:, :n_stocks, :] = _apply_scaler(
        test_arr[:, :n_stocks, :], stock_mean, stock_std
    )
    test_arr[:, n_stocks:, :] = _apply_scaler(
        test_arr[:, n_stocks:, :], crypto_mean, crypto_std
    )

    # ── Final sanitize AFTER scaling (z-score can still produce NaN/Inf
    #    if std was near-zero for a feature, even with the 1e-8 guard) ────
    train_arr = _sanitize(train_arr, "train_arr (post-scale)")
    test_arr = _sanitize(test_arr, "test_arr  (post-scale)")

    # ── Save scaler parameters ────────────────────────────────────────────
    np.savez(
        SCALER_PATH,
        stock_mean=stock_mean,
        stock_std=stock_std,
        crypto_mean=crypto_mean,
        crypto_std=crypto_std,
    )
    print(f"[Preprocessor] Scaler params saved → {SCALER_PATH}")

    # ── Save flattened CSVs ───────────────────────────────────────────────
    _save_arr_csv(train_arr, train_dates, TRAIN_CSV)
    _save_arr_csv(test_arr, test_dates, TEST_CSV)
    _save_arr_csv(
        train_prices,
        train_dates,
        os.path.join(DATA_CACHE_DIR, "train_prices.csv"),
        is_prices=True,
    )
    _save_arr_csv(
        test_prices,
        test_dates,
        os.path.join(DATA_CACHE_DIR, "test_prices.csv"),
        is_prices=True,
    )

    _print_summary(train_arr, test_arr, stock_mean, stock_std, crypto_mean, crypto_std)

    return train_arr, test_arr, train_prices, test_prices, train_dates, test_dates


def load_datasets() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]
]:
    """
    Load pre-built arrays from CSV cache. Raises FileNotFoundError if missing.
    Call prepare_datasets() first to generate the cache.
    """
    required = [TRAIN_CSV, TEST_CSV, SCALER_PATH]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"Cache files missing: {missing}\n"
            "Run prepare_datasets() first (or: python data/preprocessor.py)."
        )

    print("[Preprocessor] Loading cached datasets …")
    train_arr, train_dates = _load_arr_csv(TRAIN_CSV)
    test_arr, test_dates = _load_arr_csv(TEST_CSV)

    price_train_path = os.path.join(DATA_CACHE_DIR, "train_prices.csv")
    price_test_path = os.path.join(DATA_CACHE_DIR, "test_prices.csv")
    train_prices, _ = _load_prices_csv(price_train_path)
    test_prices, _ = _load_prices_csv(price_test_path)

    print(f"[Preprocessor] Loaded — train: {train_arr.shape}, test: {test_arr.shape}")
    return train_arr, test_arr, train_prices, test_prices, train_dates, test_dates


# ═══════════════════════════════════════════════════════════════════════════
#  CSV SAVE / LOAD HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _save_arr_csv(
    arr: np.ndarray, dates: list[str], path: str, is_prices: bool = False
):
    """Save 3-D feature array (T, N_ASSETS, N_FEAT) or 2-D price array to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if is_prices:
        df = pd.DataFrame(arr, index=dates, columns=ALL_TICKERS)
    else:
        T, A, F = arr.shape
        flat = arr.reshape(T, A * F)
        cols = [f"{ticker}__{feat}" for ticker in ALL_TICKERS for feat in FEATURE_NAMES]
        df = pd.DataFrame(flat, index=dates, columns=cols)
    df.index.name = "date"
    df.to_csv(path)
    print(f"[Preprocessor] Saved → {path}  shape={arr.shape}")


def _load_arr_csv(path: str) -> tuple[np.ndarray, list[str]]:
    """Load feature CSV back into (T, N_ASSETS, N_FEAT) array."""
    df = pd.read_csv(path, index_col=0)
    dates = df.index.tolist()
    T = len(df)
    arr = df.values.astype(np.float32).reshape(T, N_ASSETS, N_FEAT)
    # Sanitize after loading — CSV round-trip can reintroduce edge-case NaN
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr, dates


def _load_prices_csv(path: str) -> tuple[np.ndarray, list[str]]:
    """Load price CSV back into (T, N_ASSETS) array."""
    df = pd.read_csv(path, index_col=0)
    return df.values.astype(np.float32), df.index.tolist()


# ═══════════════════════════════════════════════════════════════════════════
#  SUMMARY PRINTER
# ═══════════════════════════════════════════════════════════════════════════


def _print_summary(train_arr, test_arr, stock_mean, stock_std, crypto_mean, crypto_std):
    print("\n" + "=" * 62)
    print("  PREPROCESSOR SUMMARY")
    print("=" * 62)
    print(
        f"  Train shape : {train_arr.shape}  "
        f"({train_arr.shape[0]} days × {N_ASSETS} assets × {N_FEAT} features)"
    )
    print(f"  Test  shape : {test_arr.shape}")
    print()
    print(
        f"  {'Feature':<18}  {'Stock mean':>10}  {'Stock std':>10}  "
        f"{'Crypto mean':>12}  {'Crypto std':>10}"
    )
    print(f"  {'-' * 18}  {'-' * 10}  {'-' * 10}  {'-' * 12}  {'-' * 10}")
    for i, feat in enumerate(FEATURE_NAMES):
        print(
            f"  {feat:<18}  {stock_mean[i]:>10.4f}  {stock_std[i]:>10.4f}  "
            f"{crypto_mean[i]:>12.4f}  {crypto_std[i]:>10.4f}"
        )
    print("=" * 62)
    print("  Stock  scaler fitted on stocks  only (AAPL, GOOGL, MSFT, TSLA, AMZN)")
    print("  Crypto scaler fitted on crypto  only (BTC, ETH, BNB, SOL, ADA)")
    print("  Test data normalised with TRAIN statistics (no data leakage)")
    print("=" * 62 + "\n")


# ═══════════════════════════════════════════════════════════════════════════
#  STANDALONE TEST
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = (
        prepare_datasets()
    )
    print(f"train_arr shape  : {train_arr.shape}")
    print(f"test_arr  shape  : {test_arr.shape}")
    print(f"train_prices     : {train_prices.shape}")
    print(f"train_dates[0]   : {train_dates[0]}  →  {train_dates[-1]}")
    print(f"test_dates[0]    : {test_dates[0]}   →  {test_dates[-1]}")
    print("\nFirst row of features (asset 0 = AAPL):")
    print(dict(zip(FEATURE_NAMES, train_arr[0, 0, :])))
    print("\nFirst row of features (asset 5 = BTC-USD):")
    print(dict(zip(FEATURE_NAMES, train_arr[0, 5, :])))
