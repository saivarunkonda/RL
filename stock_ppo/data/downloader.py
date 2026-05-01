"""
downloader.py - Downloads and caches OHLCV data for all stock + crypto tickers.

Stocks  : AAPL, GOOGL, MSFT, TSLA, AMZN  (NYSE/NASDAQ, weekdays only)
Crypto  : BTC-USD, ETH-USD, BNB-USD, SOL-USD, ADA-USD  (24/7, all calendar days)

Because the two asset classes trade on different calendars, they are downloaded
and cached separately then aligned on a common business-day index.
"""

import os
import warnings

import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── re-export so callers can do `from data.downloader import *`
try:
    from config import (
        ALL_TICKERS,
        DATA_CACHE_DIR,
        TEST_END,
        TEST_START,
        TICKERS_CRYPTO,
        TICKERS_STOCKS,
        TRAIN_END,
        TRAIN_START,
    )
except ImportError:
    # Fallback if run standalone
    TICKERS_STOCKS = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
    TICKERS_CRYPTO = ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "ADA-USD"]
    ALL_TICKERS = TICKERS_STOCKS + TICKERS_CRYPTO
    DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
    TRAIN_START, TRAIN_END = "2019-01-01", "2022-12-31"
    TEST_START, TEST_END = "2023-01-01", "2024-12-31"

# Cache file names (one for each split)
_STOCK_TRAIN_CACHE = os.path.join(DATA_CACHE_DIR, "stocks_train_raw.csv")
_CRYPTO_TRAIN_CACHE = os.path.join(DATA_CACHE_DIR, "crypto_train_raw.csv")
_STOCK_TEST_CACHE = os.path.join(DATA_CACHE_DIR, "stocks_test_raw.csv")
_CRYPTO_TEST_CACHE = os.path.join(DATA_CACHE_DIR, "crypto_test_raw.csv")
_COMBINED_TRAIN = os.path.join(DATA_CACHE_DIR, "combined_train_raw.csv")
_COMBINED_TEST = os.path.join(DATA_CACHE_DIR, "combined_test_raw.csv")

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


# ═══════════════════════════════════════════════════════════════════════════
#  LOW-LEVEL DOWNLOAD HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _download_group(
    tickers: list[str], start: str, end: str, label: str
) -> pd.DataFrame:
    """
    Download OHLCV data for a list of tickers via yfinance.

    Returns a DataFrame with a 2-level column MultiIndex:
        Level 0 : OHLCV field  (Open / High / Low / Close / Volume)
        Level 1 : ticker symbol

    Rows are indexed by date (DatetimeIndex).
    """
    print(f"  [Downloader] Fetching {label} tickers: {tickers} ({start} → {end}) …")

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,  # adjusts for splits/dividends
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise RuntimeError(
            f"yfinance returned an empty DataFrame for {label} tickers. "
            "Check your internet connection and ticker symbols."
        )

    # yfinance ≥ 0.2 returns a MultiIndex (Price, Ticker) when len(tickers)>1
    # Normalise to (Field, Ticker) MultiIndex
    if isinstance(raw.columns, pd.MultiIndex):
        # swap levels so level-0 = OHLCV field, level-1 = ticker
        if raw.columns.names[0] != "Price":
            raw.columns = raw.columns.swaplevel(0, 1)
        # rename level-0 to "Price" just for clarity, keep OHLCV names
        raw = raw.sort_index(axis=1)
    else:
        # Single ticker → add ticker level
        ticker = tickers[0]
        raw.columns = pd.MultiIndex.from_product([raw.columns, [ticker]])

    # Keep only standard OHLCV columns (drop 'Adj Close' if present)
    keep = [c for c in raw.columns.get_level_values(0).unique() if c in OHLCV_COLS]
    raw = raw[keep]

    print(
        f"  [Downloader] {label}: {len(raw)} rows, "
        f"{raw.columns.get_level_values(1).nunique()} tickers."
    )
    return raw


def _fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill then backward-fill missing values in every column."""
    return df.ffill().bfill()


# ═══════════════════════════════════════════════════════════════════════════
#  ALIGN STOCKS + CRYPTO ON BUSINESS-DAY CALENDAR
# ═══════════════════════════════════════════════════════════════════════════


def _align_on_bdays(stocks_df: pd.DataFrame, crypto_df: pd.DataFrame) -> pd.DataFrame:
    """
    Stocks only trade on business days; crypto trades every day.
    Strategy:
        1. Reindex BOTH on the union of their date indices
           (includes weekends from crypto).
        2. Forward-fill stock prices on non-trading days (price didn't move).
        3. Reindex to business days only — this gives a common calendar
           where crypto weekend gaps are filled and stocks have real prices.

    Returns a combined DataFrame with MultiIndex columns (Field, Ticker)
    and a DatetimeIndex covering business days only.
    """
    # Combine on a full union index first
    union_idx = stocks_df.index.union(crypto_df.index)
    stocks_reindexed = stocks_df.reindex(union_idx).ffill().bfill()
    crypto_reindexed = crypto_df.reindex(union_idx).ffill().bfill()

    combined = pd.concat([stocks_reindexed, crypto_reindexed], axis=1)
    combined = combined.sort_index()

    # Keep only business days so episode lengths are consistent
    bday_mask = combined.index.dayofweek < 5  # Mon–Fri
    combined = combined[bday_mask]
    combined = combined.ffill().bfill()

    print(
        f"  [Downloader] Aligned combined dataset: {len(combined)} business days, "
        f"{combined.columns.get_level_values(1).nunique()} tickers."
    )
    return combined


# ═══════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════


def download_split(
    start: str, end: str, stock_cache: str, crypto_cache: str, combined_cache: str
) -> pd.DataFrame:
    """
    Download (or load from cache) stock + crypto data for a date range.

    Stocks and crypto are downloaded separately (different calendars),
    then aligned on business days and combined into a single DataFrame
    that is saved to *combined_cache*.

    Returns the combined DataFrame.
    """
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)

    # ── Stocks ──────────────────────────────────────────────────────────
    if os.path.exists(stock_cache):
        print(f"  [Downloader] Loading cached stocks → {stock_cache}")
        stocks_df = pd.read_csv(
            stock_cache, header=[0, 1], index_col=0, parse_dates=True
        )
    else:
        stocks_df = _download_group(TICKERS_STOCKS, start, end, "Stocks")
        stocks_df = _fill_missing(stocks_df)
        stocks_df.to_csv(stock_cache)
        print(f"  [Downloader] Stocks cached → {stock_cache}")

    # ── Crypto ───────────────────────────────────────────────────────────
    if os.path.exists(crypto_cache):
        print(f"  [Downloader] Loading cached crypto  → {crypto_cache}")
        crypto_df = pd.read_csv(
            crypto_cache, header=[0, 1], index_col=0, parse_dates=True
        )
    else:
        crypto_df = _download_group(TICKERS_CRYPTO, start, end, "Crypto")
        crypto_df = _fill_missing(crypto_df)
        crypto_df.to_csv(crypto_cache)
        print(f"  [Downloader] Crypto cached  → {crypto_cache}")

    # ── Align & combine ─────────────────────────────────────────────────
    combined = _align_on_bdays(stocks_df, crypto_df)
    combined.to_csv(combined_cache)
    print(f"  [Downloader] Combined data cached → {combined_cache}\n")
    return combined


def load_or_download_train() -> pd.DataFrame:
    """Return the training-period combined OHLCV DataFrame."""
    if os.path.exists(_COMBINED_TRAIN):
        print(f"[Downloader] Loading train cache: {_COMBINED_TRAIN}")
        df = pd.read_csv(_COMBINED_TRAIN, header=[0, 1], index_col=0, parse_dates=True)
        return df
    print("[Downloader] Train cache not found — downloading …")
    return download_split(
        TRAIN_START, TRAIN_END, _STOCK_TRAIN_CACHE, _CRYPTO_TRAIN_CACHE, _COMBINED_TRAIN
    )


def load_or_download_test() -> pd.DataFrame:
    """Return the test-period combined OHLCV DataFrame."""
    if os.path.exists(_COMBINED_TEST):
        print(f"[Downloader] Loading test  cache: {_COMBINED_TEST}")
        df = pd.read_csv(_COMBINED_TEST, header=[0, 1], index_col=0, parse_dates=True)
        return df
    print("[Downloader] Test cache not found — downloading …")
    return download_split(
        TEST_START, TEST_END, _STOCK_TEST_CACHE, _CRYPTO_TEST_CACHE, _COMBINED_TEST
    )


def clear_cache():
    """Delete all cached CSV files (forces a fresh download next run)."""
    for path in [
        _STOCK_TRAIN_CACHE,
        _CRYPTO_TRAIN_CACHE,
        _STOCK_TEST_CACHE,
        _CRYPTO_TEST_CACHE,
        _COMBINED_TRAIN,
        _COMBINED_TEST,
    ]:
        if os.path.exists(path):
            os.remove(path)
            print(f"[Downloader] Deleted cache: {path}")


# ═══════════════════════════════════════════════════════════════════════════
#  QUICK SANITY CHECK (run this file directly)
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Downloader sanity check")
    print("=" * 60)

    train_df = load_or_download_train()
    test_df = load_or_download_test()

    print(f"\nTrain shape : {train_df.shape}")
    print(f"Test  shape : {test_df.shape}")
    print(
        f"\nTickers present: "
        f"{sorted(train_df.columns.get_level_values(1).unique().tolist())}"
    )
    print(
        f"\nTrain date range: {train_df.index[0].date()} → {train_df.index[-1].date()}"
    )
    print(f"Test  date range: {test_df.index[0].date()} → {test_df.index[-1].date()}")
    print("\nFirst 3 rows (Close prices):")
    print(train_df["Close"].head(3).to_string())
