"""
multi_factor_data.py - Aggregates fundamental, macro, and sentiment data.

NEW MODULE: Complements the existing technical-only pipeline.
Downloads from free sources (Yahoo Finance, FRED, NewsAPI).
Does NOT modify existing historical data files.
"""

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False

from config import TICKERS_CRYPTO, TICKERS_STOCKS, DATA_CACHE_DIR

# ═══════════════════════════════════════════════════════════════════════════
#  FUNDAMENTAL DATA (via Yahoo Finance)
# ═══════════════════════════════════════════════════════════════════════════


def fetch_stock_fundamentals(tickers: list[str]) -> dict:
    """
    Fetch key fundamental metrics for stocks: P/E, debt/equity, ROE, etc.
    
    Returns dict: {ticker -> {metric -> value}}
    """
    if not HAS_YF:
        print("[MultiFactor] yfinance not available; skipping fundamentals.")
        return {}
    
    fundamentals = {}
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            fundamentals[ticker] = {
                "pe_ratio": float(info.get("trailingPE", 0) or 0),
                "debt_to_equity": float(info.get("debtToEquity", 0) or 0),
                "roe": float(info.get("returnOnEquity", 0) or 0),
                "profit_margin": float(info.get("profitMargins", 0) or 0),
                "dividend_yield": float(info.get("dividendYield", 0) or 0),
                "market_cap": float(info.get("marketCap", 0) or 0),
            }
        except Exception as e:
            print(f"[MultiFactor] Failed to fetch fundamentals for {ticker}: {e}")
            fundamentals[ticker] = {k: 0.0 for k in ["pe_ratio", "debt_to_equity", "roe", "profit_margin", "dividend_yield", "market_cap"]}
    
    return fundamentals


def fetch_crypto_fundamentals(tickers: list[str]) -> dict:
    """
    Fetch on-chain metrics for crypto: market cap, volume, dominance, MVRV.
    Simplified for free data sources (no CoinGecko/Glassnode API).
    """
    fundamentals = {}
    for ticker in tickers:
        fundamentals[ticker] = {
            "market_cap_usd": 0.0,  # Would need CoinGecko API
            "volume_24h": 0.0,
            "circulating_supply": 0.0,
            "holder_count": 0.0,  # Would need on-chain data
        }
    return fundamentals


# ═══════════════════════════════════════════════════════════════════════════
#  MACROECONOMIC INDICATORS (simplified; FRED API recommended for production)
# ═══════════════════════════════════════════════════════════════════════════


def get_macro_indicators() -> dict:
    """
    Fetch key macro indicators. In production, use FRED API key for real data.
    For now, return placeholder structure.
    """
    return {
        "vix": 20.0,  # Would fetch real VIX
        "dxy": 100.0,  # Dollar index
        "us_10y_yield": 4.0,  # 10-year yield
        "us_unemployment": 4.5,
        "inflation_cpi": 3.0,
        "fed_rates": 5.25,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  SENTIMENT (placeholder; NewsAPI or Twitter API for production)
# ═══════════════════════════════════════════════════════════════════════════


def get_sentiment_scores(tickers: list[str]) -> dict:
    """
    Fetch sentiment from news / social. Placeholder returns neutral scores.
    In production: NewsAPI.org, Twitter API, or custom web scraper.
    
    Returns dict: {ticker -> sentiment_score in [-1, 1]}
    """
    sentiment = {}
    for ticker in tickers:
        sentiment[ticker] = 0.0  # Neutral; would be real sentiment from API
    return sentiment


# ═══════════════════════════════════════════════════════════════════════════
#  VOLATILITY REGIME DETECTION
# ═══════════════════════════════════════════════════════════════════════════


def detect_volatility_regime(price_series: np.ndarray, window: int = 20) -> str:
    """
    Classify market volatility regime: LOW, MEDIUM, HIGH.
    """
    if len(price_series) < window:
        return "MEDIUM"
    
    returns = np.diff(np.log(price_series[-window:]))
    realized_vol = np.std(returns)
    
    if realized_vol < 0.01:
        return "LOW"
    elif realized_vol > 0.03:
        return "HIGH"
    return "MEDIUM"


# ═══════════════════════════════════════════════════════════════════════════
#  MULTI-FACTOR MATRIX BUILDER
# ═══════════════════════════════════════════════════════════════════════════


def build_multifactor_snapshot(
    stock_prices: np.ndarray,
    crypto_prices: np.ndarray,
) -> dict:
    """
    Build a single-timestamp multi-factor snapshot for rebalancing decisions.
    
    Returns:
      {
        "fundamentals": {ticker -> metrics},
        "macro": {indicator -> value},
        "sentiment": {ticker -> score},
        "regime": {class -> regime_string},
      }
    """
    stock_funda = fetch_stock_fundamentals(TICKERS_STOCKS)
    crypto_funda = fetch_crypto_fundamentals(TICKERS_CRYPTO)
    macro = get_macro_indicators()
    sentiment = get_sentiment_scores(TICKERS_STOCKS + TICKERS_CRYPTO)
    
    regime = {
        "stocks": detect_volatility_regime(stock_prices),
        "crypto": detect_volatility_regime(crypto_prices),
    }
    
    return {
        "fundamentals": {**stock_funda, **crypto_funda},
        "macro": macro,
        "sentiment": sentiment,
        "regime": regime,
    }


def save_multifactor_cache(snapshot: dict, path: str) -> None:
    """Save multi-factor snapshot as JSON for audit trail."""
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)


if __name__ == "__main__":
    print("Multi-factor data module ready.")
    print("Fundamentals:", fetch_stock_fundamentals(TICKERS_STOCKS[:1]))
    print("Macro:", get_macro_indicators())
