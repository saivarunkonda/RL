"""
multi_factor_data.py - External factor snapshot for live signals and portfolio.

This module adds a lightweight news-sentiment + macro context layer on top of
price/volume technical features. It is optional and does not change the core
training tensor shape.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

try:
    import yfinance as yf
    HAS_YF = True
except Exception:
    HAS_YF = False

from config import TICKERS_CRYPTO, TICKERS_STOCKS

POSITIVE_WORDS = {
    "beat", "beats", "bull", "bullish", "growth", "surge", "surges",
    "rally", "rallies", "record", "strong", "upgrade", "upgrades",
    "profit", "profits", "positive", "win", "wins", "gain", "gains",
    "optimistic", "improve", "improves", "improving", "expansion",
}
NEGATIVE_WORDS = {
    "miss", "misses", "bear", "bearish", "drop", "drops", "fall", "falls",
    "slump", "slumps", "weak", "downgrade", "downgrades", "loss", "losses",
    "negative", "risk", "risks", "concern", "concerns", "lawsuit", "hack",
    "hackers", "crash", "crashes", "selloff", "probe", "probe", "fear",
}


def _score_text(text: str) -> float:
    text = (text or "").lower()
    words = re.findall(r"[a-zA-Z']+", text)
    if not words:
        return 0.0
    pos = sum(w in POSITIVE_WORDS for w in words)
    neg = sum(w in NEGATIVE_WORDS for w in words)
    raw = (pos - neg) / max(len(words) ** 0.5, 1.0)
    return float(np.clip(raw * 3.0, -1.0, 1.0))


def _yfinance_news_for_ticker(ticker: str, limit: int = 10) -> list[dict[str, Any]]:
    if not HAS_YF:
        return []
    try:
        news = yf.Ticker(ticker).news or []
        return news[:limit]
    except Exception:
        return []


def get_news_sentiment_scores(tickers: list[str]) -> dict[str, float]:
    """Return sentiment in [-1, 1] for each ticker using available news headlines."""
    scores: dict[str, float] = {}
    for ticker in tickers:
        items = _yfinance_news_for_ticker(ticker)
        if not items:
            scores[ticker] = 0.0
            continue

        headline_scores = []
        for item in items:
            title = str(item.get("title", ""))
            summary = str(item.get("summary", ""))
            headline_scores.append(_score_text(f"{title}. {summary}"))

        if headline_scores:
            scores[ticker] = float(np.clip(np.mean(headline_scores), -1.0, 1.0))
        else:
            scores[ticker] = 0.0
    return scores


def get_macro_context() -> dict[str, float]:
    """Simple macro context placeholder that can be extended later."""
    return {
        "vix": 20.0,
        "risk_appetite": 0.0,
        "macro_bias": 0.0,
    }


def build_multifactor_snapshot() -> dict[str, Any]:
    """Build a compact external-factor snapshot for stocks + crypto."""
    tickers = TICKERS_STOCKS + TICKERS_CRYPTO
    sentiment = get_news_sentiment_scores(tickers)
    macro = get_macro_context()

    stock_sent = float(np.mean([sentiment.get(t, 0.0) for t in TICKERS_STOCKS]))
    crypto_sent = float(np.mean([sentiment.get(t, 0.0) for t in TICKERS_CRYPTO]))

    # Higher VIX = lower risk appetite.
    vix = macro.get("vix", 20.0)
    risk_appetite = float(np.clip(20.0 / max(vix, 1.0), 0.5, 1.5))

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "sentiment": sentiment,
        "macro": {
            **macro,
            "risk_appetite": risk_appetite,
        },
        "summary": {
            "stock_sentiment": stock_sent,
            "crypto_sentiment": crypto_sent,
        },
    }
