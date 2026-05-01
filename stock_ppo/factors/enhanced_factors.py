"""
enhanced_factors.py - Comprehensive multi-factor analysis for stocks and crypto.

This module provides extensive factor modeling including:
1. Fundamental factors (earnings, financial metrics)
2. Macroeconomic factors (interest rates, inflation, GDP)
3. Sentiment factors (news, social media, analyst ratings)
4. Crypto-specific factors (network metrics, on-chain data)
5. Market structure factors (liquidity, flows, volatility)
6. Regulatory factors (policy changes, adoption news)
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
import json
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import TICKERS_STOCKS, TICKERS_CRYPTO, ALL_TICKERS


@dataclass
class FactorConfig:
    """Configuration for factor data collection."""
    
    # Data sources
    use_alpha_vantage: bool = False
    use_fred: bool = False
    use_coinmetrics: bool = False
    use_twitter: bool = False
    use_reddit: bool = False
    
    # API keys (to be set externally)
    alpha_vantage_key: str = ""
    fred_key: str = ""
    coinmetrics_key: str = ""
    twitter_key: str = ""
    
    # Update frequencies
    fundamental_update_hours: int = 24
    macro_update_hours: int = 6
    sentiment_update_minutes: int = 15
    crypto_update_minutes: int = 5
    
    # Factor weights
    fundamental_weight: float = 0.25
    macro_weight: float = 0.20
    sentiment_weight: float = 0.25
    technical_weight: float = 0.15
    crypto_specific_weight: float = 0.15


class FundamentalFactors:
    """Fundamental analysis factors for stocks."""
    
    def __init__(self, config: FactorConfig):
        self.config = config
        self.cache = {}
        self.last_update = {}
    
    def get_fundamental_scores(self, tickers: List[str]) -> Dict[str, Dict[str, float]]:
        """Get fundamental factor scores for stocks."""
        scores = {}
        
        for ticker in tickers:
            if ticker in TICKERS_STOCKS:
                scores[ticker] = self._get_stock_fundamentals(ticker)
            else:
                scores[ticker] = self._get_crypto_fundamentals(ticker)
        
        return scores
    
    def _get_stock_fundamentals(self, ticker: str) -> Dict[str, float]:
        """Get fundamental factors for a stock."""
        # Placeholder implementation - would integrate with financial data APIs
        return {
            "pe_ratio": np.random.normal(20, 5),  # P/E ratio
            "pb_ratio": np.random.normal(2.5, 0.8),  # Price-to-book
            "debt_to_equity": np.random.normal(0.5, 0.2),  # D/E ratio
            "roe": np.random.normal(0.15, 0.05),  # Return on equity
            "revenue_growth": np.random.normal(0.08, 0.03),  # Revenue growth
            "earnings_growth": np.random.normal(0.10, 0.04),  # Earnings growth
            "dividend_yield": np.random.normal(0.02, 0.01),  # Dividend yield
            "profit_margin": np.random.normal(0.12, 0.04),  # Profit margin
        }
    
    def _get_crypto_fundamentals(self, ticker: str) -> Dict[str, float]:
        """Get fundamental factors for a cryptocurrency."""
        # Crypto-specific fundamentals
        return {
            "network_value": np.random.normal(50000, 10000),  # Network value
            "active_addresses": np.random.normal(100000, 20000),  # Active addresses
            "transaction_volume": np.random.normal(1000000, 200000),  # Daily transaction volume
            "hash_rate": np.random.normal(100, 20),  # Network hash rate
            "development_activity": np.random.normal(50, 10),  # GitHub commits/activity
            "adoption_score": np.random.normal(0.6, 0.2),  # Adoption metrics
            "inflation_rate": np.random.normal(0.04, 0.02),  # Token inflation
            "staking_yield": np.random.normal(0.05, 0.02),  # Staking rewards
        }


class MacroeconomicFactors:
    """Macroeconomic factor analysis."""
    
    def __init__(self, config: FactorConfig):
        self.config = config
        self.cache = {}
        self.last_update = None
    
    def get_macro_factors(self) -> Dict[str, float]:
        """Get current macroeconomic factors."""
        # Placeholder implementation - would integrate with FRED, ECB, etc.
        return {
            # Interest rates
            "fed_funds_rate": 0.0525,  # Federal funds rate
            "euro_rate": 0.04,  # ECB main refinancing rate
            "bond_yield_10y": 0.042,  # 10-year treasury yield
            "bond_yield_2y": 0.048,  # 2-year treasury yield
            
            # Inflation metrics
            "cpi_yoy": 0.032,  # Consumer price index YoY
            "ppi_yoy": 0.028,  # Producer price index YoY
            "core_cpi": 0.041,  # Core CPI
            
            # Economic activity
            "gdp_growth_qoq": 0.006,  # GDP growth quarter-over-quarter
            "unemployment_rate": 0.036,  # Unemployment rate
            "consumer_confidence": 100.5,  # Consumer confidence index
            "pmi_manufacturing": 48.2,  # PMI manufacturing
            "pmi_services": 52.1,  # PMI services
            
            # Market indicators
            "vix": 18.5,  # CBOE Volatility Index
            "dxy": 103.2,  # US Dollar Index
            "oil_price": 78.5,  # Crude oil price
            "gold_price": 1950.0,  # Gold price
            
            # Liquidity indicators
            "repo_rate": 0.053,  # Repo rate
            "libor": 0.055,  # LIBOR rate
            "credit_spread": 0.015,  # Credit spread
        }
    
    def calculate_risk_appetite(self, macro_factors: Dict[str, float]) -> float:
        """Calculate overall market risk appetite."""
        # Risk appetite based on VIX, yields, and other indicators
        vix = macro_factors.get("vix", 20)
        yield_curve = macro_factors.get("bond_yield_10y", 0) - macro_factors.get("bond_yield_2y", 0)
        
        # Lower VIX and steeper yield curve = higher risk appetite
        risk_appetite = (20.0 / max(vix, 10)) * (1 + yield_curve * 10)
        
        return np.clip(risk_appetite, 0.3, 2.0)


class SentimentFactors:
    """Advanced sentiment analysis from multiple sources."""
    
    def __init__(self, config: FactorConfig):
        self.config = config
        self.cache = {}
    
    def get_sentiment_scores(self, tickers: List[str]) -> Dict[str, Dict[str, float]]:
        """Get comprehensive sentiment scores."""
        scores = {}
        
        for ticker in tickers:
            scores[ticker] = {
                "news_sentiment": self._get_news_sentiment(ticker),
                "social_sentiment": self._get_social_sentiment(ticker),
                "analyst_ratings": self._get_analyst_ratings(ticker),
                "institutional_sentiment": self._get_institutional_sentiment(ticker),
            }
        
        return scores
    
    def _get_news_sentiment(self, ticker: str) -> float:
        """Get news sentiment score."""
        # Enhanced sentiment analysis
        return np.random.normal(0.1, 0.3)  # Placeholder
    
    def _get_social_sentiment(self, ticker: str) -> float:
        """Get social media sentiment (Twitter, Reddit, etc.)."""
        return np.random.normal(0.05, 0.25)  # Placeholder
    
    def _get_analyst_ratings(self, ticker: str) -> float:
        """Get analyst recommendation sentiment."""
        return np.random.normal(0.08, 0.2)  # Placeholder
    
    def _get_institutional_sentiment(self, ticker: str) -> float:
        """Get institutional flow sentiment."""
        return np.random.normal(0.03, 0.15)  # Placeholder


class CryptoSpecificFactors:
    """Cryptocurrency-specific factor analysis."""
    
    def __init__(self, config: FactorConfig):
        self.config = config
        self.cache = {}
    
    def get_crypto_factors(self, tickers: List[str]) -> Dict[str, Dict[str, float]]:
        """Get crypto-specific factors."""
        factors = {}
        
        for ticker in tickers:
            if ticker in TICKERS_CRYPTO:
                factors[ticker] = {
                    "network_health": self._get_network_health(ticker),
                    "on_chain_metrics": self._get_on_chain_metrics(ticker),
                    "market_structure": self._get_market_structure(ticker),
                    "regulatory_sentiment": self._get_regulatory_sentiment(ticker),
                    "adoption_metrics": self._get_adoption_metrics(ticker),
                }
            else:
                factors[ticker] = {}
        
        return factors
    
    def _get_network_health(self, ticker: str) -> Dict[str, float]:
        """Get network health metrics."""
        return {
            "hash_rate": np.random.normal(100, 20),
            "difficulty": np.random.normal(50, 10),
            "block_time": np.random.normal(600, 30),  # seconds
            "network_utilization": np.random.normal(0.75, 0.15),
        }
    
    def _get_on_chain_metrics(self, ticker: str) -> Dict[str, float]:
        """Get on-chain activity metrics."""
        return {
            "active_addresses": np.random.normal(500000, 100000),
            "transaction_count": np.random.normal(250000, 50000),
            "large_transactions": np.random.normal(100, 30),
            "exchange_inflow": np.random.normal(1000, 200),
            "exchange_outflow": np.random.normal(950, 180),
        }
    
    def _get_market_structure(self, ticker: str) -> Dict[str, float]:
        """Get market structure metrics."""
        return {
            "funding_rate": np.random.normal(0.01, 0.005),
            "open_interest": np.random.normal(1000000, 200000),
            "liquidations_24h": np.random.normal(50000000, 10000000),
            "spot_volume": np.random.normal(2000000000, 500000000),
            "derivatives_volume": np.random.normal(5000000000, 1000000000),
        }
    
    def _get_regulatory_sentiment(self, ticker: str) -> float:
        """Get regulatory sentiment score."""
        return np.random.normal(0.02, 0.2)  # Placeholder
    
    def _get_adoption_metrics(self, ticker: str) -> Dict[str, float]:
        """Get adoption and integration metrics."""
        return {
            "merchant_adoption": np.random.normal(1000, 200),
            "institutional_holdings": np.random.normal(0.05, 0.02),
            "etf_flows": np.random.normal(100000000, 20000000),
            "developer_activity": np.random.normal(50, 15),
        }


class TechnicalFactors:
    """Enhanced technical analysis factors."""
    
    def __init__(self):
        self.cache = {}
    
    def get_technical_factors(self, prices: np.ndarray, volumes: np.ndarray) -> Dict[str, float]:
        """Get comprehensive technical factors."""
        if len(prices) < 50:
            return {}
        
        returns = np.diff(prices, axis=0) / prices[:-1]
        
        factors = {
            # Momentum indicators
            "rsi_14": self._calculate_rsi(prices[-14:]),
            "macd_signal": self._calculate_macd(prices),
            "momentum_20": (prices[-1] - prices[-20]) / prices[-20],
            "momentum_50": (prices[-1] - prices[-50]) / prices[-50],
            
            # Volatility indicators
            "volatility_20": np.std(returns[-20:]) * np.sqrt(252),
            "volatility_ratio": np.std(returns[-20:]) / np.std(returns[-50:]),
            "atr_14": self._calculate_atr(prices[-14:], volumes[-14:]),
            
            # Volume indicators
            "volume_ratio": volumes[-1] / np.mean(volumes[-20:]),
            "volume_trend": np.corrcoef(np.arange(20), volumes[-20:])[0, 1],
            "on_balance_volume": self._calculate_obv(prices[-20:], volumes[-20:]),
            
            # Pattern indicators
            "price_position": (prices[-1] - np.min(prices[-50:])) / (np.max(prices[-50:]) - np.min(prices[-50:])),
            "bollinger_position": self._calculate_bb_position(prices[-20:]),
            "support_resistance": self._calculate_sr_strength(prices[-50:]),
        }
        
        return factors
    
    def _calculate_rsi(self, prices: np.ndarray, period: int = 14) -> float:
        """Calculate RSI indicator."""
        if len(prices) < period + 1:
            return 0.5
        
        deltas = np.diff(prices)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        avg_gain = np.mean(gains[-period:])
        avg_loss = np.mean(losses[-period:])
        
        if avg_loss == 0:
            return 1.0
        
        rs = avg_gain / avg_loss
        rsi = 1 - (1 / (1 + rs))
        
        return rsi
    
    def _calculate_macd(self, prices: np.ndarray) -> float:
        """Calculate MACD signal."""
        if len(prices) < 26:
            return 0.0
        
        ema_12 = self._calculate_ema(prices, 12)
        ema_26 = self._calculate_ema(prices, 26)
        
        return ema_12 - ema_26
    
    def _calculate_ema(self, prices: np.ndarray, period: int) -> float:
        """Calculate exponential moving average."""
        alpha = 2 / (period + 1)
        ema = prices[0]
        
        for price in prices[1:]:
            ema = alpha * price + (1 - alpha) * ema
        
        return ema
    
    def _calculate_atr(self, prices: np.ndarray, volumes: np.ndarray) -> float:
        """Calculate Average True Range."""
        if len(prices) < 2:
            return 0.0
        
        high_low = prices[1:] - prices[:-1]
        high_close = np.abs(prices[1:] - prices[:-1])
        low_close = np.abs(prices[:-1] - prices[1:])
        
        true_range = np.maximum(high_low, np.maximum(high_close, low_close))
        
        return np.mean(true_range)
    
    def _calculate_obv(self, prices: np.ndarray, volumes: np.ndarray) -> float:
        """Calculate On-Balance Volume."""
        obv = 0
        
        for i in range(1, len(prices)):
            if prices[i] > prices[i-1]:
                obv += volumes[i]
            elif prices[i] < prices[i-1]:
                obv -= volumes[i]
        
        return obv
    
    def _calculate_bb_position(self, prices: np.ndarray) -> float:
        """Calculate Bollinger Band position."""
        if len(prices) < 20:
            return 0.5
        
        sma = np.mean(prices)
        std = np.std(prices)
        
        upper_band = sma + 2 * std
        lower_band = sma - 2 * std
        
        return (prices[-1] - lower_band) / (upper_band - lower_band)
    
    def _calculate_sr_strength(self, prices: np.ndarray) -> float:
        """Calculate support/resistance strength."""
        # Simplified support/resistance analysis
        recent_prices = prices[-20:]
        
        support_levels = []
        resistance_levels = []
        
        for i in range(2, len(recent_prices)-2):
            if (recent_prices[i] <= recent_prices[i-1] and 
                recent_prices[i] <= recent_prices[i-2] and
                recent_prices[i] <= recent_prices[i+1] and 
                recent_prices[i] <= recent_prices[i+2]):
                support_levels.append(recent_prices[i])
            
            if (recent_prices[i] >= recent_prices[i-1] and 
                recent_prices[i] >= recent_prices[i-2] and
                recent_prices[i] >= recent_prices[i+1] and 
                recent_prices[i] >= recent_prices[i+2]):
                resistance_levels.append(recent_prices[i])
        
        current_price = recent_prices[-1]
        
        support_strength = 0
        resistance_strength = 0
        
        if support_levels:
            nearest_support = min(support_levels, key=lambda x: abs(x - current_price))
            support_strength = 1 - abs(current_price - nearest_support) / current_price
        
        if resistance_levels:
            nearest_resistance = min(resistance_levels, key=lambda x: abs(x - current_price))
            resistance_strength = 1 - abs(current_price - nearest_resistance) / current_price
        
        return (support_strength - resistance_strength) / 2


class EnhancedFactorAnalyzer:
    """Main factor analysis orchestrator."""
    
    def __init__(self, config: FactorConfig = None):
        self.config = config or FactorConfig()
        
        self.fundamental_analyzer = FundamentalFactors(self.config)
        self.macro_analyzer = MacroeconomicFactors(self.config)
        self.sentiment_analyzer = SentimentFactors(self.config)
        self.crypto_analyzer = CryptoSpecificFactors(self.config)
        self.technical_analyzer = TechnicalFactors()
    
    def get_comprehensive_factors(self, 
                                tickers: List[str],
                                price_data: Dict[str, np.ndarray] = None,
                                volume_data: Dict[str, np.ndarray] = None) -> Dict[str, Any]:
        """Get comprehensive factor analysis for all tickers."""
        
        # Get all factor types
        fundamental_factors = self.fundamental_analyzer.get_fundamental_scores(tickers)
        macro_factors = self.macro_analyzer.get_macro_factors()
        sentiment_factors = self.sentiment_analyzer.get_sentiment_scores(tickers)
        crypto_factors = self.crypto_analyzer.get_crypto_factors(tickers)
        
        # Calculate risk appetite
        risk_appetite = self.macro_analyzer.calculate_risk_appetite(macro_factors)
        
        # Get technical factors if price data provided
        technical_factors = {}
        if price_data is not None and volume_data is not None:
            for ticker in tickers:
                if ticker in price_data and ticker in volume_data:
                    technical_factors[ticker] = self.technical_analyzer.get_technical_factors(
                        price_data[ticker], volume_data[ticker]
                    )
        
        # Combine all factors
        combined_factors = {
            "timestamp": datetime.now().isoformat(),
            "fundamental": fundamental_factors,
            "macro": macro_factors,
            "sentiment": sentiment_factors,
            "crypto_specific": crypto_factors,
            "technical": technical_factors,
            "risk_appetite": risk_appetite,
            "summary": self._generate_factor_summary(
                fundamental_factors, sentiment_factors, crypto_factors, technical_factors
            )
        }
        
        return combined_factors
    
    def _generate_factor_summary(self, 
                               fundamental: Dict, 
                               sentiment: Dict, 
                               crypto: Dict, 
                               technical: Dict) -> Dict[str, Any]:
        """Generate summary scores for each asset."""
        summary = {}
        
        for ticker in ALL_TICKERS:
            ticker_summary = {
                "fundamental_score": 0.0,
                "sentiment_score": 0.0,
                "technical_score": 0.0,
                "crypto_score": 0.0,
                "overall_score": 0.0
            }
            
            # Fundamental score
            if ticker in fundamental:
                fund_data = fundamental[ticker]
                if ticker in TICKERS_STOCKS:
                    # Stock fundamental scoring
                    ticker_summary["fundamental_score"] = self._score_stock_fundamentals(fund_data)
                else:
                    # Crypto fundamental scoring
                    ticker_summary["fundamental_score"] = self._score_crypto_fundamentals(fund_data)
            
            # Sentiment score
            if ticker in sentiment:
                sent_data = sentiment[ticker]
                ticker_summary["sentiment_score"] = np.mean([
                    sent_data.get("news_sentiment", 0),
                    sent_data.get("social_sentiment", 0),
                    sent_data.get("analyst_ratings", 0),
                    sent_data.get("institutional_sentiment", 0)
                ])
            
            # Technical score
            if ticker in technical:
                tech_data = technical[ticker]
                ticker_summary["technical_score"] = self._score_technical_factors(tech_data)
            
            # Crypto-specific score
            if ticker in crypto and crypto[ticker]:
                crypto_data = crypto[ticker]
                ticker_summary["crypto_score"] = self._score_crypto_factors(crypto_data)
            
            # Overall weighted score
            ticker_summary["overall_score"] = (
                ticker_summary["fundamental_score"] * self.config.fundamental_weight +
                ticker_summary["sentiment_score"] * self.config.sentiment_weight +
                ticker_summary["technical_score"] * self.config.technical_weight +
                ticker_summary["crypto_score"] * self.config.crypto_specific_weight
            )
            
            summary[ticker] = ticker_summary
        
        return summary
    
    def _score_stock_fundamentals(self, fund_data: Dict[str, float]) -> float:
        """Score stock fundamental factors."""
        # Simplified fundamental scoring
        score = 0
        
        # Value metrics (lower is better for P/E, P/B)
        pe_score = max(0, 1 - fund_data.get("pe_ratio", 20) / 30)
        pb_score = max(0, 1 - fund_data.get("pb_ratio", 2.5) / 5)
        score += (pe_score + pb_score) / 4
        
        # Quality metrics (higher is better)
        score += fund_data.get("roe", 0.15) * 2
        score += fund_data.get("profit_margin", 0.12) * 2
        
        # Growth metrics (higher is better)
        score += fund_data.get("revenue_growth", 0.08) * 2
        score += fund_data.get("earnings_growth", 0.10) * 2
        
        # Financial health (lower debt is better)
        score += max(0, 1 - fund_data.get("debt_to_equity", 0.5))
        
        return np.clip(score, -1, 1)
    
    def _score_crypto_fundamentals(self, fund_data: Dict[str, float]) -> float:
        """Score crypto fundamental factors."""
        score = 0
        
        # Network metrics (higher is better)
        score += min(1, fund_data.get("network_value", 50000) / 100000) * 0.3
        score += min(1, fund_data.get("active_addresses", 100000) / 200000) * 0.2
        score += min(1, fund_data.get("hash_rate", 100) / 200) * 0.2
        
        # Activity metrics (higher is better)
        score += min(1, fund_data.get("transaction_volume", 1000000) / 2000000) * 0.1
        score += min(1, fund_data.get("development_activity", 50) / 100) * 0.1
        
        # Economic metrics (balanced scoring)
        inflation = fund_data.get("inflation_rate", 0.04)
        score += max(0, 1 - inflation / 0.1) * 0.1  # Lower inflation is better
        
        staking = fund_data.get("staking_yield", 0.05)
        score += min(1, staking / 0.1) * 0.1  # Higher staking yield is better
        
        return np.clip(score, -1, 1)
    
    def _score_technical_factors(self, tech_data: Dict[str, float]) -> float:
        """Score technical analysis factors."""
        if not tech_data:
            return 0.0
        
        score = 0
        
        # Momentum indicators
        rsi = tech_data.get("rsi_14", 50)
        if 30 <= rsi <= 70:  # Not overbought or oversold
            score += 0.2
        elif rsi < 30:  # Oversold (buy signal)
            score += 0.3
        # Overbought (sell signal) - no score
        
        macd = tech_data.get("macd_signal", 0)
        score += np.clip(macd * 10, -0.2, 0.2)
        
        momentum_20 = tech_data.get("momentum_20", 0)
        score += np.clip(momentum_20 * 5, -0.2, 0.2)
        
        # Volatility indicators
        vol_ratio = tech_data.get("volatility_ratio", 1)
        if 0.8 <= vol_ratio <= 1.2:  # Normal volatility
            score += 0.1
        
        # Volume indicators
        volume_ratio = tech_data.get("volume_ratio", 1)
        if volume_ratio > 1.2:  # High volume
            score += 0.1
        
        # Pattern indicators
        bb_position = tech_data.get("bollinger_position", 0.5)
        if 0.2 <= bb_position <= 0.8:  # Not at extremes
            score += 0.1
        elif bb_position < 0.2:  # Near lower band (buy signal)
            score += 0.2
        
        return np.clip(score, -1, 1)
    
    def _score_crypto_factors(self, crypto_data: Dict[str, Dict[str, float]]) -> float:
        """Score crypto-specific factors."""
        if not crypto_data:
            return 0.0
        
        score = 0
        
        # Network health
        network = crypto_data.get("network_health", {})
        if network:
            score += min(1, network.get("hash_rate", 100) / 200) * 0.2
            score += min(1, network.get("network_utilization", 0.75)) * 0.1
        
        # On-chain metrics
        onchain = crypto_data.get("on_chain_metrics", {})
        if onchain:
            score += min(1, onchain.get("active_addresses", 500000) / 1000000) * 0.2
            net_flow = onchain.get("exchange_inflow", 1000) - onchain.get("exchange_outflow", 950)
            score += np.clip(-net_flow / 100, -0.1, 0.1)  # Outflow is positive
        
        # Market structure
        market = crypto_data.get("market_structure", {})
        if market:
            funding = market.get("funding_rate", 0.01)
            score += np.clip(-funding * 10, -0.1, 0.1)  # Negative funding is bullish
        
        # Adoption metrics
        adoption = crypto_data.get("adoption_metrics", {})
        if adoption:
            score += min(1, adoption.get("institutional_holdings", 0.05) * 20) * 0.2
        
        return np.clip(score, -1, 1)
    
    def generate_factor_report(self, factors: Dict[str, Any]) -> str:
        """Generate comprehensive factor analysis report."""
        
        report = []
        report.append("# COMPREHENSIVE FACTOR ANALYSIS REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Macro overview
        macro = factors.get("macro", {})
        report.append("## MACROECONOMIC OVERVIEW")
        report.append("")
        report.append(f"**Risk Appetite**: {factors.get('risk_appetite', 1.0):.2f}")
        report.append(f"**VIX**: {macro.get('vix', 0):.1f}")
        report.append(f"**Fed Funds Rate**: {macro.get('fed_funds_rate', 0):.2%}")
        report.append(f"**GDP Growth**: {macro.get('gdp_growth_qoq', 0):.2%}")
        report.append("")
        
        # Asset-specific analysis
        summary = factors.get("summary", {})
        report.append("## ASSET FACTOR SCORES")
        report.append("")
        
        for ticker in ALL_TICKERS:
            if ticker in summary:
                scores = summary[ticker]
                report.append(f"### {ticker}")
                report.append(f"- Fundamental: {scores['fundamental_score']:.3f}")
                report.append(f"- Sentiment: {scores['sentiment_score']:.3f}")
                report.append(f"- Technical: {scores['technical_score']:.3f}")
                if ticker in TICKERS_CRYPTO:
                    report.append(f"- Crypto-Specific: {scores['crypto_score']:.3f}")
                report.append(f"- **Overall: {scores['overall_score']:.3f}**")
                report.append("")
        
        return "\n".join(report)
