"""
ensemble_portfolio_inference.py - Multi-factor ensemble for portfolio decisions.

FINAL INNOVATION:
- Load multiple agents (stocks, crypto, historical)
- Gather signals from each + multi-factor data
- Construct optimized portfolio via risk parity / Sharpe
- Output portfolio recommendations and expected metrics
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from agent.ppo_agent import PPOAgent
from config import ALL_TICKERS, TICKERS_CRYPTO, TICKERS_STOCKS
from env.trading_env import TradingEnv
from live_data_pipeline import build_live_arrays
from multi_factor_data import build_multifactor_snapshot
from portfolio_optimizer import PortfolioOptimizer, AdaptivePortfolioRebalancer


class EnsemblePortfolioAgent:
    """
    Coordinates multiple trained agents + multi-factor data to construct
    an optimized portfolio.
    
    Pipeline:
      1. Load live market data
      2. Get signals from individual agents (stock, crypto, historical)
      3. Fetch multi-factor data (sentiment, macro, fundamentals)
      4. Weight signals adaptively
      5. Construct optimal portfolio via risk parity / Sharpe
      6. Output allocation + expected metrics
    """
    
    def __init__(self, stock_ckpt: str = None, crypto_ckpt: str = None):
        """
        Stock and crypto checkpoints optional; fall back to live signals.
        """
        self.stock_agent = PPOAgent()
        self.crypto_agent = PPOAgent()
        
        if stock_ckpt and os.path.exists(stock_ckpt):
            self.stock_agent.load(stock_ckpt)
            print(f"[Ensemble] Loaded stock agent: {stock_ckpt}")
        else:
            print("[Ensemble] Stock agent not loaded (will use benchmark signals)")
        
        if crypto_ckpt and os.path.exists(crypto_ckpt):
            self.crypto_agent.load(crypto_ckpt)
            print(f"[Ensemble] Loaded crypto agent: {crypto_ckpt}")
        else:
            print("[Ensemble] Crypto agent not loaded (will use benchmark signals)")
        
        self.rebalancer = AdaptivePortfolioRebalancer(lookback_periods=120)
    
    def get_agent_signals(self, obs: np.ndarray) -> dict:
        """
        Query both agents for their signals (actions) on current observation.
        
        Returns: {stock_signal, crypto_signal, combined_signal}
        """
        obs_t = torch.FloatTensor(obs).to(self.stock_agent.device)
        
        with torch.no_grad():
            stock_action, _, _ = self.stock_agent.get_action(obs, deterministic=True)
            crypto_action, _, _ = self.crypto_agent.get_action(obs, deterministic=True)
        
        stock_signal = np.mean(stock_action[:5])  # Average of stock actions
        crypto_signal = np.mean(stock_action[5:])  # Average of crypto actions
        
        return {
            "stock_signal": float(stock_signal),
            "crypto_signal": float(crypto_signal),
            "combined_signal": (stock_signal + crypto_signal) / 2.0,
        }
    
    def incorporate_multifactor(
        self,
        agent_signals: dict,
        multifactor: dict,
    ) -> dict:
        """
        Blend agent signals with multi-factor data.
        
        Weightings:
          50% agent signal
          30% sentiment
          15% macro regime
          5% fundamentals
        """
        stock_signal = agent_signals["stock_signal"]
        crypto_signal = agent_signals["crypto_signal"]
        
        # Sentiment contribution ([-1, 1])
        sentiment = multifactor.get("sentiment", {})
        stock_sent = np.mean([sentiment.get(t, 0.0) for t in TICKERS_STOCKS])
        crypto_sent = np.mean([sentiment.get(t, 0.0) for t in TICKERS_CRYPTO])
        
        # Macro regime boost/dampening
        macro_sentiment = multifactor.get("macro", {})
        vix = macro_sentiment.get("vix", 20.0)
        regime_factor = min(1.0, max(0.5, 20.0 / max(vix, 1.0)))  # Lower VIX → higher risk appetite
        
        # Blend
        stock_final = (
            0.50 * stock_signal +
            0.30 * stock_sent +
            0.15 * (regime_factor - 1.0) +
            0.05 * 0.0  # Fundamentals TBD
        )
        crypto_final = (
            0.50 * crypto_signal +
            0.30 * crypto_sent +
            0.15 * (regime_factor - 1.0) +
            0.05 * 0.0
        )
        
        return {
            "stock_blended_signal": float(stock_final),
            "crypto_blended_signal": float(crypto_final),
        }
    
    def construct_portfolio(
        self,
        obs: np.ndarray,
        live_prices: np.ndarray,
        method: str = "risk_parity",
    ) -> dict:
        """
        Full pipeline: signals → multi-factor blend → portfolio construction.
        
        Returns: {
            weights: (N_ASSETS,) portfolio allocation,
            expected_return: float,
            expected_volatility: float,
            expected_sharpe: float,
            signals: dict of raw signals,
        }
        """
        # 1. Get agent signals
        agent_sigs = self.get_agent_signals(obs)
        
        # 2. Fetch multi-factor data
        try:
            stock_px = live_prices[:5]
            crypto_px = live_prices[5:]
            multifactor = build_multifactor_snapshot(stock_px, crypto_px)
        except Exception as e:
            print(f"[Ensemble] Multi-factor fetch failed: {e}; using agent signals only")
            multifactor = {"sentiment": {}, "macro": {}}
        
        # 3. Blend signals with multi-factor
        blended = self.incorporate_multifactor(agent_sigs, multifactor)
        
        # 4. Update rebalancer history
        self.rebalancer.update_history(live_prices)
        
        # 5. Construct action vector for portfolio optimization
        model_actions = np.zeros(len(ALL_TICKERS))
        for i, ticker in enumerate(ALL_TICKERS):
            if ticker in TICKERS_STOCKS:
                model_actions[i] = blended["stock_blended_signal"]
            else:
                model_actions[i] = blended["crypto_blended_signal"]
        
        # 6. Get expected returns and covariance
        exp_ret = self.rebalancer.get_expected_returns(model_actions)
        cov = self.rebalancer.get_covariance_matrix()
        
        # 7. Optimize portfolio
        optimizer = PortfolioOptimizer(exp_ret, cov)
        
        if method == "risk_parity":
            weights = optimizer.risk_parity()
        elif method == "sharpe":
            weights = optimizer.sharpe_optimal()
        elif method == "hierarchical_risk_parity":
            weights = optimizer.hierarchical_risk_parity()
        else:
            weights = np.ones(len(ALL_TICKERS)) / len(ALL_TICKERS)
        
        # 8. Compute portfolio metrics
        port_ret, port_vol = optimizer._portfolio_stats(weights)
        port_sharpe = (port_ret - 0.04) / max(port_vol, 1e-6)
        
        return {
            "weights": weights,
            "expected_return": float(port_ret),
            "expected_volatility": float(port_vol),
            "expected_sharpe": float(port_sharpe),
            "agent_signals": agent_sigs,
            "blended_signals": blended,
            "method": method,
        }
    
    def print_recommendation(self, portfolio: dict) -> None:
        """Pretty-print portfolio recommendation."""
        print("\n" + "═" * 80)
        print("  ENSEMBLE PORTFOLIO RECOMMENDATION")
        print("═" * 80)
        print(f"  Method        : {portfolio['method']}")
        print(f"  Expected Return  : {portfolio['expected_return']:>+.2%}")
        print(f"  Expected Volatility: {portfolio['expected_volatility']:>6.2%}")
        print(f"  Expected Sharpe    : {portfolio['expected_sharpe']:>6.3f}")
        print("\n  Asset Allocation:")
        print("  " + "─" * 76)
        for ticker, weight in zip(ALL_TICKERS, portfolio["weights"]):
            if weight > 0.001:
                print(f"    {ticker:<10s}: {weight:>6.1%}")
        print("═" * 80 + "\n")


def run_ensemble_inference(
    stock_ckpt: str = "models_separate/ppo_stocks_agent.pth",
    crypto_ckpt: str = "models_separate/ppo_crypto_agent.pth",
    history_days: int = 730,
    portfolio_method: str = "risk_parity",
) -> int:
    """Run full ensemble inference + portfolio construction."""
    print("\n" + "═" * 80)
    print("  ENSEMBLE PORTFOLIO INFERENCE")
    print("═" * 80)
    
    # Load live data
    print("[Ensemble] Building live data …")
    try:
        feature_arr, raw_prices, dates = build_live_arrays(history_days)
    except Exception as e:
        print(f"[Ensemble] Failed to build live data: {e}")
        return 1
    
    # Create environment for current obs
    env = TradingEnv(feature_arr, raw_prices, dates, mode="test")
    obs, _ = env.reset(seed=0)
    env.current_step = env.end_step
    obs = env._get_obs()
    latest_prices = raw_prices[env.current_step]
    latest_date = dates[env.current_step]
    
    # Initialize ensemble agent
    agent = EnsemblePortfolioAgent(stock_ckpt, crypto_ckpt)
    
    # Construct portfolio
    print("[Ensemble] Constructing portfolio …")
    portfolio = agent.construct_portfolio(obs, latest_prices, method=portfolio_method)
    
    # Print recommendation
    agent.print_recommendation(portfolio)
    
    print(f"Date: {latest_date}")
    print(f"Price snapshot: {dict(zip(ALL_TICKERS[:3], latest_prices[:3]))}")  # Sample
    
    return 0


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Ensemble inference: multi-factor portfolio construction."
    )
    parser.add_argument(
        "--stock-checkpoint",
        type=str,
        default="models_separate/ppo_stocks_agent.pth",
        help="Trained stock agent checkpoint.",
    )
    parser.add_argument(
        "--crypto-checkpoint",
        type=str,
        default="models_separate/ppo_crypto_agent.pth",
        help="Trained crypto agent checkpoint.",
    )
    parser.add_argument(
        "--history-days",
        type=int,
        default=730,
        help="Recent days for live data.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="risk_parity",
        choices=["risk_parity", "sharpe", "hierarchical_risk_parity"],
        help="Portfolio construction method.",
    )
    args = parser.parse_args()
    
    raise SystemExit(
        run_ensemble_inference(
            stock_ckpt=args.stock_checkpoint,
            crypto_ckpt=args.crypto_checkpoint,
            history_days=args.history_days,
            portfolio_method=args.method,
        )
    )
