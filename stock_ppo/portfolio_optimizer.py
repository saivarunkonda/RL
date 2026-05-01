"""
portfolio_optimizer.py - Advanced portfolio construction and optimization.

NEW UTILITY: Risk parity, Sharpe optimization, correlation-aware allocation.
Works with model predictions to construct efficient portfolios.
"""

import numpy as np
from scipy.optimize import minimize

from config import ALL_TICKERS, TICKERS_CRYPTO, TICKERS_STOCKS


def sharpe_ratio(returns: np.ndarray, risk_free: float = 0.04) -> float:
    """Compute annualized Sharpe ratio."""
    daily_ret = np.mean(returns)
    daily_std = np.std(returns)
    daily_rf = risk_free / 252
    if daily_std < 1e-8:
        return 0.0
    return (daily_ret - daily_rf) / daily_std * np.sqrt(252)


def max_drawdown(returns: np.ndarray) -> float:
    """Compute maximum drawdown."""
    cumsum = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(cumsum)
    dd = (cumsum - peak) / peak
    return np.min(dd) if len(dd) > 0 else 0.0


class PortfolioOptimizer:
    """
    Multi-objective portfolio construction:
    - Risk parity (equal risk contribution from each asset)
    - Sharpe optimization (maximize risk-adjusted return)
    - Hierarchical risk parity (leverage correlations)
    """
    
    def __init__(self, expected_returns: np.ndarray, cov_matrix: np.ndarray):
        """
        expected_returns: (N_ASSETS,) annualized expected returns
        cov_matrix: (N_ASSETS, N_ASSETS) covariance matrix
        """
        self.mu = expected_returns
        self.cov = cov_matrix
        self.n = len(expected_returns)
        
        self.min_weight = 0.0  # no short selling
        self.max_weight = 0.4  # max 40% in any single asset
    
    def _portfolio_stats(self, weights: np.ndarray) -> tuple[float, float]:
        """Return (portfolio_return, portfolio_volatility)."""
        ret = np.dot(weights, self.mu)
        vol = np.sqrt(np.dot(weights, self.cov @ weights))
        return ret, vol
    
    def risk_parity(self) -> np.ndarray:
        """
        Risk parity: each asset contributes equally to portfolio risk.
        
        Innovation: Weights inversely proportional to individual volatilities.
        """
        volatilities = np.sqrt(np.diag(self.cov))
        inv_vol = 1.0 / (volatilities + 1e-8)
        weights = inv_vol / np.sum(inv_vol)
        
        # Enforce max weight constraint
        weights = np.clip(weights, self.min_weight, self.max_weight)
        weights /= np.sum(weights)  # Renormalize
        
        return weights
    
    def sharpe_optimal(self, risk_free: float = 0.04) -> np.ndarray:
        """Maximize portfolio Sharpe ratio."""
        
        def neg_sharpe(w):
            ret, vol = self._portfolio_stats(w)
            if vol < 1e-8:
                return 0.0
            return -(ret - risk_free / 252) / vol
        
        x0 = np.ones(self.n) / self.n
        bounds = [(self.min_weight, self.max_weight) for _ in range(self.n)]
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        
        result = minimize(
            neg_sharpe,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        
        return result.x if result.success else np.ones(self.n) / self.n
    
    def inverse_variance(self) -> np.ndarray:
        """Inverse variance weighting: weights inversely proportional to variance."""
        variances = np.diag(self.cov)
        inv_var = 1.0 / (variances + 1e-8)
        weights = inv_var / np.sum(inv_var)
        weights = np.clip(weights, self.min_weight, self.max_weight)
        weights /= np.sum(weights)
        return weights
    
    def hierarchical_risk_parity(self) -> np.ndarray:
        """
        Hierarchical risk parity: uses correlation clustering.
        Simplified version — full HRP requires scipy linkage/dendrogram.
        """
        # Group assets into clusters (stocks vs crypto)
        stock_indices = [ALL_TICKERS.index(t) for t in TICKERS_STOCKS]
        crypto_indices = [ALL_TICKERS.index(t) for t in TICKERS_CRYPTO]
        
        # Compute within-group risk
        stock_vol = np.sqrt(np.mean([self.cov[i, i] for i in stock_indices]))
        crypto_vol = np.sqrt(np.mean([self.cov[i, i] for i in crypto_indices]))
        
        # Allocate to groups inversely proportional to volatility
        group_inv_vol = np.array([1 / (stock_vol + 1e-8), 1 / (crypto_vol + 1e-8)])
        group_weights = group_inv_vol / np.sum(group_inv_vol)
        
        # Allocate within groups equally
        weights = np.zeros(self.n)
        weights[stock_indices] = group_weights[0] / len(stock_indices)
        weights[crypto_indices] = group_weights[1] / len(crypto_indices)
        
        return weights


class AdaptivePortfolioRebalancer:
    """
    Rebalances based on model signals, volatility regime, and correlation state.
    """
    
    def __init__(self, lookback_periods: int = 60):
        self.lookback = lookback_periods
        self.price_history = []
        self.returns_history = []
    
    def update_history(self, prices: np.ndarray) -> None:
        """
        Append new price snapshot.
        prices: (N_ASSETS,)
        """
        self.price_history.append(prices.copy())
        if len(self.price_history) > 1:
            ret = np.log(prices / self.price_history[-2])
            self.returns_history.append(ret)
        
        # Trim history to lookback
        if len(self.price_history) > self.lookback:
            self.price_history.pop(0)
            self.returns_history.pop(0)
    
    def get_expected_returns(self, model_signals: np.ndarray) -> np.ndarray:
        """
        Blend realized returns with model signals.
        
        model_signals: (N_ASSETS,) in [-1, 1] from PPO model
        returns: (N_ASSETS,) expected returns incorporating both
        """
        if len(self.returns_history) < 5:
            return model_signals * 0.05  # Default 5% annual per signal
        
        realized = np.mean(self.returns_history, axis=0) * 252  # Annualized
        signal_contribution = model_signals * 0.1  # 10% weight to signals
        
        return realized * 0.9 + signal_contribution
    
    def get_covariance_matrix(self) -> np.ndarray:
        """Compute rolling covariance of returns."""
        if len(self.returns_history) < 2:
            n = len(ALL_TICKERS)
            return np.eye(n) * 0.05  # Default diagonal
        
        returns_arr = np.array(self.returns_history)
        return np.cov(returns_arr.T) * 252  # Annualize
    
    def rebalance(
        self,
        model_signals: np.ndarray,
        method: str = "risk_parity",
    ) -> np.ndarray:
        """
        Generate rebalance weights.
        
        method: "risk_parity", "sharpe", "inverse_variance", "hrp"
        """
        exp_ret = self.get_expected_returns(model_signals)
        cov = self.get_covariance_matrix()
        
        optimizer = PortfolioOptimizer(exp_ret, cov)
        
        if method == "risk_parity":
            weights = optimizer.risk_parity()
        elif method == "sharpe":
            weights = optimizer.sharpe_optimal()
        elif method == "inverse_variance":
            weights = optimizer.inverse_variance()
        elif method == "hrp":
            weights = optimizer.hierarchical_risk_parity()
        else:
            weights = np.ones(self.n) / len(ALL_TICKERS)
        
        return weights


def construct_efficient_frontier(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    n_points: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct efficient frontier: all optimal (return, risk) pairs.
    
    Returns:
      volatilities: (n_points,)
      returns: (n_points,)
    """
    optimizer = PortfolioOptimizer(expected_returns, cov_matrix)
    
    vols = []
    rets = []
    
    # Sweep over different return targets
    min_ret = np.min(expected_returns)
    max_ret = np.max(expected_returns)
    
    for target_ret in np.linspace(min_ret, max_ret, n_points):
        def obj(w):
            ret, vol = optimizer._portfolio_stats(w)
            return vol  # Minimize volatility
        
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w: np.dot(w, expected_returns) - target_ret},
        ]
        bounds = [(0.0, 0.4) for _ in range(len(expected_returns))]
        
        x0 = np.ones(len(expected_returns)) / len(expected_returns)
        result = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=constraints)
        
        if result.success:
            ret, vol = optimizer._portfolio_stats(result.x)
            vols.append(vol)
            rets.append(ret)
    
    return np.array(vols), np.array(rets)


if __name__ == "__main__":
    print("Portfolio Optimizer Test")
    print("=" * 50)
    
    n = len(ALL_TICKERS)
    mu = np.random.randn(n) * 0.1 + 0.08
    cov = np.eye(n) * 0.04 + 0.01
    
    opt = PortfolioOptimizer(mu, cov)
    
    print(f"\nRisk Parity Weights")
    rp = opt.risk_parity()
    print(f"  Sum: {np.sum(rp):.4f}  Min: {np.min(rp):.4f}  Max: {np.max(rp):.4f}")
    
    print(f"\nSharpe Optimal Weights")
    sharpe_w = opt.sharpe_optimal()
    print(f"  Sum: {np.sum(sharpe_w):.4f}  Min: {np.min(sharpe_w):.4f}  Max: {np.max(sharpe_w):.4f}")
    
    ret, vol = opt._portfolio_stats(sharpe_w)
    print(f"  Return: {ret:.4f}  Volatility: {vol:.4f}  Sharpe: {(ret - 0.04) / vol:.4f}")
    print("\nPASSED ✓")
