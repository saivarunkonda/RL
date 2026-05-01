"""
advanced_optimizer.py - Advanced portfolio optimization with constraints.

Implements sophisticated optimization strategies:
1. Multiple objective optimization (return, risk, ESG)
2. Constraint-based optimization (sector limits, turnover, liquidity)
3. Robust optimization with uncertainty sets
4. Dynamic rebalancing strategies
5. Transaction cost optimization
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
from dataclasses import dataclass
from enum import Enum
import numpy as np
import pandas as pd
from scipy.optimize import minimize, LinearConstraint, Bounds
from scipy.stats import multivariate_normal
import cvxpy as cp
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO


class OptimizationObjective(Enum):
    """Portfolio optimization objectives."""
    MAX_SHARPE = "max_sharpe"
    MIN_RISK = "min_risk"
    MAX_RETURN = "max_return"
    RISK_PARITY = "risk_parity"
    EQUAL_RISK_CONTRIBUTION = "equal_risk_contribution"
    ROBUST_OPTIMIZATION = "robust"
    MULTI_OBJECTIVE = "multi_objective"


class RebalancingStrategy(Enum):
    """Portfolio rebalancing strategies."""
    TIME_BASED = "time_based"
    THRESHOLD_BASED = "threshold_based"
    VOLATILITY_TARGET = "volatility_target"
    DRAWDOWN_CONTROL = "drawdown_control"


@dataclass
class OptimizationConstraints:
    """Portfolio optimization constraints."""
    
    # Basic constraints
    min_weight: float = 0.0
    max_weight: float = 0.25
    max_turnover: float = 0.5
    min_assets: int = 5
    max_assets: int = 15
    
    # Sector constraints (if sector mapping available)
    sector_limits: Dict[str, float] = None  # Max exposure per sector
    sector_min_weights: Dict[str, float] = None  # Min exposure per sector
    
    # Risk constraints
    max_volatility: float = 0.20  # 20% annual volatility
    max_var_95: float = 0.05  # 5% VaR
    max_drawdown: float = 0.15  # 15% max drawdown
    beta_neutral: bool = False
    target_beta: float = 0.0
    
    # Liquidity constraints
    min_liquidity: float = 1e6  # Minimum daily trading volume
    max_liquidity_ratio: float = 0.1  # Max position size relative to daily volume
    
    # ESG constraints (if ESG data available)
    min_esg_score: float = 0.0
    max_carbon_intensity: float = None
    
    # Transaction costs
    transaction_cost_bps: float = 10  # 10 bps transaction cost
    min_trade_size: float = 1000  # Minimum trade size
    
    def __post_init__(self):
        if self.sector_limits is None:
            self.sector_limits = {}
        if self.sector_min_weights is None:
            self.sector_min_weights = {}


@dataclass
class RobustnessParameters:
    """Parameters for robust optimization."""
    
    # Uncertainty set parameters
    uncertainty_type: str = "box"  # box, ellipsoidal, budget
    uncertainty_budget: float = 0.1
    return_uncertainty: float = 0.02  # 2% return uncertainty
    covariance_uncertainty: float = 0.1  # 10% covariance uncertainty
    
    # Robust optimization parameters
    confidence_level: float = 0.95
    worst_case_scenarios: int = 100
    
    # Scenario analysis
    stress_scenarios: List[Dict[str, float]] = None
    
    def __post_init__(self):
        if self.stress_scenarios is None:
            self.stress_scenarios = [
                {"market_crash": -0.30},
                {"crypto_crash": -0.50},
                {"inflation_spike": 0.15},
                {"recession": -0.20}
            ]


class UncertaintyEstimator:
    """Estimate parameter uncertainty for robust optimization."""
    
    def __init__(self, confidence_level: float = 0.95):
        self.confidence_level = confidence_level
    
    def estimate_return_uncertainty(self, returns: np.ndarray, lookback_days: int = 252) -> np.ndarray:
        """Estimate uncertainty in expected returns."""
        if len(returns) < lookback_days:
            lookback_days = len(returns)
        
        recent_returns = returns[-lookback_days:]
        
        # Bootstrap confidence intervals
        n_bootstrap = 1000
        bootstrap_means = []
        
        for _ in range(n_bootstrap):
            sample = np.random.choice(recent_returns, size=len(recent_returns), replace=True)
            bootstrap_means.append(np.mean(sample, axis=0))
        
        bootstrap_means = np.array(bootstrap_means)
        
        # Confidence interval width
        alpha = 1 - self.confidence_level
        lower = np.percentile(bootstrap_means, 100 * alpha / 2, axis=0)
        upper = np.percentile(bootstrap_means, 100 * (1 - alpha / 2), axis=0)
        
        uncertainty = (upper - lower) / 2
        
        return uncertainty
    
    def estimate_covariance_uncertainty(self, returns: np.ndarray) -> np.ndarray:
        """Estimate uncertainty in covariance matrix."""
        # Use Ledoit-Wolf shrinkage for more stable covariance estimation
        n_assets = returns.shape[1]
        
        # Sample covariance
        sample_cov = np.cov(returns.T)
        
        # Shrinkage target (diagonal matrix)
        shrinkage_target = np.diag(np.diag(sample_cov))
        
        # Optimal shrinkage intensity (simplified)
        shrinkage_intensity = 0.1
        
        # Shrinkage estimator
        shrunk_cov = (1 - shrinkage_intensity) * sample_cov + shrinkage_intensity * shrinkage_target
        
        # Uncertainty as difference between sample and shrunk
        uncertainty = np.abs(sample_cov - shrunk_cov)
        
        return uncertainty


class AdvancedPortfolioOptimizer:
    """Advanced portfolio optimizer with constraints and robustness."""
    
    def __init__(self, 
                 expected_returns: np.ndarray,
                 covariance_matrix: np.ndarray,
                 constraints: OptimizationConstraints = None,
                 robust_params: RobustnessParameters = None):
        
        self.expected_returns = expected_returns
        self.covariance_matrix = covariance_matrix
        self.n_assets = len(expected_returns)
        
        self.constraints = constraints or OptimizationConstraints()
        self.robust_params = robust_params or RobustnessParameters()
        
        self.uncertainty_estimator = UncertaintyEstimator(self.robust_params.confidence_level)
        
        # Optimization history
        self.optimization_history = []
        self.constraint_violations = []
    
    def optimize(self, 
                 objective: OptimizationObjective = OptimizationObjective.MAX_SHARPE,
                 current_weights: np.ndarray = None,
                 market_conditions: Dict[str, Any] = None) -> Dict[str, Any]:
        """Main optimization interface."""
        
        print(f"[AdvancedOptimizer] Optimizing with objective: {objective.value}")
        
        # Preprocessing
        self._validate_inputs()
        
        # Select optimization method
        if objective == OptimizationObjective.MAX_SHARPE:
            result = self._maximize_sharpe(current_weights)
        elif objective == OptimizationObjective.MIN_RISK:
            result = self._minimize_risk(current_weights)
        elif objective == OptimizationObjective.MAX_RETURN:
            result = self._maximize_return(current_weights)
        elif objective == OptimizationObjective.RISK_PARITY:
            result = self._risk_parity(current_weights)
        elif objective == OptimizationObjective.EQUAL_RISK_CONTRIBUTION:
            result = self._equal_risk_contribution(current_weights)
        elif objective == OptimizationObjective.ROBUST_OPTIMIZATION:
            result = self._robust_optimization(current_weights)
        elif objective == OptimizationObjective.MULTI_OBJECTIVE:
            result = self._multi_objective_optimization(current_weights)
        else:
            raise ValueError(f"Unknown objective: {objective}")
        
        # Post-processing
        result = self._post_process_results(result, current_weights)
        
        # Store optimization history
        self.optimization_history.append({
            "timestamp": pd.Timestamp.now(),
            "objective": objective.value,
            "result": result
        })
        
        return result
    
    def _maximize_sharpe(self, current_weights: np.ndarray = None) -> Dict[str, Any]:
        """Maximize Sharpe ratio with constraints."""
        
        # Risk-free rate (assume 2% annual)
        risk_free_rate = 0.02
        
        def objective_function(weights):
            portfolio_return = np.dot(weights, self.expected_returns)
            portfolio_variance = np.dot(weights, np.dot(self.covariance_matrix, weights))
            portfolio_volatility = np.sqrt(portfolio_variance)
            
            if portfolio_volatility < 1e-6:
                return -1e6  # Penalty for zero volatility
            
            sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility
            return -sharpe_ratio  # Negative for minimization
        
        # Constraints
        constraints = self._build_basic_constraints()
        
        # Bounds
        bounds = Bounds([self.constraints.min_weight] * self.n_assets,
                       [self.constraints.max_weight] * self.n_assets)
        
        # Initial guess
        if current_weights is not None:
            x0 = current_weights
        else:
            x0 = np.ones(self.n_assets) / self.n_assets
        
        # Optimize
        result = minimize(objective_function, x0, method='SLSQP',
                         bounds=bounds, constraints=constraints,
                         options={'ftol': 1e-9, 'disp': False, 'maxiter': 1000})
        
        if result.success:
            weights = result.x
            weights = weights / np.sum(weights)  # Normalize
            
            portfolio_stats = self._calculate_portfolio_stats(weights)
            
            return {
                "weights": weights,
                "success": True,
                "portfolio_stats": portfolio_stats,
                "optimization_method": "max_sharpe"
            }
        else:
            return {
                "weights": current_weights if current_weights is not None else np.ones(self.n_assets) / self.n_assets,
                "success": False,
                "error": result.message,
                "optimization_method": "max_sharpe"
            }
    
    def _minimize_risk(self, current_weights: np.ndarray = None) -> Dict[str, Any]:
        """Minimize portfolio risk with target return constraint."""
        
        # Target return (average of individual returns)
        target_return = np.mean(self.expected_returns)
        
        def objective_function(weights):
            portfolio_variance = np.dot(weights, np.dot(self.covariance_matrix, weights))
            return portfolio_variance
        
        # Constraints
        constraints = self._build_basic_constraints()
        
        # Add target return constraint
        def return_constraint(weights):
            return np.dot(weights, self.expected_returns) - target_return
        
        constraints.append({"type": "eq", "fun": return_constraint})
        
        # Bounds
        bounds = Bounds([self.constraints.min_weight] * self.n_assets,
                       [self.constraints.max_weight] * self.n_assets)
        
        # Initial guess
        if current_weights is not None:
            x0 = current_weights
        else:
            x0 = np.ones(self.n_assets) / self.n_assets
        
        # Optimize
        result = minimize(objective_function, x0, method='SLSQP',
                         bounds=bounds, constraints=constraints,
                         options={'ftol': 1e-9, 'disp': False, 'maxiter': 1000})
        
        if result.success:
            weights = result.x
            weights = weights / np.sum(weights)  # Normalize
            
            portfolio_stats = self._calculate_portfolio_stats(weights)
            
            return {
                "weights": weights,
                "success": True,
                "portfolio_stats": portfolio_stats,
                "optimization_method": "min_risk"
            }
        else:
            return {
                "weights": current_weights if current_weights is not None else np.ones(self.n_assets) / self.n_assets,
                "success": False,
                "error": result.message,
                "optimization_method": "min_risk"
            }
    
    def _maximize_return(self, current_weights: np.ndarray = None) -> Dict[str, Any]:
        """Maximize return with risk constraint."""
        
        def objective_function(weights):
            return -np.dot(weights, self.expected_returns)  # Negative for minimization
        
        # Constraints
        constraints = self._build_basic_constraints()
        
        # Add volatility constraint
        def volatility_constraint(weights):
            portfolio_variance = np.dot(weights, np.dot(self.covariance_matrix, weights))
            portfolio_volatility = np.sqrt(portfolio_variance)
            return self.constraints.max_volatility - portfolio_volatility
        
        constraints.append({"type": "ineq", "fun": volatility_constraint})
        
        # Bounds
        bounds = Bounds([self.constraints.min_weight] * self.n_assets,
                       [self.constraints.max_weight] * self.n_assets)
        
        # Initial guess
        if current_weights is not None:
            x0 = current_weights
        else:
            x0 = np.ones(self.n_assets) / self.n_assets
        
        # Optimize
        result = minimize(objective_function, x0, method='SLSQP',
                         bounds=bounds, constraints=constraints,
                         options={'ftol': 1e-9, 'disp': False, 'maxiter': 1000})
        
        if result.success:
            weights = result.x
            weights = weights / np.sum(weights)  # Normalize
            
            portfolio_stats = self._calculate_portfolio_stats(weights)
            
            return {
                "weights": weights,
                "success": True,
                "portfolio_stats": portfolio_stats,
                "optimization_method": "max_return"
            }
        else:
            return {
                "weights": current_weights if current_weights is not None else np.ones(self.n_assets) / self.n_assets,
                "success": False,
                "error": result.message,
                "optimization_method": "max_return"
            }
    
    def _risk_parity(self, current_weights: np.ndarray = None) -> Dict[str, Any]:
        """Risk parity optimization."""
        
        def objective_function(weights):
            # Calculate risk contributions
            portfolio_variance = np.dot(weights, np.dot(self.covariance_matrix, weights))
            marginal_contrib = np.dot(self.covariance_matrix, weights)
            risk_contrib = weights * marginal_contrib / portfolio_variance
            
            # Risk parity: equalize risk contributions
            target_risk_contrib = 1.0 / self.n_assets
            risk_parity_error = np.sum((risk_contrib - target_risk_contrib) ** 2)
            
            return risk_parity_error
        
        # Constraints
        constraints = self._build_basic_constraints()
        
        # Bounds
        bounds = Bounds([self.constraints.min_weight] * self.n_assets,
                       [self.constraints.max_weight] * self.n_assets)
        
        # Initial guess
        if current_weights is not None:
            x0 = current_weights
        else:
            x0 = np.ones(self.n_assets) / self.n_assets
        
        # Optimize
        result = minimize(objective_function, x0, method='SLSQP',
                         bounds=bounds, constraints=constraints,
                         options={'ftol': 1e-9, 'disp': False, 'maxiter': 1000})
        
        if result.success:
            weights = result.x
            weights = weights / np.sum(weights)  # Normalize
            
            portfolio_stats = self._calculate_portfolio_stats(weights)
            
            return {
                "weights": weights,
                "success": True,
                "portfolio_stats": portfolio_stats,
                "optimization_method": "risk_parity"
            }
        else:
            return {
                "weights": current_weights if current_weights is not None else np.ones(self.n_assets) / self.n_assets,
                "success": False,
                "error": result.message,
                "optimization_method": "risk_parity"
            }
    
    def _equal_risk_contribution(self, current_weights: np.ndarray = None) -> Dict[str, Any]:
        """Equal risk contribution optimization (more sophisticated than risk parity)."""
        
        def objective_function(weights):
            # Calculate risk contributions
            portfolio_variance = np.dot(weights, np.dot(self.covariance_matrix, weights))
            marginal_contrib = np.dot(self.covariance_matrix, weights)
            risk_contrib = weights * marginal_contrib / np.sqrt(portfolio_variance)
            
            # Equal risk contribution
            target_contrib = np.sum(risk_contrib) / self.n_assets
            erc_error = np.sum((risk_contrib - target_contrib) ** 2)
            
            return erc_error
        
        # Constraints
        constraints = self._build_basic_constraints()
        
        # Bounds
        bounds = Bounds([self.constraints.min_weight] * self.n_assets,
                       [self.constraints.max_weight] * self.n_assets)
        
        # Initial guess
        if current_weights is not None:
            x0 = current_weights
        else:
            x0 = np.ones(self.n_assets) / self.n_assets
        
        # Optimize
        result = minimize(objective_function, x0, method='SLSQP',
                         bounds=bounds, constraints=constraints,
                         options={'ftol': 1e-9, 'disp': False, 'maxiter': 1000})
        
        if result.success:
            weights = result.x
            weights = weights / np.sum(weights)  # Normalize
            
            portfolio_stats = self._calculate_portfolio_stats(weights)
            
            return {
                "weights": weights,
                "success": True,
                "portfolio_stats": portfolio_stats,
                "optimization_method": "equal_risk_contribution"
            }
        else:
            return {
                "weights": current_weights if current_weights is not None else np.ones(self.n_assets) / self.n_assets,
                "success": False,
                "error": result.message,
                "optimization_method": "equal_risk_contribution"
            }
    
    def _robust_optimization(self, current_weights: np.ndarray = None) -> Dict[str, Any]:
        """Robust optimization with uncertainty sets."""
        
        # Estimate parameter uncertainties
        return_uncertainty = self.uncertainty_estimator.estimate_return_uncertainty(
            np.random.multivariate_normal(self.expected_returns, self.covariance_matrix, 1000)
        )
        
        # Robust objective: worst-case Sharpe ratio
        def robust_objective(weights):
            # Worst-case returns
            worst_case_returns = self.expected_returns - return_uncertainty
            
            portfolio_return = np.dot(weights, worst_case_returns)
            portfolio_variance = np.dot(weights, np.dot(self.covariance_matrix, weights))
            portfolio_volatility = np.sqrt(portfolio_variance)
            
            if portfolio_volatility < 1e-6:
                return -1e6
            
            sharpe_ratio = portfolio_return / portfolio_volatility
            return -sharpe_ratio
        
        # Constraints
        constraints = self._build_basic_constraints()
        
        # Bounds
        bounds = Bounds([self.constraints.min_weight] * self.n_assets,
                       [self.constraints.max_weight] * self.n_assets)
        
        # Initial guess
        if current_weights is not None:
            x0 = current_weights
        else:
            x0 = np.ones(self.n_assets) / self.n_assets
        
        # Optimize
        result = minimize(robust_objective, x0, method='SLSQP',
                         bounds=bounds, constraints=constraints,
                         options={'ftol': 1e-9, 'disp': False, 'maxiter': 1000})
        
        if result.success:
            weights = result.x
            weights = weights / np.sum(weights)  # Normalize
            
            portfolio_stats = self._calculate_portfolio_stats(weights)
            
            # Add robustness metrics
            portfolio_stats["robustness_score"] = self._calculate_robustness_score(weights)
            
            return {
                "weights": weights,
                "success": True,
                "portfolio_stats": portfolio_stats,
                "optimization_method": "robust"
            }
        else:
            return {
                "weights": current_weights if current_weights is not None else np.ones(self.n_assets) / self.n_assets,
                "success": False,
                "error": result.message,
                "optimization_method": "robust"
            }
    
    def _multi_objective_optimization(self, current_weights: np.ndarray = None) -> Dict[str, Any]:
        """Multi-objective optimization (return, risk, and ESG)."""
        
        # Weights for different objectives
        w_return = 0.4
        w_risk = 0.4
        w_esg = 0.2
        
        def multi_objective(weights):
            # Return objective (to maximize)
            portfolio_return = np.dot(weights, self.expected_returns)
            
            # Risk objective (to minimize)
            portfolio_variance = np.dot(weights, np.dot(self.covariance_matrix, weights))
            
            # ESG objective (to maximize) - simplified as placeholder
            esg_score = np.mean(weights)  # Placeholder
            
            # Combined objective (to minimize)
            combined = -(w_return * portfolio_return - w_risk * portfolio_variance + w_esg * esg_score)
            
            return combined
        
        # Constraints
        constraints = self._build_basic_constraints()
        
        # Bounds
        bounds = Bounds([self.constraints.min_weight] * self.n_assets,
                       [self.constraints.max_weight] * self.n_assets)
        
        # Initial guess
        if current_weights is not None:
            x0 = current_weights
        else:
            x0 = np.ones(self.n_assets) / self.n_assets
        
        # Optimize
        result = minimize(multi_objective, x0, method='SLSQP',
                         bounds=bounds, constraints=constraints,
                         options={'ftol': 1e-9, 'disp': False, 'maxiter': 1000})
        
        if result.success:
            weights = result.x
            weights = weights / np.sum(weights)  # Normalize
            
            portfolio_stats = self._calculate_portfolio_stats(weights)
            
            return {
                "weights": weights,
                "success": True,
                "portfolio_stats": portfolio_stats,
                "optimization_method": "multi_objective"
            }
        else:
            return {
                "weights": current_weights if current_weights is not None else np.ones(self.n_assets) / self.n_assets,
                "success": False,
                "error": result.message,
                "optimization_method": "multi_objective"
            }
    
    def _build_basic_constraints(self) -> List[Dict]:
        """Build basic optimization constraints."""
        constraints = []
        
        # Weights sum to 1
        def weight_sum_constraint(weights):
            return np.sum(weights) - 1.0
        
        constraints.append({"type": "eq", "fun": weight_sum_constraint})
        
        # Minimum number of assets
        def min_assets_constraint(weights):
            active_assets = np.sum(weights > 0.01)
            return active_assets - self.constraints.min_assets
        
        constraints.append({"type": "ineq", "fun": min_assets_constraint})
        
        # Maximum number of assets
        def max_assets_constraint(weights):
            active_assets = np.sum(weights > 0.01)
            return self.constraints.max_assets - active_assets
        
        constraints.append({"type": "ineq", "fun": max_assets_constraint})
        
        return constraints
    
    def _calculate_portfolio_stats(self, weights: np.ndarray) -> Dict[str, float]:
        """Calculate portfolio statistics."""
        portfolio_return = np.dot(weights, self.expected_returns)
        portfolio_variance = np.dot(weights, np.dot(self.covariance_matrix, weights))
        portfolio_volatility = np.sqrt(portfolio_variance)
        
        risk_free_rate = 0.02
        sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility if portfolio_volatility > 0 else 0
        
        # Risk contributions
        marginal_contrib = np.dot(self.covariance_matrix, weights)
        risk_contrib = weights * marginal_contrib / portfolio_variance if portfolio_variance > 0 else np.zeros_like(weights)
        
        return {
            "expected_return": portfolio_return,
            "volatility": portfolio_volatility,
            "sharpe_ratio": sharpe_ratio,
            "risk_contributions": risk_contrib,
            "diversification_ratio": self._calculate_diversification_ratio(weights),
            "effective_number_bets": 1.0 / np.sum(risk_contrib ** 2) if np.any(risk_contrib > 0) else 0
        }
    
    def _calculate_diversification_ratio(self, weights: np.ndarray) -> float:
        """Calculate diversification ratio."""
        weighted_vol = np.sum(weights * np.sqrt(np.diag(self.covariance_matrix)))
        portfolio_vol = np.sqrt(np.dot(weights, np.dot(self.covariance_matrix, weights)))
        
        return weighted_vol / portfolio_vol if portfolio_vol > 0 else 0
    
    def _calculate_robustness_score(self, weights: np.ndarray) -> float:
        """Calculate robustness score for portfolio."""
        # Simulate scenarios
        n_scenarios = 1000
        
        # Generate scenario returns
        scenario_returns = np.random.multivariate_normal(
            self.expected_returns, self.covariance_matrix, n_scenarios
        )
        
        # Apply stress scenarios
        for stress_scenario in self.robust_params.stress_scenarios:
            for asset, stress_return in stress_scenario.items():
                if asset in ALL_TICKERS:
                    asset_idx = ALL_TICKERS.index(asset)
                    scenario_returns[:, asset_idx] *= (1 + stress_return)
        
        # Calculate portfolio returns in scenarios
        portfolio_returns = np.dot(scenario_returns, weights)
        
        # Robustness metrics
        worst_case_return = np.percentile(portfolio_returns, 5)
        return_std = np.std(portfolio_returns)
        
        # Higher robustness score = better
        robustness_score = worst_case_return / return_std if return_std > 0 else 0
        
        return robustness_score
    
    def _validate_inputs(self):
        """Validate optimization inputs."""
        if len(self.expected_returns) != self.n_assets:
            raise ValueError("Expected returns length mismatch")
        
        if self.covariance_matrix.shape != (self.n_assets, self.n_assets):
            raise ValueError("Covariance matrix shape mismatch")
        
        if not np.allclose(self.covariance_matrix, self.covariance_matrix.T):
            raise ValueError("Covariance matrix must be symmetric")
        
        # Check for positive semi-definite
        eigenvalues = np.linalg.eigvals(self.covariance_matrix)
        if np.any(eigenvalues < -1e-8):
            raise ValueError("Covariance matrix must be positive semi-definite")
    
    def _post_process_results(self, result: Dict[str, Any], current_weights: np.ndarray = None) -> Dict[str, Any]:
        """Post-process optimization results."""
        if not result["success"]:
            return result
        
        weights = result["weights"]
        
        # Apply turnover constraint
        if current_weights is not None:
            turnover = np.sum(np.abs(weights - current_weights)) / 2
            
            if turnover > self.constraints.max_turnover:
                # Scale back weights to meet turnover constraint
                scaling_factor = self.constraints.max_turnover / turnover
                weights = current_weights + scaling_factor * (weights - current_weights)
                weights = np.maximum(weights, 0)
                weights = weights / np.sum(weights)
                
                result["weights"] = weights
                result["turnover_limited"] = True
                result["actual_turnover"] = turnover
                result["scaled_turnover"] = np.sum(np.abs(weights - current_weights)) / 2
        
        # Calculate transaction costs
        if current_weights is not None:
            trades = np.abs(weights - current_weights)
            transaction_costs = np.sum(trades) * self.constraints.transaction_cost_bps / 10000
            result["transaction_costs"] = transaction_costs
        
        # Check constraint violations
        violations = self._check_constraint_violations(weights)
        result["constraint_violations"] = violations
        
        return result
    
    def _check_constraint_violations(self, weights: np.ndarray) -> List[str]:
        """Check for constraint violations."""
        violations = []
        
        # Weight constraints
        if np.any(weights < self.constraints.min_weight - 1e-6):
            violations.append("Minimum weight constraint violated")
        
        if np.any(weights > self.constraints.max_weight + 1e-6):
            violations.append("Maximum weight constraint violated")
        
        # Asset count constraints
        active_assets = np.sum(weights > 0.01)
        if active_assets < self.constraints.min_assets:
            violations.append(f"Minimum assets constraint violated: {active_assets} < {self.constraints.min_assets}")
        
        if active_assets > self.constraints.max_assets:
            violations.append(f"Maximum assets constraint violated: {active_assets} > {self.constraints.max_assets}")
        
        # Risk constraints
        portfolio_stats = self._calculate_portfolio_stats(weights)
        
        if portfolio_stats["volatility"] > self.constraints.max_volatility:
            violations.append(f"Maximum volatility constraint violated: {portfolio_stats['volatility']:.3f} > {self.constraints.max_volatility}")
        
        return violations
    
    def generate_optimization_report(self, results: Dict[str, Any]) -> str:
        """Generate comprehensive optimization report."""
        
        report = []
        report.append("# ADVANCED PORTFOLIO OPTIMIZATION REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Optimization results
        weights = results.get("weights", np.array([]))
        portfolio_stats = results.get("portfolio_stats", {})
        
        report.append("## OPTIMIZATION RESULTS")
        report.append("")
        report.append(f"**Success**: {results.get('success', False)}")
        report.append(f"**Method**: {results.get('optimization_method', 'Unknown')}")
        report.append("")
        
        if results.get("success"):
            report.append("### Portfolio Statistics")
            report.append(f"- Expected Return: {portfolio_stats.get('expected_return', 0):.2%}")
            report.append(f"- Volatility: {portfolio_stats.get('volatility', 0):.2%}")
            report.append(f"- Sharpe Ratio: {portfolio_stats.get('sharpe_ratio', 0):.3f}")
            report.append(f"- Diversification Ratio: {portfolio_stats.get('diversification_ratio', 0):.3f}")
            report.append(f"- Effective Number of Bets: {portfolio_stats.get('effective_number_bets', 0):.1f}")
            report.append("")
            
            # Asset allocation
            report.append("### Asset Allocation")
            for i, (ticker, weight) in enumerate(zip(ALL_TICKERS, weights)):
                if weight > 0.001:
                    report.append(f"- {ticker:<10s}: {weight:>6.1%}")
            report.append("")
            
            # Risk contributions
            risk_contrib = portfolio_stats.get("risk_contributions", np.array([]))
            if len(risk_contrib) > 0:
                report.append("### Risk Contributions")
                for i, (ticker, contrib) in enumerate(zip(ALL_TICKERS, risk_contrib)):
                    if weight > 0.001:
                        report.append(f"- {ticker:<10s}: {contrib:>6.1%}")
                report.append("")
            
            # Transaction costs
            if "transaction_costs" in results:
                report.append(f"### Transaction Costs: {results['transaction_costs']:.2%}")
                report.append("")
            
            # Constraint violations
            violations = results.get("constraint_violations", [])
            if violations:
                report.append("### Constraint Violations")
                for violation in violations:
                    report.append(f"- ⚠️ {violation}")
                report.append("")
        else:
            report.append(f"### Optimization Failed: {results.get('error', 'Unknown error')}")
            report.append("")
        
        return "\n".join(report)
    
    def save_optimization_results(self, results: Dict[str, Any], filepath: str):
        """Save optimization results to file."""
        
        # Prepare data for saving
        save_data = {
            "weights": results.get("weights", []).tolist(),
            "portfolio_stats": results.get("portfolio_stats", {}),
            "success": results.get("success", False),
            "optimization_method": results.get("optimization_method", ""),
            "constraint_violations": results.get("constraint_violations", []),
            "timestamp": pd.Timestamp.now().isoformat(),
            "constraints": self.constraints.__dict__,
            "robust_params": self.robust_params.__dict__
        }
        
        # Add numpy arrays handling
        if "portfolio_stats" in save_data:
            for key, value in save_data["portfolio_stats"].items():
                if isinstance(value, np.ndarray):
                    save_data["portfolio_stats"][key] = value.tolist()
        
        import json
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"Optimization results saved to {filepath}")
