"""
risk_manager.py - Advanced risk management for trading system.

Implements comprehensive risk controls:
1. Dynamic stop-loss mechanisms
2. Position sizing based on volatility and correlation
3. Portfolio-level risk limits
4. Drawdown controls
5. Volatility-based position scaling
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
import numpy as np
import pandas as pd
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO, INITIAL_BALANCE


class StopLossType(Enum):
    FIXED_PERCENTAGE = "fixed_percentage"
    ATR_BASED = "atr_based"
    TRAILING = "trailing"
    VOLATILITY_BASED = "volatility_based"


class PositionSizingMethod(Enum):
    FIXED_FRACTION = "fixed_fraction"
    VOLATILITY_TARGET = "volatility_target"
    KELLY_CRITERION = "kelly_criterion"
    RISK_PARITY = "risk_parity"


@dataclass
class RiskConfig:
    """Configuration for risk management parameters."""
    
    # Stop-loss settings
    stop_loss_type: StopLossType = StopLossType.VOLATILITY_BASED
    fixed_stop_loss: float = 0.05  # 5% fixed stop-loss
    atr_multiplier: float = 2.0  # ATR multiplier for ATR-based stop-loss
    trailing_stop_activation: float = 0.02  # 2% profit to activate trailing stop
    trailing_stop_distance: float = 0.05  # 5% trailing distance
    volatility_stop_multiplier: float = 2.0  # Volatility multiplier for stop-loss
    
    # Position sizing settings
    position_sizing_method: PositionSizingMethod = PositionSizingMethod.VOLATILITY_TARGET
    max_position_size: float = 0.20  # Maximum 20% of portfolio per asset
    min_position_size: float = 0.01  # Minimum 1% of portfolio per asset
    volatility_target: float = 0.15  # Target portfolio volatility (15%)
    kelly_fraction: float = 0.25  # Fraction of Kelly criterion to use
    
    # Portfolio risk limits
    max_portfolio_risk: float = 0.02  # Maximum 2% daily portfolio risk
    max_drawdown: float = 0.20  # Maximum 20% drawdown
    max_correlation_exposure: float = 0.40  # Max exposure to correlated assets
    beta_neutral: bool = False  # Maintain beta-neutral portfolio
    target_beta: float = 0.0  # Target portfolio beta
    
    # Risk monitoring
    risk_lookback_days: int = 20  # Days for risk calculations
    correlation_threshold: float = 0.7  # Correlation threshold for grouping
    var_confidence: float = 0.95  # VaR confidence level
    
    # Emergency controls
    emergency_stop_loss: float = 0.10  # Emergency 10% stop-loss
    circuit_breaker_threshold: float = 0.15  # 15% daily loss triggers circuit breaker
    position_limit_reached_action: str = "reduce_all"  # Action when position limits reached


class PositionTracker:
    """Track individual positions and their risk metrics."""
    
    def __init__(self, ticker: str, initial_price: float):
        self.ticker = ticker
        self.entry_price = initial_price
        self.current_price = initial_price
        self.position_size = 0.0
        self.unrealized_pnl = 0.0
        self.realized_pnl = 0.0
        self.highest_price = initial_price
        self.lowest_price = initial_price
        self.stop_loss_price = None
        self.atr = None
        self.volatility = None
        self.entry_date = None
        self.last_update = None
    
    def update_price(self, new_price: float, timestamp=None):
        """Update position with new price."""
        self.current_price = new_price
        self.highest_price = max(self.highest_price, new_price)
        self.lowest_price = min(self.lowest_price, new_price)
        self.last_update = timestamp
        
        if self.position_size != 0:
            self.unrealized_pnl = self.position_size * (new_price - self.entry_price)
    
    def calculate_return(self) -> float:
        """Calculate position return."""
        if self.entry_price == 0:
            return 0.0
        return (self.current_price - self.entry_price) / self.entry_price
    
    def should_stop_loss(self, config: RiskConfig) -> bool:
        """Check if position should be stopped out."""
        if self.position_size == 0:
            return False
        
        current_return = self.calculate_return()
        
        if config.stop_loss_type == StopLossType.FIXED_PERCENTAGE:
            return current_return <= -config.fixed_stop_loss
        
        elif config.stop_loss_type == StopLossType.TRAILING:
            if self.calculate_return() >= config.trailing_stop_activation:
                trailing_stop = self.highest_price * (1 - config.trailing_stop_distance)
                return self.current_price <= trailing_stop
        
        elif config.stop_loss_type == StopLossType.VOLATILITY_BASED:
            if self.volatility is not None:
                volatility_stop = config.volatility_stop_multiplier * self.volatility
                return current_return <= -volatility_stop
        
        elif config.stop_loss_type == StopLossType.ATR_BASED:
            if self.atr is not None:
                atr_stop = self.entry_price - (config.atr_multiplier * self.atr)
                return self.current_price <= atr_stop
        
        return False


class RiskManager:
    """Advanced risk management system."""
    
    def __init__(self, config: RiskConfig = None):
        self.config = config or RiskConfig()
        self.positions: Dict[str, PositionTracker] = {}
        self.portfolio_value_history = deque(maxlen=100)
        self.daily_returns = deque(maxlen=50)
        self.risk_metrics_history = deque(maxlen=100)
        
        # Risk state
        self.circuit_breaker_active = False
        self.emergency_mode = False
        self.risk_violations = []
        
        # Correlation matrix cache
        self.correlation_matrix = None
        self.last_correlation_update = None
    
    def add_position(self, ticker: str, price: float, size: float, timestamp=None):
        """Add or update a position."""
        if ticker not in self.positions:
            self.positions[ticker] = PositionTracker(ticker, price)
        
        position = self.positions[ticker]
        position.position_size = size
        position.entry_price = price
        position.entry_date = timestamp
        position.update_price(price, timestamp)
    
    def update_prices(self, price_data: Dict[str, float], timestamp=None):
        """Update all position prices."""
        for ticker, price in price_data.items():
            if ticker in self.positions:
                self.positions[ticker].update_price(price, timestamp)
    
    def calculate_position_size(self, 
                              ticker: str, 
                              price: float, 
                              available_capital: float,
                              volatility: float = None,
                              expected_return: float = None,
                              correlation_risk: float = None) -> float:
        """Calculate optimal position size based on risk parameters."""
        
        if self.config.position_sizing_method == PositionSizingMethod.FIXED_FRACTION:
            base_size = self.config.max_position_size * available_capital / price
        
        elif self.config.position_sizing_method == PositionSizingMethod.VOLATILITY_TARGET:
            if volatility is None or volatility == 0:
                volatility = 0.02  # Default 2% daily volatility
            
            # Size position to target volatility
            risk_per_dollar = volatility
            target_risk = self.config.volatility_target * available_capital
            base_size = target_risk / (risk_per_dollar * price)
        
        elif self.config.position_sizing_method == PositionSizingMethod.KELLY_CRITERION:
            if expected_return is None or volatility is None:
                # Fall back to fixed fraction
                base_size = self.config.max_position_size * available_capital / price
            else:
                # Kelly criterion: f* = (bp - q) / b
                # where b = expected_return / volatility^2, p = win_rate, q = lose_rate
                # Simplified version assuming 50% win rate
                sharpe_ratio = expected_return / volatility if volatility > 0 else 0
                kelly_fraction = (sharpe_ratio - 0.5) / 2  # Conservative estimate
                kelly_fraction = max(0, min(kelly_fraction, 1.0))  # Bound between 0 and 1
                base_size = kelly_fraction * self.config.kelly_fraction * available_capital / price
        
        elif self.config.position_sizing_method == PositionSizingMethod.RISK_PARITY:
            # Equal risk contribution - simplified version
            base_size = available_capital / (len(ALL_TICKERS) * price)
        
        else:
            base_size = self.config.max_position_size * available_capital / price
        
        # Apply risk limits
        max_size_value = self.config.max_position_size * available_capital
        min_size_value = self.config.min_position_size * available_capital
        
        position_value = base_size * price
        position_value = np.clip(position_value, min_size_value, max_size_value)
        
        # Adjust for correlation risk
        if correlation_risk is not None and correlation_risk > self.config.correlation_threshold:
            position_value *= 0.5  # Reduce size by half for highly correlated positions
        
        return position_value / price
    
    def check_stop_losses(self) -> List[str]:
        """Check all positions for stop-loss triggers."""
        stop_loss_signals = []
        
        for ticker, position in self.positions.items():
            if position.should_stop_loss(self.config):
                stop_loss_signals.append(ticker)
        
        return stop_loss_signals
    
    def calculate_portfolio_risk(self, current_portfolio_value: float) -> Dict[str, float]:
        """Calculate comprehensive portfolio risk metrics."""
        if not self.positions:
            return {}
        
        # Calculate portfolio metrics
        total_position_value = sum(pos.position_size * pos.current_price for pos in self.positions.values())
        total_unrealized_pnl = sum(pos.unrealized_pnl for pos in self.positions.values())
        
        # Calculate portfolio return
        portfolio_return = total_unrealized_pnl / current_portfolio_value if current_portfolio_value > 0 else 0
        
        # Calculate individual position risks
        position_risks = {}
        for ticker, position in self.positions.items():
            position_risk = abs(position.position_size * position.current_price) / current_portfolio_value
            position_risks[ticker] = position_risk
        
        # Calculate maximum position concentration
        max_concentration = max(position_risks.values()) if position_risks else 0
        
        # Calculate Value at Risk (simplified)
        if len(self.daily_returns) > 10:
            returns_array = np.array(list(self.daily_returns))
            var_95 = np.percentile(returns_array, 5)  # 5th percentile for 95% VaR
        else:
            var_95 = 0.0
        
        # Calculate drawdown
        if len(self.portfolio_value_history) > 1:
            peak = max(self.portfolio_value_history)
            current_drawdown = (peak - current_portfolio_value) / peak
        else:
            current_drawdown = 0.0
        
        risk_metrics = {
            "portfolio_return": portfolio_return,
            "total_position_value": total_position_value,
            "max_concentration": max_concentration,
            "var_95": var_95,
            "current_drawdown": current_drawdown,
            "position_risks": position_risks,
        }
        
        return risk_metrics
    
    def check_risk_limits(self, current_portfolio_value: float) -> List[str]:
        """Check if any risk limits are violated."""
        violations = []
        risk_metrics = self.calculate_portfolio_risk(current_portfolio_value)
        
        # Check drawdown limit
        if risk_metrics.get("current_drawdown", 0) > self.config.max_drawdown:
            violations.append(f"Max drawdown exceeded: {risk_metrics['current_drawdown']:.2%}")
        
        # Check position concentration
        if risk_metrics.get("max_concentration", 0) > self.config.max_position_size:
            violations.append(f"Max position concentration exceeded: {risk_metrics['max_concentration']:.2%}")
        
        # Check VaR
        if abs(risk_metrics.get("var_95", 0)) > self.config.max_portfolio_risk:
            violations.append(f"VaR limit exceeded: {risk_metrics['var_95']:.2%}")
        
        # Check circuit breaker
        if risk_metrics.get("portfolio_return", 0) < -self.config.circuit_breaker_threshold:
            violations.append(f"Circuit breaker triggered: {risk_metrics['portfolio_return']:.2%}")
            self.circuit_breaker_active = True
        
        # Check emergency stop-loss
        if risk_metrics.get("portfolio_return", 0) < -self.config.emergency_stop_loss:
            violations.append(f"Emergency stop-loss triggered: {risk_metrics['portfolio_return']:.2%}")
            self.emergency_mode = True
        
        return violations
    
    def adjust_positions_for_risk(self, 
                                current_positions: Dict[str, float],
                                current_portfolio_value: float) -> Dict[str, float]:
        """Adjust positions to comply with risk limits."""
        adjusted_positions = current_positions.copy()
        violations = self.check_risk_limits(current_portfolio_value)
        
        if not violations:
            return adjusted_positions
        
        # Emergency mode - reduce all positions
        if self.emergency_mode:
            for ticker in adjusted_positions:
                adjusted_positions[ticker] *= 0.5
            return adjusted_positions
        
        # Circuit breaker - reduce all positions significantly
        if self.circuit_breaker_active:
            for ticker in adjusted_positions:
                adjusted_positions[ticker] *= 0.3
            return adjusted_positions
        
        # Check individual position limits
        risk_metrics = self.calculate_portfolio_risk(current_portfolio_value)
        position_risks = risk_metrics.get("position_risks", {})
        
        for ticker, risk in position_risks.items():
            if risk > self.config.max_position_size:
                # Reduce position to meet limit
                current_value = adjusted_positions.get(ticker, 0) * self.positions[ticker].current_price
                max_allowed_value = self.config.max_position_size * current_portfolio_value
                adjusted_positions[ticker] = max_allowed_value / self.positions[ticker].current_price
        
        return adjusted_positions
    
    def update_correlation_matrix(self, returns_data: np.ndarray):
        """Update correlation matrix for risk calculations."""
        if returns_data.shape[0] < 10:  # Need at least 10 data points
            return
        
        self.correlation_matrix = np.corrcoef(returns_data.T)
        self.last_correlation_update = pd.Timestamp.now()
    
    def calculate_correlation_risk(self, ticker: str, new_position_size: float) -> float:
        """Calculate correlation risk for a new position."""
        if self.correlation_matrix is None or ticker not in ALL_TICKERS:
            return 0.0
        
        ticker_idx = ALL_TICKERS.index(ticker)
        correlation_risk = 0.0
        
        # Calculate average correlation with existing positions
        for other_ticker, position in self.positions.items():
            if position.position_size > 0 and other_ticker in ALL_TICKERS:
                other_idx = ALL_TICKERS.index(other_ticker)
                correlation = abs(self.correlation_matrix[ticker_idx, other_idx])
                correlation_risk += correlation * abs(position.position_size)
        
        return correlation_risk
    
    def get_risk_report(self, current_portfolio_value: float) -> Dict[str, Any]:
        """Generate comprehensive risk report."""
        risk_metrics = self.calculate_portfolio_risk(current_portfolio_value)
        violations = self.check_risk_limits(current_portfolio_value)
        stop_loss_signals = self.check_stop_losses()
        
        report = {
            "risk_metrics": risk_metrics,
            "violations": violations,
            "stop_loss_signals": stop_loss_signals,
            "circuit_breaker_active": self.circuit_breaker_active,
            "emergency_mode": self.emergency_mode,
            "position_count": len([p for p in self.positions.values() if p.position_size != 0]),
            "total_exposure": risk_metrics.get("total_position_value", 0) / current_portfolio_value if current_portfolio_value > 0 else 0,
        }
        
        # Add position details
        position_details = {}
        for ticker, position in self.positions.items():
            if position.position_size != 0:
                position_details[ticker] = {
                    "size": position.position_size,
                    "entry_price": position.entry_price,
                    "current_price": position.current_price,
                    "return": position.calculate_return(),
                    "unrealized_pnl": position.unrealized_pnl,
                    "stop_loss_triggered": position.should_stop_loss(self.config),
                }
        
        report["positions"] = position_details
        
        return report
    
    def reset_emergency_controls(self):
        """Reset emergency controls after cooling period."""
        self.circuit_breaker_active = False
        self.emergency_mode = False
        self.risk_violations = []
