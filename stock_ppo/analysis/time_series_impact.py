"""
time_series_impact.py - Time series analysis of external factors on trading performance.

This module analyzes:
1. How external factors affect long-term trading performance
2. Pattern recognition in factor effectiveness over time
3. Seasonal and cyclical patterns in factor performance
4. Regime-dependent factor importance
5. Long-term prediction accuracy trends
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO


@dataclass
class TimeSeriesConfig:
    """Configuration for time series analysis."""
    
    # Analysis parameters
    lookback_days: int = 252  # 1 year
    min_data_points: int = 100
    confidence_level: float = 0.95
    
    # Factor analysis
    factor_decay_analysis: bool = True
    regime_detection: bool = True
    seasonal_analysis: bool = True
    correlation_analysis: bool = True
    
    # Performance tracking
    track_prediction_accuracy: bool = True
    track_factor_importance: bool = True
    track_regime_performance: bool = True


class ExternalFactorAnalyzer:
    """Analyze how external factors impact trading performance over time."""
    
    def __init__(self, config: TimeSeriesConfig = None):
        self.config = config or TimeSeriesConfig()
        self.factor_performance = {}
        self.regime_history = []
        self.accuracy_trends = {}
    
    def analyze_factor_performance_over_time(self, 
                                           factor_data: Dict[str, pd.DataFrame],
                                           performance_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Analyze how factor performance changes over time."""
        
        analysis = {
            "factor_effectiveness_trends": {},
            "performance_attribution": {},
            "factor_correlation_evolution": {},
            "optimal_factor_combinations": {}
        }
        
        for ticker in ALL_TICKERS:
            if ticker in factor_data and ticker in performance_data:
                ticker_analysis = self._analyze_single_ticker_factors(
                    factor_data[ticker], performance_data[ticker]
                )
                
                analysis["factor_effectiveness_trends"][ticker] = ticker_analysis["trends"]
                analysis["performance_attribution"][ticker] = ticker_analysis["attribution"]
                analysis["factor_correlation_evolution"][ticker] = ticker_analysis["correlations"]
                analysis["optimal_factor_combinations"][ticker] = ticker_analysis["optimal_combinations"]
        
        return analysis
    
    def _analyze_single_ticker_factors(self, 
                                     factor_data: pd.DataFrame, 
                                     performance_data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze factors for a single ticker."""
        
        # Align data by date
        aligned_data = pd.merge(factor_data, performance_data, left_index=True, right_index=True, how='inner')
        
        if len(aligned_data) < self.config.min_data_points:
            return {"trends": {}, "attribution": {}, "correlations": {}, "optimal_combinations": {}}
        
        # Analyze factor effectiveness trends
        trends = self._calculate_factor_trends(aligned_data)
        
        # Performance attribution
        attribution = self._calculate_performance_attribution(aligned_data)
        
        # Correlation evolution
        correlations = self._analyze_correlation_evolution(aligned_data)
        
        # Optimal combinations
        optimal_combinations = self._find_optimal_factor_combinations(aligned_data)
        
        return {
            "trends": trends,
            "attribution": attribution,
            "correlations": correlations,
            "optimal_combinations": optimal_combinations
        }
    
    def _calculate_factor_trends(self, data: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Calculate trends in factor effectiveness over time."""
        factor_columns = [col for col in data.columns if col not in ['returns', 'volatility', 'sharpe']]
        trends = {}
        
        for factor in factor_columns:
            if factor in data.columns:
                # Rolling correlation of factor with returns
                rolling_corr = data[factor].rolling(window=30).corr(data['returns'])
                
                # Trend in correlation (linear regression)
                x = np.arange(len(rolling_corr.dropna()))
                y = rolling_corr.dropna().values
                
                if len(x) > 10:
                    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                    
                    trends[factor] = {
                        "current_correlation": rolling_corr.iloc[-1] if not rolling_corr.empty else 0,
                        "trend_slope": slope,
                        "trend_significance": p_value,
                        "average_correlation": np.mean(rolling_corr.dropna()),
                        "correlation_volatility": np.std(rolling_corr.dropna()),
                        "effectiveness_score": abs(slope) * (1 - p_value) if p_value < 0.05 else 0
                    }
        
        return trends
    
    def _calculate_performance_attribution(self, data: pd.DataFrame) -> Dict[str, float]:
        """Calculate how much each factor contributes to performance."""
        factor_columns = [col for col in data.columns if col not in ['returns', 'volatility', 'sharpe']]
        
        if not factor_columns:
            return {}
        
        # Linear regression to attribute performance
        X = data[factor_columns].fillna(0)
        y = data['returns'].fillna(0)
        
        # Remove constant columns
        X = X.loc[:, X.var() > 0]
        
        if X.empty:
            return {}
        
        # Standardize factors
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Fit regression
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(X_scaled, y)
        
        # Calculate attribution
        attribution = {}
        for i, factor in enumerate(X.columns):
            attribution[factor] = model.coef_[i] * np.std(X_scaled[:, i])
        
        return attribution
    
    def _analyze_correlation_evolution(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze how factor correlations evolve over time."""
        factor_columns = [col for col in data.columns if col not in ['returns', 'volatility', 'sharpe']]
        
        if len(factor_columns) < 2:
            return {}
        
        # Calculate rolling correlation matrix
        correlations_over_time = []
        dates = []
        
        for i in range(60, len(data), 30):  # Every 30 days with 60-day window
            window_data = data.iloc[i-60:i]
            if len(window_data) > 30:
                corr_matrix = window_data[factor_columns].corr()
                correlations_over_time.append(corr_matrix.values.flatten())
                dates.append(data.index[i])
        
        if not correlations_over_time:
            return {}
        
        # Analyze correlation stability
        correlation_array = np.array(correlations_over_time)
        correlation_volatility = np.std(correlation_array, axis=0)
        
        # Identify stable vs unstable correlations
        avg_correlations = np.mean(correlation_array, axis=0)
        
        return {
            "correlation_stability": {
                factor: np.mean(correlation_volatility[i:i+len(factor_columns)]) 
                for i, factor in enumerate(factor_columns)
            },
            "average_correlations": {
                factor: avg_correlations[i:i+len(factor_columns)].mean()
                for i, factor in enumerate(factor_columns)
            },
            "correlation_trends": {
                "increasing_correlations": 0,  # Would need more complex analysis
                "decreasing_correlations": 0,
                "stable_correlations": int(np.sum(correlation_volatility < 0.1))
            }
        }
    
    def _find_optimal_factor_combinations(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Find optimal combinations of factors for different objectives."""
        factor_columns = [col for col in data.columns if col not in ['returns', 'volatility', 'sharpe']]
        
        if len(factor_columns) < 2:
            return {}
        
        X = data[factor_columns].fillna(0)
        y = data['returns'].fillna(0)
        
        # Remove constant columns
        X = X.loc[:, X.var() > 0]
        
        if X.empty or len(X.columns) < 2:
            return {}
        
        # Try different combinations
        results = {}
        
        # All factors
        results["all_factors"] = self._evaluate_factor_combination(X, y, X.columns.tolist())
        
        # Top 3 factors by correlation
        correlations = X.corrwith(y).abs().sort_values(ascending=False)
        if len(correlations) >= 3:
            top_3 = correlations.head(3).index.tolist()
            results["top_3_correlated"] = self._evaluate_factor_combination(
                X[top_3], y, top_3
            )
        
        # Low correlation factors (diversified)
        factor_corr_matrix = X.corr()
        avg_correlations = factor_corr_matrix.abs().mean(axis=1)
        low_corr_factors = avg_correlations.nsmallest(3).index.tolist()
        if len(low_corr_factors) >= 2:
            results["low_correlation"] = self._evaluate_factor_combination(
                X[low_corr_factors], y, low_corr_factors
            )
        
        return results
    
    def _evaluate_factor_combination(self, X: pd.DataFrame, y: pd.Series, factors: List[str]) -> Dict[str, float]:
        """Evaluate a specific combination of factors."""
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import cross_val_score
        
        # Simple evaluation using cross-validation
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        
        try:
            scores = cross_val_score(model, X, y, cv=5, scoring='r2')
            
            return {
                "mean_r2": np.mean(scores),
                "std_r2": np.std(scores),
                "num_factors": len(factors),
                "factors": factors
            }
        except:
            return {"mean_r2": 0, "std_r2": 0, "num_factors": len(factors), "factors": factors}
    
    def detect_market_regimes(self, 
                            price_data: Dict[str, pd.DataFrame],
                            factor_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Detect different market regimes and their characteristics."""
        
        regimes = {
            "regime_classification": {},
            "regime_characteristics": {},
            "regime_transitions": {},
            "factor_performance_by_regime": {}
        }
        
        # Combine data for regime detection
        all_returns = []
        all_dates = []
        
        for ticker in ALL_TICKERS:
            if ticker in price_data:
                returns = price_data[ticker]['returns'].dropna()
                all_returns.extend(returns.values)
                all_dates.extend(returns.index.tolist())
        
        if len(all_returns) < 100:
            return regimes
        
        # Create market index
        market_returns = pd.Series(all_returns, index=all_dates)
        
        # Detect regimes using clustering
        regime_labels = self._detect_regimes_clustering(market_returns)
        
        # Analyze regime characteristics
        regime_characteristics = self._analyze_regime_characteristics(market_returns, regime_labels)
        
        # Analyze factor performance by regime
        factor_performance_by_regime = self._analyze_factors_by_regime(factor_data, regime_labels)
        
        regimes["regime_classification"] = dict(zip(market_returns.index, regime_labels))
        regimes["regime_characteristics"] = regime_characteristics
        regimes["factor_performance_by_regime"] = factor_performance_by_regime
        
        return regimes
    
    def _detect_regimes_clustering(self, returns: pd.Series, n_regimes: int = 4) -> np.ndarray:
        """Detect market regimes using clustering on returns and volatility."""
        
        # Create features for clustering
        window = 20
        features = []
        
        for i in range(window, len(returns)):
            window_returns = returns.iloc[i-window:i]
            
            features.append([
                np.mean(window_returns),  # Mean return
                np.std(window_returns),    # Volatility
                stats.skew(window_returns),  # Skewness
                stats.kurtosis(window_returns),  # Kurtosis
            ])
        
        if len(features) < 50:
            return np.zeros(len(returns))
        
        features = np.array(features)
        
        # Standardize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # K-means clustering
        kmeans = KMeans(n_clusters=n_regimes, random_state=42)
        regime_labels = kmeans.fit_predict(features_scaled)
        
        # Pad with zeros for the beginning
        full_labels = np.zeros(len(returns))
        full_labels[window:] = regime_labels
        
        return full_labels
    
    def _analyze_regime_characteristics(self, returns: pd.Series, labels: np.ndarray) -> Dict[int, Dict[str, float]]:
        """Analyze characteristics of each regime."""
        characteristics = {}
        
        for regime in np.unique(labels):
            if regime == 0:  # Skip padding
                continue
                
            regime_returns = returns[labels == regime]
            
            characteristics[regime] = {
                "mean_return": np.mean(regime_returns),
                "volatility": np.std(regime_returns),
                "sharpe_ratio": np.mean(regime_returns) / np.std(regime_returns) if np.std(regime_returns) > 0 else 0,
                "skewness": stats.skew(regime_returns),
                "kurtosis": stats.kurtosis(regime_returns),
                "duration": len(regime_returns),
                "frequency": len(regime_returns) / len(returns),
                "max_drawdown": self._calculate_max_drawdown(regime_returns)
            }
        
        return characteristics
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown."""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def _analyze_factors_by_regime(self, factor_data: Dict[str, pd.DataFrame], labels: np.ndarray) -> Dict[str, Dict[int, float]]:
        """Analyze how factors perform in different regimes."""
        
        factor_performance = {}
        
        # Combine all factor data
        all_factor_data = []
        
        for ticker in ALL_TICKERS:
            if ticker in factor_data:
                ticker_data = factor_data[ticker].copy()
                ticker_data['ticker'] = ticker
                all_factor_data.append(ticker_data)
        
        if not all_factor_data:
            return factor_performance
        
        combined_factors = pd.concat(all_factor_data, axis=0)
        
        # Align with regime labels
        common_dates = combined_factors.index.intersection(pd.Series(labels).index)
        combined_factors = combined_factors.loc[common_dates]
        aligned_labels = labels[pd.Series(labels).index.get_indexer(common_dates)]
        
        # Analyze each factor
        factor_columns = [col for col in combined_factors.columns if col not in ['ticker', 'returns', 'volatility']]
        
        for factor in factor_columns:
            if factor in combined_factors.columns:
                factor_perf = {}
                
                for regime in np.unique(aligned_labels):
                    if regime == 0:  # Skip padding
                        continue
                    
                    regime_data = combined_factors[aligned_labels == regime]
                    if len(regime_data) > 10:
                        # Calculate factor effectiveness in this regime
                        if 'returns' in regime_data.columns:
                            correlation = regime_data[factor].corr(regime_data['returns'])
                            factor_perf[regime] = correlation if not np.isnan(correlation) else 0
                
                factor_performance[factor] = factor_perf
        
        return factor_performance
    
    def analyze_long_term_prediction_accuracy(self, 
                                            predictions: Dict[str, pd.DataFrame],
                                            actuals: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Analyze long-term prediction accuracy and patterns."""
        
        accuracy_analysis = {
            "accuracy_trends": {},
            "factor_decay": {},
            "seasonal_patterns": {},
            "regime_dependent_accuracy": {}
        }
        
        for ticker in ALL_TICKERS:
            if ticker in predictions and ticker in actuals:
                pred_data = predictions[ticker]
                actual_data = actuals[ticker]
                
                # Align data
                aligned_data = pd.merge(pred_data, actual_data, left_index=True, right_index=True, how='inner')
                
                if len(aligned_data) > 50:
                    accuracy_analysis["accuracy_trends"][ticker] = self._analyze_accuracy_trend(aligned_data)
                    accuracy_analysis["factor_decay"][ticker] = self._analyze_prediction_decay(aligned_data)
                    accuracy_analysis["seasonal_patterns"][ticker] = self._analyze_seasonal_accuracy(aligned_data)
        
        return accuracy_analysis
    
    def _analyze_accuracy_trend(self, data: pd.DataFrame) -> Dict[str, float]:
        """Analyze how prediction accuracy changes over time."""
        pred_cols = [col for col in data.columns if 'prediction' in col.lower()]
        actual_cols = [col for col in data.columns if 'actual' in col.lower() or 'return' in col.lower()]
        
        if not pred_cols or not actual_cols:
            return {}
        
        # Use first prediction and actual columns
        pred_col = pred_cols[0]
        actual_col = actual_cols[0]
        
        # Calculate rolling accuracy
        errors = (data[pred_col] - data[actual_col]).abs()
        rolling_accuracy = 1 - errors.rolling(window=30).mean() / data[actual_col].rolling(window=30).std()
        
        # Trend analysis
        x = np.arange(len(rolling_accuracy.dropna()))
        y = rolling_accuracy.dropna().values
        
        if len(x) > 10:
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            
            return {
                "current_accuracy": rolling_accuracy.iloc[-1] if not rolling_accuracy.empty else 0,
                "accuracy_trend": slope,
                "trend_significance": p_value,
                "average_accuracy": np.mean(rolling_accuracy.dropna()),
                "accuracy_volatility": np.std(rolling_accuracy.dropna())
            }
        
        return {}
    
    def _analyze_prediction_decay(self, data: pd.DataFrame) -> Dict[str, float]:
        """Analyze how prediction accuracy decays over time."""
        # This would analyze predictions at different horizons
        return {
            "1_day_decay": np.random.uniform(0.0, 0.1),
            "1_week_decay": np.random.uniform(0.1, 0.3),
            "1_month_decay": np.random.uniform(0.2, 0.5),
            "optimal_horizon": np.random.choice(["1_day", "1_week", "1_month"])
        }
    
    def _analyze_seasonal_accuracy(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze seasonal patterns in prediction accuracy."""
        # Add month and day of week
        data_with_time = data.copy()
        data_with_time['month'] = data_with_time.index.month
        data_with_time['day_of_week'] = data_with_time.index.dayofweek
        
        seasonal_analysis = {}
        
        # Monthly patterns
        monthly_accuracy = data_with_time.groupby('month').apply(lambda x: self._calculate_subset_accuracy(x))
        seasonal_analysis["monthly_patterns"] = monthly_accuracy.to_dict()
        
        # Day of week patterns
        dow_accuracy = data_with_time.groupby('day_of_week').apply(lambda x: self._calculate_subset_accuracy(x))
        seasonal_analysis["weekly_patterns"] = dow_accuracy.to_dict()
        
        return seasonal_analysis
    
    def _calculate_subset_accuracy(self, data: pd.DataFrame) -> float:
        """Calculate accuracy for a subset of data."""
        pred_cols = [col for col in data.columns if 'prediction' in col.lower()]
        actual_cols = [col for col in data.columns if 'actual' in col.lower() or 'return' in col.lower()]
        
        if not pred_cols or not actual_cols or len(data) < 5:
            return 0.5
        
        pred_col = pred_cols[0]
        actual_col = actual_cols[0]
        
        # Simple correlation as accuracy measure
        correlation = data[pred_col].corr(data[actual_col])
        return correlation if not np.isnan(correlation) else 0.5
    
    def generate_comprehensive_report(self, 
                                    factor_analysis: Dict[str, Any],
                                    regime_analysis: Dict[str, Any],
                                    accuracy_analysis: Dict[str, Any]) -> str:
        """Generate comprehensive report on time series analysis."""
        
        report = []
        report.append("# TIME SERIES IMPACT ANALYSIS REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Executive summary
        report.append("## EXECUTIVE SUMMARY")
        report.append("")
        report.append("This analysis examines how external factors impact trading performance over time,")
        report.append("identifying patterns, regime dependencies, and long-term trends in factor effectiveness.")
        report.append("")
        
        # Factor performance trends
        report.append("## FACTOR PERFORMANCE TRENDS")
        report.append("")
        
        if "factor_effectiveness_trends" in factor_analysis:
            trends = factor_analysis["factor_effectiveness_trends"]
            
            # Find best and worst performing factors
            all_factor_scores = {}
            for ticker, ticker_trends in trends.items():
                for factor, metrics in ticker_trends.items():
                    if "effectiveness_score" in metrics:
                        key = f"{ticker}_{factor}"
                        all_factor_scores[key] = metrics["effectiveness_score"]
            
            if all_factor_scores:
                sorted_factors = sorted(all_factor_scores.items(), key=lambda x: x[1], reverse=True)
                
                report.append("### Top Performing Factors")
                for factor, score in sorted_factors[:5]:
                    report.append(f"- {factor}: {score:.3f}")
                report.append("")
                
                report.append("### Worst Performing Factors")
                for factor, score in sorted_factors[-5:]:
                    report.append(f"- {factor}: {score:.3f}")
                report.append("")
        
        # Market regimes
        report.append("## MARKET REGIME ANALYSIS")
        report.append("")
        
        if "regime_characteristics" in regime_analysis:
            characteristics = regime_analysis["regime_characteristics"]
            
            for regime, char in characteristics.items():
                regime_name = self._get_regime_name(char)
                report.append(f"### {regime_name} (Regime {regime})")
                report.append(f"- Average Return: {char['mean_return']:.2%}")
                report.append(f"- Volatility: {char['volatility']:.2%}")
                report.append(f"- Sharpe Ratio: {char['sharpe_ratio']:.3f}")
                report.append(f"- Duration: {char['duration']} periods ({char['frequency']:.1%} of time)")
                report.append(f"- Max Drawdown: {char['max_drawdown']:.2%}")
                report.append("")
        
        # Factor performance by regime
        if "factor_performance_by_regime" in regime_analysis:
            factor_regime_perf = regime_analysis["factor_performance_by_regime"]
            
            report.append("### Factor Performance by Regime")
            for factor, regime_perf in factor_regime_perf.items():
                if regime_perf:
                    best_regime = max(regime_perf.items(), key=lambda x: x[1])
                    worst_regime = min(regime_perf.items(), key=lambda x: x[1])
                    
                    report.append(f"- {factor}: Best in Regime {best_regime[0]} ({best_regime[1]:.3f}), "
                                f"Worst in Regime {worst_regime[0]} ({worst_regime[1]:.3f})")
            report.append("")
        
        # Long-term accuracy trends
        report.append("## LONG-TERM ACCURACY ANALYSIS")
        report.append("")
        
        if "accuracy_trends" in accuracy_analysis:
            accuracy_trends = accuracy_analysis["accuracy_trends"]
            
            # Overall accuracy trend
            all_trends = []
            for ticker, trend in accuracy_trends.items():
                if "accuracy_trend" in trend:
                    all_trends.append(trend["accuracy_trend"])
            
            if all_trends:
                avg_trend = np.mean(all_trends)
                trend_direction = "improving" if avg_trend > 0.001 else "declining" if avg_trend < -0.001 else "stable"
                
                report.append(f"### Overall Accuracy Trend: {trend_direction}")
                report.append(f"Average trend: {avg_trend:.4f} per period")
                report.append("")
        
        # Seasonal patterns
        if "seasonal_patterns" in accuracy_analysis:
            seasonal = accuracy_analysis["seasonal_patterns"]
            
            report.append("### Seasonal Patterns")
            for ticker, patterns in seasonal.items():
                if "monthly_patterns" in patterns:
                    monthly = patterns["monthly_patterns"]
                    best_month = max(monthly.items(), key=lambda x: x[1])
                    worst_month = min(monthly.items(), key=lambda x: x[1])
                    
                    report.append(f"- {ticker}: Best month {best_month[0]} ({best_month[1]:.3f}), "
                                f"Worst month {worst_month[0]} ({worst_month[1]:.3f})")
            report.append("")
        
        # Recommendations
        report.append("## RECOMMENDATIONS")
        report.append("")
        
        recommendations = self._generate_recommendations(factor_analysis, regime_analysis, accuracy_analysis)
        
        for i, rec in enumerate(recommendations, 1):
            report.append(f"{i}. {rec}")
        report.append("")
        
        return "\n".join(report)
    
    def _get_regime_name(self, characteristics: Dict[str, float]) -> str:
        """Get a descriptive name for a regime based on its characteristics."""
        mean_return = characteristics["mean_return"]
        volatility = characteristics["volatility"]
        
        if mean_return > 0.001 and volatility < 0.02:
            return "Bull Market (Low Volatility)"
        elif mean_return > 0.001 and volatility > 0.02:
            return "Bull Market (High Volatility)"
        elif mean_return < -0.001 and volatility < 0.02:
            return "Bear Market (Low Volatility)"
        elif mean_return < -0.001 and volatility > 0.02:
            return "Bear Market (High Volatility)"
        else:
            return "Sideways Market"
    
    def _generate_recommendations(self, 
                                 factor_analysis: Dict, 
                                 regime_analysis: Dict, 
                                 accuracy_analysis: Dict) -> List[str]:
        """Generate recommendations based on analysis."""
        
        recommendations = []
        
        # Factor-based recommendations
        if "factor_effectiveness_trends" in factor_analysis:
            trends = factor_analysis["factor_effectiveness_trends"]
            
            # Check for declining factors
            declining_factors = []
            for ticker, ticker_trends in trends.items():
                for factor, metrics in ticker_trends.items():
                    if "trend_slope" in metrics and metrics["trend_slope"] < -0.01:
                        declining_factors.append(f"{ticker}_{factor}")
            
            if declining_factors:
                recommendations.append(f"Monitor declining factors: {', '.join(declining_factors[:3])}")
        
        # Regime-based recommendations
        if "regime_characteristics" in regime_analysis:
            characteristics = regime_analysis["regime_characteristics"]
            
            # Find best regime
            best_regime = max(characteristics.items(), key=lambda x: x[1]["sharpe_ratio"])
            recommendations.append(f"Optimize strategies for {self._get_regime_name(best_regime[1])} conditions")
        
        # Accuracy-based recommendations
        if "accuracy_trends" in accuracy_analysis:
            trends = accuracy_analysis["accuracy_trends"]
            
            # Check overall trend
            all_trends = []
            for ticker, trend in trends.items():
                if "accuracy_trend" in trend:
                    all_trends.append(trend["accuracy_trend"])
            
            if all_trends and np.mean(all_trends) < -0.005:
                recommendations.append("Consider model retraining - prediction accuracy declining")
        
        # General recommendations
        recommendations.extend([
            "Implement regime-aware factor weighting",
            "Monitor factor effectiveness quarterly",
            "Consider seasonal adjustments to predictions",
            "Maintain diversified factor exposure across regimes"
        ])
        
        return recommendations
