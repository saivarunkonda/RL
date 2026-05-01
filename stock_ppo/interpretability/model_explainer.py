"""
model_explainer.py - Model interpretability and explainability for trading agents.

Implements various explainability techniques:
1. Feature importance analysis using SHAP and permutation importance
2. Attention visualization for LSTM models
3. Decision boundary analysis
4. Temporal importance tracking
5. Portfolio attribution analysis
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, deque
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO, N_FEAT, LOOKBACK, N_ASSETS

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("SHAP not available - some explainability features will be limited")

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("PyTorch not available - gradient-based explanations will be limited")


@dataclass
class ExplainabilityConfig:
    """Configuration for explainability features."""
    
    # Feature importance
    use_shap: bool = True
    n_shap_samples: int = 100
    permutation_importance_samples: int = 50
    
    # Attention analysis
    analyze_attention: bool = True
    attention_heatmap: bool = True
    
    # Temporal analysis
    temporal_importance_window: int = 20
    track_feature_evolution: bool = True
    
    # Visualization
    create_plots: bool = True
    save_plots: bool = True
    plot_dir: str = "explainability_plots"
    
    # Attribution analysis
    portfolio_attribution: bool = True
    decision_boundary_analysis: bool = True


class FeatureImportanceAnalyzer:
    """Analyze feature importance for trading decisions."""
    
    def __init__(self, config: ExplainabilityConfig = None):
        self.config = config or ExplainabilityConfig()
        self.feature_names = self._generate_feature_names()
        self.importance_history = deque(maxlen=100)
        
    def _generate_feature_names(self) -> List[str]:
        """Generate feature names for all assets and features."""
        feature_types = [
            "daily_return", "vol_ratio", "rsi_14", 
            "macd_signal", "bb_position", "momentum_5", "volatility_10"
        ]
        
        names = []
        for ticker in ALL_TICKERS:
            for feat_type in feature_types:
                names.append(f"{ticker}_{feat_type}")
        
        return names
    
    def calculate_shap_values(self, model, X_sample: np.ndarray) -> Dict[str, np.ndarray]:
        """Calculate SHAP values for model explanations."""
        if not HAS_SHAP or not self.config.use_shap:
            return {}
        
        try:
            # Sample subset for SHAP analysis
            if len(X_sample) > self.config.n_shap_samples:
                indices = np.random.choice(len(X_sample), self.config.n_shap_samples, replace=False)
                X_sample = X_sample[indices]
            
            # Create explainer (using KernelExplainer for model-agnostic approach)
            def model_predict(X):
                # Reshape for model input if needed
                if len(X.shape) == 2:
                    X = X.reshape(-1, LOOKBACK, N_ASSETS * N_FEAT)
                
                actions = []
                for x in X:
                    action, _, _ = model.get_action(x, deterministic=True)
                    actions.append(action)
                
                return np.array(actions)
            
            explainer = shap.KernelExplainer(model_predict, X_sample[:10])
            shap_values = explainer.shap_values(X_sample)
            
            # Organize SHAP values by asset
            asset_shap = {}
            for i, ticker in enumerate(ALL_TICKERS):
                asset_shap[ticker] = shap_values[:, i]
            
            return asset_shap
            
        except Exception as e:
            print(f"SHAP calculation failed: {e}")
            return {}
    
    def calculate_permutation_importance(self, model, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Calculate permutation importance for features."""
        from sklearn.metrics import mean_squared_error
        
        # Get baseline predictions
        baseline_predictions = []
        for x in X[:self.config.permutation_importance_samples]:
            action, _, _ = model.get_action(x, deterministic=True)
            baseline_predictions.append(action)
        
        baseline_predictions = np.array(baseline_predictions)
        baseline_score = mean_squared_error(y[:len(baseline_predictions)], baseline_predictions)
        
        # Calculate importance for each feature group
        importance_scores = {}
        
        for i, feature_name in enumerate(self.feature_names):
            # Create perturbed data
            X_perturbed = X.copy()
            
            # Shuffle the feature across all samples and timesteps
            for t in range(LOOKBACK):
                feature_indices = []
                for asset_idx in range(N_ASSETS):
                    feature_indices.append(t * (N_ASSETS * N_FEAT) + asset_idx * N_FEAT + (i % N_FEAT))
                
                # Shuffle these feature values
                if len(feature_indices) > 0:
                    feature_values = X_perturbed[:self.config.permutation_importance_samples, feature_indices].flatten()
                    np.random.shuffle(feature_values)
                    X_perturbed[:self.config.permutation_importance_samples, feature_indices] = feature_values.reshape(-1, len(feature_indices))
            
            # Get perturbed predictions
            perturbed_predictions = []
            for x in X_perturbed[:self.config.permutation_importance_samples]:
                action, _, _ = model.get_action(x, deterministic=True)
                perturbed_predictions.append(action)
            
            perturbed_predictions = np.array(perturbed_predictions)
            perturbed_score = mean_squared_error(y[:len(perturbed_predictions)], perturbed_predictions)
            
            # Importance is the increase in error
            importance_scores[feature_name] = perturbed_score - baseline_score
        
        return importance_scores
    
    def analyze_temporal_importance(self, model, X_sequence: np.ndarray) -> Dict[int, float]:
        """Analyze importance of different time steps in the sequence."""
        temporal_importance = {}
        
        for t in range(LOOKBACK):
            # Create sequence with this timestep masked
            X_masked = X_sequence.copy()
            X_masked[:, t * (N_ASSETS * N_FEAT):(t + 1) * (N_ASSETS * N_FEAT)] = 0
            
            # Compare predictions
            original_action, _, _ = model.get_action(X_sequence[0], deterministic=True)
            masked_action, _, _ = model.get_action(X_masked[0], deterministic=True)
            
            # Importance is the difference in predictions
            importance = np.mean(np.abs(original_action - masked_action))
            temporal_importance[t] = importance
        
        return temporal_importance


class AttentionAnalyzer:
    """Analyze attention patterns in LSTM-based models."""
    
    def __init__(self, config: ExplainabilityConfig = None):
        self.config = config or ExplainabilityConfig()
    
    def extract_attention_weights(self, model, X: np.ndarray) -> np.ndarray:
        """Extract attention weights from LSTM model."""
        if not HAS_TORCH or not hasattr(model.actor_critic, 'attention'):
            return np.array([])
        
        try:
            # Convert to tensor
            if not isinstance(X, torch.Tensor):
                X = torch.FloatTensor(X).to(model.device)
            
            # Forward pass to get attention weights
            with torch.no_grad():
                # This would need to be implemented in the actual model
                # For now, return placeholder
                attention_weights = torch.ones(X.shape[0], LOOKBACK, LOOKBACK)
            
            return attention_weights.cpu().numpy()
            
        except Exception as e:
            print(f"Attention extraction failed: {e}")
            return np.array([])
    
    def create_attention_heatmap(self, attention_weights: np.ndarray, ticker: str = None) -> str:
        """Create attention heatmap visualization."""
        if len(attention_weights) == 0:
            return ""
        
        try:
            plt.figure(figsize=(12, 8))
            
            # Average attention across batch
            avg_attention = np.mean(attention_weights, axis=0)
            
            sns.heatmap(avg_attention, 
                       cmap='Blues', 
                       xticklabels=[f'T-{i}' for i in range(LOOKBACK)],
                       yticklabels=[f'T-{i}' for i in range(LOOKBACK)])
            
            title = f'Attention Pattern - {ticker}' if ticker else 'Attention Pattern'
            plt.title(title)
            plt.xlabel('Key Timesteps')
            plt.ylabel('Query Timesteps')
            
            if self.config.save_plots:
                os.makedirs(self.config.plot_dir, exist_ok=True)
                filename = os.path.join(self.config.plot_dir, f'attention_{ticker or "global"}.png')
                plt.savefig(filename, dpi=300, bbox_inches='tight')
                plt.close()
                return filename
            else:
                plt.show()
                return ""
                
        except Exception as e:
            print(f"Attention heatmap creation failed: {e}")
            return ""


class DecisionAnalyzer:
    """Analyze decision boundaries and trading patterns."""
    
    def __init__(self, config: ExplainabilityConfig = None):
        self.config = config or ExplainabilityConfig()
        self.decision_history = deque(maxlen=1000)
    
    def analyze_decision_boundary(self, model, X: np.ndarray, feature_ranges: Dict[str, Tuple[float, float]]) -> Dict[str, Any]:
        """Analyze decision boundaries for key features."""
        boundary_analysis = {}
        
        # Select a few key features for analysis
        key_features = ['daily_return', 'vol_ratio', 'rsi_14']
        
        for feature in key_features:
            if feature not in feature_ranges:
                continue
            
            min_val, max_val = feature_ranges[feature]
            test_values = np.linspace(min_val, max_val, 20)
            
            feature_responses = []
            for val in test_values:
                # Create test input with this feature value
                X_test = X.copy()
                
                # Find and modify the feature for all assets
                for i, ticker in enumerate(ALL_TICKERS):
                    feature_idx = i * N_FEAT + key_features.index(feature)
                    # Apply to all timesteps
                    for t in range(LOOKBACK):
                        X_test[0, t, feature_idx] = val
                
                # Get model response
                action, _, _ = model.get_action(X_test[0], deterministic=True)
                feature_responses.append(action.copy())
            
            boundary_analysis[feature] = {
                'test_values': test_values,
                'responses': np.array(feature_responses),
                'sensitivity': np.std(feature_responses, axis=0)
            }
        
        return boundary_analysis
    
    def track_decisions(self, observations: np.ndarray, actions: np.ndarray, 
                       portfolio_values: np.ndarray, timestamps: List[str]):
        """Track trading decisions over time."""
        for i, (obs, action, pv, timestamp) in enumerate(zip(observations, actions, portfolio_values, timestamps)):
            decision = {
                'timestamp': timestamp,
                'action': action.copy(),
                'portfolio_value': pv,
                'observation_summary': {
                    'mean': np.mean(obs),
                    'std': np.std(obs),
                    'min': np.min(obs),
                    'max': np.max(obs)
                }
            }
            self.decision_history.append(decision)
    
    def analyze_trading_patterns(self) -> Dict[str, Any]:
        """Analyze patterns in trading decisions."""
        if len(self.decision_history) == 0:
            return {}
        
        # Extract actions and portfolio values
        actions = np.array([d['action'] for d in self.decision_history])
        portfolio_values = np.array([d['portfolio_value'] for d in self.decision_history])
        
        # Analyze action patterns
        action_stats = {}
        for i, ticker in enumerate(ALL_TICKERS):
            ticker_actions = actions[:, i]
            
            action_stats[ticker] = {
                'mean_action': np.mean(ticker_actions),
                'action_std': np.std(ticker_actions),
                'buy_frequency': np.sum(ticker_actions > 0.1) / len(ticker_actions),
                'sell_frequency': np.sum(ticker_actions < -0.1) / len(ticker_actions),
                'hold_frequency': np.sum(np.abs(ticker_actions) <= 0.1) / len(ticker_actions),
                'max_position': np.max(ticker_actions),
                'min_position': np.min(ticker_actions)
            }
        
        # Analyze portfolio patterns
        portfolio_stats = {
            'value_mean': np.mean(portfolio_values),
            'value_std': np.std(portfolio_values),
            'max_drawdown': self._calculate_max_drawdown(portfolio_values),
            'volatility': np.std(np.diff(portfolio_values) / portfolio_values[:-1]) * np.sqrt(252)
        }
        
        return {
            'action_patterns': action_stats,
            'portfolio_patterns': portfolio_stats,
            'total_decisions': len(self.decision_history)
        }
    
    def _calculate_max_drawdown(self, values: np.ndarray) -> float:
        """Calculate maximum drawdown."""
        peak = np.maximum.accumulate(values)
        drawdown = (values - peak) / peak
        return np.min(drawdown)


class PortfolioAttributionAnalyzer:
    """Analyze portfolio performance attribution."""
    
    def __init__(self, config: ExplainabilityConfig = None):
        self.config = config or ExplainabilityConfig()
    
    def calculate_attribution(self, 
                            portfolio_returns: np.ndarray,
                            asset_returns: np.ndarray,
                            portfolio_weights: np.ndarray) -> Dict[str, float]:
        """Calculate performance attribution by asset."""
        
        # Calculate contribution of each asset
        attribution = {}
        
        for i, ticker in enumerate(ALL_TICKERS):
            asset_contribution = portfolio_weights[:, i] * asset_returns[:, i]
            total_contribution = np.sum(asset_contribution)
            
            attribution[ticker] = {
                'total_contribution': total_contribution,
                'avg_contribution': np.mean(asset_contribution),
                'contribution_std': np.std(asset_contribution),
                'avg_weight': np.mean(portfolio_weights[:, i]),
                'participation_ratio': np.sum(portfolio_weights[:, i] > 0.01) / len(portfolio_weights)
            }
        
        return attribution
    
    def analyze_risk_attribution(self, 
                               portfolio_returns: np.ndarray,
                               asset_returns: np.ndarray,
                               portfolio_weights: np.ndarray) -> Dict[str, float]:
        """Analyze risk contribution by asset."""
        
        # Calculate covariance matrix
        cov_matrix = np.cov(asset_returns.T)
        
        # Calculate marginal contribution to risk
        portfolio_variance = np.dot(portfolio_weights.T, np.dot(cov_matrix, portfolio_weights))
        
        risk_attribution = {}
        for i, ticker in enumerate(ALL_TICKERS):
            # Marginal contribution to risk
            marginal_risk = np.dot(cov_matrix[i], portfolio_weights) / np.sqrt(portfolio_variance)
            risk_contribution = portfolio_weights[:, i] * marginal_risk
            
            risk_attribution[ticker] = {
                'avg_risk_contribution': np.mean(risk_contribution),
                'risk_contribution_std': np.std(risk_contribution),
                'relative_risk': np.mean(risk_contribution) / np.mean(risk_contribution) if np.mean(risk_contribution) != 0 else 0
            }
        
        return risk_attribution


class ModelExplainer:
    """Main model explainability interface."""
    
    def __init__(self, config: ExplainabilityConfig = None):
        self.config = config or ExplainabilityConfig()
        
        self.feature_analyzer = FeatureImportanceAnalyzer(config)
        self.attention_analyzer = AttentionAnalyzer(config)
        self.decision_analyzer = DecisionAnalyzer(config)
        self.portfolio_analyzer = PortfolioAttributionAnalyzer(config)
        
        # Create plot directory
        if self.config.save_plots:
            os.makedirs(self.config.plot_dir, exist_ok=True)
    
    def explain_model(self, model, X: np.ndarray, y: np.ndarray = None) -> Dict[str, Any]:
        """Generate comprehensive model explanation."""
        
        explanation = {
            "feature_importance": {},
            "attention_analysis": {},
            "decision_patterns": {},
            "portfolio_attribution": {},
            "temporal_importance": {}
        }
        
        print("Generating model explanations...")
        
        # Feature importance
        if self.config.use_shap and HAS_SHAP:
            print("  Calculating SHAP values...")
            shap_values = self.feature_analyzer.calculate_shap_values(model, X)
            explanation["feature_importance"]["shap"] = shap_values
        
        print("  Calculating permutation importance...")
        if y is not None:
            perm_importance = self.feature_analyzer.calculate_permutation_importance(model, X, y)
            explanation["feature_importance"]["permutation"] = perm_importance
        
        # Temporal importance
        print("  Analyzing temporal importance...")
        if len(X) > 0:
            temporal_importance = self.feature_analyzer.analyze_temporal_importance(model, X[:1])
            explanation["temporal_importance"] = temporal_importance
        
        # Attention analysis
        if self.config.analyze_attention:
            print("  Analyzing attention patterns...")
            attention_weights = self.attention_analyzer.extract_attention_weights(model, X)
            if len(attention_weights) > 0:
                explanation["attention_analysis"]["weights"] = attention_weights
                
                if self.config.attention_heatmap:
                    heatmap_path = self.attention_analyzer.create_attention_heatmap(attention_weights)
                    if heatmap_path:
                        explanation["attention_analysis"]["heatmap_path"] = heatmap_path
        
        # Decision patterns
        if self.config.decision_boundary_analysis:
            print("  Analyzing decision patterns...")
            # This would need historical decision data
            decision_patterns = self.decision_analyzer.analyze_trading_patterns()
            explanation["decision_patterns"] = decision_patterns
        
        print("Model explanation complete!")
        return explanation
    
    def create_explanation_report(self, explanation: Dict[str, Any], save_path: str = None) -> str:
        """Create a comprehensive explanation report."""
        
        report = []
        report.append("# MODEL EXPLAINABILITY REPORT")
        report.append("=" * 50)
        report.append("")
        
        # Feature importance
        if "feature_importance" in explanation:
            report.append("## FEATURE IMPORTANCE")
            report.append("")
            
            if "shap" in explanation["feature_importance"]:
                report.append("### SHAP Values")
                shap_data = explanation["feature_importance"]["shap"]
                for ticker, values in shap_data.items():
                    if len(values) > 0:
                        report.append(f"**{ticker}**: Mean SHAP = {np.mean(values):.4f}")
                report.append("")
            
            if "permutation" in explanation["feature_importance"]:
                report.append("### Permutation Importance")
                perm_data = explanation["feature_importance"]["permutation"]
                
                # Sort by importance
                sorted_features = sorted(perm_data.items(), key=lambda x: x[1], reverse=True)
                for feature, importance in sorted_features[:10]:  # Top 10
                    report.append(f"**{feature}**: {importance:.4f}")
                report.append("")
        
        # Temporal importance
        if "temporal_importance" in explanation:
            report.append("## TEMPORAL IMPORTANCE")
            report.append("")
            temporal_data = explanation["temporal_importance"]
            
            for timestep, importance in sorted(temporal_data.items(), key=lambda x: x[1], reverse=True):
                report.append(f"Timestep T-{timestep}: {importance:.4f}")
            report.append("")
        
        # Attention analysis
        if "attention_analysis" in explanation:
            report.append("## ATTENTION ANALYSIS")
            report.append("")
            if "heatmap_path" in explanation["attention_analysis"]:
                report.append(f"Attention heatmap saved to: {explanation['attention_analysis']['heatmap_path']}")
            report.append("")
        
        # Decision patterns
        if "decision_patterns" in explanation:
            report.append("## DECISION PATTERNS")
            report.append("")
            patterns = explanation["decision_patterns"]
            
            if "action_patterns" in patterns:
                report.append("### Action Patterns")
                for ticker, stats in patterns["action_patterns"].items():
                    report.append(f"**{ticker}**:")
                    report.append(f"  - Mean action: {stats['mean_action']:.3f}")
                    report.append(f"  - Buy frequency: {stats['buy_frequency']:.1%}")
                    report.append(f"  - Sell frequency: {stats['sell_frequency']:.1%}")
                    report.append(f"  - Hold frequency: {stats['hold_frequency']:.1%}")
                report.append("")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Explanation report saved to {save_path}")
        
        return report_text
    
    def save_explanation(self, explanation: Dict[str, Any], filepath: str):
        """Save explanation data to file."""
        import json
        
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            return obj
        
        # Convert numpy arrays for JSON serialization
        json_explanation = json.loads(json.dumps(explanation, default=convert_numpy))
        
        with open(filepath, 'w') as f:
            json.dump(json_explanation, f, indent=2)
        
        print(f"Explanation data saved to {filepath}")
