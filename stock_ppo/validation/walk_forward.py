"""
walk_forward.py - Walk-forward validation and out-of-sample testing.

Implements robust validation strategies:
1. Walk-forward optimization with rolling windows
2. Out-of-sample testing with multiple time periods
3. Cross-validation for time series data
4. Performance stability analysis
5. Model decay detection
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.ppo_agent import PPOAgent
from agent.ensemble_agent import EnsembleAgent, EnsembleConfig, EnsembleMethod
from agent.adaptive_agent import AdaptivePPOAgent, AdaptiveConfig
from env.trading_env import TradingEnv
from utils.metrics import compute_all
from config import ALL_TICKERS, INITIAL_BALANCE


@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward validation."""
    
    # Window configuration
    train_window_months: int = 24  # Training window in months
    test_window_months: int = 6   # Testing window in months
    step_months: int = 3          # Step size for rolling window
    
    # Validation parameters
    min_train_samples: int = 1000  # Minimum samples for training
    n_validation_runs: int = 3     # Number of validation runs per window
    
    # Performance thresholds
    min_sharpe_ratio: float = 0.5  # Minimum Sharpe ratio to continue
    max_drawdown_threshold: float = 0.25  # Maximum acceptable drawdown
    performance_decay_threshold: float = 0.2  # Performance decay threshold
    
    # Model selection
    ensemble_methods: List[str] = None
    use_adaptive: bool = True
    
    # Early stopping
    early_stopping_patience: int = 2  # Windows to wait before early stopping
    performance_improvement_threshold: float = 0.05  # Minimum improvement required


class WalkForwardValidator:
    """Walk-forward validation system for trading models."""
    
    def __init__(self, config: WalkForwardConfig = None):
        self.config = config or WalkForwardConfig()
        
        if self.config.ensemble_methods is None:
            self.config.ensemble_methods = ["voting", "weighted", "diversity"]
        
        # Storage for results
        self.validation_results = []
        self.window_performance = []
        self.model_performance = defaultdict(list)
        self.stability_metrics = []
        
        # Best model tracking
        self.best_model_type = None
        self.best_model_config = None
        self.best_performance = None
    
    def prepare_time_windows(self, 
                           dates: List[datetime], 
                           features: np.ndarray, 
                           prices: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[datetime], List[datetime]]]:
        """Prepare rolling time windows for walk-forward validation."""
        
        if len(dates) < self.config.min_train_samples:
            raise ValueError("Insufficient data for walk-forward validation")
        
        windows = []
        date_array = np.array(dates)
        
        # Convert to pandas for easier date handling
        date_series = pd.Series(dates)
        
        # Calculate window sizes in days
        train_window_days = self.config.train_window_months * 30
        test_window_days = self.config.test_window_months * 30
        step_days = self.config.step_months * 30
        
        # Generate rolling windows
        start_date = date_series.iloc[0]
        end_date = date_series.iloc[-1]
        
        current_train_start = start_date
        window_idx = 0
        
        while True:
            current_train_end = current_train_start + timedelta(days=train_window_days)
            current_test_end = current_train_end + timedelta(days=test_window_days)
            
            # Check if we have enough data
            if current_test_end > end_date:
                break
            
            # Find indices for this window
            train_mask = (date_series >= current_train_start) & (date_series < current_train_end)
            test_mask = (date_series >= current_train_end) & (date_series < current_test_end)
            
            train_indices = np.where(train_mask)[0]
            test_indices = np.where(test_mask)[0]
            
            if len(train_indices) >= self.config.min_train_samples and len(test_indices) > 0:
                # Extract window data
                train_features = features[train_indices]
                train_prices = prices[train_indices]
                train_dates = date_series[train_indices].tolist()
                
                test_features = features[test_indices]
                test_prices = prices[test_indices]
                test_dates = date_series[test_indices].tolist()
                
                windows.append((
                    train_features, train_prices,
                    test_features, test_prices,
                    train_dates, test_dates
                ))
                
                print(f"Window {window_idx}: Train {len(train_indices)} samples ({train_dates[0]} to {train_dates[-1]}), "
                      f"Test {len(test_indices)} samples ({test_dates[0]} to {test_dates[-1]})")
                
                window_idx += 1
            
            # Move to next window
            current_train_start += timedelta(days=step_days)
        
        return windows
    
    def train_and_evaluate_model(self, 
                               model_type: str,
                               train_features: np.ndarray,
                               train_prices: np.ndarray,
                               train_dates: List[datetime],
                               test_features: np.ndarray,
                               test_prices: np.ndarray,
                               test_dates: List[datetime],
                               window_idx: int) -> Dict[str, Any]:
        """Train and evaluate a specific model type."""
        
        results = {
            "model_type": model_type,
            "window_idx": window_idx,
            "train_metrics": {},
            "test_metrics": {},
            "training_time": 0,
            "success": False
        }
        
        try:
            import time
            start_time = time.time()
            
            # Initialize model based on type
            if model_type == "single":
                agent = PPOAgent()
                train_success = self._train_single_agent(agent, train_features, train_prices, train_dates)
                
            elif model_type == "adaptive":
                adaptive_config = AdaptiveConfig()
                agent = AdaptivePPOAgent(adaptive_config)
                train_success = self._train_adaptive_agent(agent, train_features, train_prices, train_dates)
                
            elif model_type in self.config.ensemble_methods:
                ensemble_config = EnsembleConfig(method=EnsembleMethod(model_type))
                agent = EnsembleAgent(ensemble_config)
                train_success = self._train_ensemble_agent(agent, train_features, train_prices, train_dates)
                
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            training_time = time.time() - start_time
            
            if not train_success:
                results["error"] = "Training failed"
                return results
            
            # Evaluate on training set
            train_metrics = self._evaluate_agent(agent, train_features, train_prices, train_dates, "train")
            
            # Evaluate on test set
            test_metrics = self._evaluate_agent(agent, test_features, test_prices, test_dates, "test")
            
            results.update({
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
                "training_time": training_time,
                "success": True
            })
            
            # Store model performance
            self.model_performance[model_type].append({
                "window": window_idx,
                "test_sharpe": test_metrics.get("sharpe_ratio", 0),
                "test_return": test_metrics.get("total_return", 0),
                "test_max_dd": test_metrics.get("max_drawdown", 0)
            })
            
        except Exception as e:
            results["error"] = str(e)
            print(f"Error training {model_type} model: {e}")
        
        return results
    
    def _train_single_agent(self, agent: PPOAgent, 
                          train_features: np.ndarray, 
                          train_prices: np.ndarray, 
                          train_dates: List[datetime]) -> bool:
        """Train a single PPO agent."""
        try:
            env = TradingEnv(train_features, train_prices, train_dates, mode="train")
            obs, _ = env.reset()
            
            # Simplified training for validation (fewer steps)
            max_steps = min(50000, len(train_features) // 2)
            step = 0
            
            while step < max_steps:
                action, log_prob, value = agent.get_action(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                agent.store(obs, action, reward, done, value, log_prob)
                step += 1
                
                if agent.buffer_full():
                    agent.update()
                
                if done:
                    obs, _ = env.reset()
                else:
                    obs = next_obs
            
            return True
            
        except Exception as e:
            print(f"Single agent training failed: {e}")
            return False
    
    def _train_adaptive_agent(self, agent: AdaptivePPOAgent,
                            train_features: np.ndarray,
                            train_prices: np.ndarray,
                            train_dates: List[datetime]) -> bool:
        """Train an adaptive PPO agent."""
        try:
            env = TradingEnv(train_features, train_prices, train_dates, mode="train")
            obs, _ = env.reset()
            
            max_steps = min(50000, len(train_features) // 2)
            step = 0
            
            while step < max_steps:
                action, log_prob, value = agent.get_action(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                agent.store(obs, action, reward, done, value, log_prob)
                step += 1
                
                if agent.buffer_full():
                    agent.update()
                
                if done:
                    obs, _ = env.reset()
                else:
                    obs = next_obs
            
            return True
            
        except Exception as e:
            print(f"Adaptive agent training failed: {e}")
            return False
    
    def _train_ensemble_agent(self, agent: EnsembleAgent,
                            train_features: np.ndarray,
                            train_prices: np.ndarray,
                            train_dates: List[datetime]) -> bool:
        """Train an ensemble agent."""
        try:
            # Train each agent in the ensemble
            for sub_agent in agent.agents:
                success = self._train_single_agent(sub_agent, train_features, train_prices, train_dates)
                if not success:
                    return False
            
            return True
            
        except Exception as e:
            print(f"Ensemble agent training failed: {e}")
            return False
    
    def _evaluate_agent(self, agent, 
                       features: np.ndarray, 
                       prices: np.ndarray, 
                       dates: List[datetime],
                       mode: str = "test") -> Dict[str, float]:
        """Evaluate agent performance."""
        try:
            env = TradingEnv(features, prices, dates, mode=mode)
            obs, _ = env.reset()
            done = False
            
            while not done:
                if hasattr(agent, 'get_action'):
                    action, _, _ = agent.get_action(obs, deterministic=True)
                else:
                    # Ensemble agent
                    action, _, _ = agent.get_action(obs, deterministic=True)
                
                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            
            pv = np.array(env.portfolio_value_history, dtype=np.float64)
            metrics = compute_all(pv)
            
            return metrics
            
        except Exception as e:
            print(f"Evaluation failed: {e}")
            return {}
    
    def run_walk_forward_validation(self, 
                                  features: np.ndarray, 
                                  prices: np.ndarray, 
                                  dates: List[datetime]) -> Dict[str, Any]:
        """Run complete walk-forward validation."""
        
        print("Starting walk-forward validation...")
        
        # Prepare time windows
        windows = self.prepare_time_windows(dates, features, prices)
        
        if len(windows) == 0:
            raise ValueError("No valid windows found for validation")
        
        print(f"Created {len(windows)} validation windows")
        
        # Model types to evaluate
        model_types = ["single"]
        if self.config.use_adaptive:
            model_types.append("adaptive")
        model_types.extend(self.config.ensemble_methods)
        
        # Run validation for each window
        for window_idx, (train_features, train_prices, test_features, test_prices, train_dates, test_dates) in enumerate(windows):
            print(f"\n{'='*60}")
            print(f"VALIDATION WINDOW {window_idx + 1}/{len(windows)}")
            print(f"{'='*60}")
            
            window_results = {
                "window_idx": window_idx,
                "train_period": f"{train_dates[0]} to {train_dates[-1]}",
                "test_period": f"{test_dates[0]} to {test_dates[-1]}",
                "model_results": {}
            }
            
            # Test each model type
            for model_type in model_types:
                print(f"\nTesting {model_type} model...")
                
                # Run multiple validation runs for robustness
                run_results = []
                for run in range(self.config.n_validation_runs):
                    result = self.train_and_evaluate_model(
                        model_type, train_features, train_prices, train_dates,
                        test_features, test_prices, test_dates, window_idx
                    )
                    run_results.append(result)
                
                # Aggregate results
                successful_runs = [r for r in run_results if r["success"]]
                if successful_runs:
                    # Average metrics across successful runs
                    avg_test_metrics = {}
                    for key in successful_runs[0]["test_metrics"]:
                        values = [r["test_metrics"].get(key, 0) for r in successful_runs]
                        avg_test_metrics[key] = np.mean(values)
                    
                    window_results["model_results"][model_type] = {
                        "avg_test_metrics": avg_test_metrics,
                        "success_rate": len(successful_runs) / len(run_results),
                        "avg_training_time": np.mean([r["training_time"] for r in successful_runs])
                    }
                    
                    print(f"  Sharpe: {avg_test_metrics.get('sharpe_ratio', 0):.3f}, "
                          f"Return: {avg_test_metrics.get('total_return', 0):.2%}, "
                          f"Max DD: {avg_test_metrics.get('max_drawdown', 0):.2%}")
                else:
                    window_results["model_results"][model_type] = {
                        "error": "All runs failed",
                        "success_rate": 0
                    }
            
            self.validation_results.append(window_results)
        
        # Analyze results
        return self._analyze_validation_results()
    
    def _analyze_validation_results(self) -> Dict[str, Any]:
        """Analyze walk-forward validation results."""
        
        print("\n" + "="*80)
        print("WALK-FORWARD VALIDATION ANALYSIS")
        print("="*80)
        
        analysis = {
            "summary": {},
            "model_comparison": {},
            "stability_analysis": {},
            "best_model": None,
            "recommendations": []
        }
        
        # Aggregate performance by model type
        model_performance = defaultdict(list)
        for window in self.validation_results:
            for model_type, results in window["model_results"].items():
                if "avg_test_metrics" in results:
                    metrics = results["avg_test_metrics"]
                    model_performance[model_type].append({
                        "sharpe": metrics.get("sharpe_ratio", 0),
                        "return": metrics.get("total_return", 0),
                        "max_dd": metrics.get("max_drawdown", 0),
                        "window": window["window_idx"]
                    })
        
        # Calculate summary statistics for each model
        for model_type, performances in model_performance.items():
            if performances:
                sharpe_values = [p["sharpe"] for p in performances]
                return_values = [p["return"] for p in performances]
                dd_values = [p["max_dd"] for p in performances]
                
                summary = {
                    "avg_sharpe": np.mean(sharpe_values),
                    "std_sharpe": np.std(sharpe_values),
                    "avg_return": np.mean(return_values),
                    "std_return": np.std(return_values),
                    "avg_max_dd": np.mean(dd_values),
                    "worst_max_dd": np.max(dd_values),
                    "success_rate": len([s for s in sharpe_values if s > self.config.min_sharpe_ratio]) / len(sharpe_values),
                    "n_windows": len(performances)
                }
                
                analysis["model_comparison"][model_type] = summary
                
                print(f"\n{model_type.upper()} MODEL PERFORMANCE:")
                print(f"  Avg Sharpe: {summary['avg_sharpe']:.3f} ± {summary['std_sharpe']:.3f}")
                print(f"  Avg Return: {summary['avg_return']:.2%} ± {summary['std_return']:.2%}")
                print(f"  Avg Max DD: {summary['avg_max_dd']:.2%}")
                print(f"  Worst Max DD: {summary['worst_max_dd']:.2%}")
                print(f"  Success Rate: {summary['success_rate']:.1%}")
        
        # Find best model
        best_model = None
        best_score = float('-inf')
        
        for model_type, summary in analysis["model_comparison"].items():
            # Composite score: Sharpe - penalty for drawdown
            score = summary["avg_sharpe"] - abs(summary["avg_max_dd"]) * 2
            
            if score > best_score:
                best_score = score
                best_model = model_type
        
        analysis["best_model"] = best_model
        
        if best_model:
            print(f"\n🏆 BEST MODEL: {best_model.upper()}")
            print(f"   Score: {best_score:.3f}")
        
        # Stability analysis
        stability_analysis = self._analyze_stability(model_performance)
        analysis["stability_analysis"] = stability_analysis
        
        # Generate recommendations
        recommendations = self._generate_recommendations(analysis)
        analysis["recommendations"] = recommendations
        
        print(f"\n📋 RECOMMENDATIONS:")
        for rec in recommendations:
            print(f"   • {rec}")
        
        return analysis
    
    def _analyze_stability(self, model_performance: Dict[str, List[Dict]]) -> Dict[str, Any]:
        """Analyze performance stability across windows."""
        
        stability = {}
        
        for model_type, performances in model_performance.items():
            if len(performances) < 3:
                continue
            
            # Calculate performance trends
            window_indices = [p["window"] for p in performances]
            sharpe_values = [p["sharpe"] for p in performances]
            
            # Linear trend analysis
            if len(window_indices) > 1:
                trend_slope = np.polyfit(window_indices, sharpe_values, 1)[0]
                trend_r2 = np.corrcoef(window_indices, sharpe_values)[0, 1] ** 2
            else:
                trend_slope = 0
                trend_r2 = 0
            
            # Performance decay detection
            if len(performances) >= 5:
                early_performance = np.mean([p["sharpe"] for p in performances[:len(performances)//2]])
                late_performance = np.mean([p["sharpe"] for p in performances[len(performances)//2:]])
                performance_decay = (early_performance - late_performance) / abs(early_performance) if early_performance != 0 else 0
            else:
                performance_decay = 0
            
            stability[model_type] = {
                "trend_slope": trend_slope,
                "trend_r2": trend_r2,
                "performance_decay": performance_decay,
                "stability_score": 1 - abs(trend_slope) - performance_decay
            }
        
        return stability
    
    def _generate_recommendations(self, analysis: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on validation results."""
        
        recommendations = []
        
        if not analysis["model_comparison"]:
            return ["No successful model validations - check data and configuration"]
        
        # Model selection recommendation
        best_model = analysis["best_model"]
        if best_model:
            recommendations.append(f"Use {best_model} model for production (best validation performance)")
        
        # Performance recommendations
        for model_type, summary in analysis["model_comparison"].items():
            if summary["avg_max_dd"] < -self.config.max_drawdown_threshold:
                recommendations.append(f"{model_type} model shows excessive drawdown - consider additional risk controls")
            
            if summary["success_rate"] < 0.5:
                recommendations.append(f"{model_type} model has low success rate - may need hyperparameter tuning")
            
            if summary["std_sharpe"] > summary["avg_sharpe"]:
                recommendations.append(f"{model_type} model shows high performance variability - consider ensemble methods")
        
        # Stability recommendations
        if "stability_analysis" in analysis:
            for model_type, stability in analysis["stability_analysis"].items():
                if stability["performance_decay"] > self.config.performance_decay_threshold:
                    recommendations.append(f"{model_type} model shows significant performance decay - consider retraining frequency")
        
        # General recommendations
        if len(analysis["model_comparison"]) > 1:
            recommendations.append("Consider ensemble methods to combine multiple model strengths")
        
        recommendations.append("Implement continuous monitoring with walk-forward validation")
        recommendations.append("Set up automated retraining triggers based on performance decay")
        
        return recommendations
    
    def save_validation_results(self, filepath: str):
        """Save validation results to file."""
        import json
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.float64):
                return float(obj)
            elif isinstance(obj, np.int64):
                return int(obj)
            return obj
        
        # Deep convert the results
        json_results = json.loads(json.dumps(self.validation_results, default=convert_numpy))
        
        with open(filepath, 'w') as f:
            json.dump({
                "validation_results": json_results,
                "config": self.config.__dict__
            }, f, indent=2)
        
        print(f"Validation results saved to {filepath}")
    
    def load_validation_results(self, filepath: str):
        """Load validation results from file."""
        import json
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.validation_results = data["validation_results"]
        
        # Reconstruct config
        self.config = WalkForwardConfig(**data["config"])
        
        print(f"Validation results loaded from {filepath}")
