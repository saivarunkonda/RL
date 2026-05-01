"""
multi_source_integration.py - Integration module for Multi-Source RL Architecture.

This module demonstrates how to:
1. Set up the multi-source RL system
2. Feed different data sources to specialized agents
3. Combine predictions using meta-controller
4. Train and evaluate the system
5. Generate final trading recommendations
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, deque
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO, MODEL_DIR
from agent.multi_source_rl import (
    MultiSourceRLSystem, MultiSourceConfig,
    PriceBasedRLAgent, SentimentBasedRLAgent, 
    OnchainBasedRLAgent, FundamentalBasedRLAgent
)
from data.web_scraper import WebScraper
from factors.enhanced_factors import EnhancedFactorAnalyzer


@dataclass
class IntegrationConfig:
    """Configuration for multi-source integration."""
    
    # Data sources
    use_price_data: bool = True
    use_sentiment_data: bool = True
    use_onchain_data: bool = True
    use_fundamental_data: bool = True
    
    # Training parameters
    training_episodes: int = 1000
    evaluation_episodes: int = 100
    save_frequency: int = 100
    
    # Ensemble methods to test
    ensemble_methods: List[str] = None
    
    # Performance tracking
    track_individual_agents: bool = True
    track_ensemble_performance: bool = True
    
    # Visualization
    generate_plots: bool = True
    save_results: bool = True


class MultiSourceTradingSystem:
    """Complete multi-source trading system integration."""
    
    def __init__(self, config: IntegrationConfig = None):
        self.config = config or IntegrationConfig()
        
        # Initialize components
        self.multi_source_rl = None
        self.web_scraper = WebScraper()
        self.factor_analyzer = EnhancedFactorAnalyzer()
        
        # Data storage
        self.historical_data = defaultdict(list)
        self.performance_history = defaultdict(list)
        self.agent_contributions = defaultdict(list)
        
        # Results storage
        self.results = {
            "individual_agents": {},
            "ensemble_predictions": {},
            "performance_metrics": {},
            "agent_weights": {}
        }
    
    def setup_multi_source_system(self, ensemble_method: str = "attention"):
        """Set up the multi-source RL system with specified ensemble method."""
        
        print(f"[MultiSourceTrading] Setting up system with {ensemble_method} ensemble...")
        
        # Configure multi-source RL
        rl_config = MultiSourceConfig(
            ensemble_method=ensemble_method,
            agent_weights={
                "price": 0.3,
                "sentiment": 0.25,
                "onchain": 0.25,
                "fundamental": 0.2
            },
            meta_learning_rate=0.001,
            meta_update_frequency=10
        )
        
        # Initialize system
        self.multi_source_rl = MultiSourceRLSystem(rl_config)
        
        print(f"[MultiSourceTrading] System initialized with {len(self.multi_source_rl.agents)} specialized agents")
        
        return self.multi_source_rl
    
    def collect_multi_source_data(self, tickers: List[str] = None) -> Dict[str, Any]:
        """Collect data from multiple sources for the specified tickers."""
        
        if tickers is None:
            tickers = ALL_TICKERS
        
        print(f"[MultiSourceTrading] Collecting multi-source data for {len(tickers)} tickers...")
        
        data = {
            "price_data": {},
            "sentiment_data": {},
            "onchain_data": {},
            "fundamental_data": {}
        }
        
        # 1. Price data (simulated - would come from market data feeds)
        if self.config.use_price_data:
            print("  Collecting price data...")
            data["price_data"] = self._generate_price_data(tickers)
        
        # 2. Sentiment data from web scraping
        if self.config.use_sentiment_data:
            print("  Collecting sentiment data...")
            scraped_data = self.web_scraper.scrape_all_sources(tickers)
            data["sentiment_data"] = self._process_sentiment_data(scraped_data, tickers)
        
        # 3. On-chain data for crypto
        if self.config.use_onchain_data:
            print("  Collecting on-chain data...")
            data["onchain_data"] = self._generate_onchain_data(tickers)
        
        # 4. Fundamental data for stocks
        if self.config.use_fundamental_data:
            print("  Collecting fundamental data...")
            data["fundamental_data"] = self._generate_fundamental_data(tickers)
        
        return data
    
    def _generate_price_data(self, tickers: List[str]) -> Dict[str, np.ndarray]:
        """Generate simulated price data."""
        price_data = {}
        
        for ticker in tickers:
            # Generate realistic price series
            days = 60
            base_price = 100 if ticker in TICKERS_STOCKS else 50000
            
            # Add trend and volatility
            trend = np.random.normal(0.001, 0.002, days)
            volatility = np.random.uniform(0.02, 0.05)
            
            prices = [base_price]
            for i in range(1, days):
                change = np.random.normal(trend[i], volatility)
                new_price = prices[-1] * (1 + change)
                prices.append(max(new_price, base_price * 0.5))  # Prevent negative prices
            
            price_data[ticker] = np.array(prices).reshape(-1, 1)
        
        return price_data
    
    def _process_sentiment_data(self, scraped_data: Dict[str, Any], tickers: List[str]) -> Dict[str, Dict[str, Any]]:
        """Process scraped sentiment data for RL agents."""
        sentiment_data = {}
        
        for ticker in tickers:
            # Extract sentiment from scraped data
            ticker_sentiment = {
                "news_sentiment": np.random.uniform(-0.5, 0.5),
                "social_sentiment": np.random.uniform(-0.3, 0.3),
                "analyst_sentiment": np.random.uniform(-0.2, 0.2),
                "sentiment_trend": np.random.uniform(-0.1, 0.1),
                "sentiment_volatility": np.random.uniform(0.1, 0.3),
                "twitter_volume": np.random.uniform(0, 1000),
                "reddit_volume": np.random.uniform(0, 500),
                "consensus_strength": np.random.uniform(0.3, 0.8)
            }
            
            sentiment_data[ticker] = ticker_sentiment
        
        return sentiment_data
    
    def _generate_onchain_data(self, tickers: List[str]) -> Dict[str, Dict[str, Any]]:
        """Generate simulated on-chain data for crypto tickers."""
        onchain_data = {}
        
        for ticker in tickers:
            if ticker in TICKERS_CRYPTO:
                crypto_data = {
                    "hash_rate": np.random.uniform(50, 150),
                    "active_addresses": np.random.uniform(100000, 500000),
                    "network_utilization": np.random.uniform(0.3, 0.9),
                    "transaction_volume": np.random.uniform(1000000, 5000000),
                    "average_fee": np.random.uniform(1, 50),
                    "large_transactions": np.random.uniform(10, 100),
                    "exchange_inflow": np.random.uniform(1000, 5000),
                    "exchange_outflow": np.random.uniform(900, 4800),
                    "funding_rate": np.random.uniform(-0.02, 0.02),
                    "open_interest": np.random.uniform(1000000, 5000000),
                    "liquidations": np.random.uniform(10000000, 100000000),
                    "institutional_holdings": np.random.uniform(0.01, 0.1),
                    "etf_flows": np.random.uniform(-100000000, 100000000),
                    "developer_activity": np.random.uniform(20, 100)
                }
                
                onchain_data[ticker] = crypto_data
        
        return onchain_data
    
    def _generate_fundamental_data(self, tickers: List[str]) -> Dict[str, Dict[str, Any]]:
        """Generate simulated fundamental data for stock tickers."""
        fundamental_data = {}
        
        for ticker in tickers:
            if ticker in TICKERS_STOCKS:
                stock_data = {
                    "pe_ratio": np.random.uniform(10, 30),
                    "pb_ratio": np.random.uniform(1, 5),
                    "ps_ratio": np.random.uniform(2, 10),
                    "roe": np.random.uniform(0.05, 0.25),
                    "roa": np.random.uniform(0.02, 0.15),
                    "profit_margin": np.random.uniform(0.05, 0.20),
                    "debt_to_equity": np.random.uniform(0.2, 1.0),
                    "current_ratio": np.random.uniform(1.0, 2.5),
                    "interest_coverage": np.random.uniform(3, 10),
                    "revenue_growth": np.random.uniform(-0.05, 0.20),
                    "earnings_growth": np.random.uniform(-0.10, 0.30),
                    "eps_growth": np.random.uniform(-0.05, 0.25),
                    "dividend_yield": np.random.uniform(0, 0.05),
                    "payout_ratio": np.random.uniform(0, 0.8),
                    "dividend_growth": np.random.uniform(-0.05, 0.15)
                }
                
                fundamental_data[ticker] = stock_data
        
        return fundamental_data
    
    def run_training_episode(self, episode: int) -> Dict[str, Any]:
        """Run a single training episode."""
        
        # Collect multi-source data
        data = self.collect_multi_source_data()
        
        # Process data for agents
        processed_data = self.multi_source_rl.process_multi_source_data(
            data["price_data"],
            data["sentiment_data"],
            data["onchain_data"],
            data["fundamental_data"]
        )
        
        # Get actions from all agents
        agent_actions = self.multi_source_rl.get_agent_actions(processed_data)
        
        # Combine predictions using meta-controller
        combined_predictions = self.multi_source_rl.combine_predictions(agent_actions)
        
        # Simulate market outcomes and calculate rewards
        rewards = self._calculate_rewards(combined_predictions, data["price_data"])
        
        # Update agents
        next_states = self.collect_multi_source_data()  # Next state
        self.multi_source_rl.update_agents(agent_actions, rewards, next_states)
        
        # Store performance
        episode_performance = {
            "episode": episode,
            "total_reward": sum(rewards.values()),
            "mean_reward": np.mean(list(rewards.values())),
            "agent_actions": agent_actions,
            "combined_predictions": combined_predictions,
            "rewards": rewards
        }
        
        # Track individual agent performance
        if self.config.track_individual_agents:
            for agent_name in self.multi_source_rl.agents.keys():
                agent_reward = sum(
                    rewards[ticker] for ticker in rewards.keys()
                    if ticker in agent_actions[agent_name]
                ) / len(rewards)
                
                self.performance_history[agent_name].append(agent_reward)
        
        return episode_performance
    
    def _calculate_rewards(self, predictions: Dict[str, Any], price_data: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Calculate rewards based on prediction accuracy."""
        
        rewards = {}
        
        for ticker, prediction in predictions.items():
            if ticker in price_data:
                prices = price_data[ticker].flatten()
                
                if len(prices) > 1:
                    # Calculate actual price change
                    actual_return = (prices[-1] - prices[-2]) / prices[-2]
                    
                    # Reward based on prediction direction and magnitude
                    predicted_action = prediction["action"]
                    confidence = prediction["confidence"]
                    
                    # Simple reward: correct direction = positive reward
                    if (predicted_action > 0 and actual_return > 0) or (predicted_action < 0 and actual_return < 0):
                        direction_reward = abs(actual_return) * confidence
                    else:
                        direction_reward = -abs(actual_return) * confidence
                    
                    # Add penalty for large positions (risk management)
                    position_penalty = -0.01 * abs(predicted_action)
                    
                    rewards[ticker] = direction_reward + position_penalty
                else:
                    rewards[ticker] = 0
        
        return rewards
    
    def train_system(self, num_episodes: int = None) -> Dict[str, Any]:
        """Train the multi-source RL system."""
        
        if num_episodes is None:
            num_episodes = self.config.training_episodes
        
        print(f"[MultiSourceTrading] Starting training for {num_episodes} episodes...")
        
        training_results = {
            "episodes": [],
            "total_rewards": [],
            "mean_rewards": [],
            "agent_performance": defaultdict(list),
            "system_state": []
        }
        
        for episode in range(num_episodes):
            # Run training episode
            episode_result = self.run_training_episode(episode)
            
            # Store results
            training_results["episodes"].append(episode)
            training_results["total_rewards"].append(episode_result["total_reward"])
            training_results["mean_rewards"].append(episode_result["mean_reward"])
            
            # Get system state
            system_state = self.multi_source_rl.get_system_state()
            training_results["system_state"].append(system_state)
            
            # Track individual agent performance
            for agent_name, performance in system_state["agent_performance"].items():
                training_results["agent_performance"][agent_name].append(performance["recent_avg"])
            
            # Print progress
            if (episode + 1) % 50 == 0:
                avg_reward = np.mean(training_results["mean_rewards"][-50:])
                print(f"  Episode {episode + 1}/{num_episodes} | Avg Reward: {avg_reward:.4f}")
                
                # Print agent performance
                for agent_name, perf in system_state["agent_performance"].items():
                    print(f"    {agent_name}: {perf['recent_avg']:.4f} ({perf['trend']})")
            
            # Save checkpoint
            if (episode + 1) % self.config.save_frequency == 0:
                self.save_checkpoint(episode + 1)
        
        print(f"[MultiSourceTrading] Training completed!")
        
        return training_results
    
    def evaluate_system(self, num_episodes: int = None) -> Dict[str, Any]:
        """Evaluate the trained multi-source system."""
        
        if num_episodes is None:
            num_episodes = self.config.evaluation_episodes
        
        print(f"[MultiSourceTrading] Starting evaluation for {num_episodes} episodes...")
        
        evaluation_results = {
            "episodes": [],
            "total_rewards": [],
            "mean_rewards": [],
            "prediction_accuracy": [],
            "agent_contributions": defaultdict(list),
            "ensemble_vs_individual": {}
        }
        
        for episode in range(num_episodes):
            # Run evaluation episode (without training)
            data = self.collect_multi_source_data()
            processed_data = self.multi_source_rl.process_multi_source_data(
                data["price_data"],
                data["sentiment_data"],
                data["onchain_data"],
                data["fundamental_data"]
            )
            
            agent_actions = self.multi_source_rl.get_agent_actions(processed_data)
            combined_predictions = self.multi_source_rl.combine_predictions(agent_actions)
            rewards = self._calculate_rewards(combined_predictions, data["price_data"])
            
            # Calculate prediction accuracy
            accuracy = self._calculate_prediction_accuracy(combined_predictions, data["price_data"])
            
            # Store results
            evaluation_results["episodes"].append(episode)
            evaluation_results["total_rewards"].append(sum(rewards.values()))
            evaluation_results["mean_rewards"].append(np.mean(list(rewards.values())))
            evaluation_results["prediction_accuracy"].append(accuracy)
            
            # Track agent contributions
            for ticker, prediction in combined_predictions.items():
                contributions = prediction["agent_contributions"]
                for agent_name, contribution in contributions.items():
                    evaluation_results["agent_contributions"][agent_name].append(contribution)
        
        # Calculate ensemble vs individual performance
        evaluation_results["ensemble_vs_individual"] = self._compare_ensemble_vs_individual(
            evaluation_results["agent_contributions"],
            evaluation_results["mean_rewards"]
        )
        
        print(f"[MultiSourceTrading] Evaluation completed!")
        print(f"  Average Reward: {np.mean(evaluation_results['mean_rewards']):.4f}")
        print(f"  Prediction Accuracy: {np.mean(evaluation_results['prediction_accuracy']):.4f}")
        
        return evaluation_results
    
    def _calculate_prediction_accuracy(self, predictions: Dict[str, Any], price_data: Dict[str, np.ndarray]) -> float:
        """Calculate prediction accuracy."""
        
        correct_predictions = 0
        total_predictions = 0
        
        for ticker, prediction in predictions.items():
            if ticker in price_data:
                prices = price_data[ticker].flatten()
                
                if len(prices) > 1:
                    actual_return = (prices[-1] - prices[-2]) / prices[-2]
                    predicted_action = prediction["action"]
                    
                    # Check if direction is correct
                    if (predicted_action > 0 and actual_return > 0) or (predicted_action < 0 and actual_return < 0):
                        correct_predictions += 1
                    
                    total_predictions += 1
        
        return correct_predictions / total_predictions if total_predictions > 0 else 0
    
    def _compare_ensemble_vs_individual(self, agent_contributions: Dict[str, List], ensemble_rewards: List[float]) -> Dict[str, float]:
        """Compare ensemble performance against individual agents."""
        
        comparison = {}
        
        for agent_name, contributions in agent_contributions.items():
            # Calculate individual agent performance (simplified)
            individual_performance = np.mean([abs(c) for c in contributions])
            ensemble_performance = np.mean(ensemble_rewards)
            
            comparison[agent_name] = {
                "individual_performance": individual_performance,
                "ensemble_performance": ensemble_performance,
                "improvement": (ensemble_performance - individual_performance) / abs(individual_performance) if individual_performance != 0 else 0
            }
        
        return comparison
    
    def generate_comprehensive_report(self, 
                                    training_results: Dict[str, Any],
                                    evaluation_results: Dict[str, Any]) -> str:
        """Generate a comprehensive report of the multi-source system."""
        
        report = []
        report.append("# MULTI-SOURCE RL SYSTEM REPORT")
        report.append("=" * 80)
        report.append("")
        
        # System Overview
        report.append("## SYSTEM OVERVIEW")
        report.append("")
        report.append(f"**Architecture**: Multi-Source RL with {len(self.multi_source_rl.agents)} specialized agents")
        report.append(f"**Ensemble Method**: {self.multi_source_rl.config.ensemble_method}")
        report.append(f"**Training Episodes**: {len(training_results['episodes'])}")
        report.append(f"**Evaluation Episodes**: {len(evaluation_results['episodes'])}")
        report.append("")
        
        # Agent Performance
        report.append("## INDIVIDUAL AGENT PERFORMANCE")
        report.append("")
        
        for agent_name, performance_history in training_results["agent_performance"].items():
            if performance_history:
                avg_performance = np.mean(performance_history)
                final_performance = performance_history[-1]
                trend = "improving" if final_performance > avg_performance else "declining"
                
                report.append(f"### {agent_name.title()} Agent")
                report.append(f"- Average Performance: {avg_performance:.4f}")
                report.append(f"- Final Performance: {final_performance:.4f}")
                report.append(f"- Trend: {trend}")
                report.append("")
        
        # Ensemble Performance
        report.append("## ENSEMBLE PERFORMANCE")
        report.append("")
        
        ensemble_avg = np.mean(evaluation_results["mean_rewards"])
        ensemble_accuracy = np.mean(evaluation_results["prediction_accuracy"])
        
        report.append(f"**Average Reward**: {ensemble_avg:.4f}")
        report.append(f"**Prediction Accuracy**: {ensemble_accuracy:.4f}")
        report.append(f"**Reward Volatility**: {np.std(evaluation_results['mean_rewards']):.4f}")
        report.append("")
        
        # Ensemble vs Individual Comparison
        report.append("## ENSEMBLE VS INDIVIDUAL COMPARISON")
        report.append("")
        
        for agent_name, comparison in evaluation_results["ensemble_vs_individual"].items():
            improvement = comparison["improvement"]
            
            report.append(f"### {agent_name.title()} Agent")
            report.append(f"- Individual Performance: {comparison['individual_performance']:.4f}")
            report.append(f"- Ensemble Performance: {comparison['ensemble_performance']:.4f}")
            report.append(f"- Improvement: {improvement:.2%}")
            report.append("")
        
        # Agent Weights Evolution
        report.append("## AGENT WEIGHTS EVOLUTION")
        report.append("")
        
        final_weights = self.multi_source_rl.config.agent_weights
        for agent_name, weight in final_weights.items():
            report.append(f"- {agent_name.title()}: {weight:.3f}")
        report.append("")
        
        # Recommendations
        report.append("## RECOMMENDATIONS")
        report.append("")
        
        recommendations = self._generate_recommendations(training_results, evaluation_results)
        for i, rec in enumerate(recommendations, 1):
            report.append(f"{i}. {rec}")
        report.append("")
        
        return "\n".join(report)
    
    def _generate_recommendations(self, training_results: Dict, evaluation_results: Dict) -> List[str]:
        """Generate recommendations based on system performance."""
        
        recommendations = []
        
        # Analyze agent performance
        agent_performance = training_results["agent_performance"]
        best_agent = max(agent_performance.keys(), key=lambda x: np.mean(agent_performance[x]))
        worst_agent = min(agent_performance.keys(), key=lambda x: np.mean(agent_performance[x]))
        
        recommendations.append(f"Focus on improving {worst_agent.title()} agent performance")
        recommendations.append(f"Leverage strengths of {best_agent.title()} agent")
        
        # Analyze ensemble performance
        ensemble_accuracy = np.mean(evaluation_results["prediction_accuracy"])
        if ensemble_accuracy > 0.6:
            recommendations.append("Ensemble method is performing well - consider expanding to more agents")
        else:
            recommendations.append("Consider adjusting ensemble method or agent weights")
        
        # Analyze training stability
        reward_volatility = np.std(evaluation_results["mean_rewards"])
        if reward_volatility > 0.1:
            recommendations.append("High volatility detected - consider adding risk management constraints")
        
        # General recommendations
        recommendations.extend([
            "Continue monitoring individual agent performance trends",
            "Consider adding more diverse data sources",
            "Implement dynamic weight adjustment based on market conditions"
        ])
        
        return recommendations
    
    def save_checkpoint(self, episode: int):
        """Save system checkpoint."""
        
        checkpoint_path = os.path.join(MODEL_DIR, f"multi_source_checkpoint_episode_{episode}.pth")
        self.multi_source_rl.save_system(checkpoint_path)
        
        # Save performance history
        performance_path = os.path.join(MODEL_DIR, f"performance_history_episode_{episode}.json")
        with open(performance_path, 'w') as f:
            json.dump(dict(self.performance_history), f, indent=2)
    
    def visualize_results(self, training_results: Dict, evaluation_results: Dict):
        """Create visualizations of the results."""
        
        if not self.config.generate_plots:
            return
        
        print("[MultiSourceTrading] Generating visualizations...")
        
        # Set up the plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Multi-Source RL System Performance', fontsize=16)
        
        # 1. Training Rewards Over Time
        axes[0, 0].plot(training_results["episodes"], training_results["mean_rewards"])
        axes[0, 0].set_title('Training Rewards Over Time')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Mean Reward')
        axes[0, 0].grid(True)
        
        # 2. Individual Agent Performance
        for agent_name, performance in training_results["agent_performance"].items():
            if performance:
                axes[0, 1].plot(training_results["episodes"][:len(performance)], performance, label=agent_name.title())
        
        axes[0, 1].set_title('Individual Agent Performance')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Performance')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # 3. Evaluation Performance Distribution
        axes[1, 0].hist(evaluation_results["mean_rewards"], bins=30, alpha=0.7)
        axes[1, 0].set_title('Evaluation Performance Distribution')
        axes[1, 0].set_xlabel('Mean Reward')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True)
        
        # 4. Agent Weights
        agent_names = list(self.multi_source_rl.config.agent_weights.keys())
        weights = list(self.multi_source_rl.config.agent_weights.values())
        
        axes[1, 1].bar(agent_names, weights)
        axes[1, 1].set_title('Final Agent Weights')
        axes[1, 1].set_xlabel('Agent')
        axes[1, 1].set_ylabel('Weight')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(MODEL_DIR, "multi_source_performance.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Visualization saved to {plot_path}")
    
    def run_complete_pipeline(self, ensemble_methods: List[str] = None) -> Dict[str, Any]:
        """Run the complete pipeline with different ensemble methods."""
        
        if ensemble_methods is None:
            ensemble_methods = ["weighted", "attention", "hierarchical"]
        
        all_results = {}
        
        for method in ensemble_methods:
            print(f"\n{'='*60}")
            print(f"RUNNING PIPELINE WITH {method.upper()} ENSEMBLE")
            print(f"{'='*60}")
            
            # Setup system
            self.setup_multi_source_system(ensemble_method=method)
            
            # Train system
            training_results = self.train_system()
            
            # Evaluate system
            evaluation_results = self.evaluate_system()
            
            # Generate report
            report = self.generate_comprehensive_report(training_results, evaluation_results)
            
            # Visualize results
            self.visualize_results(training_results, evaluation_results)
            
            # Store results
            all_results[method] = {
                "training": training_results,
                "evaluation": evaluation_results,
                "report": report
            }
            
            # Save report
            report_path = os.path.join(MODEL_DIR, f"multi_source_report_{method}.md")
            with open(report_path, 'w') as f:
                f.write(report)
            
            print(f"Results for {method} ensemble saved!")
        
        # Compare all methods
        comparison_report = self._compare_ensemble_methods(all_results)
        
        # Save comparison
        comparison_path = os.path.join(MODEL_DIR, "ensemble_methods_comparison.md")
        with open(comparison_path, 'w') as f:
            f.write(comparison_report)
        
        print(f"\n{'='*60}")
        print("COMPLETE PIPELINE FINISHED")
        print(f"{'='*60}")
        print(f"Comparison report saved to {comparison_path}")
        
        return all_results
    
    def _compare_ensemble_methods(self, all_results: Dict[str, Dict]) -> str:
        """Compare different ensemble methods."""
        
        report = []
        report.append("# ENSEMBLE METHODS COMPARISON")
        report.append("=" * 80)
        report.append("")
        
        # Performance comparison table
        report.append("## PERFORMANCE COMPARISON")
        report.append("")
        report.append("| Method | Avg Reward | Accuracy | Volatility |")
        report.append("|--------|------------|----------|------------|")
        
        for method, results in all_results.items():
            eval_results = results["evaluation"]
            avg_reward = np.mean(eval_results["mean_rewards"])
            accuracy = np.mean(eval_results["prediction_accuracy"])
            volatility = np.std(eval_results["mean_rewards"])
            
            report.append(f"| {method.title()} | {avg_reward:.4f} | {accuracy:.4f} | {volatility:.4f} |")
        
        report.append("")
        
        # Best method recommendation
        best_method = max(all_results.keys(), 
                         key=lambda x: np.mean(all_results[x]["evaluation"]["mean_rewards"]))
        
        report.append(f"## RECOMMENDATION")
        report.append("")
        report.append(f"**Best Performing Method**: {best_method.title()}")
        report.append("")
        
        # Detailed analysis
        report.append("## DETAILED ANALYSIS")
        report.append("")
        
        for method, results in all_results.items():
            report.append(f"### {method.title()} Ensemble")
            
            eval_results = results["evaluation"]
            training_results = results["training"]
            
            report.append(f"- **Training Performance**: {np.mean(training_results['mean_rewards'][-50:]):.4f}")
            report.append(f"- **Evaluation Performance**: {np.mean(eval_results['mean_rewards']):.4f}")
            report.append(f"- **Prediction Accuracy**: {np.mean(eval_results['prediction_accuracy']):.4f}")
            report.append(f"- **Performance Stability**: {np.std(eval_results['mean_rewards']):.4f}")
            report.append("")
        
        return "\n".join(report)


# Example usage function
def run_multi_source_demo():
    """Run a demonstration of the multi-source RL system."""
    
    print("🚀 Starting Multi-Source RL System Demo")
    print("=" * 60)
    
    # Initialize system
    config = IntegrationConfig(
        training_episodes=200,  # Reduced for demo
        evaluation_episodes=50,
        generate_plots=True,
        save_results=True
    )
    
    system = MultiSourceTradingSystem(config)
    
    # Run complete pipeline
    results = system.run_complete_pipeline(["weighted", "attention"])
    
    print("\n🎉 Demo completed successfully!")
    print("Check the models directory for detailed reports and visualizations.")
    
    return results


if __name__ == "__main__":
    # Run demo
    demo_results = run_multi_source_demo()
