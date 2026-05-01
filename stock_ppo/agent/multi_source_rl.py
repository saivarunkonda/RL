"""
multi_source_rl.py - Multi-Source Reinforcement Learning Architecture.

This module implements specialized RL agents for different data sources:
1. Price-based RL Agent (technical analysis focus)
2. Sentiment-based RL Agent (social/news sentiment focus)
3. On-chain RL Agent (blockchain/crypto metrics focus)
4. Fundamental RL Agent (fundamentals focus)
5. Meta-Controller (combines all specialized agents)

Each agent specializes in its domain and the meta-controller makes final decisions.
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import (
    ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO,
    OBS_DIM, ACT_DIM, LR, GAMMA, CLIP_EPS, ENTROPY_COEF,
    VALUE_COEF, MAX_GRAD_NORM, N_EPOCHS, BATCH_SIZE
)
from agent.ppo_agent import PPOAgent
from agent.actor_critic import DualBranchActorCritic


@dataclass
class MultiSourceConfig:
    """Configuration for multi-source RL system."""
    
    # Agent configurations
    price_agent_config: Dict[str, Any] = None
    sentiment_agent_config: Dict[str, Any] = None
    onchain_agent_config: Dict[str, Any] = None
    fundamental_agent_config: Dict[str, Any] = None
    
    # Meta-controller configuration
    meta_learning_rate: float = 0.001
    meta_update_frequency: int = 10
    ensemble_method: str = "weighted"  # weighted, voting, attention, hierarchical
    
    # Agent weights
    agent_weights: Dict[str, float] = None
    
    # Training parameters
    separate_training: bool = True
    joint_training_epochs: int = 100
    meta_training_epochs: int = 50


class PriceBasedRLAgent(PPOAgent):
    """Specialized RL agent for price and technical analysis data."""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        self.agent_type = "price"
        self.config = config or {}
        
        # Specialized observation space for price data
        self.price_obs_dim = self.config.get("price_obs_dim", 50)  # More detailed price history
        
        # Enhanced network for price patterns
        self.network = PricePatternNetwork(
            price_features=self.price_obs_dim,
            hidden_size=self.config.get("hidden_size", 256)
        )
        
        # Price-specific hyperparameters
        self.price_lr = self.config.get("learning_rate", LR * 1.2)  # Higher LR for price patterns
        self.price_clip_eps = self.config.get("clip_eps", CLIP_EPS * 1.1)
        
        # Initialize optimizers
        self._initialize_optimizers()
    
    def _initialize_optimizers(self):
        """Initialize optimizers with price-specific parameters."""
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.price_lr,
            eps=1e-5
        )
    
    def get_price_features(self, price_data: np.ndarray) -> np.ndarray:
        """Extract specialized price features."""
        # Technical indicators
        returns = np.diff(price_data, axis=0)
        volatility = pd.Series(price_data.flatten()).rolling(20).std().fillna(0)
        
        # Price patterns
        sma_5 = pd.Series(price_data.flatten()).rolling(5).mean().fillna(price_data[0])
        sma_20 = pd.Series(price_data.flatten()).rolling(20).mean().fillna(price_data[0])
        
        # Momentum indicators
        momentum_5 = (price_data[-1] - price_data[-6]) / price_data[-6] if len(price_data) > 5 else 0
        momentum_20 = (price_data[-1] - price_data[-21]) / price_data[-21] if len(price_data) > 20 else 0
        
        # Combine features
        features = np.array([
            price_data[-1, 0],  # Current price
            returns[-1, 0] if len(returns) > 0 else 0,  # Latest return
            volatility.iloc[-1],  # Current volatility
            sma_5.iloc[-1],  # 5-day SMA
            sma_20.iloc[-1],  # 20-day SMA
            momentum_5,  # 5-day momentum
            momentum_20,  # 20-day momentum
        ])
        
        return features


class SentimentBasedRLAgent(PPOAgent):
    """Specialized RL agent for sentiment and social data."""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        self.agent_type = "sentiment"
        self.config = config or {}
        
        # Sentiment-specific observation space
        self.sentiment_obs_dim = self.config.get("sentiment_obs_dim", 30)
        
        # Network for sentiment processing
        self.network = SentimentNetwork(
            sentiment_features=self.sentiment_obs_dim,
            hidden_size=self.config.get("hidden_size", 128)
        )
        
        # Sentiment-specific hyperparameters
        self.sentiment_lr = self.config.get("learning_rate", LR * 0.8)  # Lower LR for noisy sentiment
        self.sentiment_clip_eps = self.config.get("clip_eps", CLIP_EPS * 0.9)
        
        # Initialize optimizers
        self._initialize_optimizers()
    
    def _initialize_optimizers(self):
        """Initialize optimizers with sentiment-specific parameters."""
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.sentiment_lr,
            eps=1e-5
        )
    
    def get_sentiment_features(self, sentiment_data: Dict[str, Any]) -> np.ndarray:
        """Extract specialized sentiment features."""
        features = []
        
        # News sentiment
        news_sentiment = sentiment_data.get("news_sentiment", 0)
        features.extend([news_sentiment, abs(news_sentiment)])
        
        # Social sentiment
        social_sentiment = sentiment_data.get("social_sentiment", 0)
        features.extend([social_sentiment, abs(social_sentiment)])
        
        # Analyst sentiment
        analyst_sentiment = sentiment_data.get("analyst_sentiment", 0)
        features.extend([analyst_sentiment, abs(analyst_sentiment)])
        
        # Sentiment trends
        sentiment_trend = sentiment_data.get("sentiment_trend", 0)
        features.extend([sentiment_trend, abs(sentiment_trend)])
        
        # Sentiment volatility
        sentiment_vol = sentiment_data.get("sentiment_volatility", 0.1)
        features.extend([sentiment_vol])
        
        # Social media metrics
        twitter_volume = sentiment_data.get("twitter_volume", 0)
        reddit_volume = sentiment_data.get("reddit_volume", 0)
        features.extend([twitter_volume, reddit_volume])
        
        # Consensus strength
        consensus_strength = sentiment_data.get("consensus_strength", 0.5)
        features.extend([consensus_strength])
        
        return np.array(features)


class OnchainBasedRLAgent(PPOAgent):
    """Specialized RL agent for on-chain and blockchain data."""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        self.agent_type = "onchain"
        self.config = config or {}
        
        # On-chain specific observation space
        self.onchain_obs_dim = self.config.get("onchain_obs_dim", 40)
        
        # Network for on-chain processing
        self.network = OnchainNetwork(
            onchain_features=self.onchain_obs_dim,
            hidden_size=self.config.get("hidden_size", 200)
        )
        
        # On-chain specific hyperparameters
        self.onchain_lr = self.config.get("learning_rate", LR * 0.9)
        self.onchain_clip_eps = self.config.get("clip_eps", CLIP_EPS)
        
        # Initialize optimizers
        self._initialize_optimizers()
    
    def _initialize_optimizers(self):
        """Initialize optimizers with on-chain-specific parameters."""
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.onchain_lr,
            eps=1e-5
        )
    
    def get_onchain_features(self, onchain_data: Dict[str, Any]) -> np.ndarray:
        """Extract specialized on-chain features."""
        features = []
        
        # Network health
        hash_rate = onchain_data.get("hash_rate", 0)
        active_addresses = onchain_data.get("active_addresses", 0)
        network_utilization = onchain_data.get("network_utilization", 0.5)
        features.extend([hash_rate, active_addresses, network_utilization])
        
        # Transaction metrics
        transaction_volume = onchain_data.get("transaction_volume", 0)
        average_fee = onchain_data.get("average_fee", 0)
        large_transactions = onchain_data.get("large_transactions", 0)
        features.extend([transaction_volume, average_fee, large_transactions])
        
        # Exchange flows
        exchange_inflow = onchain_data.get("exchange_inflow", 0)
        exchange_outflow = onchain_data.get("exchange_outflow", 0)
        net_flow = exchange_inflow - exchange_outflow
        features.extend([exchange_inflow, exchange_outflow, net_flow])
        
        # Market structure
        funding_rate = onchain_data.get("funding_rate", 0)
        open_interest = onchain_data.get("open_interest", 0)
        liquidations = onchain_data.get("liquidations", 0)
        features.extend([funding_rate, open_interest, liquidations])
        
        # Adoption metrics
        institutional_holdings = onchain_data.get("institutional_holdings", 0)
        etf_flows = onchain_data.get("etf_flows", 0)
        developer_activity = onchain_data.get("developer_activity", 0)
        features.extend([institutional_holdings, etf_flows, developer_activity])
        
        return np.array(features)


class FundamentalBasedRLAgent(PPOAgent):
    """Specialized RL agent for fundamental data."""
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        self.agent_type = "fundamental"
        self.config = config or {}
        
        # Fundamental specific observation space
        self.fundamental_obs_dim = self.config.get("fundamental_obs_dim", 35)
        
        # Network for fundamental processing
        self.network = FundamentalNetwork(
            fundamental_features=self.fundamental_obs_dim,
            hidden_size=self.config.get("hidden_size", 150)
        )
        
        # Fundamental specific hyperparameters
        self.fundamental_lr = self.config.get("learning_rate", LR * 0.7)  # Lower LR for slow-moving fundamentals
        self.fundamental_clip_eps = self.config.get("clip_eps", CLIP_EPS * 0.8)
        
        # Initialize optimizers
        self._initialize_optimizers()
    
    def _initialize_optimizers(self):
        """Initialize optimizers with fundamental-specific parameters."""
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.fundamental_lr,
            eps=1e-5
        )
    
    def get_fundamental_features(self, fundamental_data: Dict[str, Any]) -> np.ndarray:
        """Extract specialized fundamental features."""
        features = []
        
        # Valuation metrics
        pe_ratio = fundamental_data.get("pe_ratio", 20)
        pb_ratio = fundamental_data.get("pb_ratio", 2.5)
        ps_ratio = fundamental_data.get("ps_ratio", 5)
        features.extend([pe_ratio, pb_ratio, ps_ratio])
        
        # Profitability metrics
        roe = fundamental_data.get("roe", 0.15)
        roa = fundamental_data.get("roa", 0.05)
        profit_margin = fundamental_data.get("profit_margin", 0.12)
        features.extend([roe, roa, profit_margin])
        
        # Financial health
        debt_to_equity = fundamental_data.get("debt_to_equity", 0.5)
        current_ratio = fundamental_data.get("current_ratio", 1.5)
        interest_coverage = fundamental_data.get("interest_coverage", 5)
        features.extend([debt_to_equity, current_ratio, interest_coverage])
        
        # Growth metrics
        revenue_growth = fundamental_data.get("revenue_growth", 0.08)
        earnings_growth = fundamental_data.get("earnings_growth", 0.10)
        eps_growth = fundamental_data.get("eps_growth", 0.12)
        features.extend([revenue_growth, earnings_growth, eps_growth])
        
        # Dividend metrics
        dividend_yield = fundamental_data.get("dividend_yield", 0.02)
        payout_ratio = fundamental_data.get("payout_ratio", 0.4)
        dividend_growth = fundamental_data.get("dividend_growth", 0.05)
        features.extend([dividend_yield, payout_ratio, dividend_growth])
        
        return np.array(features)


class MetaController(nn.Module):
    """Meta-controller that combines specialized agent outputs."""
    
    def __init__(self, num_agents: int, hidden_size: int = 256, ensemble_method: str = "weighted"):
        super().__init__()
        self.num_agents = num_agents
        self.ensemble_method = ensemble_method
        
        if ensemble_method == "attention":
            # Attention-based ensemble
            self.attention = nn.MultiheadAttention(hidden_size, num_heads=8)
            self.agent_projectors = nn.ModuleList([
                nn.Linear(hidden_size, hidden_size) for _ in range(num_agents)
            ])
            self.output_layer = nn.Linear(hidden_size, ACT_DIM)
            
        elif ensemble_method == "hierarchical":
            # Hierarchical ensemble
            self.layer1 = nn.Linear(num_agents * hidden_size, hidden_size * 2)
            self.layer2 = nn.Linear(hidden_size * 2, hidden_size)
            self.output_layer = nn.Linear(hidden_size, ACT_DIM)
            
        else:  # weighted or voting
            # Weighted ensemble
            self.agent_weights = nn.Parameter(torch.ones(num_agents))
            self.weight_normalizer = nn.Softmax(dim=0)
            self.output_layer = nn.Linear(hidden_size, ACT_DIM)
    
    def forward(self, agent_outputs: List[torch.Tensor]) -> torch.Tensor:
        """Combine agent outputs using specified ensemble method."""
        
        if self.ensemble_method == "attention":
            # Attention mechanism
            projected_outputs = [proj(output) for proj, output in zip(self.agent_projectors, agent_outputs)]
            stacked_outputs = torch.stack(projected_outputs, dim=1)
            
            attended_output, _ = self.attention(stacked_outputs, stacked_outputs, stacked_outputs)
            combined_output = attended_output.mean(dim=1)
            
        elif self.ensemble_method == "hierarchical":
            # Hierarchical combination
            concatenated = torch.cat(agent_outputs, dim=-1)
            hidden1 = F.relu(self.layer1(concatenated))
            hidden2 = F.relu(self.layer2(hidden1))
            combined_output = hidden2
            
        else:  # weighted or voting
            # Weighted combination
            normalized_weights = self.weight_normalizer(self.agent_weights)
            combined_output = sum(w * output for w, output in zip(normalized_weights, agent_outputs))
        
        # Final output
        return self.output_layer(combined_output)


class MultiSourceRLSystem:
    """Multi-source RL system that combines specialized agents."""
    
    def __init__(self, config: MultiSourceConfig = None):
        self.config = config or MultiSourceConfig()
        
        # Initialize specialized agents
        self.agents = {}
        self._initialize_agents()
        
        # Initialize meta-controller
        self.meta_controller = MetaController(
            num_agents=len(self.agents),
            ensemble_method=self.config.ensemble_method
        )
        
        # Training state
        self.training_step = 0
        self.agent_performance = {name: deque(maxlen=100) for name in self.agents.keys()}
        
        # Agent weights (if using weighted ensemble)
        if self.config.agent_weights is None:
            self.config.agent_weights = {name: 0.25 for name in self.agents.keys()}
    
    def _initialize_agents(self):
        """Initialize specialized agents for each data source."""
        
        # Price-based agent
        self.agents["price"] = PriceBasedRLAgent(
            self.config.price_agent_config or {}
        )
        
        # Sentiment-based agent
        self.agents["sentiment"] = SentimentBasedRLAgent(
            self.config.sentiment_agent_config or {}
        )
        
        # On-chain agent (for crypto)
        self.agents["onchain"] = OnchainBasedRLAgent(
            self.config.onchain_agent_config or {}
        )
        
        # Fundamental agent
        self.agents["fundamental"] = FundamentalBasedRLAgent(
            self.config.fundamental_agent_config or {}
        )
    
    def process_multi_source_data(self, 
                                price_data: Dict[str, np.ndarray],
                                sentiment_data: Dict[str, Any],
                                onchain_data: Dict[str, Any],
                                fundamental_data: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Process multi-source data for each agent."""
        
        processed_data = {}
        
        for ticker in price_data.keys():
            ticker_data = {}
            
            # Price features
            if ticker in price_data:
                ticker_data["price_features"] = self.agents["price"].get_price_features(
                    price_data[ticker]
                )
            
            # Sentiment features
            if ticker in sentiment_data:
                ticker_data["sentiment_features"] = self.agents["sentiment"].get_sentiment_features(
                    sentiment_data[ticker]
                )
            
            # On-chain features (for crypto)
            if ticker in TICKERS_CRYPTO and ticker in onchain_data:
                ticker_data["onchain_features"] = self.agents["onchain"].get_onchain_features(
                    onchain_data[ticker]
                )
            
            # Fundamental features (for stocks)
            if ticker in TICKERS_STOCKS and ticker in fundamental_data:
                ticker_data["fundamental_features"] = self.agents["fundamental"].get_fundamental_features(
                    fundamental_data[ticker]
                )
            
            processed_data[ticker] = ticker_data
        
        return processed_data
    
    def get_agent_actions(self, processed_data: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Dict[str, Any]]:
        """Get actions from each specialized agent."""
        
        agent_actions = {}
        
        for agent_name, agent in self.agents.items():
            agent_actions[agent_name] = {}
            
            for ticker, ticker_data in processed_data.items():
                # Get appropriate features for this agent
                feature_key = f"{agent_name}_features"
                
                if feature_key in ticker_data:
                    features = ticker_data[feature_key]
                    
                    # Get action from agent
                    action, log_prob, value = agent.get_action(features)
                    
                    agent_actions[agent_name][ticker] = {
                        "action": action,
                        "log_prob": log_prob,
                        "value": value,
                        "confidence": abs(action)  # Simple confidence metric
                    }
        
        return agent_actions
    
    def combine_predictions(self, agent_actions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Combine predictions from all agents using meta-controller."""
        
        combined_predictions = {}
        
        for ticker in list(agent_actions.values())[0].keys():
            # Collect agent outputs for this ticker
            agent_outputs = []
            agent_confidences = []
            
            for agent_name in self.agents.keys():
                if ticker in agent_actions[agent_name]:
                    agent_data = agent_actions[agent_name][ticker]
                    agent_outputs.append(torch.tensor([agent_data["action"]]))
                    agent_confidences.append(agent_data["confidence"])
            
            if len(agent_outputs) > 0:
                # Combine using meta-controller
                combined_output = self.meta_controller(agent_outputs)
                combined_action = combined_output.detach().numpy()[0]
                
                # Calculate combined confidence
                combined_confidence = np.mean(agent_confidences)
                
                # Weight by agent performance
                if self.config.ensemble_method == "weighted":
                    performance_weights = [
                        self.agent_performance[agent_name][-1] if len(self.agent_performance[agent_name]) > 0 else 0.5
                        for agent_name in self.agents.keys()
                    ]
                    
                    weighted_action = sum(
                        w * a.item() for w, a in zip(performance_weights, agent_outputs)
                    ) / sum(performance_weights)
                    
                    combined_action = weighted_action
                
                combined_predictions[ticker] = {
                    "action": combined_action,
                    "confidence": combined_confidence,
                    "agent_contributions": {
                        agent_name: agent_actions[agent_name][ticker]["action"]
                        for agent_name in agent_actions.keys()
                        if ticker in agent_actions[agent_name]
                    }
                }
        
        return combined_predictions
    
    def update_agents(self, 
                     agent_actions: Dict[str, Dict[str, Any]],
                     rewards: Dict[str, float],
                     next_states: Dict[str, Dict[str, np.ndarray]]):
        """Update individual agents based on their performance."""
        
        agent_rewards = {}
        
        # Calculate rewards for each agent
        for agent_name in self.agents.keys():
            agent_reward = 0
            count = 0
            
            for ticker in rewards.keys():
                if ticker in agent_actions[agent_name]:
                    # Weight reward by agent's contribution
                    agent_contribution = abs(agent_actions[agent_name][ticker]["action"])
                    total_contribution = sum(
                        abs(agent_actions[other_agent][ticker]["action"])
                        for other_agent in self.agents.keys()
                        if ticker in agent_actions[other_agent]
                    )
                    
                    if total_contribution > 0:
                        weight = agent_contribution / total_contribution
                        agent_reward += rewards[ticker] * weight
                        count += 1
            
            agent_rewards[agent_name] = agent_reward / count if count > 0 else 0
        
        # Update each agent
        for agent_name, agent in self.agents.items():
            # Store performance
            self.agent_performance[agent_name].append(agent_rewards[agent_name])
            
            # Update agent (simplified - would need full PPO update in practice)
            if hasattr(agent, 'update'):
                agent.update()
        
        # Update meta-controller
        if self.training_step % self.config.meta_update_frequency == 0:
            self._update_meta_controller(agent_rewards)
        
        self.training_step += 1
    
    def _update_meta_controller(self, agent_rewards: Dict[str, float]):
        """Update meta-controller based on agent performance."""
        
        if self.config.ensemble_method == "weighted":
            # Update agent weights based on recent performance
            for i, agent_name in enumerate(self.agents.keys()):
                if len(self.agent_performance[agent_name]) > 0:
                    recent_performance = np.mean(list(self.agent_performance[agent_name])[-10:])
                    # Adjust weight based on performance
                    current_weight = self.config.agent_weights[agent_name]
                    new_weight = current_weight * (1 + 0.1 * recent_performance)
                    self.config.agent_weights[agent_name] = np.clip(new_weight, 0.1, 0.5)
            
            # Normalize weights
            total_weight = sum(self.config.agent_weights.values())
            for agent_name in self.config.agent_weights:
                self.config.agent_weights[agent_name] /= total_weight
    
    def get_system_state(self) -> Dict[str, Any]:
        """Get current system state for monitoring."""
        
        return {
            "training_step": self.training_step,
            "agent_performance": {
                name: {
                    "recent_avg": np.mean(list(performance)[-10:]) if len(performance) > 0 else 0,
                    "overall_avg": np.mean(list(performance)) if len(performance) > 0 else 0,
                    "trend": "improving" if len(performance) > 5 and np.mean(list(performance)[-3:]) > np.mean(list(performance)[-6:-3]) else "stable"
                }
                for name, performance in self.agent_performance.items()
            },
            "agent_weights": self.config.agent_weights.copy(),
            "ensemble_method": self.config.ensemble_method
        }
    
    def save_system(self, filepath: str):
        """Save the multi-source system state."""
        
        system_state = {
            "config": self.config.__dict__,
            "agent_weights": self.config.agent_weights,
            "training_step": self.training_step,
            "agent_performance": {
                name: list(performance) for name, performance in self.agent_performance.items()
            },
            "meta_controller_state": self.meta_controller.state_dict()
        }
        
        # Save individual agents
        for agent_name, agent in self.agents.items():
            if hasattr(agent, 'network'):
                system_state[f"{agent_name}_network"] = agent.network.state_dict()
        
        torch.save(system_state, filepath)
        print(f"[MultiSourceRL] System saved to {filepath}")
    
    def load_system(self, filepath: str):
        """Load the multi-source system state."""
        
        system_state = torch.load(filepath, map_location='cpu')
        
        # Restore config
        for key, value in system_state["config"].items():
            setattr(self.config, key, value)
        
        # Restore training state
        self.config.agent_weights = system_state["agent_weights"]
        self.training_step = system_state["training_step"]
        
        # Restore performance history
        for name, performance_list in system_state["agent_performance"].items():
            self.agent_performance[name] = deque(performance_list, maxlen=100)
        
        # Restore meta-controller
        self.meta_controller.load_state_dict(system_state["meta_controller_state"])
        
        # Restore individual agents
        for agent_name, agent in self.agents.items():
            if f"{agent_name}_network" in system_state:
                agent.network.load_state_dict(system_state[f"{agent_name}_network"])
        
        print(f"[MultiSourceRL] System loaded from {filepath}")


# Specialized Network Architectures

class PricePatternNetwork(nn.Module):
    """Specialized network for price pattern recognition."""
    
    def __init__(self, price_features: int, hidden_size: int = 256):
        super().__init__()
        
        # LSTM for temporal patterns
        self.price_lstm = nn.LSTM(price_features, hidden_size, batch_first=True, num_layers=2)
        
        # Technical analysis layers
        self.tech_layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2)
        )
        
        # Actor and critic heads
        self.actor_head = nn.Linear(hidden_size // 2, ACT_DIM)
        self.critic_head = nn.Linear(hidden_size // 2, 1)
    
    def forward(self, x):
        # Reshape for LSTM
        if x.dim() == 1:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 2:
            x = x.unsqueeze(0)
        
        # LSTM processing
        lstm_out, _ = self.price_lstm(x)
        last_hidden = lstm_out[:, -1, :]
        
        # Technical analysis
        tech_features = self.tech_layers(last_hidden)
        
        # Outputs
        action_logits = self.actor_head(tech_features)
        value = self.critic_head(tech_features)
        
        return action_logits, value


class SentimentNetwork(nn.Module):
    """Specialized network for sentiment analysis."""
    
    def __init__(self, sentiment_features: int, hidden_size: int = 128):
        super().__init__()
        
        # Sentiment processing layers
        self.sentiment_layers = nn.Sequential(
            nn.Linear(sentiment_features, hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_size),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Attention mechanism for different sentiment sources
        self.attention = nn.MultiheadAttention(hidden_size, num_heads=4)
        
        # Actor and critic heads
        self.actor_head = nn.Linear(hidden_size, ACT_DIM)
        self.critic_head = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        # Ensure proper dimensions
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        # Sentiment processing
        sentiment_features = self.sentiment_layers(x)
        
        # Self-attention
        attended_features = sentiment_features.unsqueeze(0)
        attended_features, _ = self.attention(attended_features, attended_features, attended_features)
        attended_features = attended_features.squeeze(0)
        
        # Outputs
        action_logits = self.actor_head(attended_features)
        value = self.critic_head(attended_features)
        
        return action_logits, value


class OnchainNetwork(nn.Module):
    """Specialized network for on-chain data."""
    
    def __init__(self, onchain_features: int, hidden_size: int = 200):
        super().__init__()
        
        # On-chain feature processing
        self.onchain_layers = nn.Sequential(
            nn.Linear(onchain_features, hidden_size),
            nn.ReLU(),
            nn.LayerNorm(hidden_size),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Graph-like processing for network effects
        self.network_layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, hidden_size // 4)
        )
        
        # Actor and critic heads
        self.actor_head = nn.Linear(hidden_size // 4, ACT_DIM)
        self.critic_head = nn.Linear(hidden_size // 4, 1)
    
    def forward(self, x):
        # Ensure proper dimensions
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        # On-chain processing
        onchain_features = self.onchain_layers(x)
        
        # Network effect processing
        network_features = self.network_layers(onchain_features)
        
        # Outputs
        action_logits = self.actor_head(network_features)
        value = self.critic_head(network_features)
        
        return action_logits, value


class FundamentalNetwork(nn.Module):
    """Specialized network for fundamental data."""
    
    def __init__(self, fundamental_features: int, hidden_size: int = 150):
        super().__init__()
        
        # Fundamental processing layers
        self.fundamental_layers = nn.Sequential(
            nn.Linear(fundamental_features, hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_size),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Value investing layers
        self.value_layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, hidden_size // 4)
        )
        
        # Actor and critic heads
        self.actor_head = nn.Linear(hidden_size // 4, ACT_DIM)
        self.critic_head = nn.Linear(hidden_size // 4, 1)
    
    def forward(self, x):
        # Ensure proper dimensions
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        # Fundamental processing
        fundamental_features = self.fundamental_layers(x)
        
        # Value investing processing
        value_features = self.value_layers(fundamental_features)
        
        # Outputs
        action_logits = self.actor_head(value_features)
        value = self.critic_head(value_features)
        
        return action_logits, value
