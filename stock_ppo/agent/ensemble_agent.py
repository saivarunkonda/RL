"""
ensemble_agent.py - Ensemble of PPO agents for robust trading decisions.

Implements multiple ensemble strategies:
1. Voting Ensemble: Majority vote across agents
2. Weighted Ensemble: Performance-weighted averaging
3. Diversity Ensemble: Different architectures/hyperparameters
4. Temporal Ensemble: Combines predictions across time windows
"""

import os
import sys
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.ppo_agent import PPOAgent
from config import ALL_TICKERS, N_ASSETS


class EnsembleMethod(Enum):
    VOTING = "voting"
    WEIGHTED = "weighted"
    DIVERSITY = "diversity"
    TEMPORAL = "temporal"


@dataclass
class EnsembleConfig:
    method: EnsembleMethod
    n_agents: int = 3
    diversity_factors: List[float] = None  # For diversity ensemble
    temporal_window: int = 5  # For temporal ensemble
    performance_decay: float = 0.95  # Performance weighting decay


class DiversityAgent(PPOAgent):
    """PPO Agent with diverse architecture/hyperparameters."""
    
    def __init__(self, 
                 lstm_hidden: int = 256,
                 lstm_layers: int = 2,
                 learning_rate: float = 2e-4,
                 dropout: float = 0.1,
                 device=None):
        
        # Store diversity parameters
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers
        self.learning_rate = learning_rate
        self.dropout = dropout
        
        # Initialize with modified architecture
        super().__init__(device=device)
        
    def _build_network(self):
        """Override to create diverse network architectures."""
        from agent.actor_critic import DualBranchActorCritic
        
        self.actor_critic = DualBranchActorCritic(
            lstm_hidden=self.lstm_hidden,
            lstm_layers=self.lstm_layers,
            dropout=self.dropout
        ).to(self.device)
        
        # Create separate optimizers with different learning rates
        self.optimizer = torch.optim.Adam([
            {'params': self.actor_critic.stock_branch.parameters(), 'lr': self.learning_rate * 1.5},
            {'params': self.actor_critic.crypto_branch.parameters(), 'lr': self.learning_rate * 0.5},
            {'params': self.actor_critic.shared_layers.parameters(), 'lr': self.learning_rate},
        ])


class EnsembleAgent:
    """Ensemble of trading agents for robust decision making."""
    
    def __init__(self, config: EnsembleConfig, device=None):
        self.config = config
        self.device = device
        self.agents: List[PPOAgent] = []
        self.agent_weights: np.ndarray = np.array([])
        self.performance_history: List[Dict] = []
        self.temporal_predictions: List[np.ndarray] = []
        
        self._initialize_ensemble()
    
    def _initialize_ensemble(self):
        """Initialize ensemble agents based on configuration."""
        if self.config.method == EnsembleMethod.DIVERSITY:
            self._create_diverse_ensemble()
        else:
            self._create_homogeneous_ensemble()
        
        # Initialize equal weights for weighted ensemble
        if self.config.method == EnsembleMethod.WEIGHTED:
            self.agent_weights = np.ones(len(self.agents)) / len(self.agents)
    
    def _create_diverse_ensemble(self):
        """Create agents with diverse architectures and hyperparameters."""
        diversity_configs = [
            {"lstm_hidden": 256, "lstm_layers": 2, "lr": 2e-4, "dropout": 0.1},
            {"lstm_hidden": 128, "lstm_layers": 3, "lr": 1e-4, "dropout": 0.2},
            {"lstm_hidden": 512, "lstm_layers": 1, "lr": 3e-4, "dropout": 0.05},
        ]
        
        for i in range(min(self.config.n_agents, len(diversity_configs))):
            config = diversity_configs[i]
            agent = DiversityAgent(
                lstm_hidden=config["lstm_hidden"],
                lstm_layers=config["lstm_layers"],
                learning_rate=config["lr"],
                dropout=config["dropout"],
                device=self.device
            )
            self.agents.append(agent)
    
    def _create_homogeneous_ensemble(self):
        """Create identical agents (trained with different seeds)."""
        for i in range(self.config.n_agents):
            agent = PPOAgent(device=self.device)
            self.agents.append(agent)
    
    def get_action(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, float, float]:
        """Get ensemble action."""
        if self.config.method == EnsembleMethod.VOTING:
            return self._voting_action(obs, deterministic)
        elif self.config.method == EnsembleMethod.WEIGHTED:
            return self._weighted_action(obs, deterministic)
        elif self.config.method == EnsembleMethod.DIVERSITY:
            return self._diversity_action(obs, deterministic)
        elif self.config.method == EnsembleMethod.TEMPORAL:
            return self._temporal_action(obs, deterministic)
        else:
            # Default to first agent
            return self.agents[0].get_action(obs, deterministic)
    
    def _voting_action(self, obs: np.ndarray, deterministic: bool) -> Tuple[np.ndarray, float, float]:
        """Majority voting across agents."""
        actions = []
        log_probs = []
        values = []
        
        for agent in self.agents:
            action, log_prob, value = agent.get_action(obs, deterministic)
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
        
        # Convert actions to discrete votes (buy/hold/sell)
        votes = np.zeros((len(self.agents), N_ASSETS, 3))  # 3: sell, hold, buy
        
        for i, action in enumerate(actions):
            for j, act_val in enumerate(action):
                if act_val > 0.1:
                    votes[i, j, 2] = 1  # Buy
                elif act_val < -0.1:
                    votes[i, j, 0] = 1  # Sell
                else:
                    votes[i, j, 1] = 1  # Hold
        
        # Majority vote
        vote_counts = np.sum(votes, axis=0)
        ensemble_actions = np.zeros(N_ASSETS)
        
        for j in range(N_ASSETS):
            if vote_counts[j, 2] > vote_counts[j, 0] and vote_counts[j, 2] > vote_counts[j, 1]:
                ensemble_actions[j] = 0.5  # Buy
            elif vote_counts[j, 0] > vote_counts[j, 1]:
                ensemble_actions[j] = -0.5  # Sell
            else:
                ensemble_actions[j] = 0.0  # Hold
        
        # Average log_prob and value
        avg_log_prob = np.mean(log_probs)
        avg_value = np.mean(values)
        
        return ensemble_actions, avg_log_prob, avg_value
    
    def _weighted_action(self, obs: np.ndarray, deterministic: bool) -> Tuple[np.ndarray, float, float]:
        """Performance-weighted action averaging."""
        if len(self.agent_weights) == 0:
            self.agent_weights = np.ones(len(self.agents)) / len(self.agents)
        
        actions = []
        log_probs = []
        values = []
        
        for agent in self.agents:
            action, log_prob, value = agent.get_action(obs, deterministic)
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
        
        # Weighted average
        ensemble_action = np.average(actions, axis=0, weights=self.agent_weights)
        avg_log_prob = np.average(log_probs, weights=self.agent_weights)
        avg_value = np.average(values, weights=self.agent_weights)
        
        return ensemble_action, avg_log_prob, avg_value
    
    def _diversity_action(self, obs: np.ndarray, deterministic: bool) -> Tuple[np.ndarray, float, float]:
        """Diversity-weighted action combining different architectures."""
        if self.config.diversity_factors is None:
            self.config.diversity_factors = [0.4, 0.35, 0.25]  # Default diversity weights
        
        actions = []
        log_probs = []
        values = []
        
        for agent in self.agents:
            action, log_prob, value = agent.get_action(obs, deterministic)
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
        
        # Diversity-weighted combination
        weights = np.array(self.config.diversity_factors[:len(self.agents)])
        weights = weights / np.sum(weights)  # Normalize
        
        ensemble_action = np.average(actions, axis=0, weights=weights)
        avg_log_prob = np.average(log_probs, weights=weights)
        avg_value = np.average(values, weights=weights)
        
        return ensemble_action, avg_log_prob, avg_value
    
    def _temporal_action(self, obs: np.ndarray, deterministic: bool) -> Tuple[np.ndarray, float, float]:
        """Temporal ensemble combining predictions across time windows."""
        # Get current prediction
        current_actions = []
        current_log_probs = []
        current_values = []
        
        for agent in self.agents:
            action, log_prob, value = agent.get_action(obs, deterministic)
            current_actions.append(action)
            current_log_probs.append(log_prob)
            current_values.append(value)
        
        current_avg_action = np.mean(current_actions, axis=0)
        
        # Add to temporal buffer
        self.temporal_predictions.append(current_avg_action)
        if len(self.temporal_predictions) > self.config.temporal_window:
            self.temporal_predictions.pop(0)
        
        # Temporal averaging
        if len(self.temporal_predictions) >= 2:
            temporal_weights = np.exp(np.linspace(-1, 0, len(self.temporal_predictions)))
            temporal_weights = temporal_weights / np.sum(temporal_weights)
            
            ensemble_action = np.average(
                np.array(self.temporal_predictions), 
                axis=0, 
                weights=temporal_weights
            )
        else:
            ensemble_action = current_avg_action
        
        avg_log_prob = np.mean(current_log_probs)
        avg_value = np.mean(current_values)
        
        return ensemble_action, avg_log_prob, avg_value
    
    def update_performance(self, metrics: Dict[str, float]):
        """Update agent weights based on performance."""
        if self.config.method != EnsembleMethod.WEIGHTED:
            return
        
        # Store performance metrics
        self.performance_history.append(metrics)
        
        # Update weights based on recent performance
        if len(self.performance_history) >= 2:
            recent_performance = []
            for i, agent in enumerate(self.agents):
                # Use Sharpe ratio as primary performance metric
                agent_performance = metrics.get(f"agent_{i}_sharpe", 0.0)
                recent_performance.append(max(agent_performance, 0.01))  # Avoid zero weights
            
            # Apply performance decay and normalize
            if len(self.agent_weights) == 0:
                self.agent_weights = np.ones(len(self.agents)) / len(self.agents)
            
            # Exponential moving average of weights
            new_weights = np.array(recent_performance)
            new_weights = new_weights / np.sum(new_weights)
            
            self.agent_weights = (
                self.config.performance_decay * self.agent_weights + 
                (1 - self.config.performance_decay) * new_weights
            )
            
            # Ensure weights sum to 1
            self.agent_weights = self.agent_weights / np.sum(self.agent_weights)
    
    def save_ensemble(self, path: str):
        """Save all ensemble agents."""
        os.makedirs(path, exist_ok=True)
        
        for i, agent in enumerate(self.agents):
            agent_path = os.path.join(path, f"agent_{i}.pth")
            agent.save(agent_path)
        
        # Save ensemble metadata
        import json
        metadata = {
            "method": self.config.method.value,
            "n_agents": len(self.agents),
            "agent_weights": self.agent_weights.tolist(),
            "performance_history": self.performance_history[-10:],  # Keep last 10 entries
        }
        
        with open(os.path.join(path, "ensemble_metadata.json"), "w") as f:
            import json
            json.dump(metadata, f, indent=2)
    
    def load_ensemble(self, path: str):
        """Load ensemble agents from path."""
        for i, agent in enumerate(self.agents):
            agent_path = os.path.join(path, f"agent_{i}.pth")
            if os.path.exists(agent_path):
                agent.load(agent_path)
        
        # Load ensemble metadata
        metadata_path = os.path.join(path, "ensemble_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                import json
                metadata = json.load(f)
                self.agent_weights = np.array(metadata.get("agent_weights", []))
                self.performance_history = metadata.get("performance_history", [])
    
    def get_ensemble_stats(self) -> Dict[str, Any]:
        """Get ensemble statistics and diversity metrics."""
        if len(self.agents) == 0:
            return {}
        
        stats = {
            "n_agents": len(self.agents),
            "method": self.config.method.value,
            "agent_weights": self.agent_weights.tolist() if len(self.agent_weights) > 0 else [],
            "performance_history_length": len(self.performance_history),
        }
        
        # Calculate diversity metrics if we have multiple agents
        if len(self.agents) > 1:
            # This would need actual observations to compute
            stats["diversity_score"] = 0.0  # Placeholder
        
        return stats
