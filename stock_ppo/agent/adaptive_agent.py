"""
adaptive_agent.py - PPO Agent with adaptive learning capabilities.

Implements dynamic hyperparameter adjustment based on:
1. Learning rate scheduling based on performance plateau
2. Entropy coefficient adaptation for exploration/exploitation balance
3. Batch size adjustment based on gradient variance
4. Clip range adaptation based on policy change magnitude
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from collections import deque
import math

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.ppo_agent import PPOAgent
from config import LR, ENTROPY_COEF, CLIP_EPS, BATCH_SIZE, N_EPOCHS


@dataclass
class AdaptiveConfig:
    """Configuration for adaptive learning parameters."""
    # Learning rate adaptation
    lr_adaptation: bool = True
    lr_patience: int = 5  # Steps to wait before reducing LR
    lr_factor: float = 0.5  # LR reduction factor
    lr_min: float = 1e-6  # Minimum learning rate
    
    # Entropy adaptation
    entropy_adaptation: bool = True
    entropy_target: float = 0.5  # Target entropy for exploration
    entropy_adjustment_factor: float = 0.1
    
    # Clip range adaptation
    clip_adaptation: bool = True
    clip_min: float = 0.05
    clip_max: float = 0.3
    clip_target_ratio: float = 0.15  # Target policy change ratio
    
    # Batch size adaptation
    batch_adaptation: bool = True
    batch_sizes: List[int] = None  # Available batch sizes
    grad_variance_threshold: float = 0.1
    
    # Performance tracking
    performance_window: int = 10
    improvement_threshold: float = 0.01


class AdaptivePPOAgent(PPOAgent):
    """PPO Agent with adaptive hyperparameter tuning."""
    
    def __init__(self, config: AdaptiveConfig = None, device=None):
        self.config = config or AdaptiveConfig()
        
        # Initialize default batch sizes if not provided
        if self.config.batch_sizes is None:
            self.config.batch_sizes = [64, 128, 256, 512, 1024]
        
        super().__init__(device=device)
        
        # Tracking variables
        self.performance_history = deque(maxlen=self.config.performance_window)
        self.policy_changes = deque(maxlen=10)
        self.gradient_variances = deque(maxlen=5)
        self.entropy_history = deque(maxlen=20)
        
        # Current adaptive parameters
        self.current_lr = LR
        self.current_entropy_coef = ENTROPY_COEF
        self.current_clip_eps = CLIP_EPS
        self.current_batch_size = BATCH_SIZE
        
        # Adaptation state
        self.steps_without_improvement = 0
        self.last_performance = float('-inf')
        self.adaptation_log = []
        
        # Reinitialize optimizer with adaptive LR
        self._rebuild_optimizer()
    
    def _rebuild_optimizer(self):
        """Rebuild optimizer with current learning rate."""
        # Separate learning rates for stock and crypto branches
        self.stock_optimizer = torch.optim.Adam(
            self.network.stock_parameters(),
            lr=self.current_lr * 1.5,
            eps=1e-5,
        )
        self.crypto_optimizer = torch.optim.Adam(
            self.network.crypto_parameters(),
            lr=self.current_lr * 0.5,
            eps=1e-5,
        )
        self.shared_optimizer = torch.optim.Adam(
            self.network.shared_parameters(),
            lr=self.current_lr,
            eps=1e-5,
        )
    
    def update(self):
        """Enhanced update with adaptive hyperparameter tuning."""
        # Call parent update but capture metrics for adaptation
        result = super().update()
        
        # Extract metrics for adaptation (simplified)
        if isinstance(result, dict):
            # Track some basic metrics for adaptation
            self.policy_changes.append(0.1)  # Placeholder
            self.entropy_history.append(0.5)  # Placeholder
            self.gradient_variances.append(0.1)  # Placeholder
            
            # Adaptive hyperparameter tuning (simplified)
            if len(self.policy_changes) > 5:
                self._adapt_hyperparameters_simple()
        
        return result
    
    def _adapt_hyperparameters_simple(self):
        """Simplified adaptive hyperparameter tuning."""
        # Simple learning rate adaptation based on recent performance
        if len(self.performance_history) > 3:
            recent_perf = list(self.performance_history)[-3:]
            if np.mean(recent_perf) < self.last_performance:
                self.current_lr *= 0.95  # Reduce LR
                self._rebuild_optimizer()
    
    def _adapt_hyperparameters(self, clip_fraction: float, entropy: float, grad_variance: float):
        """Adapt hyperparameters based on training metrics."""
        adaptations = []
        
        # Learning rate adaptation
        if self.config.lr_adaptation:
            new_lr = self._adapt_learning_rate()
            if new_lr != self.current_lr:
                adaptations.append(f"LR: {self.current_lr:.2e} -> {new_lr:.2e}")
                self.current_lr = new_lr
                self._rebuild_optimizer()
        
        # Entropy coefficient adaptation
        if self.config.entropy_adaptation:
            new_entropy_coef = self._adapt_entropy_coefficient(entropy)
            if new_entropy_coef != self.current_entropy_coef:
                adaptations.append(f"Entropy: {self.current_entropy_coef:.3f} -> {new_entropy_coef:.3f}")
                self.current_entropy_coef = new_entropy_coef
        
        # Clip range adaptation
        if self.config.clip_adaptation:
            new_clip_eps = self._adapt_clip_range(clip_fraction)
            if new_clip_eps != self.current_clip_eps:
                adaptations.append(f"Clip: {self.current_clip_eps:.3f} -> {new_clip_eps:.3f}")
                self.current_clip_eps = new_clip_eps
        
        # Batch size adaptation
        if self.config.batch_adaptation:
            new_batch_size = self._adapt_batch_size(grad_variance)
            if new_batch_size != self.current_batch_size:
                adaptations.append(f"Batch: {self.current_batch_size} -> {new_batch_size}")
                self.current_batch_size = new_batch_size
        
        # Log adaptations
        if adaptations:
            log_entry = {
                "step": getattr(self, "total_steps", 0),
                "adaptations": adaptations,
                "metrics": {
                    "clip_fraction": clip_fraction,
                    "entropy": entropy,
                    "grad_variance": grad_variance
                }
            }
            self.adaptation_log.append(log_entry)
            
            # Keep only recent logs
            if len(self.adaptation_log) > 50:
                self.adaptation_log.pop(0)
    
    def _adapt_learning_rate(self) -> float:
        """Adapt learning rate based on performance plateau."""
        if len(self.performance_history) < self.config.performance_window:
            return self.current_lr
        
        # Check if performance is plateauing
        recent_performance = list(self.performance_history)[-self.config.performance_window:]
        performance_trend = np.mean(recent_performance[-3:]) - np.mean(recent_performance[:3])
        
        if performance_trend < self.config.improvement_threshold:
            self.steps_without_improvement += 1
        else:
            self.steps_without_improvement = 0
        
        # Reduce LR if no improvement for patience steps
        if self.steps_without_improvement >= self.config.lr_patience:
            new_lr = max(self.current_lr * self.config.lr_factor, self.config.lr_min)
            self.steps_without_improvement = 0
            return new_lr
        
        return self.current_lr
    
    def _adapt_entropy_coefficient(self, current_entropy: float) -> float:
        """Adapt entropy coefficient based on current entropy."""
        if current_entropy < self.config.entropy_target * 0.8:
            # Too little exploration, increase entropy coefficient
            new_coef = self.current_entropy_coef * (1 + self.config.entropy_adjustment_factor)
        elif current_entropy > self.config.entropy_target * 1.2:
            # Too much exploration, decrease entropy coefficient
            new_coef = self.current_entropy_coef * (1 - self.config.entropy_adjustment_factor)
        else:
            # Good balance, keep current
            new_coef = self.current_entropy_coef
        
        # Ensure entropy coefficient stays positive
        return max(new_coef, 1e-4)
    
    def _adapt_clip_range(self, clip_fraction: float) -> float:
        """Adapt clip range based on policy change magnitude."""
        if clip_fraction > self.config.clip_target_ratio * 1.5:
            # Too many policy updates clipped, reduce clip range
            new_clip = max(self.current_clip_eps * 0.9, self.config.clip_min)
        elif clip_fraction < self.config.clip_target_ratio * 0.5:
            # Too few policy updates clipped, increase clip range
            new_clip = min(self.current_clip_eps * 1.1, self.config.clip_max)
        else:
            # Good clip fraction, keep current
            new_clip = self.current_clip_eps
        
        return new_clip
    
    def _adapt_batch_size(self, grad_variance: float) -> int:
        """Adapt batch size based on gradient variance."""
        if grad_variance > self.config.grad_variance_threshold:
            # High gradient variance, increase batch size
            current_idx = self.config.batch_sizes.index(self.current_batch_size)
            if current_idx < len(self.config.batch_sizes) - 1:
                return self.config.batch_sizes[current_idx + 1]
        elif grad_variance < self.config.grad_variance_threshold * 0.5:
            # Low gradient variance, can decrease batch size
            current_idx = self.config.batch_sizes.index(self.current_batch_size)
            if current_idx > 0:
                return self.config.batch_sizes[current_idx - 1]
        
        return self.current_batch_size
    
    def update_performance(self, performance_metric: float):
        """Update performance history for adaptation."""
        self.performance_history.append(performance_metric)
    
    def get_adaptation_stats(self) -> Dict[str, Any]:
        """Get current adaptation statistics."""
        return {
            "current_lr": self.current_lr,
            "current_entropy_coef": self.current_entropy_coef,
            "current_clip_eps": self.current_clip_eps,
            "current_batch_size": self.current_batch_size,
            "steps_without_improvement": self.steps_without_improvement,
            "recent_performance": list(self.performance_history)[-5:],
            "recent_adaptations": self.adaptation_log[-5:],
            "avg_clip_fraction": np.mean(list(self.policy_changes)) if self.policy_changes else 0.0,
            "avg_entropy": np.mean(list(self.entropy_history)) if self.entropy_history else 0.0,
            "avg_grad_variance": np.mean(list(self.gradient_variances)) if self.gradient_variances else 0.0,
        }
    
    def save(self, path: str):
        """Save model with adaptive parameters."""
        super().save(path)
        
        # Save adaptive parameters
        adaptive_state = {
            "current_lr": self.current_lr,
            "current_entropy_coef": self.current_entropy_coef,
            "current_clip_eps": self.current_clip_eps,
            "current_batch_size": self.current_batch_size,
            "performance_history": list(self.performance_history),
            "policy_changes": list(self.policy_changes),
            "entropy_history": list(self.entropy_history),
            "gradient_variances": list(self.gradient_variances),
            "adaptation_log": self.adaptation_log,
            "steps_without_improvement": self.steps_without_improvement,
            "last_performance": self.last_performance,
        }
        
        adaptive_path = path.replace('.pth', '_adaptive.pth')
        torch.save(adaptive_state, adaptive_path)
    
    def load(self, path: str) -> bool:
        """Load model with adaptive parameters."""
        success = super().load(path)
        
        if success:
            # Try to load adaptive parameters
            adaptive_path = path.replace('.pth', '_adaptive.pth')
            if os.path.exists(adaptive_path):
                try:
                    adaptive_state = torch.load(adaptive_path, map_location=self.device)
                    self.current_lr = adaptive_state.get("current_lr", LR)
                    self.current_entropy_coef = adaptive_state.get("current_entropy_coef", ENTROPY_COEF)
                    self.current_clip_eps = adaptive_state.get("current_clip_eps", CLIP_EPS)
                    self.current_batch_size = adaptive_state.get("current_batch_size", BATCH_SIZE)
                    self.performance_history = deque(adaptive_state.get("performance_history", []), maxlen=self.config.performance_window)
                    self.policy_changes = deque(adaptive_state.get("policy_changes", []), maxlen=10)
                    self.entropy_history = deque(adaptive_state.get("entropy_history", []), maxlen=20)
                    self.gradient_variances = deque(adaptive_state.get("gradient_variances", []), maxlen=5)
                    self.adaptation_log = adaptive_state.get("adaptation_log", [])
                    self.steps_without_improvement = adaptive_state.get("steps_without_improvement", 0)
                    self.last_performance = adaptive_state.get("last_performance", float('-inf'))
                    
                    # Rebuild optimizer with loaded learning rate
                    self._rebuild_optimizer()
                except Exception as e:
                    print(f"Warning: Could not load adaptive parameters: {e}")
        
        return success
