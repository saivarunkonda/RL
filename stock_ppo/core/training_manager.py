"""
training_manager.py - Centralized training management for the trading system.

Handles all training operations:
1. Model training orchestration
2. Hyperparameter management
3. Checkpoint management
4. Training progress monitoring
5. Multi-GPU training coordination
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import torch
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict, deque
import json
import pickle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.ppo_agent import PPOAgent
from agent.ensemble_agent import EnsembleAgent, EnsembleConfig, EnsembleMethod
from agent.adaptive_agent import AdaptivePPOAgent, AdaptiveConfig
from env.trading_env import TradingEnv
from config import (
    ALL_TICKERS, TICKERS_STOCKS, TICKERS_CRYPTO,
    MODEL_DIR, N_ASSETS, STOCK_INDICES, CRYPTO_INDICES
)


@dataclass
class TrainingConfig:
    """Configuration for training operations."""
    
    # Training parameters
    steps_per_asset: int = 500000
    resume_extend_steps: int = 200000
    progress_interval: int = 2500
    eval_interval: int = 50000
    save_interval: int = 100000
    
    # Model selection
    model_type: str = "single"  # single, adaptive, ensemble
    ensemble_method: str = "voting"  # voting, weighted, diversity, temporal
    
    # Hardware configuration
    use_multi_gpu: bool = True
    gpu_memory_fraction: float = 0.8
    cpu_workers: int = 4
    
    # Checkpointing
    checkpoint_dir: str = MODEL_DIR
    save_best_only: bool = True
    max_checkpoints: int = 5
    
    # Monitoring
    enable_tensorboard: bool = False
    log_level: str = "INFO"
    metrics_to_track: List[str] = None
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 3
    min_improvement: float = 0.01


class TrainingMonitor:
    """Monitor and track training progress."""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.metrics_history = defaultdict(list)
        self.training_log = []
        self.best_performance = float('-inf')
        self.patience_counter = 0
        
        # Progress tracking
        self.current_step = 0
        self.total_steps = 0
        self.start_time = None
        
    def start_training(self, total_steps: int):
        """Initialize training monitoring."""
        self.total_steps = total_steps
        self.current_step = 0
        self.start_time = datetime.now()
        
        print(f"[TrainingMonitor] Starting training - {total_steps:,} steps")
    
    def log_step(self, step: int, metrics: Dict[str, float]):
        """Log training step metrics."""
        self.current_step = step
        
        # Store metrics
        for key, value in metrics.items():
            self.metrics_history[key].append((step, value))
        
        # Create log entry
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "step": step,
            "progress": step / self.total_steps,
            "metrics": metrics.copy()
        }
        self.training_log.append(log_entry)
        
        # Progress reporting
        if step % self.config.progress_interval == 0:
            self._print_progress(step, metrics)
    
    def _print_progress(self, step: int, metrics: Dict[str, float]):
        """Print training progress."""
        progress = step / self.total_steps
        elapsed = datetime.now() - self.start_time if self.start_time else None
        
        progress_bar = "█" * int(progress * 20) + "░" * (20 - int(progress * 20))
        
        print(f"\r[Training] {progress_bar} {progress:5.1%} | Step {step:>8,}/{self.total_steps:,}", end="")
        
        if elapsed:
            eta = elapsed * (self.total_steps - step) / step
            print(f" | ETA: {str(eta).split('.')[0]} | ", end="")
        
        # Print key metrics
        if "episode_reward" in metrics:
            print(f"Reward: {metrics['episode_reward']:>8.2f} | ", end="")
        
        if "buffer_size" in metrics:
            print(f"Buffer: {metrics['buffer_size']:>4}/{self.config.steps_per_asset} | ", end="")
        
        print(flush=True)
    
    def check_early_stopping(self, performance_metric: float) -> bool:
        """Check if training should stop early."""
        if not self.config.early_stopping:
            return False
        
        if performance_metric > self.best_performance + self.config.min_improvement:
            self.best_performance = performance_metric
            self.patience_counter = 0
            return False
        else:
            self.patience_counter += 1
            
        if self.patience_counter >= self.config.patience:
            print(f"\n[TrainingMonitor] Early stopping triggered - no improvement for {self.config.patience} checks")
            return True
        
        return False
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get training summary statistics."""
        if not self.training_log:
            return {}
        
        summary = {
            "total_steps": self.current_step,
            "total_time": str(datetime.now() - self.start_time) if self.start_time else "Unknown",
            "best_performance": self.best_performance,
            "final_metrics": self.training_log[-1]["metrics"] if self.training_log else {},
            "metrics_history": dict(self.metrics_history)
        }
        
        return summary


class CheckpointManager:
    """Manage model checkpoints during training."""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.checkpoint_dir = config.checkpoint_dir
        self.checkpoint_history = []
        
        os.makedirs(self.checkpoint_dir, exist_ok=True)
    
    def save_checkpoint(self, 
                       agent: Any, 
                       step: int, 
                       metrics: Dict[str, float],
                       is_best: bool = False) -> str:
        """Save model checkpoint."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create checkpoint filename
        if is_best:
            filename = f"best_model_{timestamp}.pth"
        else:
            filename = f"checkpoint_step_{step}_{timestamp}.pth"
        
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        
        # Save agent
        if hasattr(agent, 'save'):
            agent.save(checkpoint_path)
        else:
            # Fallback for ensemble agents
            if hasattr(agent, 'save_ensemble'):
                agent.save_ensemble(self.checkpoint_dir)
        
        # Save metadata
        metadata = {
            "step": step,
            "metrics": metrics,
            "timestamp": timestamp,
            "is_best": is_best,
            "model_type": self.config.model_type
        }
        
        metadata_path = checkpoint_path.replace('.pth', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Update history
        self.checkpoint_history.append({
            "path": checkpoint_path,
            "step": step,
            "metrics": metrics,
            "timestamp": timestamp,
            "is_best": is_best
        })
        
        # Manage checkpoint count
        self._manage_checkpoints()
        
        return checkpoint_path
    
    def _manage_checkpoints(self):
        """Manage number of saved checkpoints."""
        if not self.config.save_best_only:
            # Keep only the most recent checkpoints
            regular_checkpoints = [cp for cp in self.checkpoint_history if not cp["is_best"]]
            
            if len(regular_checkpoints) > self.config.max_checkpoints:
                # Remove oldest checkpoints
                to_remove = regular_checkpoints[:-self.config.max_checkpoints]
                
                for checkpoint in to_remove:
                    try:
                        os.remove(checkpoint["path"])
                        metadata_path = checkpoint["path"].replace('.pth', '_metadata.json')
                        if os.path.exists(metadata_path):
                            os.remove(metadata_path)
                        
                        self.checkpoint_history.remove(checkpoint)
                    except Exception as e:
                        print(f"Warning: Could not remove checkpoint {checkpoint['path']}: {e}")
    
    def load_best_checkpoint(self, agent: Any) -> bool:
        """Load the best checkpoint."""
        best_checkpoints = [cp for cp in self.checkpoint_history if cp["is_best"]]
        
        if not best_checkpoints:
            return False
        
        best_checkpoint = max(best_checkpoints, key=lambda x: x["metrics"].get("sharpe_ratio", 0))
        
        if hasattr(agent, 'load'):
            return agent.load(best_checkpoint["path"])
        elif hasattr(agent, 'load_ensemble'):
            agent.load_ensemble(self.checkpoint_dir)
            return True
        
        return False
    
    def get_checkpoint_info(self) -> List[Dict[str, Any]]:
        """Get information about saved checkpoints."""
        return self.checkpoint_history.copy()


class TrainingManager:
    """Centralized training management system."""
    
    def __init__(self, config: TrainingConfig = None):
        self.config = config or TrainingConfig()
        
        self.monitor = TrainingMonitor(self.config)
        self.checkpoint_manager = CheckpointManager(self.config)
        
        # Training state
        self.training_agents = {}
        self.training_active = False
        
    def create_agent(self, agent_type: str = None, device: str = None) -> Any:
        """Create agent based on configuration."""
        agent_type = agent_type or self.config.model_type
        
        if agent_type == "single":
            return PPOAgent(device=device)
        
        elif agent_type == "adaptive":
            adaptive_config = AdaptiveConfig()
            return AdaptivePPOAgent(adaptive_config, device=device)
        
        elif agent_type == "ensemble":
            ensemble_config = EnsembleConfig(method=EnsembleMethod(self.config.ensemble_method))
            return EnsembleAgent(ensemble_config, device=device)
        
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")
    
    def train_single_agent(self,
                          agent: Any,
                          train_features: np.ndarray,
                          train_prices: np.ndarray,
                          train_dates: List[datetime],
                          asset_name: str = "agent",
                          resume: bool = False) -> Dict[str, Any]:
        """Train a single agent."""
        
        print(f"[TrainingManager] Training {asset_name} agent...")
        
        # Setup environment
        env = TradingEnv(train_features, train_prices, train_dates, mode="train")
        
        # Initialize training
        self.monitor.start_training(self.config.steps_per_asset)
        
        # Training loop
        obs, _ = env.reset()
        step = 0
        episode_reward = 0.0
        episode_rewards = []
        
        try:
            while step < self.config.steps_per_asset:
                # Get action
                action, log_prob, value = agent.get_action(obs)
                
                # Apply asset masking if needed
                if asset_name == "stocks":
                    active_indices = STOCK_INDICES
                elif asset_name == "crypto":
                    active_indices = CRYPTO_INDICES
                else:
                    active_indices = list(range(N_ASSETS))
                
                masked_action = self._mask_action(action, active_indices)
                
                # Environment step
                next_obs, reward, terminated, truncated, _ = env.step(masked_action)
                done = terminated or truncated
                
                # Store experience
                agent.store(obs, masked_action, reward, done, value, log_prob)
                
                episode_reward += reward
                step += 1
                
                # Update monitoring
                if step % self.config.progress_interval == 0:
                    metrics = {
                        "episode_reward": episode_reward,
                        "buffer_size": agent.buffer.ptr if hasattr(agent, 'buffer') else 0,
                        "step": step
                    }
                    self.monitor.log_step(step, metrics)
                
                # PPO update
                if hasattr(agent, 'buffer') and agent.buffer_full():
                    agent.update()
                
                # Episode management
                if done:
                    episode_rewards.append(episode_reward)
                    obs, _ = env.reset()
                    episode_reward = 0.0
                    
                    # Performance evaluation
                    if step % self.config.eval_interval == 0 and len(episode_rewards) > 0:
                        avg_reward = np.mean(episode_rewards[-20:])
                        
                        # Check early stopping
                        if self.monitor.check_early_stopping(avg_reward):
                            break
                        
                        # Save checkpoint if needed
                        if step % self.config.save_interval == 0:
                            metrics = {"avg_reward": avg_reward, "step": step}
                            self.checkpoint_manager.save_checkpoint(agent, step, metrics)
                else:
                    obs = next_obs
        
        except KeyboardInterrupt:
            print(f"\n[TrainingManager] Training interrupted for {asset_name}")
        
        finally:
            # Final checkpoint
            final_metrics = {
                "final_reward": episode_reward if episode_rewards else 0,
                "avg_reward": np.mean(episode_rewards) if episode_rewards else 0,
                "total_steps": step
            }
            
            checkpoint_path = self.checkpoint_manager.save_checkpoint(
                agent, step, final_metrics, is_best=True
            )
            
            print(f"[TrainingManager] {asset_name} training complete: {checkpoint_path}")
        
        # Return training summary
        summary = self.monitor.get_training_summary()
        summary["checkpoint_path"] = checkpoint_path
        summary["asset_name"] = asset_name
        
        return summary
    
    def train_multiple_agents(self,
                             train_features: np.ndarray,
                             train_prices: np.ndarray,
                             train_dates: List[datetime],
                             resume: bool = False) -> Dict[str, Any]:
        """Train multiple agents (stocks and crypto)."""
        
        print("[TrainingManager] Starting multi-agent training...")
        
        # Check GPU availability
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        
        if gpu_count >= 2 and self.config.use_multi_gpu:
            print(f"[TrainingManager] Using {gpu_count} GPUs for parallel training")
            return self._train_parallel(train_features, train_prices, train_dates, resume)
        else:
            print("[TrainingManager] Using sequential training")
            return self._train_sequential(train_features, train_prices, train_dates, resume)
    
    def _train_parallel(self,
                       train_features: np.ndarray,
                       train_prices: np.ndarray,
                       train_dates: List[datetime],
                       resume: bool) -> Dict[str, Any]:
        """Train agents in parallel on multiple GPUs."""
        
        # Prepare worker arguments
        stock_path = os.path.join(self.config.checkpoint_dir, "stock_agent.pth")
        crypto_path = os.path.join(self.config.checkpoint_dir, "crypto_agent.pth")
        
        worker_args = [
            ("stocks", STOCK_INDICES, train_features, train_prices, train_dates, stock_path, resume, 0),
            ("crypto", CRYPTO_INDICES, train_features, train_prices, train_dates, crypto_path, resume, 1),
        ]
        
        try:
            spawn_ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=2, mp_context=spawn_ctx) as executor:
                results = list(executor.map(self._train_worker, worker_args))
            
            # Load trained agents
            stock_agent = PPOAgent(device="cuda:0")
            crypto_agent = PPOAgent(device="cuda:1")
            
            stock_agent.load(stock_path)
            crypto_agent.load(crypto_path)
            
            return {
                "stock": stock_agent,
                "crypto": crypto_agent,
                "training_type": "parallel",
                "results": results
            }
            
        except Exception as e:
            print(f"[TrainingManager] Parallel training failed: {e}")
            print("[TrainingManager] Falling back to sequential training")
            return self._train_sequential(train_features, train_prices, train_dates, resume)
    
    def _train_sequential(self,
                         train_features: np.ndarray,
                         train_prices: np.ndarray,
                         train_dates: List[datetime],
                         resume: bool) -> Dict[str, Any]:
        """Train agents sequentially."""
        
        # Train stock agent
        stock_agent = self.create_agent("single", device="cuda:0" if torch.cuda.is_available() else None)
        stock_summary = self.train_single_agent(
            stock_agent, train_features, train_prices, train_dates, "stocks", resume
        )
        
        # Train crypto agent
        crypto_agent = self.create_agent("single", device="cuda:0" if torch.cuda.is_available() else None)
        crypto_summary = self.train_single_agent(
            crypto_agent, train_features, train_prices, train_dates, "crypto", resume
        )
        
        return {
            "stock": stock_agent,
            "crypto": crypto_agent,
            "training_type": "sequential",
            "stock_summary": stock_summary,
            "crypto_summary": crypto_summary
        }
    
    def _train_worker(self, args: Tuple) -> Dict[str, Any]:
        """Worker function for parallel training."""
        (asset_name, active_indices, train_features, train_prices, train_dates, 
         checkpoint_path, resume, device_id) = args
        
        # Set device
        if device_id is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_device(device_id)
                device = f"cuda:{device_id}"
            except Exception:
                device = None
        else:
            device = None
        
        # Create and train agent
        agent = self.create_agent("single", device)
        
        # Train the agent
        summary = self.train_single_agent(
            agent, train_features, train_prices, train_dates, asset_name, resume
        )
        
        return summary
    
    def _mask_action(self, action: np.ndarray, active_indices: List[int]) -> np.ndarray:
        """Mask action for specific asset indices."""
        masked = np.zeros_like(action, dtype=np.float32)
        masked[active_indices] = action[active_indices]
        return masked
    
    def evaluate_agent(self,
                      agent: Any,
                      features: np.ndarray,
                      prices: np.ndarray,
                      dates: List[datetime],
                      mode: str = "test") -> Dict[str, float]:
        """Evaluate agent performance."""
        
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
        
        # Calculate metrics
        from utils.metrics import compute_all
        pv = np.array(env.portfolio_value_history, dtype=np.float64)
        metrics = compute_all(pv)
        
        return metrics
    
    def save_training_report(self, results: Dict[str, Any], filepath: str):
        """Save comprehensive training report."""
        
        report = {
            "training_config": self.config.__dict__,
            "results": results,
            "checkpoint_info": self.checkpoint_manager.get_checkpoint_info(),
            "training_summary": self.monitor.get_training_summary(),
            "timestamp": datetime.now().isoformat()
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"Training report saved to {filepath}")
    
    def load_training_report(self, filepath: str) -> Dict[str, Any]:
        """Load training report from file."""
        with open(filepath, 'r') as f:
            report = json.load(f)
        
        return report
