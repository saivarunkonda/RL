"""
t4_optimized_ppo.py - T4x2 Optimized PPO Agent

This module provides an optimized PPO agent specifically for T4x2 GPUs:
- Increased batch sizes for maximum GPU utilization
- Reduced learning rates for stability
- Mixed precision training
- Memory optimization
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.actor_critic import DualBranchActorCritic
from agent.rollout_buffer import RolloutBuffer
from config import ACT_DIM, CLIP_EPS, ENTROPY_COEF, GAE_LAMBDA, GAMMA, MAX_GRAD_NORM, MODEL_PATH, N_EPOCHS, N_STEPS
from config.t4_optimized_config import get_t4_config, setup_t4_optimization


class T4OptimizedPPOAgent:
    """T4x2 optimized PPO agent with increased batch sizes and tuned hyperparameters."""
    
    def __init__(self, agent_type="stock", device=None):
        self.agent_type = agent_type
        
        # Setup T4 optimization
        setup_t4_optimization()
        
        # Get optimized configuration
        self.config = get_t4_config(f"{agent_type}_training")
        
        # Device setup
        if device is None:
            self.device = self.config["device"]
        else:
            self.device = device
            
        print(f"[T4PPO] Initializing {agent_type} agent on {self.device}")
        print(f"  • Batch size: {self.config['batch_size']}")
        print(f"  • Learning rate: {self.config['learning_rate']}")
        print(f"  • Mixed precision: {self.config.get('mixed_precision', True)}")
        
        # Initialize network
        self.network = DualBranchActorCritic().to(self.device)
        
        # Initialize rollout buffer with larger batch size
        self.rollout_buffer = RolloutBuffer(
            n_steps=N_STEPS,
            device=self.device
        )
        
        # Optimizer with reduced learning rate
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.network.stock_parameters(), "lr": self.config["learning_rate"]},
                {"params": self.network.crypto_parameters(), "lr": self.config["learning_rate"] * 0.7},
                {"params": self.network.shared_parameters(), "lr": self.config["learning_rate"]}
            ],
            eps=1e-5
        )
        
        # Mixed precision scaler
        self.use_amp = self.config.get("mixed_precision", True)
        if self.use_amp:
            self.scaler = GradScaler()
        
        # Training parameters
        self.clip_eps = CLIP_EPS
        self.entropy_coef = ENTROPY_COEF
        self.value_coef = 0.5
        self.max_grad_norm = MAX_GRAD_NORM
        self.n_epochs = self.config.get("n_epochs", N_EPOCHS)
        
        # Model compilation (PyTorch 2.0+)
        if self.config.get("compile_model", False):
            try:
                self.network = torch.compile(self.network)
                print(f"  • Model compiled: Yes")
            except:
                print(f"  • Model compiled: No (not supported)")
        
        # Training statistics
        self.update_count = 0
        self.total_steps = 0
    
    def collect_rollouts(self, env, n_steps=N_STEPS):
        """Collect rollouts with optimized batch processing."""
        
        self.network.train()
        episode_rewards = []
        
        # Reset environment
        obs = env.reset()
        done = False
        
        for step in range(n_steps):
            # Get action from network
            with autocast(enabled=self.use_amp):
                action_logits, value = self.network(obs)
                
                # Sample action
                dist = torch.distributions.Categorical(logits=action_logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)
            
            # Take environment step
            next_obs, reward, done, info = env.step(action.cpu().numpy())
            
            # Store in buffer
            self.rollout_buffer.add(
                obs=obs,
                action=action,
                reward=torch.tensor(reward, dtype=torch.float32, device=self.device),
                done=torch.tensor(done, dtype=torch.float32, device=self.device),
                value=value,
                log_prob=log_prob
            )
            
            obs = next_obs
            self.total_steps += 1
            
            if done:
                episode_rewards.append(info.get("episode_reward", 0))
                obs = env.reset()
        
        return episode_rewards
    
    def update(self):
        """Update policy with optimized batch processing."""
        
        # Get batch data
        with torch.no_grad():
            advantages, returns = self.rollout_buffer.compute_returns_and_advantages()
        
        batch_data = self.rollout_buffer.get_batch()
        
        # Training epochs with larger batches
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy_loss = 0
        
        for epoch in range(self.n_epochs):
            # Process in larger batches
            batch_size = self.config["batch_size"]
            n_batches = len(batch_data["obs"]) // batch_size
            
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = start_idx + batch_size
                
                batch_obs = batch_data["obs"][start_idx:end_idx]
                batch_actions = batch_data["actions"][start_idx:end_idx]
                batch_old_log_probs = batch_data["log_probs"][start_idx:end_idx]
                batch_advantages = advantages[start_idx:end_idx]
                batch_returns = returns[start_idx:end_idx]
                batch_old_values = batch_data["values"][start_idx:end_idx]
                
                # Forward pass with mixed precision
                with autocast(enabled=self.use_amp):
                    action_logits, values = self.network(batch_obs)
                    
                    # Calculate policy loss
                    dist = torch.distributions.Categorical(logits=action_logits)
                    new_log_probs = dist.log_prob(batch_actions)
                    entropy = dist.entropy().mean()
                    
                    # Calculate ratio
                    ratio = torch.exp(new_log_probs - batch_old_log_probs)
                    
                    # Clipped surrogate loss
                    surr1 = ratio * batch_advantages
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * batch_advantages
                    policy_loss = -torch.min(surr1, surr2).mean()
                    
                    # Value loss
                    value_loss = F.mse_loss(values.squeeze(), batch_returns)
                    
                    # Total loss
                    loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # Backward pass with gradient scaling
                self.optimizer.zero_grad()
                
                if self.use_amp:
                    self.scaler.scale(loss).backward()
                    
                    # Gradient clipping
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                
                # Accumulate losses
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy.item()
        
        # Clear buffer
        self.rollout_buffer.clear()
        self.update_count += 1
        
        # Return average losses
        n_total_batches = (len(batch_data["obs"]) // batch_size) * self.n_epochs
        return {
            "policy_loss": total_policy_loss / n_total_batches,
            "value_loss": total_value_loss / n_total_batches,
            "entropy_loss": total_entropy_loss / n_total_batches,
            "update_count": self.update_count
        }
    
    def save_model(self, path):
        """Save model with optimization metadata."""
        
        save_data = {
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "update_count": self.update_count,
            "total_steps": self.total_steps,
            "agent_type": self.agent_type
        }
        
        if self.use_amp:
            save_data["scaler_state_dict"] = self.scaler.state_dict()
        
        torch.save(save_data, path)
        print(f"[T4PPO] Model saved to {path}")
    
    def load_model(self, path):
        """Load model with optimization metadata."""
        
        save_data = torch.load(path, map_location=self.device)
        
        self.network.load_state_dict(save_data["model_state_dict"])
        self.optimizer.load_state_dict(save_data["optimizer_state_dict"])
        
        if self.use_amp and "scaler_state_dict" in save_data:
            self.scaler.load_state_dict(save_data["scaler_state_dict"])
        
        self.update_count = save_data.get("update_count", 0)
        self.total_steps = save_data.get("total_steps", 0)
        self.agent_type = save_data.get("agent_type", self.agent_type)
        
        print(f"[T4PPO] Model loaded from {path}")
        print(f"  • Update count: {self.update_count}")
        print(f"  • Total steps: {self.total_steps}")
    
    def get_action(self, obs):
        """Get action from network."""
        
        self.network.eval()
        
        with torch.no_grad():
            with autocast(enabled=self.use_amp):
                action_logits, value = self.network(obs)
                
                # Sample action
                dist = torch.distributions.Categorical(logits=action_logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)
        
        return action, log_prob, value
    
    def get_performance_stats(self):
        """Get performance statistics."""
        
        return {
            "agent_type": self.agent_type,
            "device": self.device,
            "batch_size": self.config["batch_size"],
            "learning_rate": self.config["learning_rate"],
            "update_count": self.update_count,
            "total_steps": self.total_steps,
            "mixed_precision": self.use_amp,
            "memory_usage": self.get_memory_usage()
        }
    
    def get_memory_usage(self):
        """Get current memory usage."""
        
        if "cuda" in self.device:
            memory_allocated = torch.cuda.memory_allocated(self.device) / 1e9
            memory_reserved = torch.cuda.memory_reserved(self.device) / 1e9
            memory_total = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            
            return {
                "allocated_gb": memory_allocated,
                "reserved_gb": memory_reserved,
                "total_gb": memory_total,
                "utilization_percent": (memory_allocated / memory_total) * 100
            }
        else:
            return {"cpu": True}


def create_t4_optimized_agent(agent_type="stock", device=None):
    """Create a T4 optimized PPO agent."""
    
    return T4OptimizedPPOAgent(agent_type=agent_type, device=device)


if __name__ == "__main__":
    # Test T4 optimized agent
    print("🚀 Testing T4 Optimized PPO Agent")
    print("=" * 50)
    
    # Create stock agent
    stock_agent = create_t4_optimized_agent("stock")
    print("\nStock Agent Stats:")
    stats = stock_agent.get_performance_stats()
    for key, value in stats.items():
        print(f"  • {key}: {value}")
    
    # Create crypto agent  
    crypto_agent = create_t4_optimized_agent("crypto")
    print("\nCrypto Agent Stats:")
    stats = crypto_agent.get_performance_stats()
    for key, value in stats.items():
        print(f"  • {key}: {value}")
    
    print("\n✅ T4 Optimized PPO Agent test completed!")
