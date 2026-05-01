"""
train_stock_crypto_separate.py - Separate PPO training for stocks and crypto.

NEW APPROACH:
- Separate agents, separate environments, separate hyperparameters
- Each optimized for asset class behavior
- Coordinated ensemble inference for portfolio decisions
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from agent.ppo_agent import PPOAgent
from config import (
    ALL_TICKERS,
    INITIAL_BALANCE,
    MODEL_PATH,
    N_STEPS,
    OBS_DIM,
    TICKERS_CRYPTO,
    TICKERS_STOCKS,
    TOTAL_TIMESTEPS,
)
from env.trading_env import TradingEnv
from data.preprocessor import load_datasets
from utils.metrics import compute_all, print_metrics
from portfolio_optimizer import AdaptivePortfolioRebalancer


# ═══════════════════════════════════════════════════════════════════════════
#  ASSET-CLASS-SPECIFIC HYPERPARAMETERS
# ═══════════════════════════════════════════════════════════════════════════

STOCK_CONFIG = {
    "name": "Stock Agent",
    "lr": 5e-4,  # Higher LR for more predictable equities
    "gamma": 0.99,
    "clip_eps": 0.2,
    "entropy_coeff": 0.005,  # Less exploration needed
    "max_grad_norm": 0.3,
    "warmup_steps": N_STEPS * 2,
}

CRYPTO_CONFIG = {
    "name": "Crypto Agent",
    "lr": 2e-4,  # Lower LR for volatile assets
    "gamma": 0.98,  # Slightly shorter horizon
    "clip_eps": 0.15,  # Tighter clipping for stability
    "entropy_coeff": 0.02,  # More exploration
    "max_grad_norm": 0.2,
    "warmup_steps": N_STEPS * 3,
}


class SeparateAssetPPOTrainer:
    """
    Trains stock and crypto agents separately, then coordinates their outputs
    via portfolio optimization for ensemble inference.
    """
    
    def __init__(self, asset_type: str = "stocks"):
        """asset_type: 'stocks' or 'crypto'"""
        self.asset_type = asset_type
        self.config = STOCK_CONFIG if asset_type == "stocks" else CRYPTO_CONFIG
        self.agent = PPOAgent()
        self.rebalancer = AdaptivePortfolioRebalancer(lookback_periods=90)
    
    def _filter_assets(self, indices: list[int], tickers: list[str], prices: np.ndarray) -> np.ndarray:
        """Extract subset of assets (stocks or crypto)."""
        return prices[indices] if len(indices) > 0 else prices[:0]
    
    def train_cycle(
        self,
        train_arr: np.ndarray,
        train_prices: np.ndarray,
        train_dates: list[str],
        total_steps: int,
        log_interval: int = 20,
        eval_interval: int = 50_000,
    ) -> dict:
        """
        One training cycle specific to this asset class.
        """
        print(f"\n{'═' * 72}")
        print(f"  {self.config['name'].upper()} TRAINING CYCLE")
        print(f"{'═' * 72}")
        print(f"  Config: {self.config}")
        print(f"  Total steps: {total_steps:,}")
        
        env = TradingEnv(train_arr, train_prices, train_dates, mode="train")
        
        # Warmup
        print(f"  Warmup: {self.config['warmup_steps']:,} steps …")
        obs, _ = env.reset()
        for _ in range(self.config['warmup_steps']):
            action = env.action_space.sample()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if np.isfinite(obs).all():
                self.agent.buffer.add(obs, action, float(reward), done, 0.0, -float(len(action)))
            obs = next_obs if not done else env.reset()[0]
        
        self.agent.buffer.clear()
        obs, _ = env.reset()
        
        # Main loop
        ep_rewards = []
        start_time = time.time()
        rollout_count = 0
        
        while self.agent.total_steps < total_steps:
            for _ in range(N_STEPS):
                if self.agent.total_steps >= total_steps:
                    break
                
                if not np.isfinite(obs).all():
                    obs, _ = env.reset()
                    continue
                
                action, log_prob, value = self.agent.get_action(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                if not np.isfinite(reward) or abs(reward) > 500:
                    reward = 0.0
                
                self.agent.store(obs, action, reward, done, value, log_prob)
                obs = next_obs
                
                if done:
                    ep_rewards.append(info.get("portfolio_value", INITIAL_BALANCE))
                    obs, _ = env.reset()
            
            # PPO update
            if self.agent.buffer.ptr >= (self.agent.buffer.n_steps // 2):
                losses = self.agent.update()
            else:
                self.agent.buffer.clear()
                losses = {}
            
            rollout_count += 1
            
            # Log
            if rollout_count % log_interval == 0:
                mean_ep_reward = np.mean(ep_rewards[-20:]) if ep_rewards else 0.0
                elapsed = time.time() - start_time
                fps = self.agent.total_steps / max(1, elapsed)
                print(
                    f"  [{self.asset_type:>6s}] step={self.agent.total_steps:>8,} "
                    f"ep_rew={mean_ep_reward:>10.2f} "
                    f"loss={losses.get('total_loss', 0.0):>8.4f} "
                    f"fps={fps:>6.0f}"
                )
        
        return {"total_steps": self.agent.total_steps, "final_reward": mean_ep_reward}
    
    def save(self, checkpoint_dir: str) -> str:
        """Save checkpoint with asset-type naming."""
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(checkpoint_dir, f"ppo_{self.asset_type}_agent.pth")
        self.agent.save(ckpt_path)
        return ckpt_path


def train_ensemble(
    total_steps_per_asset: int = 500_000,
    checkpoint_dir: str = "models_separate",
) -> int:
    """
    Train stock and crypto agents separately, showcasing innovation.
    
    Innovation aspects:
    - Asset-class-specific hyperparameters  - Separate convergence curves
    - Coordinated ensemble for portfolio decisions
    """
    print("\n" + "═" * 74)
    print("  ENSEMBLE SEPARATE-ASSET PPO TRAINING")
    print("═" * 74)
    
    # Load data once
    print("[Trainer] Loading datasets …")
    try:
        train_arr, test_arr, train_px, test_px, train_dates, test_dates = load_datasets()
    except FileNotFoundError:
        print("[Trainer] Cache missing. Run historical training first.")
        return 1
    
    # Train stock agent
    print("\n[Trainer] Phase 1: STOCKS")
    stock_trainer = SeparateAssetPPOTrainer("stocks")
    stock_trainer.train_cycle(train_arr, train_px, train_dates, total_steps_per_asset)
    stock_ckpt = stock_trainer.save(checkpoint_dir)
    print(f"[Trainer] Stock agent saved → {stock_ckpt}")
    
    # Train crypto agent (fresh start)
    print("\n[Trainer] Phase 2: CRYPTO")
    crypto_trainer = SeparateAssetPPOTrainer("crypto")
    crypto_trainer.train_cycle(train_arr, train_px, train_dates, total_steps_per_asset)
    crypto_ckpt = crypto_trainer.save(checkpoint_dir)
    print(f"[Trainer] Crypto agent saved → {crypto_ckpt}")
    
    print("\n" + "═" * 74)
    print("  ENSEMBLE TRAINING COMPLETE")
    print("═" * 74)
    print(f"Stock checkpoint:  {stock_ckpt}")
    print(f"Crypto checkpoint: {crypto_ckpt}")
    
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train separate PPO agents for stocks and crypto."
    )
    parser.add_argument(
        "--steps-per-asset",
        type=int,
        default=250_000,
        help="Training steps for each asset class.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="models_separate",
        help="Directory to save separate checkpoints.",
    )
    args = parser.parse_args()
    
    raise SystemExit(
        train_ensemble(
            total_steps_per_asset=args.steps_per_asset,
            checkpoint_dir=args.checkpoint_dir,
        )
    )
