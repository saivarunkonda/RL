"""
live_signal.py - Run PPO inference on the latest downloadable market data.

This is a separate live-data utility and does not modify historical training files.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from agent.ppo_agent import PPOAgent
from config import ALL_TICKERS, MODEL_PATH
from env.trading_env import TradingEnv
from live_data_pipeline import build_live_arrays


def _signal_label(value: float, hold_threshold: float = 0.05) -> str:
    if value > hold_threshold:
        return "BUY"
    if value < -hold_threshold:
        return "SELL"
    return "HOLD"


def run_live_signal(checkpoint: str, history_days: int, deterministic: bool = True) -> int:
    print("\n" + "═" * 68)
    print("  LIVE DATA PPO SIGNAL")
    print("═" * 68)

    feature_arr, raw_prices, dates = build_live_arrays(history_days=history_days)

    env = TradingEnv(feature_arr, raw_prices, dates, mode="test")
    obs, _ = env.reset(seed=42)

    env.current_step = env.end_step
    obs = env._get_obs()

    latest_date = dates[env.current_step]
    latest_prices = raw_prices[env.current_step]

    agent = PPOAgent()
    if not agent.load(checkpoint):
        print(f"[LiveSignal] Checkpoint not found or unreadable: {checkpoint}")
        return 1

    action, _, value = agent.get_action(obs, deterministic=deterministic)
    action = np.asarray(action, dtype=np.float32)

    print(f"\nDate: {latest_date}")
    print(f"Critic value estimate: {value:.4f}")
    print("\nTicker      Price        Action    Signal")
    print("-" * 44)
    for ticker, price, a in zip(ALL_TICKERS, latest_prices, action):
        print(f"{ticker:<10}  {price:>9.2f}   {a:>+7.3f}   {_signal_label(float(a))}")

    print("\nNote: This is model inference only (no order execution).")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run PPO action inference on latest downloaded market data."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=MODEL_PATH,
        help=f"Path to PPO checkpoint (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--history-days",
        type=int,
        default=730,
        help="How many recent calendar days to download before feature building.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy sampling instead of deterministic action mean.",
    )
    args = parser.parse_args()

    raise SystemExit(
        run_live_signal(
            checkpoint=args.checkpoint,
            history_days=args.history_days,
            deterministic=not args.stochastic,
        )
    )
