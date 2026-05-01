"""
master.py - ONE-CLICK ENTRY POINT for the entire trading system.

This orchestrator handles:
  1. DATA LOADING (train/test split, preprocessing)
  2. AGENT TRAINING (separate stocks & crypto agents)
  3. LIVE INFERENCE (real-time trading signals)
  4. PORTFOLIO OPTIMIZATION (risk parity, Sharpe, HRP)
  5. PERFORMANCE REPORTING

Usage:
    python master.py --mode train              # Train agents
    python master.py --mode live               # Get live signals
    python master.py --mode portfolio          # Portfolio allocation
    python master.py --mode evaluate           # Full evaluation
    python master.py --mode all                # Full pipeline (train + eval)

Or just run: python master.py  (defaults to all)
"""

import argparse
import os
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from agent.ppo_agent import PPOAgent
from config import (
    ALL_TICKERS,
    EXT_FACTOR_DIM,
    INITIAL_BALANCE,
    MODEL_DIR,
    N_ASSETS,
    TICKERS_CRYPTO,
    TICKERS_STOCKS,
)
from data.preprocessor import load_datasets, prepare_datasets
from env.trading_env import TradingEnv
from multi_factor_data import build_multifactor_snapshot
from utils.metrics import compute_all, print_metrics

try:
    from accelerate import Accelerator
except Exception:
    Accelerator = None


# ═══════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

CONFIG = {
    "train": {
        "steps_per_asset": 500000,  # Total training steps per agent
        "resume_extend_steps": 200000,  # Extra steps when resumed checkpoint already hit target
        "progress_interval": 2500,  # Print a live progress line every N steps
        "progress_window": 10,      # Keep only the latest N progress lines on screen
        "eval_interval": 50000,     # Evaluate every N steps
        "save_interval": 100000,    # Save checkpoint every N steps
    },
    "live": {
        "history_days": 180,         # Days of history for inference
        "poll_interval": 300,        # Seconds between polls
        "max_runs": 100,             # Max polling iterations
    },
    "portfolio": {
        "method": "risk_parity",     # risk_parity / sharpe / hierarchical_risk_parity
        "lookback_days": 120,        # Days for covariance calculation
    },
}

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models_output")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
STOCK_INDICES = list(range(len(TICKERS_STOCKS)))
CRYPTO_INDICES = list(range(len(TICKERS_STOCKS), len(ALL_TICKERS)))

# ═══════════════════════════════════════════════════════════════════════════
#  1. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════


def load_data(force_rebuild: bool = False):
    """Load and preprocess training/test data."""
    print("[Master] Loading datasets …")
    if force_rebuild:
        print("[Master] Rebuild requested — regenerating datasets from source windows …")
        train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = (
            prepare_datasets()
        )
    else:
        try:
            train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = (
                load_datasets()
            )
        except FileNotFoundError:
            print("[Master] Cache not found. Building datasets …")
            train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = (
                prepare_datasets()
            )
    
    print(
        f"[Master] Loaded — Train: {train_arr.shape}, Test: {test_arr.shape}"
    )
    return {
        "train": {
            "features": train_arr,
            "prices": train_prices,
            "dates": train_dates,
        },
        "test": {
            "features": test_arr,
            "prices": test_prices,
            "dates": test_dates,
        },
    }


# ═══════════════════════════════════════════════════════════════════════════
#  2. TRAINING
# ═══════════════════════════════════════════════════════════════════════════


def _mask_action(action: np.ndarray, active_indices: list[int]) -> np.ndarray:
    masked = np.zeros_like(action, dtype=np.float32)
    masked[active_indices] = action[active_indices]
    return masked


def _render_training_panel(asset_name: str, header: str, lines: list[str]) -> None:
    """Clear the previous training block and redraw the latest lines."""
    # ANSI clear screen + home cursor. Works in most terminals including Kaggle.
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.write(header + "\n")
    sys.stdout.write("-" * len(header) + "\n")
    for line in lines[-CONFIG["train"].get("progress_window", 10) :]:
        sys.stdout.write(line + "\n")
    sys.stdout.write(f"[{asset_name}] showing latest {min(len(lines), CONFIG['train'].get('progress_window', 10))} progress lines\n")
    sys.stdout.flush()


def _train_asset_worker(args: tuple) -> tuple[str, str]:
    """Worker for parallel asset training. Returns (asset_name, checkpoint_path)."""
    (
        asset_name,
        active_indices,
        train_arr,
        train_prices,
        train_dates,
        checkpoint_path,
        resume,
        device_id,
    ) = args

    # Pin this worker to the requested GPU (if any)
    if device_id is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_device(device_id)
        except Exception:
            pass

    device = f"cuda:{device_id}" if device_id is not None else None

    _train_single_asset_agent(
        asset_name=asset_name,
        active_indices=active_indices,
        train_arr=train_arr,
        train_prices=train_prices,
        train_dates=train_dates,
        checkpoint_path=checkpoint_path,
        resume=resume,
        device_override=device,
    )
    return asset_name, checkpoint_path


def _train_single_asset_agent(
    asset_name: str,
    active_indices: list[int],
    train_arr: np.ndarray,
    train_prices: np.ndarray,
    train_dates: list,
    checkpoint_path: str,
    resume: bool,
    device_override=None,
) -> PPOAgent:
    env = TradingEnv(train_arr, train_prices, train_dates, mode="train")
    agent = PPOAgent(device=device_override)
    start_step = 0
    target_steps = int(CONFIG["train"]["steps_per_asset"])

    if resume and os.path.exists(checkpoint_path):
        agent.load(checkpoint_path)
        print(f"[Master] Resumed {asset_name} agent from checkpoint")
        start_step = int(getattr(agent, "total_steps", 0))
        if start_step >= target_steps:
            extend = int(CONFIG["train"].get("resume_extend_steps", 200000))
            target_steps = start_step + max(extend, 1)
            print(
                f"[Master] {asset_name} checkpoint already at target ({start_step:,}). "
                f"Auto-extending target to {target_steps:,} steps."
            )

    print(
        f"[Master] Training {asset_name} agent for "
        f"{target_steps:,} steps …"
    )
    print(
        f"[Master:{asset_name}] warmup: collecting rollout data on {agent.device} …",
        flush=True,
    )

    obs, _ = env.reset()
    step = start_step
    episode_reward = 0.0
    episode_rewards = []
    progress_lines: list[str] = []

    try:
        while step < target_steps:
            action, log_prob, value = agent.get_action(obs)
            masked_action = _mask_action(action, active_indices)

            next_obs, reward, terminated, truncated, _ = env.step(masked_action)
            done = terminated or truncated

            agent.store(obs, masked_action, reward, done, value, log_prob)

            episode_reward += reward
            step += 1

            progress_interval = CONFIG["train"].get("progress_interval", 2500)
            if (
                step == start_step + 1
                or step % progress_interval == 0
            ):
                pct = 100.0 * step / target_steps
                progress_lines.append(
                    f"  [{asset_name:>6s}] step {step:>8,} / {target_steps:,} "
                    f"({pct:5.1f}%) | episode_reward={episode_reward:>8.2f} | "
                    f"buffer={agent.buffer.ptr:>4}/{agent.buffer.n_steps} | device={agent.device}"
                )
                _render_training_panel(
                    asset_name=asset_name,
                    header=f"[Master] Training {asset_name} agent — live progress",
                    lines=progress_lines,
                )

            if agent.buffer_full():
                agent.update()

            if done:
                episode_rewards.append(episode_reward)
                obs, _ = env.reset()
                episode_reward = 0.0

                if step % CONFIG["train"]["eval_interval"] == 0:
                    pct = 100.0 * step / target_steps
                    mean_reward = float(np.mean(episode_rewards[-20:]))
                    progress_lines.append(
                        f"  [{asset_name:>6s}] eval {pct:5.1f}% | step {step:>8,} | mean_reward={mean_reward:>8.2f}"
                    )
                    _render_training_panel(
                        asset_name=asset_name,
                        header=f"[Master] Training {asset_name} agent — live progress",
                        lines=progress_lines,
                    )

                if step % CONFIG["train"]["save_interval"] == 0:
                    os.makedirs(MODELS_DIR, exist_ok=True)
                    agent.save(checkpoint_path)
                    progress_lines.append(f"  ✅ Saved {asset_name} checkpoint at step {step:,}")
                    _render_training_panel(
                        asset_name=asset_name,
                        header=f"[Master] Training {asset_name} agent — live progress",
                        lines=progress_lines,
                    )
            else:
                obs = next_obs
    except KeyboardInterrupt:
        print(f"[Master] Training interrupted for {asset_name}; saving checkpoint …")
    finally:
        os.makedirs(MODELS_DIR, exist_ok=True)
        agent.save(checkpoint_path)
        print(f"✅ {asset_name} checkpoint saved at step {step:,}: {checkpoint_path}")

    print(f"✅ Final {asset_name} model saved: {checkpoint_path}")
    return agent


def train_agents(data: dict, resume: bool = False):
    """Train separate stock and crypto agents by default."""
    print("\n" + "═" * 80)
    print("  TRAINING STOCK & CRYPTO AGENTS (SEPARATE BY DEFAULT)")
    print("═" * 80)

    train_arr = data["train"]["features"]
    train_prices = data["train"]["prices"]
    train_dates = data["train"]["dates"]

    stock_path = os.path.join(MODELS_DIR, "stock_agent.pth")
    crypto_path = os.path.join(MODELS_DIR, "crypto_agent.pth")

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if gpu_count >= 2:
        print(f"[Master] Detected {gpu_count} GPUs — training stocks/crypto in parallel")
        worker_args = [
            (
                "stocks",
                STOCK_INDICES,
                train_arr,
                train_prices,
                train_dates,
                stock_path,
                resume,
                0,
            ),
            (
                "crypto",
                CRYPTO_INDICES,
                train_arr,
                train_prices,
                train_dates,
                crypto_path,
                resume,
                1,
            ),
        ]
        try:
            spawn_ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=2, mp_context=spawn_ctx) as executor:
                results = list(executor.map(_train_asset_worker, worker_args))
            print(f"[Master] Parallel training complete: {results}")
            stock_agent = PPOAgent(device="cuda:0")
            crypto_agent = PPOAgent(device="cuda:1")
            stock_agent.load(stock_path)
            crypto_agent.load(crypto_path)
            return {"stock": stock_agent, "crypto": crypto_agent}
        except Exception as exc:
            print(f"[Master] Parallel multi-GPU failed ({exc.__class__.__name__}); falling back to sequential training.")

    print("[Master] Using single GPU/CPU fallback: training sequentially")
    stock_agent = _train_single_asset_agent(
        asset_name="stocks",
        active_indices=STOCK_INDICES,
        train_arr=train_arr,
        train_prices=train_prices,
        train_dates=train_dates,
        checkpoint_path=stock_path,
        resume=resume,
    )
    crypto_agent = _train_single_asset_agent(
        asset_name="crypto",
        active_indices=CRYPTO_INDICES,
        train_arr=train_arr,
        train_prices=train_prices,
        train_dates=train_dates,
        checkpoint_path=crypto_path,
        resume=resume,
    )

    print("[Master] Separate training complete!")
    return {"stock": stock_agent, "crypto": crypto_agent}


def _combined_action(agent_bundle, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
    """Build one full action vector from separate stock + crypto agents."""
    if isinstance(agent_bundle, dict):
        stock_agent = agent_bundle.get("stock")
        crypto_agent = agent_bundle.get("crypto")

        stock_action, _, _ = stock_agent.get_action(obs, deterministic=deterministic)
        crypto_action, _, _ = crypto_agent.get_action(obs, deterministic=deterministic)

        merged = np.zeros_like(stock_action, dtype=np.float32)
        merged[STOCK_INDICES] = stock_action[STOCK_INDICES]
        merged[CRYPTO_INDICES] = crypto_action[CRYPTO_INDICES]
        return merged

    action, _, _ = agent_bundle.get_action(obs, deterministic=deterministic)
    return action


def _apply_external_factors(action: np.ndarray, factors: dict) -> np.ndarray:
    """Apply a lightweight news/macro bias to model actions."""
    adjusted = action.astype(np.float32).copy()
    sentiment = factors.get("sentiment", {})
    summary = factors.get("summary", {})
    risk_appetite = float(factors.get("macro", {}).get("risk_appetite", 1.0))

    stock_bias = float(summary.get("stock_sentiment", 0.0))
    crypto_bias = float(summary.get("crypto_sentiment", 0.0))

    for i, ticker in enumerate(ALL_TICKERS):
        sent = float(sentiment.get(ticker, 0.0))
        if ticker in TICKERS_STOCKS:
            combined_bias = 0.6 * sent + 0.4 * stock_bias
        else:
            combined_bias = 0.6 * sent + 0.4 * crypto_bias

        adjusted[i] = np.clip(adjusted[i] * risk_appetite + 0.15 * combined_bias, -1.0, 1.0)

    return adjusted


def _obs_with_external_factors(obs: np.ndarray, factors: dict) -> np.ndarray:
    """Inject real-time external factors into the final observation channels."""
    if EXT_FACTOR_DIM <= 0:
        return obs

    out = np.asarray(obs, dtype=np.float32).copy()
    sent = factors.get("sentiment", {})
    summary = factors.get("summary", {})
    macro = factors.get("macro", {})

    stock_sent = float(summary.get("stock_sentiment", 0.0))
    crypto_sent = float(summary.get("crypto_sentiment", 0.0))
    risk_appetite = float(macro.get("risk_appetite", 1.0))

    market_risk_regime = float(np.clip(risk_appetite - 1.0, -1.0, 1.0))

    external = np.array(
        [
            np.clip(stock_sent, -1.0, 1.0),
            np.clip(crypto_sent, -1.0, 1.0),
            market_risk_regime,
        ],
        dtype=np.float32,
    )

    # Blend ticker-level sentiment into class-level channels for extra signal.
    stock_detail = np.mean([float(sent.get(t, 0.0)) for t in TICKERS_STOCKS])
    crypto_detail = np.mean([float(sent.get(t, 0.0)) for t in TICKERS_CRYPTO])
    external[0] = float(np.clip(0.6 * external[0] + 0.4 * stock_detail, -1.0, 1.0))
    external[1] = float(np.clip(0.6 * external[1] + 0.4 * crypto_detail, -1.0, 1.0))

    if EXT_FACTOR_DIM > 3:
        external = np.pad(external, (0, EXT_FACTOR_DIM - 3), mode="constant")
    else:
        external = external[:EXT_FACTOR_DIM]

    out[-EXT_FACTOR_DIM:] = external.astype(np.float32)
    return out


def _model_quality_verdict(metrics: dict) -> tuple[str, bool]:
    """Simple readiness gate for model quality in deployment-style use."""
    total_return = float(metrics.get("total_return", 0.0))
    sharpe = float(metrics.get("sharpe_ratio", 0.0))
    max_dd = float(metrics.get("max_drawdown", 0.0))

    good_return = total_return >= 0.05
    good_sharpe = sharpe >= 0.80
    safe_dd = max_dd >= -0.30

    passed = good_return and good_sharpe and safe_dd
    verdict = (
        "READY" if passed else "NEEDS_TUNING"
    )
    reason = (
        f"return={total_return:+.2%}, sharpe={sharpe:.2f}, maxDD={max_dd:.2%}"
    )
    return f"{verdict} ({reason})", passed


# ═══════════════════════════════════════════════════════════════════════════
#  3. EVALUATION
# ═══════════════════════════════════════════════════════════════════════════


def evaluate_agent(agent, data: dict, label: str = "Test"):
    """Evaluate agent on train/test data."""
    print(f"\n[Master] Evaluating on {label} set …")
    
    eval_arr = data["features"]
    eval_prices = data["prices"]
    eval_dates = data["dates"]
    
    env = TradingEnv(eval_arr, eval_prices, eval_dates, mode="test")
    obs, _ = env.reset()
    done = False
    
    while not done:
        action = _combined_action(agent, obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    
    pv = np.array(env.portfolio_value_history, dtype=np.float64)
    metrics = compute_all(pv)
    verdict, passed = _model_quality_verdict(metrics)
    metrics["quality_verdict"] = verdict
    metrics["quality_passed"] = passed
    
    print(f"\n  {label} Set Results:")
    print_metrics(metrics, f"{label} Performance")
    print(f"  Quality verdict: {verdict}")
    
    return metrics


# ═══════════════════════════════════════════════════════════════════════════
#  4. LIVE INFERENCE
# ═══════════════════════════════════════════════════════════════════════════


def live_signals(agent=None, checkpoint: str = None):
    """Get live trading signals."""
    print("\n" + "═" * 80)
    print("  LIVE TRADING SIGNALS")
    print("═" * 80)
    
    if agent is None:
        stock_ckpt = os.path.join(MODELS_DIR, "stock_agent.pth")
        crypto_ckpt = os.path.join(MODELS_DIR, "crypto_agent.pth")
        if os.path.exists(stock_ckpt) and os.path.exists(crypto_ckpt):
            stock_agent = PPOAgent()
            crypto_agent = PPOAgent()
            if not stock_agent.load(stock_ckpt) or not crypto_agent.load(crypto_ckpt):
                print("[ERROR] Failed loading separate checkpoints!")
                return {}
            agent = {"stock": stock_agent, "crypto": crypto_agent}
        else:
            if checkpoint is None:
                checkpoint = os.path.join(MODELS_DIR, "agent.pth")
            single_agent = PPOAgent()
            if not single_agent.load(checkpoint):
                print("[ERROR] No checkpoint found!")
                return {}
            agent = single_agent
    
    from live_data_pipeline import build_live_arrays
    
    try:
        feature_arr, raw_prices, dates = build_live_arrays(
            CONFIG["live"]["history_days"]
        )
    except Exception as e:
        print(f"[ERROR] Failed to fetch live data: {e}")
        return {}
    
    env = TradingEnv(feature_arr, raw_prices, dates, mode="test")
    obs, _ = env.reset()
    env.current_step = env.end_step
    obs = env._get_obs()
    
    factors = build_multifactor_snapshot()
    obs = _obs_with_external_factors(obs, factors)
    action = _combined_action(agent, obs, deterministic=True)
    action = _apply_external_factors(action, factors)
    
    signals = {}
    for i, ticker in enumerate(ALL_TICKERS):
        action_val = float(action[i])
        if action_val > 0.1:
            signal = "BUY"
        elif action_val < -0.1:
            signal = "SELL"
        else:
            signal = "HOLD"
        signals[ticker] = {"action": action_val, "signal": signal}
    
    print("\n  Live Signals:")
    for ticker, data in signals.items():
        print(f"    {ticker:<10s}: {data['signal']:<4s} (action={data['action']:>+.3f})")
    print(
        f"\n  External factors: stock_sent={factors['summary']['stock_sentiment']:+.3f}, "
        f"crypto_sent={factors['summary']['crypto_sentiment']:+.3f}, "
        f"risk_appetite={factors['macro']['risk_appetite']:.2f}"
    )
    
    return signals


# ═══════════════════════════════════════════════════════════════════════════
#  5. PORTFOLIO OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════


def portfolio_recommendation(agent=None, checkpoint: str = None):
    """Generate optimized portfolio allocation."""
    print("\n" + "═" * 80)
    print("  PORTFOLIO OPTIMIZATION")
    print("═" * 80)
    
    if agent is None:
        stock_ckpt = os.path.join(MODELS_DIR, "stock_agent.pth")
        crypto_ckpt = os.path.join(MODELS_DIR, "crypto_agent.pth")
        if os.path.exists(stock_ckpt) and os.path.exists(crypto_ckpt):
            stock_agent = PPOAgent()
            crypto_agent = PPOAgent()
            if not stock_agent.load(stock_ckpt) or not crypto_agent.load(crypto_ckpt):
                print("[ERROR] Failed loading separate checkpoints!")
                return {}
            agent = {"stock": stock_agent, "crypto": crypto_agent}
        else:
            if checkpoint is None:
                checkpoint = os.path.join(MODELS_DIR, "agent.pth")
            single_agent = PPOAgent()
            if not single_agent.load(checkpoint):
                print("[ERROR] No checkpoint found!")
                return {}
            agent = single_agent
    
    from live_data_pipeline import build_live_arrays
    from portfolio_optimizer import PortfolioOptimizer
    
    try:
        feature_arr, raw_prices, dates = build_live_arrays(730)
    except Exception as e:
        print(f"[ERROR] Failed to fetch live data: {e}")
        return {}
    
    env = TradingEnv(feature_arr, raw_prices, dates, mode="test")
    obs, _ = env.reset()
    env.current_step = env.end_step
    obs = env._get_obs()
    latest_prices = raw_prices[env.current_step]
    
    # Get agent actions + external-factor adjustment
    factors = build_multifactor_snapshot()
    obs = _obs_with_external_factors(obs, factors)
    action = _combined_action(agent, obs, deterministic=True)
    action = _apply_external_factors(action, factors)
    
    # Compute expected returns and covariance
    returns = np.diff(raw_prices, axis=0) / raw_prices[:-1]
    exp_ret = np.mean(returns[-120:], axis=0)
    cov_matrix = np.cov(returns[-120:].T)
    
    # Portfolio optimization
    optimizer = PortfolioOptimizer(exp_ret, cov_matrix)
    
    if CONFIG["portfolio"]["method"] == "risk_parity":
        weights = optimizer.risk_parity()
    elif CONFIG["portfolio"]["method"] == "sharpe":
        weights = optimizer.sharpe_optimal()
    else:
        weights = optimizer.hierarchical_risk_parity()
    
    port_ret, port_vol = optimizer._portfolio_stats(weights)
    port_sharpe = (port_ret - 0.04) / max(port_vol, 1e-6)
    
    print(f"\n  Method: {CONFIG['portfolio']['method']}")
    print(f"  Expected Return: {port_ret:>+.2%}")
    print(f"  Expected Volatility: {port_vol:>6.2%}")
    print(f"  Expected Sharpe: {port_sharpe:>6.3f}")
    print(
        f"  External factors: stock_sent={factors['summary']['stock_sentiment']:+.3f}, "
        f"crypto_sent={factors['summary']['crypto_sentiment']:+.3f}, "
        f"risk_appetite={factors['macro']['risk_appetite']:.2f}"
    )
    print("\n  Asset Allocation:")
    for ticker, weight in zip(ALL_TICKERS, weights):
        if weight > 0.001:
            print(f"    {ticker:<10s}: {weight:>6.1%}")
    
    return {"weights": weights, "return": port_ret, "vol": port_vol, "sharpe": port_sharpe}


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════


def main():
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    parser = argparse.ArgumentParser(
        description="ONE-CLICK Trading System Orchestrator"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["train", "live", "portfolio", "evaluate", "all"],
        help="Mode: train/live/portfolio/evaluate/all",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from checkpoint",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start training from scratch even if checkpoints exist",
    )
    parser.add_argument(
        "--rebuild-data",
        action="store_true",
        help="Rebuild train/test datasets from source data instead of using cache",
    )
    args = parser.parse_args()

    stock_ckpt = os.path.join(MODELS_DIR, "stock_agent.pth")
    crypto_ckpt = os.path.join(MODELS_DIR, "crypto_agent.pth")
    auto_resume = os.path.exists(stock_ckpt) and os.path.exists(crypto_ckpt)
    resume_training = (args.resume or auto_resume) and not args.fresh
    
    # Load data once
    data = load_data(force_rebuild=args.rebuild_data)
    
    if args.mode in ["train", "all"]:
        if resume_training:
            print("[Master] Existing checkpoint found — resuming training automatically")
        elif args.fresh:
            print("[Master] Fresh start requested — ignoring existing checkpoints")
        agent = train_agents(data, resume=resume_training)
    else:
        if os.path.exists(stock_ckpt) and os.path.exists(crypto_ckpt):
            stock_agent = PPOAgent()
            crypto_agent = PPOAgent()
            if not stock_agent.load(stock_ckpt) or not crypto_agent.load(crypto_ckpt):
                print("[ERROR] Failed loading separate checkpoints! Run --mode train.")
                return
            agent = {"stock": stock_agent, "crypto": crypto_agent}
        else:
            agent = PPOAgent()
            chk = os.path.join(MODELS_DIR, "agent.pth")
            if not agent.load(chk):
                print("[ERROR] No checkpoint found! Run with --mode train first.")
                return
    
    if args.mode in ["evaluate", "all"]:
        evaluate_agent(agent, data["train"], "Train")
        evaluate_agent(agent, data["test"], "Test")
    
    if args.mode in ["live", "all"]:
        live_signals(agent)
    
    if args.mode in ["portfolio", "all"]:
        portfolio_recommendation(agent)


if __name__ == "__main__":
    main()
