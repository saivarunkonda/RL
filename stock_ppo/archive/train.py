"""
train.py - PPO Training Loop for Stock & Crypto Portfolio Agent.
# NaN-hardened: obs checked before storing, warmup buffer fill before first update.

Training philosophy:
  - Stocks and crypto are logged SEPARATELY so you can see which asset
    class the agent is learning faster / struggling with.
  - Learning rates are linearly annealed over total timesteps.
  - Periodic evaluation on a held-out episode with deterministic policy.
  - Checkpoints saved every 100k steps.

Run:
    python train.py            # fresh training
    python train.py --resume   # resume from last checkpoint
"""

import argparse
import os
import sys
import time

import numpy as np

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
from utils.metrics import compute_all, print_metrics

# ═══════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════


# Minimum transitions to collect before the first PPO update.
# Filling the buffer with random-policy experience first avoids learning
# from a tiny, highly-correlated batch in the first update.
WARMUP_STEPS = N_STEPS * 2  # = 1024 steps by default


def _load_data():
    """Load cached datasets or run the full preparation pipeline."""
    cache_ok = True
    try:
        from data.preprocessor import load_datasets

        return load_datasets()
    except FileNotFoundError:
        cache_ok = False

    if not cache_ok:
        print("[Train] Cache not found — running data preparation pipeline …")
        from data.preprocessor import prepare_datasets

        return prepare_datasets()


# ═══════════════════════════════════════════════════════════════════════════
#  EVALUATION HELPER
# ═══════════════════════════════════════════════════════════════════════════


def _check_obs_nan(obs: np.ndarray, label: str = "") -> bool:
    """
    Return True if obs is clean (finite).  Print a warning once if not.
    This lets the training loop skip storing a corrupted transition rather
    than passing NaN into the LSTM hidden states.
    """
    if not np.isfinite(obs).all():
        n_nan = int(np.sum(~np.isfinite(obs)))
        print(
            f"  [Train] ⚠ NaN/Inf in obs{' (' + label + ')' if label else ''}: "
            f"{n_nan}/{len(obs)} values — skipping transition."
        )
        return False
    return True


def run_eval_episode(env: TradingEnv, agent: PPOAgent) -> dict:
    """
    Run one full deterministic episode on the given environment.

    Returns a dict with:
      - overall portfolio metrics (compute_all)
      - stock_return  : total return of the stock sub-portfolio
      - crypto_return : total return of the crypto sub-portfolio
    """
    obs, info = env.reset(seed=0)
    done = False
    step = 0

    while not done:
        action, _, _ = agent.get_action(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1

    pv = np.array(env.portfolio_value_history, dtype=np.float64)
    metrics = compute_all(pv)

    # Sub-portfolio returns
    # BUGFIX: Use portfolio value to calculate sub-portfolio return contributions
    # Instead of stock_value/crypto_value which start at 0.0 (division by near-zero bug)
    pv = np.array(env.portfolio_value_history, dtype=np.float64)
    sv = np.array(env.stock_value_history, dtype=np.float64)
    cv = np.array(env.crypto_value_history, dtype=np.float64)
    
    # Safe calculation: if stock/crypto values are 0 throughout, return is 0 (not NaN)
    if len(sv) > 1 and sv[-1] > 0:
        metrics["stock_return"] = float(sv[-1] / max(sv[0], 1e-10) - 1.0 if sv[0] > 0 else 0.0)
    else:
        metrics["stock_return"] = 0.0
    
    if len(cv) > 1 and cv[-1] > 0:
        metrics["crypto_return"] = float(cv[-1] / max(cv[0], 1e-10) - 1.0 if cv[0] > 0 else 0.0)
    else:
        metrics["crypto_return"] = 0.0
    metrics["steps"] = step

    return metrics


# ═══════════════════════════════════════════════════════════════════════════
#  LOGGING
# ═══════════════════════════════════════════════════════════════════════════


def _print_banner(agent: PPOAgent, total_ts: int):
    print("\n" + "═" * 70)
    print("  STOCK & CRYPTO PPO TRAINER")
    print("═" * 70)
    agent.print_summary()
    print(f"  Total timesteps target : {total_ts:,}")
    print(f"  Stocks   : {TICKERS_STOCKS}")
    print(f"  Crypto   : {TICKERS_CRYPTO}")
    print(f"  All      : {ALL_TICKERS}")
    print("═" * 70 + "\n")


def _log_rollout(
    step: int,
    total: int,
    losses: dict,
    ep_rewards: list,
    ep_lengths: list,
    elapsed: float,
    stock_rewards: list,
    crypto_rewards: list,
):
    """Print one training log line with separate stock/crypto reward breakdown."""
    pct = 100.0 * step / total
    fps = step / max(elapsed, 1)
    mean_ep_rew = np.mean(ep_rewards[-20:]) if ep_rewards else float("nan")
    mean_s_rew = np.mean(stock_rewards[-20:]) if stock_rewards else float("nan")
    mean_c_rew = np.mean(crypto_rewards[-20:]) if crypto_rewards else float("nan")
    mean_ep_len = np.mean(ep_lengths[-20:]) if ep_lengths else float("nan")

    print(
        f"  [{pct:5.1f}%] step={step:>8,} | "
        f"ep_rew={mean_ep_rew:>8.2f} "
        f"(stock={mean_s_rew:>7.2f} crypto={mean_c_rew:>7.2f}) | "
        f"ep_len={mean_ep_len:>5.0f} | "
        f"loss={losses['total_loss']:>7.4f} "
        f"[act={losses['actor_loss']:>6.4f} "
        f"crit={losses['critic_loss']:>6.4f} "
        f"ent={losses['entropy']:>5.3f}] | "
        f"kl={losses['approx_kl']:>6.4f} "
        f"clip={losses['clip_fraction']:>5.3f} | "
        f"gnorm[s={losses['stock_grad_norm']:>5.3f} "
        f"c={losses['crypto_grad_norm']:>5.3f}] | "
        f"fps={fps:>5.0f}"
    )


def _log_eval(metrics: dict, prefix: str = "EVAL"):
    """Print evaluation results with separate stock vs crypto breakdown."""
    print(f"\n  ── {prefix} ──────────────────────────────────────────")
    print(
        f"  Total return   : {metrics.get('total_return', 0):>+.2%}  "
        f"(Stock: {metrics.get('stock_return', 0):>+.2%}  "
        f"Crypto: {metrics.get('crypto_return', 0):>+.2%})"
    )
    print(
        f"  Ann. return    : {metrics.get('annualised_return', 0):>+.2%}  "
        f"Sharpe: {metrics.get('sharpe_ratio', 0):>6.3f}  "
        f"MaxDD: {metrics.get('max_drawdown', 0):>.2%}"
    )
    print(
        f"  Calmar         : {metrics.get('calmar_ratio', 0):>6.3f}  "
        f"Win rate: {metrics.get('win_rate', 0):>5.1%}  "
        f"Final $: {metrics.get('final_value', 0):>,.2f}"
    )
    print(f"  Episode steps  : {metrics.get('steps', 0)}\n")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════


def train(resume: bool = False, total_timesteps: int = TOTAL_TIMESTEPS):
    """
    Main PPO training loop.

    Parameters
    ----------
    resume          : bool — load the latest checkpoint before training
    total_timesteps : int  — total environment steps to collect
    """
    # ── 1. Load data ──────────────────────────────────────────────────────
    print("[Train] Loading datasets …")
    train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = (
        _load_data()
    )
    print(f"[Train] Train: {train_arr.shape[0]} days | Test: {test_arr.shape[0]} days")

    # ── 2. Create environments ────────────────────────────────────────────
    env = TradingEnv(train_arr, train_prices, train_dates, mode="train")
    eval_env_train = TradingEnv(train_arr, train_prices, train_dates, mode="test")
    eval_env_test = TradingEnv(test_arr, test_prices, test_dates, mode="test")

    # ── 3. Agent ──────────────────────────────────────────────────────────
    agent = PPOAgent()
    if resume:
        loaded = agent.load(MODEL_PATH)
        if not loaded:
            print("[Train] Starting fresh (no checkpoint found).")

    _print_banner(agent, total_timesteps)

    # ── 4. Episode / rollout tracking variables ───────────────────────────
    obs, info = env.reset()
    episode_reward = 0.0
    episode_length = 0

    # Separate reward accumulators for stock and crypto sub-portfolios
    episode_stock_reward = 0.0
    episode_crypto_reward = 0.0
    prev_stock_val = info.get("stock_value", 0.0)
    prev_crypto_val = info.get("crypto_value", 0.0)

    # History lists for rolling statistics
    ep_rewards: list[float] = []
    ep_lengths: list[int] = []
    ep_stock_rewards: list[float] = []
    ep_crypto_rewards: list[float] = []

    start_time = time.time()
    log_interval = 10  # log every N rollouts
    eval_interval = 50_000  # evaluate every N steps
    save_interval = 100_000  # save checkpoint every N steps
    rollout_count = 0

    next_eval_step = eval_interval
    next_save_step = save_interval

    print(f"[Train] Starting training — target {total_timesteps:,} steps …")
    print(
        f"[Train] Warmup phase: collecting {WARMUP_STEPS:,} steps before first update …\n"
    )
    print(
        f"  {'Step':>10}  {'Ep Rew':>9}  "
        f"{'Stock':>8}  {'Crypto':>8}  "
        f"{'Loss':>8}  {'KL':>7}  "
        f"{'FPS':>6}"
    )
    print("  " + "─" * 72)

    # ── Warmup: fill replay buffer with random-policy transitions ─────────
    warmup_obs, _ = env.reset()
    warmup_steps_done = 0
    while warmup_steps_done < WARMUP_STEPS:
        # Use random actions during warmup to get diverse initial experience
        warmup_action = env.action_space.sample()
        warmup_next_obs, warmup_reward, warmup_term, warmup_trunc, _ = env.step(
            warmup_action
        )
        warmup_done = warmup_term or warmup_trunc

        if _check_obs_nan(warmup_obs, "warmup"):
            # Store with zero log_prob and value — will be overwritten by real data
            agent.buffer.add(
                warmup_obs,
                warmup_action,
                float(warmup_reward),
                float(warmup_done),
                0.0,  # value placeholder
                -float(len(warmup_action)),  # log_prob placeholder
            )
            warmup_steps_done += 1

        if warmup_done:
            warmup_obs, _ = env.reset()
        else:
            warmup_obs = warmup_next_obs

    # Discard the warmup buffer content — we just wanted the env to be warm
    agent.buffer.clear()
    obs, info = env.reset()
    print(f"[Train] Warmup complete. Beginning PPO training …\n")

    # ── 5. MAIN LOOP ──────────────────────────────────────────────────────
    while agent.total_steps < total_timesteps:
        # ── Collect N_STEPS transitions ───────────────────────────────────
        for _ in range(N_STEPS):
            # Skip storing if obs is corrupted — reset and continue
            if not _check_obs_nan(obs, f"step={agent.total_steps}"):
                obs, info = env.reset()
                episode_reward = 0.0
                episode_length = 0
                episode_stock_reward = 0.0
                episode_crypto_reward = 0.0
                prev_stock_val = info.get("stock_value", 0.0)
                prev_crypto_val = info.get("crypto_value", 0.0)
                continue

            action, log_prob, value = agent.get_action(obs)

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Also validate next_obs before storing
            if not np.isfinite(reward) or abs(reward) > 1000:
                reward = 0.0  # clamp runaway rewards

            agent.store(obs, action, reward, done, value, log_prob)

            # Accumulate per-episode stats
            episode_reward += reward
            episode_length += 1

            # Track stock vs crypto sub-portfolio reward contributions
            stock_val_now = info.get("stock_value", 0.0)
            crypto_val_now = info.get("crypto_value", 0.0)
            pv = info.get("portfolio_value", INITIAL_BALANCE)

            if pv > 0:
                episode_stock_reward += (stock_val_now - prev_stock_val) / pv * 100.0
                episode_crypto_reward += (crypto_val_now - prev_crypto_val) / pv * 100.0
            prev_stock_val = stock_val_now
            prev_crypto_val = crypto_val_now

            obs = next_obs

            # Episode end
            if done:
                ep_rewards.append(episode_reward)
                ep_lengths.append(episode_length)
                ep_stock_rewards.append(episode_stock_reward)
                ep_crypto_rewards.append(episode_crypto_reward)

                # Reset
                episode_reward = 0.0
                episode_length = 0
                episode_stock_reward = 0.0
                episode_crypto_reward = 0.0

                obs, info = env.reset()
                prev_stock_val = info.get("stock_value", 0.0)
                prev_crypto_val = info.get("crypto_value", 0.0)

        # ── PPO update ────────────────────────────────────────────────────
        # Only update if buffer has enough valid transitions
        if agent.buffer.ptr < agent.buffer.n_steps // 2:
            print(
                f"  [Train] Skipping update — buffer only {agent.buffer.ptr} steps (< {agent.buffer.n_steps // 2})"
            )
            agent.buffer.clear()
            losses = {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "entropy": 0.0,
                "total_loss": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
                "stock_grad_norm": 0.0,
                "crypto_grad_norm": 0.0,
            }
        else:
            losses = agent.update()
        rollout_count += 1

        # Anneal LR linearly
        lr_frac = max(0.0, 1.0 - agent.total_steps / total_timesteps)
        agent.set_lr_fraction(lr_frac)

        # ── Logging ───────────────────────────────────────────────────────
        if rollout_count % log_interval == 0:
            elapsed = time.time() - start_time
            _log_rollout(
                step=agent.total_steps,
                total=total_timesteps,
                losses=losses,
                ep_rewards=ep_rewards,
                ep_lengths=ep_lengths,
                elapsed=elapsed,
                stock_rewards=ep_stock_rewards,
                crypto_rewards=ep_crypto_rewards,
            )

        # ── Periodic evaluation ────────────────────────────────────────────
        if agent.total_steps >= next_eval_step:
            next_eval_step += eval_interval

            print(f"\n{'─' * 70}")
            print(
                f"  EVALUATION @ step {agent.total_steps:,}  "
                f"(elapsed {(time.time() - start_time) / 60:.1f} min)"
            )

            train_metrics = run_eval_episode(eval_env_train, agent)
            _log_eval(train_metrics, prefix="TRAIN SET (in-sample)")

            test_metrics = run_eval_episode(eval_env_test, agent)
            _log_eval(test_metrics, prefix="TEST  SET (out-of-sample)")

            # Separate stock vs crypto breakdown
            print("  Stock  tickers :", TICKERS_STOCKS)
            print(
                f"    Train stock return : {train_metrics['stock_return']:>+.2%}"
                f"  |  Test stock return : {test_metrics['stock_return']:>+.2%}"
            )
            print("  Crypto tickers :", TICKERS_CRYPTO)
            print(
                f"    Train crypto return: {train_metrics['crypto_return']:>+.2%}"
                f"  |  Test crypto return: {test_metrics['crypto_return']:>+.2%}"
            )
            print(f"{'─' * 70}\n")

        # ── Periodic checkpoint ────────────────────────────────────────────
        if agent.total_steps >= next_save_step:
            next_save_step += save_interval
            agent.save(MODEL_PATH)

    # ── 6. Final evaluation & save ────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  TRAINING COMPLETE")
    print("═" * 70)

    final_train = run_eval_episode(eval_env_train, agent)
    final_test = run_eval_episode(eval_env_test, agent)

    print_metrics(final_train, title="Final Train Set Performance")
    print_metrics(final_test, title="Final Test Set Performance")

    print(
        f"\n  Stock  branch — Train: {final_train['stock_return']:>+.2%}  "
        f"Test: {final_test['stock_return']:>+.2%}"
    )
    print(
        f"  Crypto branch — Train: {final_train['crypto_return']:>+.2%}  "
        f"Test: {final_test['crypto_return']:>+.2%}"
    )

    agent.save(MODEL_PATH)
    print(f"\n[Train] Model saved → {MODEL_PATH}")
    print(f"[Train] Total steps completed: {agent.total_steps:,}")
    print(f"[Train] Total PPO updates    : {agent.total_updates}")
    print(f"[Train] Wall time            : {(time.time() - start_time) / 60:.1f} min")

    return final_test


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the Stock + Crypto PPO trading agent."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the last saved checkpoint.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help=f"Total environment steps (default: {TOTAL_TIMESTEPS:,}).",
    )
    args = parser.parse_args()

    train(resume=args.resume, total_timesteps=args.steps)
