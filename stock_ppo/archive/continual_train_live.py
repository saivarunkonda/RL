"""
continual_train_live.py - Continual PPO fine-tuning on freshly downloaded data.

Standalone utility:
- does not modify the existing historical training scripts
- loads latest market data via live_data_pipeline
- fine-tunes from an existing checkpoint
- evaluates on a recent holdout window
- saves candidate checkpoint and optionally promotes it
"""

import argparse
import os
import shutil
import time

import numpy as np

from agent.ppo_agent import PPOAgent
from config import LOOKBACK, MODEL_PATH, N_STEPS
from env.trading_env import TradingEnv
from live_data_pipeline import build_live_arrays
from utils.metrics import compute_all

WARMUP_STEPS = N_STEPS * 2


def _eval_episode(env: TradingEnv, agent: PPOAgent) -> dict:
    """Run one deterministic evaluation episode and compute metrics."""
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        action, _, _ = agent.get_action(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    values = np.array(env.portfolio_value_history, dtype=np.float64)
    metrics = compute_all(values)
    return metrics


def _split_train_val(
    feature_arr: np.ndarray,
    raw_prices: np.ndarray,
    dates: list[str],
    val_days: int,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, list[str]]:
    """
    Split recent data into train and validation.

    Validation slice includes LOOKBACK context rows at the front so the
    observation window in test mode is well-formed.
    """
    total_len = len(feature_arr)
    if total_len < (LOOKBACK + val_days + 30):
        raise ValueError(
            f"Not enough rows ({total_len}) for val_days={val_days}. "
            f"Need at least {LOOKBACK + val_days + 30}."
        )

    train_end = total_len - val_days
    val_start = max(0, train_end - LOOKBACK - 1)

    train_feat = feature_arr[:train_end]
    train_prices = raw_prices[:train_end]
    train_dates = dates[:train_end]

    val_feat = feature_arr[val_start:]
    val_prices = raw_prices[val_start:]
    val_dates = dates[val_start:]

    if len(train_feat) <= LOOKBACK + 20:
        raise ValueError("Train split too small after validation cut.")
    if len(val_feat) <= LOOKBACK + 5:
        raise ValueError("Validation split too small. Reduce val_days.")

    return train_feat, train_prices, train_dates, val_feat, val_prices, val_dates


def _warmup_env(env: TradingEnv, agent: PPOAgent) -> None:
    """Collect random transitions to stabilize first updates in a cycle."""
    obs, _ = env.reset()
    filled = 0
    while filled < WARMUP_STEPS:
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        if np.isfinite(obs).all() and np.isfinite(reward):
            agent.buffer.add(
                obs,
                action,
                float(reward),
                float(done),
                0.0,
                -float(len(action)),
            )
            filled += 1

        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs

    agent.buffer.clear()


def _fine_tune(
    agent: PPOAgent,
    env: TradingEnv,
    continue_steps: int,
    log_every_rollouts: int,
) -> None:
    """Run PPO collection/update loop for a limited number of extra steps."""
    start_total_steps = agent.total_steps
    rollout_count = 0
    start_time = time.time()

    obs, _ = env.reset()

    while (agent.total_steps - start_total_steps) < continue_steps:
        for _ in range(N_STEPS):
            progressed = agent.total_steps - start_total_steps
            if progressed >= continue_steps:
                break

            if not np.isfinite(obs).all():
                obs, _ = env.reset()
                continue

            action, log_prob, value = agent.get_action(obs, deterministic=False)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if not np.isfinite(reward) or abs(reward) > 1000:
                reward = 0.0

            agent.store(obs, action, float(reward), done, float(value), float(log_prob))
            obs = next_obs

            if done:
                obs, _ = env.reset()

        if agent.buffer.ptr < (agent.buffer.n_steps // 2):
            agent.buffer.clear()
            losses = {
                "total_loss": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
            }
        else:
            losses = agent.update()

        rollout_count += 1

        progressed = agent.total_steps - start_total_steps
        frac = max(0.0, 1.0 - (progressed / max(1, continue_steps)))
        agent.set_lr_fraction(frac)

        if rollout_count % log_every_rollouts == 0:
            elapsed = time.time() - start_time
            fps = progressed / max(1.0, elapsed)
            print(
                f"  [FineTune] step={progressed:>8,}/{continue_steps:,} "
                f"loss={losses.get('total_loss', 0.0):>8.4f} "
                f"kl={losses.get('approx_kl', 0.0):>7.4f} "
                f"clip={losses.get('clip_fraction', 0.0):>6.3f} "
                f"fps={fps:>6.0f}"
            )


def _is_improved(before: dict, after: dict) -> bool:
    """Promotion criterion: Sharpe first, then total return tie-break."""
    sharpe_before = float(before.get("sharpe_ratio", 0.0))
    sharpe_after = float(after.get("sharpe_ratio", 0.0))

    if sharpe_after > sharpe_before + 1e-6:
        return True
    if abs(sharpe_after - sharpe_before) <= 1e-6:
        return float(after.get("total_return", 0.0)) > float(
            before.get("total_return", 0.0)
        )
    return False


def run_cycle(
    source_ckpt: str,
    candidate_ckpt: str,
    continue_steps: int,
    history_days: int,
    val_days: int,
    log_every_rollouts: int,
    promote: bool,
) -> int:
    print("\n" + "═" * 74)
    print("  CONTINUAL TRAINING CYCLE")
    print("═" * 74)
    print(f"Source checkpoint   : {source_ckpt}")
    print(f"Candidate checkpoint: {candidate_ckpt}")
    print(f"Continue steps      : {continue_steps:,}")
    print(f"History days        : {history_days}")
    print(f"Validation days     : {val_days}")

    if not os.path.exists(source_ckpt):
        print(f"[Continual] Missing source checkpoint: {source_ckpt}")
        return 1

    feature_arr, raw_prices, dates = build_live_arrays(history_days=history_days)
    train_feat, train_px, train_dates, val_feat, val_px, val_dates = _split_train_val(
        feature_arr, raw_prices, dates, val_days=val_days
    )

    train_env = TradingEnv(train_feat, train_px, train_dates, mode="train")
    val_env = TradingEnv(val_feat, val_px, val_dates, mode="test")

    base_agent = PPOAgent()
    if not base_agent.load(source_ckpt):
        print("[Continual] Failed to load base checkpoint.")
        return 1

    before = _eval_episode(val_env, base_agent)
    print(
        f"[Continual] Baseline val: return={before['total_return']:+.2%} "
        f"sharpe={before['sharpe_ratio']:.3f} final=${before['final_value']:,.2f}"
    )

    agent = PPOAgent()
    if not agent.load(source_ckpt):
        print("[Continual] Failed to load checkpoint for fine-tuning.")
        return 1

    print(f"[Continual] Warmup: {WARMUP_STEPS:,} steps …")
    _warmup_env(train_env, agent)

    print("[Continual] Fine-tuning …")
    _fine_tune(
        agent=agent,
        env=train_env,
        continue_steps=continue_steps,
        log_every_rollouts=log_every_rollouts,
    )

    after = _eval_episode(val_env, agent)
    print(
        f"[Continual] Candidate val: return={after['total_return']:+.2%} "
        f"sharpe={after['sharpe_ratio']:.3f} final=${after['final_value']:,.2f}"
    )

    os.makedirs(os.path.dirname(candidate_ckpt), exist_ok=True)
    agent.save(candidate_ckpt)

    if _is_improved(before, after):
        print("[Continual] Candidate improved validation metrics.")
        if promote:
            shutil.copyfile(candidate_ckpt, source_ckpt)
            print(f"[Continual] Promoted candidate -> source checkpoint: {source_ckpt}")
    else:
        print("[Continual] Candidate did not improve; source checkpoint left unchanged.")

    return 0


def run_continual(
    source_ckpt: str,
    candidate_ckpt: str,
    continue_steps: int,
    history_days: int,
    val_days: int,
    cycles: int,
    sleep_seconds: int,
    log_every_rollouts: int,
    promote: bool,
) -> int:
    if cycles < 1:
        raise ValueError("cycles must be >= 1")

    for cycle_idx in range(1, cycles + 1):
        print(f"\n[Continual] Cycle {cycle_idx}/{cycles}")
        code = run_cycle(
            source_ckpt=source_ckpt,
            candidate_ckpt=candidate_ckpt,
            continue_steps=continue_steps,
            history_days=history_days,
            val_days=val_days,
            log_every_rollouts=log_every_rollouts,
            promote=promote,
        )
        if code != 0:
            return code

        if cycle_idx < cycles:
            print(f"[Continual] Sleeping {sleep_seconds} seconds before next cycle …")
            time.sleep(sleep_seconds)

    print("\n[Continual] All cycles complete.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Continual fine-tuning of PPO on freshly downloaded market data."
    )
    parser.add_argument(
        "--source-checkpoint",
        type=str,
        default=MODEL_PATH,
        help=f"Base checkpoint to continue from (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--candidate-checkpoint",
        type=str,
        default=os.path.join(os.path.dirname(MODEL_PATH), "ppo_trader_live_candidate.pth"),
        help="Where to save fine-tuned candidate model.",
    )
    parser.add_argument(
        "--continue-steps",
        type=int,
        default=100_000,
        help="Extra PPO environment steps per cycle.",
    )
    parser.add_argument(
        "--history-days",
        type=int,
        default=900,
        help="Recent calendar days downloaded each cycle.",
    )
    parser.add_argument(
        "--val-days",
        type=int,
        default=126,
        help="Most recent business days used as validation holdout.",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=1,
        help="How many continual cycles to run.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=int,
        default=3600,
        help="Pause between cycles when cycles > 1.",
    )
    parser.add_argument(
        "--log-every-rollouts",
        type=int,
        default=10,
        help="Print fine-tune log every N PPO rollouts.",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="If candidate improves validation, overwrite source checkpoint.",
    )
    args = parser.parse_args()

    raise SystemExit(
        run_continual(
            source_ckpt=args.source_checkpoint,
            candidate_ckpt=args.candidate_checkpoint,
            continue_steps=args.continue_steps,
            history_days=args.history_days,
            val_days=args.val_days,
            cycles=args.cycles,
            sleep_seconds=args.sleep_seconds,
            log_every_rollouts=args.log_every_rollouts,
            promote=args.promote,
        )
    )
