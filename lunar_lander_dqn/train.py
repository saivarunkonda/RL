"""
train.py
--------
Training loop for the Lunar Lander Double Dueling DQN agent.

WHY THE PREVIOUS RUN FAILED (catastrophic forgetting)
------------------------------------------------------
  1. TARGET_UPDATE_STEPS = 1 000  →  hard-copied target every ~5 episodes.
     When the agent started crashing, bad weights were baked into the target
     almost immediately, compounding the damage.

  2. Epsilon decayed per EPISODE (0.997^ep).  At ep 800 ε ≈ 0.09, still
     causing 9 % random moves → crashes → buffer flooded with negatives.

  3. No resume → could not reload the best checkpoint and fine-tune.

FIXES IN THIS VERSION
----------------------
  ✓  Soft (polyak) target update every step  (τ=0.005, default in agent.py)
     — target drifts slowly; a few bad episodes cannot instantly corrupt it.
  ✓  Step-based linear epsilon decay  (not per-episode)
     — ε falls from 1.0 to 0.01 over EPSILON_DECAY_STEPS env steps,
       regardless of episode length, giving a predictable exploration schedule.
  ✓  Resume from BEST checkpoint  (python train.py --resume)
     — loads lunar_lander_dqn_best.pth, caps ε at RESUME_EPSILON,
       halves the learning rate, and runs RESUME_EXTRA_EPISODES more episodes.
  ✓  Buffer doubled to 200 000  (less forgetting of good landing episodes)
  ✓  MIN_BUFFER_SIZE warmup  (no learning until buffer has 10 000 samples)
  ✓  Separate best-avg tracking with auto-save

Run:
    python train.py                  # fresh training
    python train.py --resume         # resume from best checkpoint
"""

import argparse
import os
import shutil

import gymnasium as gym
import numpy as np
from agent import DQNAgent

# ─────────────────────────────────────────────────────────────────────────────
#  HYPERPARAMETERS  (fresh training)
# ─────────────────────────────────────────────────────────────────────────────

MAX_EPISODES = 2_000
MAX_STEPS_PER_EP = 1_000

LEARNING_RATE = 5e-4
GAMMA = 0.99
EPSILON_MIN = 0.01

# Step-based linear epsilon decay  ─────────────────────────────────────
# ε = max(ε_min,  1.0 - step / EPSILON_DECAY_STEPS)
# With ~200 steps/episode × 2000 episodes ≈ 400 000 total steps,
# decaying over 300 000 steps means ε hits 0.01 around episode 1 500.
EPSILON_DECAY_STEPS = 300_000

BUFFER_CAPACITY = 200_000  # doubled — dilutes crash episodes
BATCH_SIZE = 128
TARGET_UPDATE_STEPS = 5_000  # hard-copy interval (only used if tau >= 1.0)
TAU = 0.005  # soft polyak update coefficient (< 1.0 → soft)
HIDDEN_SIZE = 256

MIN_BUFFER_SIZE = 10_000  # don't learn until buffer has this many samples

SOLVE_THRESHOLD = 200.0  # 100-ep rolling avg to declare "solved"
SOLVE_PATIENCE = 3  # consecutive 100-ep windows above threshold
LOG_EVERY = 100  # episodes between console log rows

SAVE_PATH = "lunar_lander_dqn.pth"
BEST_SAVE_PATH = "lunar_lander_dqn_best.pth"

# ─────────────────────────────────────────────────────────────────────────────
#  RESUME HYPERPARAMETERS  (fine-tuning from best checkpoint)
# ─────────────────────────────────────────────────────────────────────────────

RESUME_LR = 1e-4  # halved LR for fine-tuning
RESUME_EPSILON = 0.10  # cap exploration — we already have a good policy
RESUME_EXTRA_EPISODES = 1_000  # episodes to run after resume
RESUME_EPSILON_DECAY_STEPS = 150_000  # decay ε from RESUME_EPSILON → 0.01


# ─────────────────────────────────────────────────────────────────────────────
#  EPSILON SCHEDULE
# ─────────────────────────────────────────────────────────────────────────────


def linear_epsilon(step: int, start: float, decay_steps: int, min_eps: float) -> float:
    """
    Linearly anneal epsilon from `start` to `min_eps` over `decay_steps` steps.

    Unlike per-episode decay, this is independent of episode length — the
    exploration schedule is predictable regardless of how quickly the agent
    terminates each episode.
    """
    fraction = min(1.0, step / max(decay_steps, 1))
    return max(min_eps, start - fraction * (start - min_eps))


# ─────────────────────────────────────────────────────────────────────────────
#  LOGGING HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def _print_header(state_size: int, action_size: int, resume: bool) -> None:
    mode = "RESUME (fine-tuning from best checkpoint)" if resume else "FRESH TRAINING"
    bar = "=" * 70
    print(f"\n{bar}")
    print(f"  Lunar Lander — Double Dueling DQN   [{mode}]")
    print(bar)
    print(f"  Environment     : LunarLander-v3")
    print(f"  State / Actions : {state_size} / {action_size}")
    if resume:
        print(f"  Loading from    : {BEST_SAVE_PATH}")
        print(f"  Extra episodes  : {RESUME_EXTRA_EPISODES}")
        print(f"  Resume LR       : {RESUME_LR}   ε cap: {RESUME_EPSILON}")
    else:
        print(f"  Max episodes    : {MAX_EPISODES:,}")
        print(f"  Learning rate   : {LEARNING_RATE}   γ: {GAMMA}")
        print(f"  Buffer          : {BUFFER_CAPACITY:,}   Batch: {BATCH_SIZE}")
        print(
            f"  ε decay         : linear over {EPSILON_DECAY_STEPS:,} steps → {EPSILON_MIN}"
        )
        print(f"  Target update   : soft polyak  τ={TAU}")
        print(f"  Min buffer fill : {MIN_BUFFER_SIZE:,} samples before first update")
    print(
        f"  Solve target    : avg {SOLVE_THRESHOLD} over last 100 eps × {SOLVE_PATIENCE}"
    )
    print(bar)
    print(
        f"  {'Episode':>8}  {'Avg(100)':>9}  {'Std':>7}  "
        f"{'Min':>8}  {'Max':>7}  {'ε':>6}  {'Loss':>9}  "
        f"{'Steps':>8}  Status"
    )
    print("  " + "─" * 88)


def _solve_badge(avg: float, threshold: float) -> str:
    if avg >= threshold:
        return "✓ SOLVED"
    pct = avg / threshold * 100
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.0f}% of target"


def _print_log_row(
    episode: int,
    max_ep: int,
    rewards: list,
    epsilon: float,
    mean_loss: float,
    step_counter: int,
    threshold: float,
) -> None:
    window = rewards[-100:]
    rolling_avg = float(np.mean(window))
    rolling_std = float(np.std(window))
    rolling_min = float(np.min(window))
    rolling_max = float(np.max(window))
    status = _solve_badge(rolling_avg, threshold)

    print(
        f"  Ep {episode:>5d}/{max_ep} | "
        f"Avg: {rolling_avg:>8.2f} | "
        f"Std: {rolling_std:>7.2f} | "
        f"Min: {rolling_min:>8.2f} | "
        f"Max: {rolling_max:>7.2f} | "
        f"ε: {epsilon:.4f} | "
        f"Loss: {mean_loss:>8.5f} | "
        f"Steps: {step_counter:>8,} | "
        f"{status}"
    )


def _print_summary(
    all_rewards: list,
    best_avg: float,
    threshold: float,
    resume: bool,
) -> None:
    total_eps = len(all_rewards)
    best_ep = float(max(all_rewards))
    worst_ep = float(min(all_rewards))
    final_avg = (
        float(np.mean(all_rewards[-100:]))
        if len(all_rewards) >= 100
        else float(np.mean(all_rewards))
    )
    solved = final_avg >= threshold

    bar = "=" * 60
    print(f"\n{bar}")
    print("  Training Summary")
    print(bar)
    print(f"  Mode                   : {'Resume' if resume else 'Fresh'}")
    print(f"  Total episodes         : {total_eps}")
    print(f"  Best episode reward    : {best_ep:.2f}")
    print(f"  Worst episode reward   : {worst_ep:.2f}")
    print(f"  Final 100-ep avg       : {final_avg:.2f}")
    print(f"  Best 100-ep avg seen   : {best_avg:.2f}   → saved to '{BEST_SAVE_PATH}'")
    print(f"  Solved (avg >= {threshold:.0f})     : {'Yes ✓' if solved else 'No ✗'}")
    print(bar)

    if solved:
        print("\n  🎉  Solved!  Run the simulation to watch it land.\n")
    else:
        gap = threshold - final_avg
        pct = final_avg / threshold * 100
        print(
            f"\n  ⚠️   Not yet solved ({pct:.0f}% of target, gap = {gap:.1f}).\n"
            f"      Try:  python train.py --resume\n"
            f"      Or :  python simulation.py demo  (uses best checkpoint)\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────


def train(resume: bool = False) -> tuple[list[float], list[float]]:
    """
    Train (or resume training) a Double Dueling DQN on LunarLander-v3.

    Parameters
    ----------
    resume : bool
        If True, load the best saved checkpoint and fine-tune.

    Returns
    -------
    rewards : list[float]
    losses  : list[float]
    """

    # ── Environment ──────────────────────────────────────────────────────────
    env = gym.make("LunarLander-v3")
    STATE_SIZE = env.observation_space.shape[0]  # 8
    ACTION_SIZE = env.action_space.n  # 4

    # ── Agent ────────────────────────────────────────────────────────────────
    lr = RESUME_LR if resume else LEARNING_RATE

    agent = DQNAgent(
        state_size=STATE_SIZE,
        action_size=ACTION_SIZE,
        lr=lr,
        gamma=GAMMA,
        epsilon=1.0,  # will be overridden below
        epsilon_decay=0.997,  # kept for compatibility; unused here
        epsilon_min=EPSILON_MIN,
        buffer_capacity=BUFFER_CAPACITY,
        batch_size=BATCH_SIZE,
        target_update_steps=TARGET_UPDATE_STEPS,
        tau=TAU,
        hidden_size=HIDDEN_SIZE,
    )

    # ── Resume: load best checkpoint ─────────────────────────────────────────
    ep_offset = 0  # episodes already completed before this run
    step_offset = 0  # env steps already completed before this run
    eps_start = 1.0
    eps_decay_steps = EPSILON_DECAY_STEPS

    if resume:
        if not os.path.exists(BEST_SAVE_PATH):
            print(
                f"[Train] Best checkpoint '{BEST_SAVE_PATH}' not found.\n"
                f"        Run 'python train.py' (without --resume) first."
            )
            env.close()
            return [], []

        agent.load(BEST_SAVE_PATH)

        # Override LR (the loaded optimizer state keeps old LR — overwrite it)
        for group in agent.optimizer.param_groups:
            group["lr"] = RESUME_LR

        # Cap exploration so we don't re-explore aggressively from a good policy
        agent.epsilon = min(agent.epsilon, RESUME_EPSILON)

        ep_offset = getattr(agent, "episode_count", 0)
        step_offset = agent.step_counter
        eps_start = agent.epsilon
        eps_decay_steps = RESUME_EPSILON_DECAY_STEPS

        print(
            f"\n[Train] Resuming from ep {ep_offset}, "
            f"step {step_offset:,}, ε={agent.epsilon:.4f}, LR={RESUME_LR}"
        )

    max_episodes = RESUME_EXTRA_EPISODES if resume else MAX_EPISODES

    _print_header(STATE_SIZE, ACTION_SIZE, resume)

    # ── Warmup: fill buffer before learning ──────────────────────────────────
    if not resume:
        print(
            f"\n[Train] Warmup — collecting {MIN_BUFFER_SIZE:,} random "
            "transitions before first update …"
        )
        warmup_state, _ = env.reset()
        while len(agent.replay_buffer) < MIN_BUFFER_SIZE:
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_transition(warmup_state, action, reward, next_state, done)
            warmup_state = next_state
            if done:
                warmup_state, _ = env.reset()
        print(
            f"[Train] Warmup complete ({len(agent.replay_buffer):,} samples). Starting PPO …\n"
        )
    else:
        print()

    # ── Tracking ─────────────────────────────────────────────────────────────
    all_rewards: list[float] = []
    all_losses: list[float] = []

    best_avg_reward = float("-inf")
    consecutive_solved = 0

    # ── Episode loop ─────────────────────────────────────────────────────────
    for episode in range(1, max_episodes + 1):
        state, _ = env.reset()
        ep_reward = 0.0
        ep_losses: list[float] = []

        for _ in range(MAX_STEPS_PER_EP):
            # ── Epsilon: step-based linear decay ─────────────────────────
            #   step relative to the start of this training run:
            local_step = agent.step_counter - step_offset
            agent.epsilon = linear_epsilon(
                local_step, eps_start, eps_decay_steps, EPSILON_MIN
            )

            # ── Act ───────────────────────────────────────────────────────
            action = agent.choose_action(state)

            # ── Step ──────────────────────────────────────────────────────
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # ── Store ─────────────────────────────────────────────────────
            agent.store_transition(state, action, reward, next_state, done)

            # ── Learn (soft target update handled inside agent.learn()) ───
            loss = agent.learn()
            if loss is not None:
                ep_losses.append(loss)

            ep_reward += reward
            state = next_state

            if done:
                break

        # ── Post-episode bookkeeping ──────────────────────────────────────
        all_rewards.append(ep_reward)
        mean_ep_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")
        all_losses.append(mean_ep_loss)

        # Track episode count inside agent (for checkpoint resume)
        agent.episode_count = ep_offset + episode

        # ── Rolling stats (last 100 episodes) ────────────────────────────
        rolling_avg = (
            float(np.mean(all_rewards[-100:]))
            if len(all_rewards) >= 100
            else float(np.mean(all_rewards))
        )

        # ── Save best checkpoint ──────────────────────────────────────────
        if len(all_rewards) >= 100 and rolling_avg > best_avg_reward:
            best_avg_reward = rolling_avg
            agent.save(BEST_SAVE_PATH)

        # ── Console log ───────────────────────────────────────────────────
        if episode % LOG_EVERY == 0:
            _print_log_row(
                episode=ep_offset + episode,
                max_ep=ep_offset + max_episodes,
                rewards=all_rewards,
                epsilon=agent.epsilon,
                mean_loss=mean_ep_loss,
                step_counter=agent.step_counter,
                threshold=SOLVE_THRESHOLD,
            )

        # ── Early-stop check ──────────────────────────────────────────────
        if len(all_rewards) >= 100 and rolling_avg >= SOLVE_THRESHOLD:
            consecutive_solved += 1
            if consecutive_solved >= SOLVE_PATIENCE:
                print(
                    f"\n  ✓ SOLVED!  100-ep avg {rolling_avg:.2f} ≥ {SOLVE_THRESHOLD}"
                    f" for {SOLVE_PATIENCE} consecutive windows."
                    f"  Stopping at episode {ep_offset + episode}."
                )
                break
        else:
            consecutive_solved = 0

    # ── Final save & summary ──────────────────────────────────────────────────
    env.close()

    # Export the best-performing checkpoint as the final model artifact.
    # This prevents a late-training collapse from overwriting a stronger policy.
    if os.path.exists(BEST_SAVE_PATH) and np.isfinite(best_avg_reward):
        shutil.copy2(BEST_SAVE_PATH, SAVE_PATH)
        print(f"[Train] Final model updated from best checkpoint → '{SAVE_PATH}'")
    else:
        agent.save(SAVE_PATH)

    _print_summary(all_rewards, best_avg_reward, SOLVE_THRESHOLD, resume)

    return all_rewards, all_losses


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train or resume the Lunar Lander Double Dueling DQN agent."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume fine-tuning from the best saved checkpoint "
            f"('{BEST_SAVE_PATH}'). "
            "Uses halved LR, capped ε, and runs "
            f"{RESUME_EXTRA_EPISODES} extra episodes."
        ),
    )
    args = parser.parse_args()

    rewards, losses = train(resume=args.resume)

    if rewards:
        print(f"\n  Final model saved : {SAVE_PATH}")
        print(f"  Best  model saved : {BEST_SAVE_PATH}")
        print(f"  Episodes this run : {len(rewards)}")
        print(f"  Best ep reward    : {max(rewards):.2f}")
        print(f"  Final 100-avg     : {np.mean(rewards[-100:]):.2f}\n")
