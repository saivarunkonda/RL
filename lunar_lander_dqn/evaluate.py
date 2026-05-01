"""
evaluate.py
-----------
Evaluation script for the trained Lunar Lander DQN agent.
Loads the best available saved model and runs 5 test episodes with
epsilon forced to 0 (purely greedy / no exploration).
"""

# Suppress the gym deprecation warnings for cleaner output
import os
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")

import gymnasium as gym
from agent import DQNAgent
from model import DQNetwork

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
MODEL_PATH = "lunar_lander_dqn.pth"
BEST_MODEL_PATH = "lunar_lander_dqn_best.pth"
NUM_EPISODES = 5
MAX_STEPS = 1000

STATE_SIZE = 8  # LunarLander-v3 observation space
ACTION_SIZE = 4  # LunarLander-v3 discrete action space


def evaluate(
    model_path: str = MODEL_PATH, num_episodes: int = NUM_EPISODES, render: bool = True
) -> list[float]:
    """
    Load the saved DQN model and evaluate it for `num_episodes` episodes.

    Parameters
    ----------
    model_path   : path to the saved network weights (.pth file)
    num_episodes : number of test episodes to run
    render       : whether to render the environment visually

    Returns
    -------
    episode_rewards : list of total rewards per episode
    """

    # ── Environment ──────────────────────────────────────────
    render_mode = "human" if render else None
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    # gymnasium API: reset() returns (obs, info), step() returns (obs, reward, terminated, truncated, info)

    # ── Agent (epsilon = 0 → fully greedy) ───────────────────
    agent = DQNAgent(
        state_size=STATE_SIZE,
        action_size=ACTION_SIZE,
        epsilon=0.0,  # no exploration during evaluation
        epsilon_min=0.0,
    )

    # ── Load weights ─────────────────────────────────────────
    load_path = BEST_MODEL_PATH if os.path.exists(BEST_MODEL_PATH) else model_path

    try:
        agent.load(load_path)
        agent.epsilon = 0.0
        agent.epsilon_min = 0.0
        print(f"Model loaded successfully from '{load_path}'\n")
    except FileNotFoundError:
        print(f"[ERROR] Model file '{load_path}' not found.")
        print("Please train the agent first by running:  python main.py")
        env.close()
        return []

    # online_net is already set to eval() inside agent.load(); no extra call needed.
    agent.online_net.eval()

    # ── Evaluation loop ───────────────────────────────────────
    episode_rewards: list[float] = []

    print("=" * 50)
    print(f"  Evaluating for {num_episodes} episode(s)  (ε = 0)")
    print("=" * 50)

    for ep in range(1, num_episodes + 1):
        state, _ = env.reset()

        total_reward = 0.0
        steps = 0

        for step in range(MAX_STEPS):
            # Choose action greedily (epsilon = 0 ensures this)
            action = agent.choose_action(state)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                break

        episode_rewards.append(total_reward)
        print(
            f"  Episode {ep:2d} | Steps: {steps:4d} | Total Reward: {total_reward:8.2f}"
        )

    # ── Summary ───────────────────────────────────────────────
    avg_reward = float(np.mean(episode_rewards))
    print("=" * 50)
    print(f"  Average Reward over {num_episodes} episodes: {avg_reward:.2f}")
    if avg_reward >= 200:
        print("  ✓ Agent meets the 'solved' threshold (≥ 200)!")
    else:
        print("  ✗ Agent has not yet met the 'solved' threshold (< 200).")
    print("=" * 50)

    env.close()
    return episode_rewards


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    evaluate()
