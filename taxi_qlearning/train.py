"""
train.py - Training loop for Taxi-v3 Q-Learning agent

Handles environment setup, episode training, reward tracking,
and saving the trained Q-table to disk.
"""

import gymnasium as gym
import numpy as np
from agent import QLearningAgent


def run_training(num_episodes=2000, max_steps=200, render=False):
    """
    Train a Q-Learning agent on the Taxi-v3 environment.

    Args:
        num_episodes (int): Number of training episodes.
        max_steps (int): Maximum steps allowed per episode.
        render (bool): Whether to render the environment during training.

    Returns:
        agent (QLearningAgent): The trained agent.
        rewards (list): Total reward collected per episode.
        steps (list): Number of steps taken per episode.
    """

    # ------------------------------------------------------------------ #
    # Environment setup                                                    #
    # ------------------------------------------------------------------ #
    env = gym.make("Taxi-v3")

    state_size = env.observation_space.n  # 500 discrete states
    action_size = env.action_space.n  # 6 discrete actions

    # ------------------------------------------------------------------ #
    # Agent setup                                                          #
    # ------------------------------------------------------------------ #
    agent = QLearningAgent(
        state_size=state_size,
        action_size=action_size,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
    )

    # ------------------------------------------------------------------ #
    # Tracking containers                                                  #
    # ------------------------------------------------------------------ #
    rewards = []  # total reward per episode
    steps = []  # steps taken per episode

    print("=" * 55)
    print("  Training Taxi-v3 Q-Learning Agent")
    print(f"  Episodes : {num_episodes}")
    print(f"  Max steps: {max_steps}")
    print(f"  State sz : {state_size}  |  Action sz: {action_size}")
    print("=" * 55)

    # ------------------------------------------------------------------ #
    # Training loop                                                        #
    # ------------------------------------------------------------------ #
    for episode in range(1, num_episodes + 1):
        # Reset environment; gym 0.26+ returns (obs, info)
        result = env.reset()
        state = result[0] if isinstance(result, tuple) else result

        total_reward = 0
        step_count = 0

        for step in range(max_steps):
            if render:
                env.render()

            # Choose action via epsilon-greedy policy
            action = agent.choose_action(state)

            # Take action in environment
            step_result = env.step(action)

            # gym 0.26+ returns (obs, reward, terminated, truncated, info)
            if len(step_result) == 5:
                next_state, reward, terminated, truncated, _ = step_result
                done = terminated or truncated
            else:  # older gym API
                next_state, reward, done, _ = step_result

            # Update Q-table
            agent.learn(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            step_count += 1

            if done:
                break

        rewards.append(total_reward)
        steps.append(step_count)

        # -------------------------------------------------------------- #
        # Progress report every 200 episodes                              #
        # -------------------------------------------------------------- #
        if episode % 200 == 0:
            window = rewards[-200:]
            avg_reward = np.mean(window)
            avg_steps = np.mean(steps[-200:])
            print(
                f"  Episode {episode:>5} / {num_episodes} | "
                f"Avg Reward (last 200): {avg_reward:>7.2f} | "
                f"Avg Steps: {avg_steps:>6.1f} | "
                f"Epsilon: {agent.epsilon:.4f}"
            )

    print("=" * 55)
    print("  Training complete.")
    print("=" * 55)

    env.close()

    # ------------------------------------------------------------------ #
    # Save Q-table                                                         #
    # ------------------------------------------------------------------ #
    q_table_path = "qtable.npy"
    np.save(q_table_path, agent.get_q_table())
    print(f"\n  Q-table saved to '{q_table_path}'")

    return agent, rewards, steps


# ------------------------------------------------------------------ #
# Allow running train.py directly                                      #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    agent, rewards, steps = run_training()
    print(f"\n  Best  reward : {max(rewards)}")
    print(f"  Worst reward : {min(rewards)}")
    print(f"  Final avg    : {np.mean(rewards[-200:]):.2f}")
