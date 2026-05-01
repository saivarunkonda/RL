"""
evaluate.py
-----------
Loads the saved Q-table from disk and evaluates the trained agent over
10 test episodes using a purely greedy policy (epsilon = 0).
Prints step-by-step actions/rewards and a final summary.
"""

import gymnasium as gym
import numpy as np


def evaluate(qtable_path: str = "qtable.npy", num_episodes: int = 10) -> None:
    """
    Run greedy evaluation episodes using a pre-trained Q-table.

    Parameters
    ----------
    qtable_path  : path to the saved .npy Q-table file
    num_episodes : number of test episodes to run
    """

    # ------------------------------------------------------------------ #
    #  Load the Q-table                                                    #
    # ------------------------------------------------------------------ #
    try:
        q_table = np.load(qtable_path)
        print(f"[Evaluate] Q-table loaded from '{qtable_path}'")
        print(
            f"           Shape: {q_table.shape}  "
            f"(states={q_table.shape[0]}, actions={q_table.shape[1]})\n"
        )
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Q-table file '{qtable_path}' not found. "
            "Please run train.py (or main.py) first."
        )

    # ------------------------------------------------------------------ #
    #  Create environment                                                  #
    # ------------------------------------------------------------------ #
    env = gym.make("Taxi-v3", render_mode="ansi")

    all_rewards = []
    all_steps = []

    # ------------------------------------------------------------------ #
    #  Evaluation loop                                                     #
    # ------------------------------------------------------------------ #
    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        step_count = 0
        done = False

        print(f"{'=' * 60}")
        print(f"  Episode {episode}/{num_episodes}")
        print(f"{'=' * 60}")

        while not done:
            # Pure greedy action — no exploration
            action = int(np.argmax(q_table[state]))

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            total_reward += reward
            step_count += 1

            # Action labels for readability
            action_labels = {
                0: "Move South",
                1: "Move North",
                2: "Move East",
                3: "Move West",
                4: "Pick Up  ",
                5: "Drop Off ",
            }
            print(
                f"  Step {step_count:>3} | "
                f"State: {state:>3} -> {next_state:>3} | "
                f"Action: {action} ({action_labels.get(action, '?')}) | "
                f"Reward: {reward:>4}"
            )

            state = next_state

        # Render final frame of the episode
        frame = env.render()
        print(f"\n  Final board state:\n{frame}")
        print(
            f"  >> Episode {episode} finished | "
            f"Total Reward: {total_reward} | Steps: {step_count}\n"
        )

        all_rewards.append(total_reward)
        all_steps.append(step_count)

    env.close()

    # ------------------------------------------------------------------ #
    #  Summary                                                             #
    # ------------------------------------------------------------------ #
    avg_reward = np.mean(all_rewards)
    avg_steps = np.mean(all_steps)
    best_ep = int(np.argmax(all_rewards)) + 1
    worst_ep = int(np.argmin(all_rewards)) + 1

    print(f"\n{'=' * 60}")
    print("  EVALUATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Episodes run       : {num_episodes}")
    print(f"  Average reward     : {avg_reward:.2f}")
    print(f"  Average steps      : {avg_steps:.2f}")
    print(f"  Best  episode      : #{best_ep}  (reward = {max(all_rewards)})")
    print(f"  Worst episode      : #{worst_ep}  (reward = {min(all_rewards)})")
    print(f"  All rewards        : {all_rewards}")
    print(f"{'=' * 60}\n")

    return avg_reward, avg_steps


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    evaluate(qtable_path="qtable.npy", num_episodes=10)
