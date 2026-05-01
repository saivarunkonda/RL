"""
main.py - Entry point for the Taxi Navigation Q-Learning project.

Orchestrates the full pipeline:
  1. Train the Q-Learning agent on Taxi-v3
  2. Visualize training results (reward/steps curves + Q-table heatmap)
  3. Print a human-readable training summary
"""

import numpy as np
from train import run_training
from visualize import plot_qtable_heatmap, plot_training_results


def print_summary(rewards: list, steps: list) -> None:
    """
    Print a concise summary of the completed training run.

    Args:
        rewards (list): Total reward recorded for each episode.
        steps   (list): Number of steps taken in each episode.
    """
    total_episodes = len(rewards)
    best_reward = max(rewards)
    worst_reward = min(rewards)

    # Final average is taken over the last 100 episodes (or all if fewer)
    window = min(100, total_episodes)
    final_avg_reward = np.mean(rewards[-window:])
    final_avg_steps = np.mean(steps[-window:])

    print("\n" + "=" * 55)
    print("              TRAINING SUMMARY")
    print("=" * 55)
    print(f"  Total Episodes Trained : {total_episodes}")
    print(f"  Best  Episode Reward   : {best_reward}")
    print(f"  Worst Episode Reward   : {worst_reward}")
    print(f"  Final Avg Reward (last {window} eps) : {final_avg_reward:.2f}")
    print(f"  Final Avg Steps  (last {window} eps) : {final_avg_steps:.1f}")
    print("=" * 55)
    print("  Artifacts saved:")
    print("    * qtable.npy            -- trained Q-table")
    print("    * training_results.png  -- reward & steps curves")
    print("    * qtable_heatmap.png    -- Q-table max-value heatmap")
    print("=" * 55 + "\n")


def main() -> None:
    """Full pipeline: train -> visualize -> summarize."""

    # ------------------------------------------------------------------
    # 1. Training
    #    run_training() returns: (agent, rewards, steps)
    # ------------------------------------------------------------------
    print("Starting Q-Learning training on Taxi-v3 ...\n")
    agent, rewards, steps = run_training()

    # Retrieve the final Q-table from the trained agent
    q_table = agent.get_q_table()

    # ------------------------------------------------------------------
    # 2. Visualization
    # ------------------------------------------------------------------
    print("\nGenerating visualizations ...")
    plot_training_results(rewards, steps)  # saves training_results.png
    plot_qtable_heatmap(q_table)  # saves qtable_heatmap.png
    print("Visualizations saved.")

    # ------------------------------------------------------------------
    # 3. Summary
    # ------------------------------------------------------------------
    print_summary(rewards, steps)


if __name__ == "__main__":
    main()
