"""
main.py - Entry point for the Lunar Lander DQN project.

Orchestrates training, visualization, and final summary reporting.
"""

from train import train
from visualize import plot_training


def main():
    print("=" * 60)
    print("  Project 2: Lunar Lander with Deep Q-Network (DQN)")
    print("=" * 60)
    print()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    print("Starting training...")
    print("-" * 60)
    rewards, losses = train()

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------
    print()
    print("Generating training plots...")
    plot_training(rewards, losses)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    total_episodes = len(rewards)
    best_reward = max(rewards)
    avg_last_100 = sum(rewards[-100:]) / min(len(rewards), 100)
    solved = avg_last_100 >= 200

    print()
    print("=" * 60)
    print("  Training Summary")
    print("=" * 60)
    print(f"  Total episodes trained : {total_episodes}")
    print(f"  Best episode reward    : {best_reward:.2f}")
    print(f"  Avg reward (last 100)  : {avg_last_100:.2f}")
    print(f"  Solved (avg >= 200)    : {'Yes ✓' if solved else 'No ✗'}")
    print("=" * 60)

    if solved:
        print(
            "\n🎉  Environment solved! The agent averaged ≥ 200 over the last"
            " 100 episodes."
        )
    else:
        print(
            "\n⚠️  Environment not yet solved. Consider training for more"
            " episodes or tuning hyperparameters."
        )


if __name__ == "__main__":
    main()
