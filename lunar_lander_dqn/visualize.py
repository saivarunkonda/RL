"""
visualize.py
------------
Visualization utilities for the Lunar Lander DQN training results.
Plots episode rewards (with rolling average) and training loss.
"""

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


def plot_training(
    rewards: list,
    losses: list,
    window: int = 50,
    save_path: str = "training_results.png",
) -> None:
    """
    Plot training metrics from the DQN training loop.

    Parameters
    ----------
    rewards : list
        Total reward collected in each episode.
    losses  : list
        Per-step losses collected during training.
        Each element may itself be a list (all losses in that episode)
        or a scalar (mean loss already computed upstream).
    window  : int
        Rolling-average window size for the rewards plot (default 50).
    save_path : str
        File path where the figure will be saved.
    """

    # ------------------------------------------------------------------ #
    #  Pre-process losses: collapse episode sub-lists to per-episode mean #
    # ------------------------------------------------------------------ #
    episode_losses = []
    for ep_loss in losses:
        if isinstance(ep_loss, (list, np.ndarray)):
            if len(ep_loss) > 0:
                episode_losses.append(float(np.mean(ep_loss)))
            else:
                episode_losses.append(0.0)
        else:
            # Already a scalar (or None)
            episode_losses.append(float(ep_loss) if ep_loss is not None else 0.0)

    episodes = np.arange(1, len(rewards) + 1)

    # ------------------------------------------------------------------ #
    #  Rolling average for rewards                                         #
    # ------------------------------------------------------------------ #
    def rolling_average(data: list, w: int) -> np.ndarray:
        """Compute a simple rolling (un-padded) mean with window w."""
        result = np.full(len(data), np.nan)
        arr = np.array(data, dtype=float)
        for i in range(len(arr)):
            start = max(0, i - w + 1)
            result[i] = arr[start : i + 1].mean()
        return result

    rolling_rewards = rolling_average(rewards, window)

    # ------------------------------------------------------------------ #
    #  Figure layout                                                       #
    # ------------------------------------------------------------------ #
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        "Lunar Lander DQN — Training Results", fontsize=16, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.40)

    # ========================= Subplot 1 — Rewards ===================== #
    ax1 = fig.add_subplot(gs[0])

    ax1.plot(
        episodes,
        rewards,
        color="#5B9BD5",
        alpha=0.35,
        linewidth=0.8,
        label="Episode Reward",
    )
    ax1.plot(
        episodes,
        rolling_rewards,
        color="#ED7D31",
        linewidth=2.2,
        label=f"Rolling Avg (window={window})",
    )

    # Horizontal reference line at 200 (solved threshold)
    ax1.axhline(
        y=200,
        color="#70AD47",
        linestyle="--",
        linewidth=1.5,
        label="Solved Threshold (200)",
    )

    ax1.set_title("Episode Rewards", fontsize=13)
    ax1.set_xlabel("Episode", fontsize=11)
    ax1.set_ylabel("Total Reward", fontsize=11)
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Annotate best episode
    best_idx = int(np.argmax(rewards))
    best_val = rewards[best_idx]
    ax1.annotate(
        f"Best: {best_val:.1f}",
        xy=(best_idx + 1, best_val),
        xytext=(best_idx + 1 + max(1, len(rewards) * 0.03), best_val),
        fontsize=9,
        color="#C00000",
        arrowprops=dict(arrowstyle="->", color="#C00000", lw=1.2),
    )

    # ========================= Subplot 2 — Loss ======================== #
    ax2 = fig.add_subplot(gs[1])

    loss_episodes = np.arange(1, len(episode_losses) + 1)

    ax2.plot(
        loss_episodes,
        episode_losses,
        color="#7030A0",
        alpha=0.45,
        linewidth=0.8,
        label="Mean Episode Loss",
    )

    # Smooth loss with rolling average for readability
    if len(episode_losses) >= window:
        rolling_loss = rolling_average(episode_losses, window)
        ax2.plot(
            loss_episodes,
            rolling_loss,
            color="#FF0000",
            linewidth=2.0,
            label=f"Rolling Avg Loss (window={window})",
        )

    ax2.set_title("Training Loss per Episode", fontsize=13)
    ax2.set_xlabel("Episode", fontsize=11)
    ax2.set_ylabel("MSE Loss", fontsize=11)
    ax2.legend(loc="upper right", fontsize=10)
    ax2.grid(True, alpha=0.3)

    # ------------------------------------------------------------------ #
    #  Save & show                                                         #
    # ------------------------------------------------------------------ #
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[Visualize] Training results saved to '{save_path}'")
    plt.show()


# --------------------------------------------------------------------------- #
#  Quick standalone test                                                        #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Generate synthetic data to verify the plot renders correctly
    np.random.seed(42)
    _n = 600
    _rewards = (np.linspace(-300, 250, _n) + np.random.randn(_n) * 60).tolist()
    _losses = (np.abs(np.linspace(1.5, 0.05, _n) + np.random.randn(_n) * 0.15)).tolist()
    plot_training(_rewards, _losses)
