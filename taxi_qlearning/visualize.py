"""
visualize.py
------------
Visualization utilities for the Taxi Q-Learning project.

Provides:
  - plot_training_results : plots episode rewards and steps with rolling averages
  - plot_qtable_heatmap   : heatmap of the max Q-value per state
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")  # non-interactive backend – safe for all environments
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rolling_average(data: list, window: int = 100) -> np.ndarray:
    """Return a numpy array of rolling averages over `window` episodes.

    For the first (window-1) elements the average is computed over however
    many samples are available so the output always has the same length as
    the input.
    """
    data = np.array(data, dtype=float)
    cumsum = np.cumsum(np.insert(data, 0, 0))
    # full windows
    rolling = (cumsum[window:] - cumsum[:-window]) / float(window)
    # partial windows at the start
    partial = np.array(
        [np.mean(data[: i + 1]) for i in range(min(window - 1, len(data)))]
    )
    return np.concatenate([partial, rolling])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plot_training_results(
    rewards: list,
    steps: list,
    window: int = 100,
    save_path: str = "training_results.png",
) -> None:
    """Plot episode rewards and steps per episode with rolling-average overlays.

    Parameters
    ----------
    rewards   : list of total rewards per episode
    steps     : list of steps taken per episode
    window    : rolling-average window size (default 100)
    save_path : file path for the saved PNG image
    """
    episodes = np.arange(1, len(rewards) + 1)
    rolling_rewards = _rolling_average(rewards, window)
    rolling_steps = _rolling_average(steps, window)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(
        "Taxi-v3  |  Q-Learning Training Progress", fontsize=15, fontweight="bold"
    )

    # ── Subplot 1 : Episode Rewards ─────────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(
        episodes,
        rewards,
        color="#90CAF9",
        alpha=0.45,
        linewidth=0.7,
        label="Episode Reward",
    )
    ax1.plot(
        episodes,
        rolling_rewards,
        color="#1565C0",
        linewidth=2.0,
        label=f"Rolling Avg (window={window})",
    )
    ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.set_ylabel("Total Reward", fontsize=11)
    ax1.set_title("Episode Rewards", fontsize=12)
    ax1.legend(loc="lower right", fontsize=9)
    ax1.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax1.grid(True, which="major", linestyle="--", alpha=0.4)
    ax1.grid(True, which="minor", linestyle=":", alpha=0.2)

    # Annotate best rolling average
    best_idx = int(np.argmax(rolling_rewards))
    ax1.annotate(
        f"Best avg: {rolling_rewards[best_idx]:.1f}",
        xy=(episodes[best_idx], rolling_rewards[best_idx]),
        xytext=(
            episodes[best_idx] + len(episodes) * 0.03,
            rolling_rewards[best_idx] - 2,
        ),
        arrowprops=dict(arrowstyle="->", color="#1565C0"),
        fontsize=8,
        color="#1565C0",
    )

    # ── Subplot 2 : Steps per Episode ───────────────────────────────────────
    ax2 = axes[1]
    ax2.plot(
        episodes,
        steps,
        color="#A5D6A7",
        alpha=0.45,
        linewidth=0.7,
        label="Steps per Episode",
    )
    ax2.plot(
        episodes,
        rolling_steps,
        color="#2E7D32",
        linewidth=2.0,
        label=f"Rolling Avg (window={window})",
    )
    ax2.set_xlabel("Episode", fontsize=11)
    ax2.set_ylabel("Steps", fontsize=11)
    ax2.set_title("Steps per Episode", fontsize=12)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax2.grid(True, which="major", linestyle="--", alpha=0.4)
    ax2.grid(True, which="minor", linestyle=":", alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Training results plot saved → {os.path.abspath(save_path)}")


def plot_qtable_heatmap(
    q_table: np.ndarray,
    save_path: str = "qtable_heatmap.png",
) -> None:
    """Plot a heatmap of the maximum Q-value for every state.

    The Taxi-v3 state space has 500 states (25 taxi positions × 5 passenger
    locations × 4 destinations).  We reshape the 500-element max-Q vector into
    a 25 × 20 grid purely for display purposes.

    Parameters
    ----------
    q_table   : numpy array of shape (state_size, action_size)
    save_path : file path for the saved PNG image
    """
    # Max Q-value per state — shape (500,)
    max_q = np.max(q_table, axis=1)

    # Try to tile into a (25, 20) grid  (500 = 25 × 20)
    n_states = max_q.shape[0]
    grid_rows, grid_cols = 25, 20  # 25 taxi cells × (5 passenger locs × 4 destinations)
    if n_states != grid_rows * grid_cols:
        # Fallback: auto-reshape to the most square shape possible
        grid_cols = int(np.ceil(np.sqrt(n_states)))
        grid_rows = int(np.ceil(n_states / grid_cols))
        pad = grid_rows * grid_cols - n_states
        max_q = np.pad(max_q, (0, pad), constant_values=np.nan)

    heatmap_data = max_q.reshape(grid_rows, grid_cols)

    fig, ax = plt.subplots(figsize=(14, 7))
    im = ax.imshow(heatmap_data, cmap="YlOrRd", aspect="auto", interpolation="nearest")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Max Q-Value", fontsize=11)

    ax.set_title(
        "Q-Table Heatmap  |  Max Q-Value per State\n"
        "(rows = taxi grid positions, cols = passenger × destination combos)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Passenger Location × Destination Index  (0–19)", fontsize=10)
    ax.set_ylabel("Taxi Position Index  (0–24)", fontsize=10)

    # Light grid lines between cells
    ax.set_xticks(np.arange(-0.5, grid_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Annotate global max / min
    valid = heatmap_data[~np.isnan(heatmap_data)]
    if valid.size:
        gmax = float(np.nanmax(heatmap_data))
        gmin = float(np.nanmin(heatmap_data))
        ax.text(
            0.01,
            0.01,
            f"Global max Q: {gmax:.2f}   |   Global min Q: {gmin:.2f}",
            transform=ax.transAxes,
            fontsize=8,
            color="navy",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7),
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Q-table heatmap saved         → {os.path.abspath(save_path)}")


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running smoke test with synthetic data …")
    _rewards = list(np.random.randint(-200, 20, size=2000))
    _steps = list(np.random.randint(10, 200, size=2000))
    _qtable = np.random.uniform(-10, 10, size=(500, 6))

    plot_training_results(_rewards, _steps)
    plot_qtable_heatmap(_qtable)
    print("Smoke test complete.")
