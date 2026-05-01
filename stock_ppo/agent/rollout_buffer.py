"""
rollout_buffer.py - Rollout Buffer with Generalised Advantage Estimation (GAE) for PPO.

WHY GAE?
--------
Plain Monte-Carlo returns have high variance (noisy gradients).
Plain TD(0) bootstrapping has high bias (inaccurate credit assignment).
GAE interpolates between the two via lambda (λ):
  λ = 0   →  pure TD(0)    (low variance, high bias)
  λ = 1   →  pure MC       (high variance, low bias)
  λ = 0.95 → sweet spot used in most PPO implementations

ADVANTAGE FORMULA:
  δ_t   = r_t + γ * V(s_{t+1}) * (1 - done_t) - V(s_t)
  A_t   = δ_t + (γλ) * δ_{t+1} + (γλ)² * δ_{t+2} + ...
        = δ_t + γλ * (1 - done_{t+1}) * A_{t+1}    [recursive]

RETURNS (targets for critic):
  G_t = A_t + V(s_t)

After computing A_t, advantages are normalised across the rollout
(zero mean, unit std) so that the actor loss scale stays stable
regardless of the reward magnitude — important here because stock
rewards and crypto rewards are scaled differently.
"""

import numpy as np
import torch

try:
    from config import (
        ACT_DIM,
        BATCH_SIZE,
        GAE_LAMBDA,
        GAMMA,
        N_STEPS,
        OBS_DIM,
    )
except ImportError:
    # Fallback for standalone testing
    OBS_DIM = 1411
    ACT_DIM = 10
    N_STEPS = 512
    BATCH_SIZE = 64
    GAMMA = 0.99
    GAE_LAMBDA = 0.95


class RolloutBuffer:
    """
    Fixed-size circular buffer that stores one PPO rollout.

    Stores N_STEPS transitions, then:
      1. Computes GAE advantages + returns in-place
      2. Yields randomised mini-batches for the PPO update
      3. Clears itself for the next rollout

    Parameters
    ----------
    n_steps    : int    — number of env steps per rollout  (default N_STEPS)
    obs_dim    : int    — flat observation dimension        (default OBS_DIM)
    act_dim    : int    — action dimension                  (default ACT_DIM)
    device     : torch.device — where tensors are sent during get_batches()
    """

    def __init__(
        self,
        n_steps: int = N_STEPS,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        device: torch.device | None = None,
    ):
        self.n_steps = n_steps
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device or torch.device("cpu")

        # Pre-allocate numpy arrays for zero-copy speed
        self.observations = np.zeros((n_steps, obs_dim), dtype=np.float32)
        self.actions = np.zeros((n_steps, act_dim), dtype=np.float32)
        self.rewards = np.zeros(n_steps, dtype=np.float32)
        self.dones = np.zeros(n_steps, dtype=np.float32)
        self.values = np.zeros(n_steps, dtype=np.float32)
        self.log_probs = np.zeros(n_steps, dtype=np.float32)

        # Computed by compute_gae()
        self.advantages = np.zeros(n_steps, dtype=np.float32)
        self.returns = np.zeros(n_steps, dtype=np.float32)

        self.ptr = 0  # write pointer
        self.full = False  # True after the first complete rollout
        self._gae_ready = False  # True after compute_gae() has been called

    # ─────────────────────────────────────────────────────────────────────
    #  ADD ONE TRANSITION
    # ─────────────────────────────────────────────────────────────────────

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
    ) -> None:
        """
        Store a single (obs, action, reward, done, value, log_prob) transition.

        Call this every environment step before calling compute_gae().
        Once the buffer is full (ptr == n_steps) further calls silently
        overwrite from index 0 — but in normal PPO usage you call clear()
        before filling again.

        Parameters
        ----------
        obs      : np.ndarray (obs_dim,)
        action   : np.ndarray (act_dim,)
        reward   : float
        done     : bool  — True if this step terminated / truncated the episode
        value    : float — V(s_t) predicted by the critic
        log_prob : float — log π(a_t | s_t) at collection time
        """
        idx = self.ptr % self.n_steps

        self.observations[idx] = obs
        self.actions[idx] = action
        self.rewards[idx] = float(reward)
        self.dones[idx] = float(done)
        self.values[idx] = float(value)
        self.log_probs[idx] = float(log_prob)

        self.ptr += 1
        if self.ptr >= self.n_steps:
            self.full = True
        self._gae_ready = False  # invalidate any prior GAE computation

    # ─────────────────────────────────────────────────────────────────────
    #  GENERALISED ADVANTAGE ESTIMATION
    # ─────────────────────────────────────────────────────────────────────

    def compute_gae(
        self,
        last_value: float,
        gamma: float = GAMMA,
        gae_lambda: float = GAE_LAMBDA,
    ) -> None:
        """
        Compute GAE advantages and discounted returns IN-PLACE.

        Must be called after filling the buffer (ptr == n_steps) and
        before get_batches().

        Parameters
        ----------
        last_value : float
            V(s_{T+1}) — critic value for the state AFTER the last stored step.
            If the last step was terminal (done=True) this should be 0.0.
        gamma      : float — discount factor
        gae_lambda : float — GAE smoothing parameter
        """
        n = self.ptr  # number of valid transitions

        last_gae = 0.0
        next_value = last_value

        for t in reversed(range(n)):
            # next_non_terminal: 1 if next state is valid, 0 if terminal
            next_non_terminal = 1.0 - self.dones[t]

            # TD residual (δ)
            delta = (
                self.rewards[t]
                + gamma * next_value * next_non_terminal
                - self.values[t]
            )

            # Recursive GAE
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae

            self.advantages[t] = last_gae

            # For the next iteration, next_value = V(s_t)
            next_value = self.values[t]

        # Returns = advantages + values  (targets for the critic)
        self.returns[:n] = self.advantages[:n] + self.values[:n]

        # ── Normalise advantages (zero mean, unit std) ─────────────────────
        adv = self.advantages[:n]
        adv_mean = adv.mean()
        adv_std = adv.std() + 1e-8
        self.advantages[:n] = (adv - adv_mean) / adv_std

        self._gae_ready = True

    # ─────────────────────────────────────────────────────────────────────
    #  MINI-BATCH GENERATOR
    # ─────────────────────────────────────────────────────────────────────

    def get_batches(self, batch_size: int = BATCH_SIZE):
        """
        Yield randomised mini-batches as PyTorch tensors on self.device.

        Must call compute_gae() first.

        Yields
        ------
        Tuple of tensors:
            obs_b     : (batch_size, obs_dim)   float32
            act_b     : (batch_size, act_dim)   float32
            logp_b    : (batch_size,)            float32  — old log-probs
            adv_b     : (batch_size,)            float32  — normalised advantages
            ret_b     : (batch_size,)            float32  — discounted returns (critic targets)
        """
        if not self._gae_ready:
            raise RuntimeError(
                "compute_gae() must be called before get_batches(). "
                "Fill the buffer, call compute_gae(last_value), then iterate."
            )

        n = self.ptr
        device = self.device

        # Convert all arrays to tensors once (avoids repeated CPU→GPU copies)
        obs_t = torch.as_tensor(
            self.observations[:n], dtype=torch.float32, device=device
        )
        act_t = torch.as_tensor(self.actions[:n], dtype=torch.float32, device=device)
        logp_t = torch.as_tensor(self.log_probs[:n], dtype=torch.float32, device=device)
        adv_t = torch.as_tensor(self.advantages[:n], dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(self.returns[:n], dtype=torch.float32, device=device)

        # Shuffle indices for decorrelated mini-batches
        indices = torch.randperm(n, device=device)

        start = 0
        while start < n:
            end = min(start + batch_size, n)
            idx = indices[start:end]

            yield (
                obs_t[idx],
                act_t[idx],
                logp_t[idx],
                adv_t[idx],
                ret_t[idx],
            )
            start = end

    # ─────────────────────────────────────────────────────────────────────
    #  RESET
    # ─────────────────────────────────────────────────────────────────────

    def clear(self) -> None:
        """
        Reset the buffer for the next rollout.

        Does NOT zero the arrays — just resets the write pointer and flags.
        The old data will be overwritten naturally as new transitions arrive.
        """
        self.ptr = 0
        self.full = False
        self._gae_ready = False

    # ─────────────────────────────────────────────────────────────────────
    #  PROPERTIES
    # ─────────────────────────────────────────────────────────────────────

    @property
    def size(self) -> int:
        """Number of transitions currently stored."""
        return self.ptr

    @property
    def is_ready(self) -> bool:
        """True when the buffer holds a full rollout and GAE is computed."""
        return self.full and self._gae_ready

    # ─────────────────────────────────────────────────────────────────────
    #  DEBUG / REPR
    # ─────────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"RolloutBuffer("
            f"n_steps={self.n_steps}, "
            f"obs_dim={self.obs_dim}, "
            f"act_dim={self.act_dim}, "
            f"ptr={self.ptr}, "
            f"full={self.full}, "
            f"gae_ready={self._gae_ready})"
        )

    def stats(self) -> dict:
        """Return summary statistics for the current rollout (useful for logging)."""
        n = self.ptr
        if n == 0:
            return {}
        return {
            "n_transitions": n,
            "mean_reward": float(self.rewards[:n].mean()),
            "std_reward": float(self.rewards[:n].std()),
            "mean_value": float(self.values[:n].mean()),
            "mean_advantage": float(self.advantages[:n].mean())
            if self._gae_ready
            else float("nan"),
            "mean_return": float(self.returns[:n].mean())
            if self._gae_ready
            else float("nan"),
            "mean_log_prob": float(self.log_probs[:n].mean()),
            "episode_done_frac": float(self.dones[:n].mean()),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  STANDALONE SANITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import torch

    print("=" * 60)
    print("  RolloutBuffer — sanity check")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}\n")

    buf = RolloutBuffer(
        n_steps=N_STEPS, obs_dim=OBS_DIM, act_dim=ACT_DIM, device=device
    )
    print(f"  Buffer created : {buf}")

    # Fill with random data
    rng = np.random.default_rng(42)
    for t in range(N_STEPS):
        obs = rng.standard_normal(OBS_DIM).astype(np.float32)
        action = rng.uniform(-1, 1, ACT_DIM).astype(np.float32)
        reward = float(rng.standard_normal())
        done = bool(rng.random() < 0.02)  # ~2 % terminal rate
        value = float(rng.standard_normal())
        log_prob = float(rng.standard_normal())
        buf.add(obs, action, reward, done, value, log_prob)

    print(f"  Buffer after filling : {buf}")
    assert buf.ptr == N_STEPS, "Buffer should be full"

    # GAE
    last_val = 0.0
    buf.compute_gae(last_value=last_val)
    print(f"\n  GAE computed.")
    s = buf.stats()
    for k, v in s.items():
        print(
            f"    {k:<25s}: {v:.4f}" if isinstance(v, float) else f"    {k:<25s}: {v}"
        )

    # Mini-batches
    total_samples = 0
    for batch in buf.get_batches(batch_size=BATCH_SIZE):
        obs_b, act_b, logp_b, adv_b, ret_b = batch
        total_samples += obs_b.shape[0]
        assert obs_b.shape[1] == OBS_DIM, f"obs dim mismatch: {obs_b.shape}"
        assert act_b.shape[1] == ACT_DIM, f"act dim mismatch: {act_b.shape}"
        assert logp_b.shape[0] == obs_b.shape[0]
        assert adv_b.shape[0] == obs_b.shape[0]
        assert ret_b.shape[0] == obs_b.shape[0]

    print(f"\n  Mini-batches iterated — total samples seen : {total_samples}")
    assert total_samples == N_STEPS, f"Expected {N_STEPS}, got {total_samples}"

    # Clear
    buf.clear()
    assert buf.ptr == 0 and not buf.full, "Buffer should be reset"
    print(f"  Buffer after clear   : {buf}")

    print("\n  PASSED ✓")
