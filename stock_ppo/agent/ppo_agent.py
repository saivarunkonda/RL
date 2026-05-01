"""
ppo_agent.py - Proximal Policy Optimization Agent for Stock & Crypto Trading.
# NaN-hardened version: obs sanitized before network, gradients checked before step.

KEY DESIGN: Separate learning rates for stock vs crypto branches.

  Stock  branch LR  : 3e-4  (standard — equities are more predictable)
  Crypto branch LR  : 1e-4  (lower    — crypto gradients are noisier/larger)
  Shared head   LR  : 3e-4

This per-branch LR strategy mirrors the separate LSTM encoders in
actor_critic.py and prevents the volatile crypto gradients from
destabilising the more stable equity representations.

PPO Update Steps (per rollout):
  1. Compute GAE advantages in RolloutBuffer
  2. For N_EPOCHS:
       For each mini-batch:
         a. Evaluate actions under current policy
         b. Compute probability ratio  r = π_new / π_old
         c. Clipped surrogate loss:  L_clip = min(r*A, clip(r,1±ε)*A)
         d. Value loss:              L_vf   = MSE(V_pred, returns)
         e. Entropy bonus:           L_ent  = -β * H(π)
         f. Total: L = -L_clip + c1*L_vf + c2*L_ent
         g. Separate backward + grad-clip per branch
"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.actor_critic import DualBranchActorCritic
from agent.rollout_buffer import RolloutBuffer
from config import (
    ACT_DIM,
    BATCH_SIZE,
    CLIP_EPS,
    ENTROPY_COEF,
    GAE_LAMBDA,
    GAMMA,
    LR,
    MAX_GRAD_NORM,
    MODEL_PATH,
    N_EPOCHS,
    N_STEPS,
    OBS_DIM,
    VALUE_COEF,
)

# ─────────────────────────────────────────────────────────────────────────────
#  PER-BRANCH LEARNING RATES
# ─────────────────────────────────────────────────────────────────────────────

LR_STOCK = LR  # 3e-4  — equities are more stationary
LR_CRYPTO = LR * 0.33  # ~1e-4 — crypto gradients are noisier
LR_SHARED = LR  # 3e-4  — shared FC + critic


def _select_device(preferred: torch.device | None = None) -> torch.device:
    """Pick CUDA when it is actually usable; otherwise fall back to CPU."""
    if preferred is not None:
        if preferred.type == "cuda" and torch.cuda.is_available():
            try:
                _ = torch.empty(1, device=preferred)
                return preferred
            except Exception:
                pass
        elif preferred.type == "cpu":
            return preferred

    if not torch.cuda.is_available():
        return torch.device("cpu")

    cuda_device = torch.device("cuda")
    try:
        # Some environments report CUDA as available but still cannot execute
        # the model on the active GPU architecture. Probe with a tiny tensor.
        _ = torch.empty(1, device=cuda_device)
        return cuda_device
    except Exception:
        return torch.device("cpu")


class PPOAgent:
    """
    PPO agent wrapping DualBranchActorCritic with:
      - Three separate Adam optimizers (stock branch, crypto branch, shared)
      - Per-branch gradient clipping
      - Rollout buffer with GAE
      - Save / load checkpoints

    Parameters
    ----------
    (all sourced from config.py — no constructor arguments required)
    """

    def __init__(self, device: str | torch.device | None = None):
        preferred_device = _select_device(
            torch.device(device) if device is not None else None
        )

        # ── Network ───────────────────────────────────────────────────────
        self.network = DualBranchActorCritic()
        try:
            self.network = self.network.to(preferred_device)
            self.device = preferred_device
        except Exception as exc:
            self.device = torch.device("cpu")
            self.network = self.network.to(self.device)
            print(
                f"[PPOAgent] CUDA move failed ({exc.__class__.__name__}); "
                "falling back to CPU."
            )

        print(f"[PPOAgent] Using device: {self.device}")

        # ── Separate optimizers per branch ────────────────────────────────
        self.stock_optimizer = torch.optim.Adam(
            self.network.stock_parameters(),
            lr=LR_STOCK,
            eps=1e-5,
        )
        self.crypto_optimizer = torch.optim.Adam(
            self.network.crypto_parameters(),
            lr=LR_CRYPTO,
            eps=1e-5,
        )
        self.shared_optimizer = torch.optim.Adam(
            self.network.shared_parameters(),
            lr=LR_SHARED,
            eps=1e-5,
        )

        # ── Rollout buffer ────────────────────────────────────────────────
        self.buffer = RolloutBuffer(
            n_steps=N_STEPS,
            obs_dim=OBS_DIM,
            act_dim=ACT_DIM,
            device=self.device,
        )

        # ── Counters ──────────────────────────────────────────────────────
        self.total_steps = 0
        self.total_updates = 0

        # ── Last observation (used for GAE bootstrap at end of rollout) ───
        self._last_obs = None
        self._last_done = False

    # ─────────────────────────────────────────────────────────────────────
    #  ACTION SELECTION
    # ─────────────────────────────────────────────────────────────────────

    def get_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """
        Select an action given a raw observation.

        Parameters
        ----------
        obs           : np.ndarray  shape (OBS_DIM,)
        deterministic : bool — True for evaluation / demo (no exploration)

        Returns
        -------
        action   : np.ndarray  shape (ACT_DIM,)  values in [-1, 1]
        log_prob : float
        value    : float
        """
        self.network.eval()
        # Layer 3: guard against any residual NaN/Inf before hitting the network
        obs_clean = np.nan_to_num(
            np.asarray(obs, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        obs_clean = np.clip(obs_clean, -5.0, 5.0)
        obs_t = torch.FloatTensor(obs_clean).to(self.device)

        with torch.no_grad():
            action, log_prob, value = self.network.get_action(obs_t, deterministic)

        # If the network still somehow returns NaN (e.g. first-step LSTM blow-up),
        # fall back to a zero action so training does not crash.
        if not np.isfinite(action).all():
            action = np.zeros(ACT_DIM, dtype=np.float32)
            log_prob = -float(ACT_DIM)  # rough placeholder
            value = 0.0

        self.network.train()
        return action, log_prob, value

    # ─────────────────────────────────────────────────────────────────────
    #  BUFFER INTERACTION
    # ─────────────────────────────────────────────────────────────────────

    def store(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
    ) -> None:
        """
        Store a single environment transition in the rollout buffer.
        Also caches the last observation for GAE bootstrapping.
        """
        self.buffer.add(obs, action, reward, done, value, log_prob)
        self._last_obs = obs
        self._last_done = done
        self.total_steps += 1

    def buffer_full(self) -> bool:
        """True when the rollout buffer has collected N_STEPS transitions."""
        return self.buffer.ptr >= self.buffer.n_steps

    # ─────────────────────────────────────────────────────────────────────
    #  PPO UPDATE
    # ─────────────────────────────────────────────────────────────────────

    def update(self) -> dict:
        """
        Run N_EPOCHS of PPO mini-batch updates on the current rollout buffer.

        Steps
        -----
        1.  Bootstrap last value for GAE (if episode is still running).
        2.  Compute GAE advantages + discounted returns in buffer.
        3.  For each epoch, shuffle buffer and iterate over mini-batches:
              a.  Evaluate actions under current policy.
              b.  Compute clipped surrogate actor loss.
              c.  Compute value (critic) loss.
              d.  Compute entropy bonus.
              e.  Backward pass with PER-BRANCH gradient clipping:
                    stock  branch : clip_norm = MAX_GRAD_NORM
                    crypto branch : clip_norm = MAX_GRAD_NORM * 0.5
                    shared        : clip_norm = MAX_GRAD_NORM
              f.  Step all three optimizers.
        4.  Clear buffer, increment update counter.

        Returns
        -------
        dict with mean losses for logging:
            actor_loss, critic_loss, entropy, total_loss,
            stock_grad_norm, crypto_grad_norm, approx_kl, clip_fraction
        """
        # ── 1. Bootstrap value ────────────────────────────────────────────
        if self._last_obs is not None and not self._last_done:
            self.network.eval()
            with torch.no_grad():
                obs_t = torch.FloatTensor(self._last_obs).to(self.device)
                _, _, last_value = self.network.get_action(obs_t, deterministic=True)
            self.network.train()
        else:
            last_value = 0.0

        # ── 2. Compute GAE + returns ──────────────────────────────────────
        self.buffer.compute_gae(
            last_value=float(last_value),
            gamma=GAMMA,
            gae_lambda=GAE_LAMBDA,
        )

        # ── 3. Accumulate metrics across epochs ───────────────────────────
        actor_losses = []
        critic_losses = []
        entropies = []
        total_losses = []
        approx_kls = []
        clip_fracs = []
        stock_gnorms = []
        crypto_gnorms = []

        # ── 4. N_EPOCHS of mini-batch updates ─────────────────────────────
        self.network.train()
        for _epoch in range(N_EPOCHS):
            for obs_b, act_b, logp_old_b, adv_b, ret_b in self.buffer.get_batches(
                BATCH_SIZE
            ):
                # ── Evaluate actions under current policy ─────────────────
                log_prob_new, entropy, value_pred = self.network.evaluate_actions(
                    obs_b, act_b
                )

                # ── Probability ratio ─────────────────────────────────────
                ratio = torch.exp(log_prob_new - logp_old_b)

                # ── Clipped surrogate actor loss ──────────────────────────
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_b
                actor_loss = -torch.min(surr1, surr2).mean()

                # ── Value (critic) loss  ──────────────────────────────────
                critic_loss = VALUE_COEF * F.mse_loss(value_pred, ret_b)

                # ── Entropy bonus (encourages exploration) ─────────────────
                entropy_loss = -ENTROPY_COEF * entropy.mean()

                # ── Total loss ────────────────────────────────────────────
                loss = actor_loss + critic_loss + entropy_loss

                # ── Backward ─────────────────────────────────────────────
                self.stock_optimizer.zero_grad()
                self.crypto_optimizer.zero_grad()
                self.shared_optimizer.zero_grad()

                loss.backward()

                # ── Per-branch gradient clipping ──────────────────────────
                # Tighter clip (0.3) prevents LSTM blow-up that causes NaN.
                # Stock branch
                s_gnorm = torch.nn.utils.clip_grad_norm_(
                    self.network.stock_parameters(),
                    max_norm=MAX_GRAD_NORM * 0.6,
                )
                # Crypto branch: even tighter — noisier gradients
                c_gnorm = torch.nn.utils.clip_grad_norm_(
                    self.network.crypto_parameters(),
                    max_norm=MAX_GRAD_NORM * 0.3,
                )
                # Shared (FC + critic)
                torch.nn.utils.clip_grad_norm_(
                    self.network.shared_parameters(),
                    max_norm=MAX_GRAD_NORM * 0.6,
                )

                # Skip update if any gradients are still NaN/Inf
                param_ok = all(
                    p.grad is None or torch.isfinite(p.grad).all()
                    for p in self.network.parameters()
                )
                if not param_ok:
                    self.stock_optimizer.zero_grad()
                    self.crypto_optimizer.zero_grad()
                    self.shared_optimizer.zero_grad()
                    continue

                # ── Optimizer steps ───────────────────────────────────────
                self.stock_optimizer.step()
                self.crypto_optimizer.step()
                self.shared_optimizer.step()

                # ── Metrics ───────────────────────────────────────────────
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (log_prob_new - logp_old_b)).mean()
                    clip_frac = ((ratio - 1.0).abs() > CLIP_EPS).float().mean()

                actor_losses.append(actor_loss.item())
                critic_losses.append(critic_loss.item())
                entropies.append(entropy.mean().item())
                total_losses.append(loss.item())
                approx_kls.append(approx_kl.item())
                clip_fracs.append(clip_frac.item())
                stock_gnorms.append(float(s_gnorm))
                crypto_gnorms.append(float(c_gnorm))

        # ── 5. Clear buffer ───────────────────────────────────────────────
        self.buffer.clear()
        self.total_updates += 1

        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropies)),
            "total_loss": float(np.mean(total_losses)),
            "approx_kl": float(np.mean(approx_kls)),
            "clip_fraction": float(np.mean(clip_fracs)),
            "stock_grad_norm": float(np.mean(stock_gnorms)),
            "crypto_grad_norm": float(np.mean(crypto_gnorms)),
        }

    # ─────────────────────────────────────────────────────────────────────
    #  LEARNING RATE SCHEDULING
    # ─────────────────────────────────────────────────────────────────────

    def set_lr_fraction(self, fraction: float) -> None:
        """
        Linearly anneal all learning rates.

        Called with fraction = 1 - (steps_done / total_steps) so that
        LR decays to zero by the end of training.

        Parameters
        ----------
        fraction : float in [0, 1]
        """
        fraction = max(0.0, min(1.0, fraction))
        for opt, base_lr in [
            (self.stock_optimizer, LR_STOCK),
            (self.crypto_optimizer, LR_CRYPTO),
            (self.shared_optimizer, LR_SHARED),
        ]:
            for group in opt.param_groups:
                group["lr"] = base_lr * fraction

    # ─────────────────────────────────────────────────────────────────────
    #  PERSISTENCE
    # ─────────────────────────────────────────────────────────────────────

    def save(self, path: str = MODEL_PATH) -> None:
        """
        Save the full agent state to a checkpoint file.

        Saved state:
          - network weights (dual-branch actor-critic)
          - all three optimizer states
          - training counters (total_steps, total_updates)
          - per-branch learning rates (for resuming with annealing)
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint = {
            "network_state": self.network.state_dict(),
            "stock_optimizer": self.stock_optimizer.state_dict(),
            "crypto_optimizer": self.crypto_optimizer.state_dict(),
            "shared_optimizer": self.shared_optimizer.state_dict(),
            "total_steps": self.total_steps,
            "total_updates": self.total_updates,
            "lr_stock": LR_STOCK,
            "lr_crypto": LR_CRYPTO,
            "lr_shared": LR_SHARED,
        }
        torch.save(checkpoint, path)
        print(
            f"[PPOAgent] Saved checkpoint → {path}  "
            f"(steps={self.total_steps:,}, updates={self.total_updates})"
        )

    def load(self, path: str = MODEL_PATH) -> bool:
        """
        Load agent state from a checkpoint file.

        Returns True on success, False if file not found.
        """
        if not os.path.exists(path):
            print(f"[PPOAgent] No checkpoint found at '{path}' — starting fresh.")
            return False

        try:
            checkpoint = torch.load(path, map_location=self.device)
            self.network.load_state_dict(checkpoint["network_state"])
            self.stock_optimizer.load_state_dict(checkpoint["stock_optimizer"])
            self.crypto_optimizer.load_state_dict(checkpoint["crypto_optimizer"])
            self.shared_optimizer.load_state_dict(checkpoint["shared_optimizer"])
            self.total_steps = checkpoint.get("total_steps", 0)
            self.total_updates = checkpoint.get("total_updates", 0)
            print(
                f"[PPOAgent] Loaded checkpoint from '{path}'  "
                f"(steps={self.total_steps:,}, updates={self.total_updates})"
            )
            return True
        except Exception as exc:
            print(f"[PPOAgent] Failed to load checkpoint: {exc}")
            return False

    # ─────────────────────────────────────────────────────────────────────
    #  DIAGNOSTICS
    # ─────────────────────────────────────────────────────────────────────

    def print_summary(self) -> None:
        """Print a summary of the agent's architecture and optimizer config."""
        total = sum(p.numel() for p in self.network.parameters())
        s_par = sum(p.numel() for p in self.network.stock_parameters())
        c_par = sum(p.numel() for p in self.network.crypto_parameters())
        sh_par = sum(p.numel() for p in self.network.shared_parameters())

        print("\n" + "═" * 58)
        print("  PPO AGENT SUMMARY")
        print("═" * 58)
        print(f"  Device              : {self.device}")
        print(f"  Total parameters    : {total:,}")
        print(f"  Stock  branch params: {s_par:,}   (LR={LR_STOCK:.0e})")
        print(f"  Crypto branch params: {c_par:,}   (LR={LR_CRYPTO:.0e})")
        print(f"  Shared (FC+critic)  : {sh_par:,}  (LR={LR_SHARED:.0e})")
        print(f"  Rollout buffer size : {N_STEPS} steps")
        print(f"  PPO epochs / update : {N_EPOCHS}")
        print(f"  Mini-batch size     : {BATCH_SIZE}")
        print(f"  Clip epsilon (ε)    : {CLIP_EPS}")
        print(f"  Gamma (γ)           : {GAMMA}")
        print(f"  GAE lambda (λ)      : {GAE_LAMBDA}")
        print(f"  Value coeff (c1)    : {VALUE_COEF}")
        print(f"  Entropy coeff (c2)  : {ENTROPY_COEF}")
        print(
            f"  Max grad norm       : {MAX_GRAD_NORM}  (crypto: {MAX_GRAD_NORM * 0.5})"
        )
        print("═" * 58 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
#  STANDALONE SANITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  PPOAgent — sanity check")
    print("=" * 60)

    agent = PPOAgent()
    agent.print_summary()

    # Simulate one rollout
    print(f"Simulating {N_STEPS} random steps …")
    obs = np.random.randn(OBS_DIM).astype(np.float32)
    for i in range(N_STEPS):
        action, log_prob, value = agent.get_action(obs)
        reward = float(np.random.randn())
        done = i == N_STEPS - 1
        agent.store(obs, action, reward, done, value, log_prob)
        obs = np.random.randn(OBS_DIM).astype(np.float32)

    print(f"Buffer full: {agent.buffer_full()}")

    losses = agent.update()
    print("\nPPO update losses:")
    for k, v in losses.items():
        print(f"  {k:<22s}: {v:.6f}")

    # Test save / load
    import os
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
        tmp_path = f.name

    agent.save(tmp_path)
    agent2 = PPOAgent()
    agent2.load(tmp_path)
    os.unlink(tmp_path)

    # Verify loaded model produces same output
    obs_t = torch.FloatTensor(obs).to(agent.device)
    with torch.no_grad():
        a1, lp1, v1 = agent.network.get_action(obs_t)
        a2, lp2, v2 = agent2.network.get_action(obs_t)
    assert np.allclose(a1, a2, atol=1e-5), "Loaded model produces different actions!"
    print(f"\nSave/load verified — actions match: {np.allclose(a1, a2, atol=1e-5)}")
    print("\nALL CHECKS PASSED ✓")
