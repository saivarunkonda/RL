"""
model.py
--------
Dueling Deep Q-Network (Dueling DQN) for the Lunar Lander environment.

WHY DUELING DQN?
----------------
Plain DQN learns a single Q(s, a) estimate for every (state, action) pair.
In many states the choice of action barely matters — the state itself is
already good or bad regardless of what the agent does.  Dueling DQN
decomposes Q into two separate streams:

    Q(s, a) = V(s)  +  A(s, a)  −  mean_a'[ A(s, a') ]

    V(s)    — State-value stream:
              "How good is it to be in state s at all?"
              Shared across all actions → learns faster from every transition.

    A(s, a) — Advantage stream:
              "How much better is action a compared to the average action?"
              Captures fine-grained action preferences.

The mean-subtraction trick (rather than max) keeps the decomposition
identifiable and was shown to be more stable in the original paper
(Wang et al., 2016, "Dueling Network Architectures for Deep RL").

ARCHITECTURE
------------

    Input (8)
        │
    ┌───▼────────────────────────────┐
    │  Shared feature extractor      │
    │  Linear(8  → 256) + ReLU      │
    │  Linear(256 → 256) + ReLU     │
    │  Linear(256 → 256) + ReLU     │
    └───┬──────────────────┬─────────┘
        │                  │
   ┌────▼────┐        ┌────▼────┐
   │ Value   │        │Advantage│
   │ stream  │        │ stream  │
   │ FC(256→128)│     │ FC(256→128)│
   │ ReLU    │        │ ReLU    │
   │ FC(128→1)│       │ FC(128→4)│
   └────┬────┘        └────┬────┘
        │                  │
        └────────┬──────────┘
                 ▼
        Q(s,a) = V(s) + A(s,a) − mean(A)
                 (shape: batch × 4)

Compared to the old architecture (2 × 128 units, plain DQN):
  ✓  3× wider hidden layers (256 vs 128)
  ✓  3 shared layers instead of 2 (more feature abstraction)
  ✓  Separate value / advantage heads (more stable learning)
  ✓  Weight initialisation: orthogonal for hidden layers,
     near-zero for output layers (standard PPO/DQN best practice)
"""

import torch
import torch.nn as nn

# ─────────────────────────────────────────────────────────────────────────────
#  WEIGHT INITIALISATION HELPER
# ─────────────────────────────────────────────────────────────────────────────


def _init(layer: nn.Linear, gain: float = 1.0) -> nn.Linear:
    """Orthogonal weight init + zero bias.  More stable than default Xavier."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


# ─────────────────────────────────────────────────────────────────────────────
#  DUELING DQN
# ─────────────────────────────────────────────────────────────────────────────


class DQNetwork(nn.Module):
    """
    Dueling Deep Q-Network for LunarLander-v3.

    Parameters
    ----------
    state_size  : int   Observation dimensions  (8 for LunarLander-v3)
    action_size : int   Number of discrete actions  (4 for LunarLander-v3)
    hidden_size : int   Width of every hidden layer  (default: 256)
    """

    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_size: int = 256,
    ):
        super().__init__()

        self.state_size = state_size
        self.action_size = action_size

        # ── Shared feature extractor (3 layers) ──────────────────────────
        self.shared = nn.Sequential(
            _init(nn.Linear(state_size, hidden_size), gain=2**0.5),
            nn.ReLU(),
            _init(nn.Linear(hidden_size, hidden_size), gain=2**0.5),
            nn.ReLU(),
            _init(nn.Linear(hidden_size, hidden_size), gain=2**0.5),
            nn.ReLU(),
        )

        # ── Value stream  V(s) → scalar ───────────────────────────────────
        self.value_stream = nn.Sequential(
            _init(nn.Linear(hidden_size, hidden_size // 2), gain=2**0.5),
            nn.ReLU(),
            _init(nn.Linear(hidden_size // 2, 1), gain=0.01),  # near-zero init
        )

        # ── Advantage stream  A(s, a) → one per action ────────────────────
        self.advantage_stream = nn.Sequential(
            _init(nn.Linear(hidden_size, hidden_size // 2), gain=2**0.5),
            nn.ReLU(),
            _init(nn.Linear(hidden_size // 2, action_size), gain=0.01),
        )

    # ─────────────────────────────────────────────────────────────────────
    #  FORWARD PASS
    # ─────────────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Q-values for all actions via dueling decomposition.

        Parameters
        ----------
        x : torch.Tensor  shape (batch, state_size)

        Returns
        -------
        torch.Tensor  shape (batch, action_size)  — Q(s, a) for every action
        """
        features = self.shared(x)  # (B, hidden)

        value = self.value_stream(features)  # (B, 1)
        advantage = self.advantage_stream(features)  # (B, action_size)

        # Combine:  Q = V + A − mean(A)
        # Subtracting the mean makes the decomposition unique (identifiable).
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values  # (B, action_size)

    # ─────────────────────────────────────────────────────────────────────
    #  CONVENIENCE METHODS
    # ─────────────────────────────────────────────────────────────────────

    def get_action(self, state: torch.Tensor) -> int:
        """
        Greedy action selection (no gradient tracked).

        Parameters
        ----------
        state : torch.Tensor  shape (state_size,) or (1, state_size)

        Returns
        -------
        int — index of the action with the highest Q-value
        """
        with torch.no_grad():
            if state.dim() == 1:
                state = state.unsqueeze(0)
            q = self.forward(state)
            return int(q.argmax(dim=1).item())

    def parameter_count(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
#  QUICK SANITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import torch

    STATE_SIZE = 8
    ACTION_SIZE = 4
    BATCH = 32

    net = DQNetwork(STATE_SIZE, ACTION_SIZE)
    print("=" * 52)
    print("  Dueling DQNetwork — sanity check")
    print("=" * 52)
    print(f"  Parameters : {net.parameter_count():,}")

    # Architecture summary
    print(f"\n  Shared extractor  : 3 × Linear({STATE_SIZE}→256) + ReLU")
    print(f"  Value  stream     : Linear(256→128) + ReLU + Linear(128→1)")
    print(f"  Adv.   stream     : Linear(256→128) + ReLU + Linear(128→4)")
    print(f"  Output formula    : Q = V + A − mean(A)")

    # Forward pass
    dummy_batch = torch.randn(BATCH, STATE_SIZE)
    q_out = net(dummy_batch)
    assert q_out.shape == (BATCH, ACTION_SIZE), (
        f"Expected ({BATCH}, {ACTION_SIZE}), got {q_out.shape}"
    )
    print(f"\n  Batch ({BATCH}) forward: Q shape = {tuple(q_out.shape)}  ✓")

    # Single state
    single = torch.randn(STATE_SIZE)
    action = net.get_action(single)
    assert 0 <= action < ACTION_SIZE, f"Action {action} out of range!"
    print(f"  Single state → action = {action}  (range [0, {ACTION_SIZE - 1}])  ✓")

    # Verify V + A decomposition has mean-zero advantage
    with torch.no_grad():
        feats = net.shared(dummy_batch)
        adv = net.advantage_stream(feats)
        adv_mean = adv.mean(dim=1)
        q_val = net(dummy_batch)
        val = net.value_stream(feats).squeeze(-1)
        # Q = V + A - mean(A)  =>  mean_a(Q) should equal V
        assert torch.allclose(q_val.mean(dim=1), val, atol=1e-5), (
            "Dueling decomposition check failed!"
        )
        print("  Dueling decomposition: mean_a(Q) == V(s)  ✓")

    print("\n  ALL CHECKS PASSED ✓\n")
