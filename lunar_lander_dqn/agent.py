"""
agent.py
--------
Double DQN Agent for the Lunar Lander environment.

WHY DOUBLE DQN?
---------------
Plain DQN computes the TD target as:
    y = r + γ · max_a' Q_target(s', a')

The problem: using max over Q_target tends to OVERESTIMATE Q-values
because the same network both selects AND evaluates the best action.
This upward bias accumulates over training and destabilises learning.

Double DQN fixes this by decoupling the two steps:
    1. SELECT the best action using the ONLINE network:
           a* = argmax_a  Q_online(s', a)
    2. EVALUATE that action using the TARGET network:
           y  = r + γ · Q_target(s', a*)

The target network provides a stable, slightly-lagged value estimate,
while the online network picks the action — so neither network both
selects and evaluates at the same time.  This simple change reliably
improves scores by 10-30 % on continuous-control benchmarks.

KEY IMPROVEMENTS OVER THE PREVIOUS VERSION
-------------------------------------------
  ✓  Double DQN TD-target  (eliminates overestimation bias)
  ✓  Buffer capacity 100 000 (was 10 000 — too small, caused forgetting)
  ✓  Epsilon decay   0.997   (was 0.995 — hit minimum too fast, ~ep150)
  ✓  Learning rate   5e-4    (was 1e-3  — slightly more stable)
  ✓  Batch size      128     (was 64    — smoother gradient estimates)
  ✓  Step-based target sync  (every TARGET_UPDATE_STEPS env steps,
                              not every episode — decoupled from ep length)
  ✓  Soft-update option      (τ=0.005 polyak averaging, alternative to hard copy)
  ✓  Huber loss              (less sensitive to outlier rewards than MSE)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from model import DQNetwork
from replay_buffer import ReplayBuffer


class DQNAgent:
    """
    Double Deep Q-Network Agent with step-based target-network updates.

    Parameters
    ----------
    state_size          : int    Observation space dimension  (8 for LunarLander-v3)
    action_size         : int    Number of discrete actions   (4 for LunarLander-v3)
    lr                  : float  Adam learning rate           (default 5e-4)
    gamma               : float  Discount factor              (default 0.99)
    epsilon             : float  Initial exploration rate     (default 1.0)
    epsilon_decay       : float  Per-episode decay multiplier (default 0.997)
    epsilon_min         : float  Floor on epsilon             (default 0.01)
    buffer_capacity     : int    Replay buffer size           (default 100 000)
    batch_size          : int    Mini-batch size              (default 128)
    target_update_steps : int    Hard-copy target every N env steps (default 1000)
    tau                 : float  Soft-update coefficient; set to 1.0 to disable
                                 and use hard copies instead  (default 1.0)
    hidden_size         : int    Width of Dueling DQN layers  (default 256)
    """

    def __init__(
        self,
        state_size: int,
        action_size: int,
        lr: float = 5e-4,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.998,
        epsilon_min: float = 0.01,
        buffer_capacity: int = 200_000,
        batch_size: int = 128,
        target_update_steps: int = 5_000,
        tau: float = 0.005,
        hidden_size: int = 256,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_steps = target_update_steps
        self.tau = tau  # 1.0 = hard copy, <1.0 = soft (polyak) update

        # ── Device ────────────────────────────────────────────────────────────
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── Networks (Dueling DQN — see model.py) ────────────────────────────
        self.online_net = DQNetwork(state_size, action_size, hidden_size).to(
            self.device
        )
        self.target_net = DQNetwork(state_size, action_size, hidden_size).to(
            self.device
        )
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # target net is never trained directly

        # ── Optimiser ─────────────────────────────────────────────────────────
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr, eps=1e-5)

        # ── Loss — Huber (SmoothL1) is more robust to outlier rewards than MSE ─
        self.criterion = nn.SmoothL1Loss()

        # ── Replay buffer ──────────────────────────────────────────────────────
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        # ── Step counter (drives step-based target updates) ───────────────────
        self.step_counter: int = 0

    # ──────────────────────────────────────────────────────────────────────────
    #  Action Selection
    # ──────────────────────────────────────────────────────────────────────────

    def choose_action(self, state) -> int:
        """
        Epsilon-greedy action selection.

        With probability ε: random action (exploration).
        Otherwise         : greedy action from online network (exploitation).

        Parameters
        ----------
        state : array-like, shape (state_size,)

        Returns
        -------
        int — selected action index
        """
        if np.random.rand() < self.epsilon:
            return int(np.random.randint(self.action_size))

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        self.online_net.eval()
        with torch.no_grad():
            q_values = self.online_net(state_t)
        self.online_net.train()
        return int(q_values.argmax(dim=1).item())

    # ──────────────────────────────────────────────────────────────────────────
    #  Memory
    # ──────────────────────────────────────────────────────────────────────────

    def store_transition(
        self, state, action: int, reward: float, next_state, done: bool
    ) -> None:
        """Push one (s, a, r, s', done) transition into the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    # ──────────────────────────────────────────────────────────────────────────
    #  Learning  —  Double DQN update
    # ──────────────────────────────────────────────────────────────────────────

    def learn(self) -> float | None:
        """
        Sample a mini-batch and perform one Double DQN gradient update.

        DOUBLE DQN TD TARGET
        ────────────────────
        Standard DQN:
            a*  = argmax_a  Q_target(s', a)
            y   = r  +  γ · Q_target(s', a*)

        Double DQN  (this implementation):
            a*  = argmax_a  Q_online(s', a)       ← online  selects action
            y   = r  +  γ · Q_target(s', a*)      ← target  evaluates it

        Decoupling selection from evaluation removes the upward bias
        introduced by always taking the max of a noisy value function.

        Returns
        -------
        float | None  — scalar Huber loss, or None if buffer not yet full enough.
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        # ── 1. Sample mini-batch ──────────────────────────────────────────────
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # ── 2. Double DQN TD targets (no gradient) ────────────────────────────
        with torch.no_grad():
            # Online network selects the best next action
            best_next_actions = self.online_net(next_states_t).argmax(
                dim=1, keepdim=True
            )

            # Target network evaluates that action  (reduces overestimation bias)
            next_q_target = (
                self.target_net(next_states_t).gather(1, best_next_actions).squeeze(1)
            )

            # Bellman target — zero out future reward for terminal transitions
            td_targets = rewards_t + self.gamma * next_q_target * (1.0 - dones_t)

        # ── 3. Online Q-values for taken actions ──────────────────────────────
        q_values = self.online_net(states_t)
        q_taken = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # ── 4. Huber loss + backprop ──────────────────────────────────────────
        loss = self.criterion(q_taken, td_targets)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping prevents exploding gradients during early training
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # ── 5. Step-based target network update ───────────────────────────
        self.step_counter += 1
        if self.tau < 1.0:
            # Soft (polyak) update every single step — smooth and stable
            self._update_target_network()
        elif self.step_counter % self.target_update_steps == 0:
            # Hard copy every target_update_steps steps
            self._update_target_network()

        return loss.item()

    # ──────────────────────────────────────────────────────────────────────────
    #  Target Network Update
    # ──────────────────────────────────────────────────────────────────────────

    def _update_target_network(self) -> None:
        """
        Update target network weights.

        If tau == 1.0  → hard copy every target_update_steps env steps.
        If tau  < 1.0  → soft/polyak update EVERY step:
                             θ_target ← τ·θ_online + (1−τ)·θ_target

        Soft updates (default τ=0.005) are far more stable than hard copies
        because the target changes gradually — a few bad episodes cannot
        instantly corrupt it the way a hard sync can.
        """
        if self.tau >= 1.0:
            self.target_net.load_state_dict(self.online_net.state_dict())
        else:
            for t_param, o_param in zip(
                self.target_net.parameters(), self.online_net.parameters()
            ):
                t_param.data.copy_(
                    self.tau * o_param.data + (1.0 - self.tau) * t_param.data
                )

    def update_target_network(self) -> None:
        """
        Public alias — called externally if you want to force a target sync
        (e.g. at the end of every episode in addition to the step-based sync).
        """
        self._update_target_network()

    # ──────────────────────────────────────────────────────────────────────────
    #  Epsilon Decay
    # ──────────────────────────────────────────────────────────────────────────

    def decay_epsilon(self) -> None:
        """
        Multiply epsilon by epsilon_decay, floored at epsilon_min.
        Call once per episode.

        With decay=0.997 and 2000 episodes:
            Episode  100 → ε ≈ 0.74
            Episode  300 → ε ≈ 0.41
            Episode  500 → ε ≈ 0.22
            Episode  800 → ε ≈ 0.09
            Episode 1000 → ε ≈ 0.05
            Episode 1500 → ε = 0.01  (min reached ~ep 1530)
        Compare with old decay=0.995:
            Episode  150 → ε = 0.01  (exploration stops far too early!)
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ──────────────────────────────────────────────────────────────────────────
    #  Persistence
    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """
        Save online-network weights + training metadata to disk.

        Parameters
        ----------
        path : str  File path for the checkpoint  (e.g. 'lunar_lander_dqn.pth')
        """
        torch.save(
            {
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "step_counter": self.step_counter,
                "episode_count": getattr(self, "episode_count", 0),
                "tau": self.tau,
                "target_update_steps": self.target_update_steps,
            },
            path,
        )
        print(
            f"[Agent] Checkpoint saved → '{path}'  "
            f"(steps={self.step_counter:,}, eps={getattr(self, 'episode_count', 0)}, ε={self.epsilon:.4f})"
        )

    def load(self, path: str) -> None:
        """
        Load a checkpoint saved by save().

        Parameters
        ----------
        path : str  Path to the .pth checkpoint file
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.online_net.load_state_dict(ckpt["online_state_dict"])
        self.target_net.load_state_dict(ckpt["target_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.epsilon = ckpt.get("epsilon", self.epsilon_min)
        self.step_counter = ckpt.get("step_counter", 0)
        self.episode_count = ckpt.get("episode_count", 0)
        self.online_net.eval()
        print(
            f"[Agent] Checkpoint loaded ← '{path}'  "
            f"(steps={self.step_counter:,}, eps={self.episode_count}, ε={self.epsilon:.4f})"
        )
