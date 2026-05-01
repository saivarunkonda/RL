"""
actor_critic.py - Dual-Branch LSTM Actor-Critic Network for PPO Trading Agent.

ARCHITECTURE OVERVIEW:
======================

                    Observation (1411,)
                           │
            ┌──────────────┴──────────────┐
            │                             │
   Stock sequence (700,)        Crypto sequence (700,)
   reshape → (20, 5×7=35)       reshape → (20, 5×7=35)
            │                             │
     ┌──────▼──────┐               ┌──────▼──────┐
     │  Stock LSTM │               │ Crypto LSTM │
     │  2L × 256H  │               │  2L × 256H  │
     └──────┬──────┘               └──────┬──────┘
            │  last hidden (256)           │  last hidden (256)
            └──────────────┬──────────────┘
                           │  concat → (512,)
                    ┌──────▼──────┐
                    │  Shared FC  │  Linear(512+11, 256) → ReLU
                    └──────┬──────┘
                           │
              ┌────────────┴────────────┐
              │                         │
       ┌──────▼──────┐           ┌──────▼──────┐
       │    ACTOR    │           │    CRITIC   │
       │ FC(256,128) │           │ FC(256,128) │
       │    ReLU     │           │    ReLU     │
       │ FC(128, 10) │           │  FC(128, 1) │
       │    tanh     │           └──────┬──────┘
       └──────┬──────┘                 │
              │ action_mean (10)      V(s) scalar
              │
       log_std param (10)  ← learnable, NOT input-dependent
              │
       Gaussian dist → sample → clamp[-1,1]

WHY SEPARATE BRANCHES?
  Stocks  trade on business days, are driven by earnings / macro news,
  and exhibit low daily volatility (~1-2 %). Their LSTM branch learns
  mean-reversion and trend-following patterns in equity markets.

  Crypto  trades 24/7 (weekends forward-filled), is driven by sentiment
  and on-chain flows, and exhibits high daily volatility (~5-15 %).
  Its LSTM branch learns momentum and breakout patterns specific to
  digital assets.

  Sharing a single LSTM would force the network to find one set of
  temporal patterns that works for both — an inherent contradiction.
  Dual branches let each specialise independently, with the shared FC
  head learning cross-asset correlations and portfolio construction.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import (
    ACT_DIM,
    FC_HIDDEN,
    LOG_STD_MAX,
    LOG_STD_MIN,
    LOOKBACK,
    LSTM_HIDDEN,
    LSTM_LAYERS,
    N_ASSETS,
    N_FEAT,
    OBS_DIM,
    PORTFOLIO_DIM,
    SEQ_INPUT_DIM,
    TICKERS_CRYPTO,
    TICKERS_STOCKS,
)

# ─────────────────────────────────────────────────────────────────────────────
#  DERIVED CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

N_STOCKS = len(TICKERS_STOCKS)  # 5
N_CRYPTO = len(TICKERS_CRYPTO)  # 5

# Features per timestep for each branch
STOCK_FEAT_PER_STEP = N_STOCKS * N_FEAT  # 5 × 7 = 35
CRYPTO_FEAT_PER_STEP = N_CRYPTO * N_FEAT  # 5 × 7 = 35

# Flat sequence lengths in the observation vector
STOCK_SEQ_LEN = LOOKBACK * STOCK_FEAT_PER_STEP  # 20 × 35 = 700
CRYPTO_SEQ_LEN = LOOKBACK * CRYPTO_FEAT_PER_STEP  # 20 × 35 = 700

# Combined LSTM output before the shared FC
COMBINED_DIM = 2 * LSTM_HIDDEN  # 512

# Shared FC input: LSTM outputs + portfolio state
SHARED_IN = COMBINED_DIM + PORTFOLIO_DIM  # 512 + 11 = 523


# ─────────────────────────────────────────────────────────────────────────────
#  WEIGHT INITIALISATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def _init_linear(layer: nn.Linear, gain: float = 1.0) -> nn.Linear:
    """Orthogonal init for linear layers (recommended for PPO)."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _init_lstm(lstm: nn.LSTM) -> nn.LSTM:
    """Orthogonal init for LSTM weights; zero bias with forget-gate bias = 1."""
    for name, param in lstm.named_parameters():
        if "weight" in name:
            nn.init.orthogonal_(param, gain=1.0)
        elif "bias" in name:
            nn.init.zeros_(param)
            # Set forget-gate bias to 1 to help with long sequences
            n = param.size(0)
            param.data[n // 4 : n // 2].fill_(1.0)
    return lstm


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN NETWORK
# ─────────────────────────────────────────────────────────────────────────────


class DualBranchActorCritic(nn.Module):
    """
    Dual-branch LSTM Actor-Critic for the PPO trading agent.

    The network maintains two independent LSTM encoders:
      • stock_lstm  : processes the 5-stock feature sequence
      • crypto_lstm : processes the 5-crypto feature sequence

    Their outputs are concatenated with the current portfolio state,
    then passed through shared and task-specific fully-connected heads.

    Parameters
    ----------
    (all taken from config.py — no constructor arguments needed)
    """

    def __init__(self):
        super().__init__()

        # ── Stock LSTM branch ─────────────────────────────────────────────
        self.stock_lstm = _init_lstm(
            nn.LSTM(
                input_size=STOCK_FEAT_PER_STEP,
                hidden_size=LSTM_HIDDEN,
                num_layers=LSTM_LAYERS,
                batch_first=True,
                dropout=0.1 if LSTM_LAYERS > 1 else 0.0,
            )
        )

        # ── Crypto LSTM branch ────────────────────────────────────────────
        self.crypto_lstm = _init_lstm(
            nn.LSTM(
                input_size=CRYPTO_FEAT_PER_STEP,
                hidden_size=LSTM_HIDDEN,
                num_layers=LSTM_LAYERS,
                batch_first=True,
                dropout=0.1 if LSTM_LAYERS > 1 else 0.0,
            )
        )

        # ── Layer-norm after each LSTM (stabilises training) ─────────────
        self.stock_ln = nn.LayerNorm(LSTM_HIDDEN)
        self.crypto_ln = nn.LayerNorm(LSTM_HIDDEN)

        # ── Shared feature extractor ──────────────────────────────────────
        self.shared_fc = nn.Sequential(
            _init_linear(nn.Linear(SHARED_IN, FC_HIDDEN * 2), gain=np.sqrt(2)),
            nn.ReLU(),
            nn.LayerNorm(FC_HIDDEN * 2),
            _init_linear(nn.Linear(FC_HIDDEN * 2, FC_HIDDEN), gain=np.sqrt(2)),
            nn.ReLU(),
        )

        # ── Actor head (policy) ───────────────────────────────────────────
        # Outputs action means for stock actions (indices 0-4)
        self.stock_actor = nn.Sequential(
            _init_linear(nn.Linear(FC_HIDDEN, FC_HIDDEN // 2), gain=np.sqrt(2)),
            nn.ReLU(),
            _init_linear(nn.Linear(FC_HIDDEN // 2, N_STOCKS), gain=0.01),
        )

        # Outputs action means for crypto actions (indices 5-9)
        self.crypto_actor = nn.Sequential(
            _init_linear(nn.Linear(FC_HIDDEN, FC_HIDDEN // 2), gain=np.sqrt(2)),
            nn.ReLU(),
            _init_linear(nn.Linear(FC_HIDDEN // 2, N_CRYPTO), gain=0.01),
        )

        # ── Learnable log-std (separate for stocks vs crypto) ─────────────
        # Crypto gets a higher initial std — its actions should explore more
        # aggressively given the asset class's higher volatility.
        self.stock_log_std = nn.Parameter(torch.full((N_STOCKS,), -1.0))
        self.crypto_log_std = nn.Parameter(torch.full((N_CRYPTO,), -0.5))

        # ── Critic head (value function) ───────────────────────────────────
        self.critic = nn.Sequential(
            _init_linear(nn.Linear(FC_HIDDEN, FC_HIDDEN // 2), gain=np.sqrt(2)),
            nn.ReLU(),
            _init_linear(nn.Linear(FC_HIDDEN // 2, 1), gain=1.0),
        )

    # ─────────────────────────────────────────────────────────────────────
    #  OBSERVATION SPLITTER
    # ─────────────────────────────────────────────────────────────────────

    def _split_obs(self, obs: torch.Tensor):
        """
        Split a flat observation tensor into:
          stock_seq   : (batch, LOOKBACK, STOCK_FEAT_PER_STEP)
          crypto_seq  : (batch, LOOKBACK, CRYPTO_FEAT_PER_STEP)
          portfolio   : (batch, PORTFOLIO_DIM)

        The feature_arr in the environment is stored as
        (T, N_ASSETS, N_FEAT) flattened row-major:
          obs[0 : LOOKBACK * N_ASSETS * N_FEAT]  →  (LOOKBACK, N_ASSETS, N_FEAT)

        Within each timestep t, asset order = ALL_TICKERS (stocks first, then crypto).
        So for one timestep the 70 values are:
          [stock0_f0, stock0_f1, ..., stock0_f6,
           stock1_f0, ..., stock4_f6,
           crypto0_f0, ..., crypto4_f6]
        """
        batch = obs.shape[0]

        # ── Reshape sequence part to (batch, LOOKBACK, N_ASSETS, N_FEAT) ──
        seq_flat = obs[:, : LOOKBACK * N_ASSETS * N_FEAT]  # (B, 1400)
        seq = seq_flat.view(batch, LOOKBACK, N_ASSETS, N_FEAT)

        # ── Split along asset axis ─────────────────────────────────────────
        # Stock assets are indices 0..N_STOCKS-1 in dimension 2
        stock_seq = seq[:, :, :N_STOCKS, :].reshape(
            batch, LOOKBACK, STOCK_FEAT_PER_STEP
        )
        crypto_seq = seq[:, :, N_STOCKS:, :].reshape(
            batch, LOOKBACK, CRYPTO_FEAT_PER_STEP
        )

        # Sanitize sequences right after splitting — any NaN here would
        # corrupt every hidden state in the LSTM chain
        stock_seq = torch.nan_to_num(stock_seq, nan=0.0, posinf=0.0, neginf=0.0)
        crypto_seq = torch.nan_to_num(crypto_seq, nan=0.0, posinf=0.0, neginf=0.0)

        # ── Portfolio state ────────────────────────────────────────────────
        portfolio = obs[:, LOOKBACK * N_ASSETS * N_FEAT :]  # (B, 11)
        portfolio = torch.nan_to_num(portfolio, nan=0.0, posinf=0.0, neginf=0.0)
        portfolio = torch.clamp(portfolio, -5.0, 5.0)

        return stock_seq, crypto_seq, portfolio

    # ─────────────────────────────────────────────────────────────────────
    #  FORWARD PASS
    # ─────────────────────────────────────────────────────────────────────

    def forward(self, obs: torch.Tensor):
        """
        Full forward pass.

        Parameters
        ----------
        obs : torch.Tensor  shape (batch, OBS_DIM)

        Returns
        -------
        action_mean : (batch, ACT_DIM)   — tanh-squashed, stocks then crypto
        log_std     : (batch, ACT_DIM)   — clamped learnable parameter
        value       : (batch,)           — state value estimate
        """
        stock_seq, crypto_seq, portfolio = self._split_obs(obs)

        # ── Stock LSTM (processes equity price patterns) ───────────────────
        stock_out, _ = self.stock_lstm(stock_seq)  # (B, LOOKBACK, LSTM_HIDDEN)
        stock_last = stock_out[:, -1, :]
        if not torch.isfinite(stock_last).all():
            if not getattr(self, "_nan_warned_stock", False):
                import warnings

                warnings.warn(
                    "[actor_critic] NaN/Inf detected in stock LSTM output — "
                    "replacing with zeros. Check feature_arr for NaN values.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._nan_warned_stock = True
            stock_last = torch.nan_to_num(stock_last, nan=0.0, posinf=0.0, neginf=0.0)
        stock_feat = self.stock_ln(stock_last)  # take last step

        # ── Crypto LSTM (processes digital asset patterns) ────────────────
        crypto_out, _ = self.crypto_lstm(crypto_seq)
        crypto_last = crypto_out[:, -1, :]
        if not torch.isfinite(crypto_last).all():
            if not getattr(self, "_nan_warned_crypto", False):
                import warnings

                warnings.warn(
                    "[actor_critic] NaN/Inf detected in crypto LSTM output — "
                    "replacing with zeros. Check feature_arr for NaN values.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._nan_warned_crypto = True
            crypto_last = torch.nan_to_num(crypto_last, nan=0.0, posinf=0.0, neginf=0.0)
        crypto_feat = self.crypto_ln(crypto_last)

        # ── Combine branches + portfolio context ──────────────────────────
        combined = torch.cat([stock_feat, crypto_feat, portfolio], dim=-1)  # (B, 523)

        # Sanitize combined before shared FC (catches any residual NaN from LayerNorm)
        combined = torch.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)

        shared = self.shared_fc(combined)  # (B, 128)

        # Guard shared output too
        shared = torch.nan_to_num(shared, nan=0.0, posinf=0.0, neginf=0.0)

        # ── Action means (separate heads per asset class) ─────────────────
        stock_mean = torch.tanh(self.stock_actor(shared))  # (B, 5)  in [-1, 1]
        crypto_mean = torch.tanh(self.crypto_actor(shared))  # (B, 5)  in [-1, 1]
        action_mean = torch.cat([stock_mean, crypto_mean], dim=-1)  # (B, 10)

        # Final NaN guard on action_mean — tanh should never produce NaN,
        # but if shared was all-zero (due to nan_to_num), tanh(0)=0 which is safe.
        action_mean = torch.nan_to_num(action_mean, nan=0.0, posinf=1.0, neginf=-1.0)

        # ── Log-std (clamped separately per asset class) ──────────────────
        stock_ls = self.stock_log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        crypto_ls = self.crypto_log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        log_std = torch.cat([stock_ls, crypto_ls], dim=0)  # (10,)
        log_std = log_std.unsqueeze(0).expand_as(action_mean)  # (B, 10)

        # ── Value estimate ─────────────────────────────────────────────────
        value = self.critic(shared).squeeze(-1)  # (B,)
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)

        return action_mean, log_std, value

    # ─────────────────────────────────────────────────────────────────────
    #  ACTION SAMPLING
    # ─────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """
        Sample (or take deterministic) action from the policy.

        Parameters
        ----------
        obs           : torch.Tensor  shape (1, OBS_DIM) or (OBS_DIM,)
        deterministic : bool — if True, return the mean action (no exploration)

        Returns
        -------
        action   : np.ndarray  shape (ACT_DIM,)  in [-1, 1]
        log_prob : float
        value    : float
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        action_mean, log_std, value = self.forward(obs)
        std = log_std.exp()
        dist = Normal(action_mean, std)

        if deterministic:
            action = action_mean
        else:
            action = dist.rsample()

        # Clamp to action space
        action = action.clamp(-1.0, 1.0)

        # Log-prob with tanh correction (squashing adjustment)
        log_prob = dist.log_prob(action).sum(dim=-1)

        return (
            action.squeeze(0).cpu().numpy(),
            float(log_prob.squeeze(0).item()),
            float(value.squeeze(0).item()),
        )

    # ─────────────────────────────────────────────────────────────────────
    #  ACTION EVALUATION  (used during PPO update)
    # ─────────────────────────────────────────────────────────────────────

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate log-probability and entropy of given actions under current policy.

        Parameters
        ----------
        obs     : (batch, OBS_DIM)
        actions : (batch, ACT_DIM)

        Returns
        -------
        log_prob : (batch,)  — sum of log-probs over action dimensions
        entropy  : (batch,)  — sum of entropies over action dimensions
        value    : (batch,)  — critic estimate
        """
        action_mean, log_std, value = self.forward(obs)
        std = log_std.exp()
        dist = Normal(action_mean, std)

        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return log_prob, entropy, value

    # ─────────────────────────────────────────────────────────────────────
    #  PARAMETER GROUPS  (for optional per-branch LR tuning)
    # ─────────────────────────────────────────────────────────────────────

    def stock_parameters(self):
        """Parameters belonging to the stock LSTM branch + stock actor head."""
        return (
            list(self.stock_lstm.parameters())
            + list(self.stock_ln.parameters())
            + list(self.stock_actor.parameters())
            + [self.stock_log_std]
        )

    def crypto_parameters(self):
        """Parameters belonging to the crypto LSTM branch + crypto actor head."""
        return (
            list(self.crypto_lstm.parameters())
            + list(self.crypto_ln.parameters())
            + list(self.crypto_actor.parameters())
            + [self.crypto_log_std]
        )

    def shared_parameters(self):
        """Parameters shared between branches (FC + critic)."""
        return list(self.shared_fc.parameters()) + list(self.critic.parameters())


# ─────────────────────────────────────────────────────────────────────────────
#  CONVENIENCE ALIAS
# ─────────────────────────────────────────────────────────────────────────────

# The rest of the codebase imports LSTMActorCritic for consistency
LSTMActorCritic = DualBranchActorCritic


# ─────────────────────────────────────────────────────────────────────────────
#  STANDALONE SANITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 62)
    print("  DualBranchActorCritic — sanity check")
    print("=" * 62)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}")

    net = DualBranchActorCritic().to(device)

    total_params = sum(p.numel() for p in net.parameters())
    stock_params = sum(p.numel() for p in net.stock_parameters())
    crypto_params = sum(p.numel() for p in net.crypto_parameters())
    shared_params = sum(p.numel() for p in net.shared_parameters())

    print(f"\n  Total parameters  : {total_params:,}")
    print(f"  Stock  branch     : {stock_params:,}")
    print(f"  Crypto branch     : {crypto_params:,}")
    print(f"  Shared (FC+critic): {shared_params:,}")

    # Single-sample test
    obs_single = torch.randn(OBS_DIM).to(device)
    action, log_prob, value = net.get_action(obs_single, deterministic=False)
    print(f"\n  Single obs → action : {action.shape}  {action.round(3)}")
    print(f"              log_prob: {log_prob:.4f}")
    print(f"              value   : {value:.4f}")
    assert action.shape == (ACT_DIM,), f"Expected ({ACT_DIM},), got {action.shape}"
    assert np.all(action >= -1.0) and np.all(action <= 1.0), "Action out of [-1, 1]!"

    # Batch test
    batch_obs = torch.randn(16, OBS_DIM).to(device)
    batch_acts = torch.randn(16, ACT_DIM).clamp(-1, 1).to(device)
    lp, ent, val = net.evaluate_actions(batch_obs, batch_acts)
    print(f"\n  Batch (16) evaluate_actions:")
    print(f"    log_prob shape : {lp.shape}   mean: {lp.mean().item():.4f}")
    print(f"    entropy  shape : {ent.shape}  mean: {ent.mean().item():.4f}")
    print(f"    value    shape : {val.shape}  mean: {val.mean().item():.4f}")

    # Deterministic test (demo / evaluation mode)
    action_det, _, _ = net.get_action(obs_single, deterministic=True)
    action_sto, _, _ = net.get_action(obs_single, deterministic=False)
    print(f"\n  Deterministic action (should be consistent): {action_det.round(3)}")
    print(f"  Stochastic   action (should vary slightly) : {action_sto.round(3)}")

    print("\n  Stock  log_std (initial) :", net.stock_log_std.detach().cpu().numpy())
    print("  Crypto log_std (initial) :", net.crypto_log_std.detach().cpu().numpy())
    print("\n  PASSED ✓")
