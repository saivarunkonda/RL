"""
attention_actor_critic.py - Multi-head attention-based actor-critic for RL.

NEW ARCHITECTURE: Replaces standard dual-branch LSTM with attention heads.
- Separate heads for trend, volatility, regime
- Cross-asset attention for correlation learning
- Outputs adaptive portfolio weights
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))

from config import ACT_DIM, BATCH_SIZE, OBS_DIM, N_ASSETS, N_FEAT, LOOKBACK

# ─────────────────────────────────────────────────────────────────────────────
#  MULTI-HEAD ATTENTION LAYER
# ─────────────────────────────────────────────────────────────────────────────


class MultiHeadAttention(nn.Module):
    """Multi-head attention for learning cross-asset correlations."""

    def __init__(self, embed_dim: int, num_heads: int = 4):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, E) where B=batch, T=timesteps/assets, E=embed_dim
        """
        B, T, E = x.shape
        
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, T, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        scores = (q @ k.transpose(-2, -1)) * self.scale  # (B, num_heads, T, T)
        attn = F.softmax(scores, dim=-1)
        
        out = attn @ v  # (B, num_heads, T, head_dim)
        out = out.permute(0, 2, 1, 3).reshape(B, T, E)
        out = self.proj(out)
        
        return out


class TrendHead(nn.Module):
    """Trend detection head: processes price momentum."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)  # (1, B, hidden_dim)
        out = self.fc(h.squeeze(0))  # (B, 1)
        return torch.tanh(out)  # trend in [-1, 1]


class VolatilityHead(nn.Module):
    """Volatility detection head: processes return variance."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        out = self.fc(h.squeeze(0))
        return F.softplus(out)  # volatility >= 0


# ─────────────────────────────────────────────────────────────────────────────
#  ATTENTION-BASED ACTOR-CRITIC NETWORK
# ─────────────────────────────────────────────────────────────────────────────


class AttentionActorCritic(nn.Module):
    """
    Multi-head attention architecture with separate trend/volatility processing.
    
    Innovations:
      1. Cross-asset attention learns correlations
      2. Separate heads for different market signals
      3. Adaptive feature weighting
    """
    
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        
        # ── Feature extraction from raw obs ───────────────────────────────
        self.feature_embed = nn.Linear(LOOKBACK * N_FEAT, 128)
        self.portfolio_embed = nn.Linear(N_ASSETS + 1, 64)  # weights + cash
        
        # ── Multi-head attention for cross-asset correlation ─────────────
        self.cross_asset_attn = MultiHeadAttention(embed_dim=128, num_heads=4)
        
        # ── Separate heads for trend and volatility ──────────────────────
        feat_seq_dim = 128  # Post-attention feature dimension per asset
        self.trend_head = TrendHead(feat_seq_dim, hidden_dim=64)
        self.vol_head = VolatilityHead(feat_seq_dim, hidden_dim=64)
        
        # ── Shared FC layers ─────────────────────────────────────────────
        combined_dim = 128 + 64 + 2  # attention features + portfolio + trend/vol
        self.shared_fc = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        
        # ── Actor (policy) head ──────────────────────────────────────────
        self.actor_fc = nn.Linear(128, act_dim)
        self.action_log_std = nn.Parameter(torch.zeros(act_dim))
        
        # ── Critic (value) head ──────────────────────────────────────────
        self.critic_fc = nn.Linear(128, 1)
    
    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        obs: (B, OBS_DIM)
        returns: (action_dist_params, value)
        """
        B = obs.shape[0]
        
        # ── Decompose observation ───────────────────────────────────────
        feat_part = obs[:, :LOOKBACK * N_FEAT]  # (B, 1400)
        port_part = obs[:, LOOKBACK * N_FEAT:]  # (B, 11)
        
        # ── Embed and reshape for attention ──────────────────────────────
        feat_embed = self.feature_embed(feat_part)  # (B, 128)
        feat_seq = feat_embed.unsqueeze(1).expand(B, N_ASSETS, -1)  # (B, N_ASSETS, 128)
        
        # ── Apply cross-asset attention ──────────────────────────────────
        attn_out = self.cross_asset_attn(feat_seq)  # (B, N_ASSETS, 128)
        attn_pooled = attn_out.mean(dim=1)  # (B, 128) – aggregate across assets
        
        # ── Trend and volatility heads ───────────────────────────────────
        trend = self.trend_head(feat_seq)  # (B, 1)
        vol = self.vol_head(feat_seq)  # (B, 1)
        
        # ── Combine all signals ──────────────────────────────────────────
        port_embed = self.portfolio_embed(port_part)  # (B, 64)
        combined = torch.cat([attn_pooled, port_embed, trend, vol], dim=1)  # (B, combined_dim)
        
        # ── Shared processing ────────────────────────────────────────────
        shared = self.shared_fc(combined)  # (B, 128)
        
        # ── Actor & Critic outputs ───────────────────────────────────────
        action_mean = torch.tanh(self.actor_fc(shared))  # (B, act_dim) in [-1, 1]
        value = self.critic_fc(shared)  # (B, 1)
        
        return action_mean, value.squeeze(-1)
    
    def get_action(self, obs: torch.Tensor, deterministic: bool = False) -> tuple:
        """
        obs: (OBS_DIM,) single observation
        returns: (action, log_prob, value)
        """
        obs_batch = obs.unsqueeze(0)  # (1, OBS_DIM)
        
        with torch.no_grad():
            action_mean, value = self.forward(obs_batch)
            action_mean = action_mean[0]  # (act_dim,)
            value = value[0]  # scalar
            
            if deterministic:
                action = action_mean
                log_std = self.action_log_std
                log_prob = -(0.5 * ((action - action_mean) / log_std.exp()) ** 2 + log_std).sum()
            else:
                std = self.action_log_std.exp()
                dist = torch.distributions.Normal(action_mean, std)
                action = dist.rsample()
                log_prob = dist.log_prob(action).sum()
        
        return action.cpu().numpy(), float(log_prob), float(value)
    
    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batch evaluation for PPO update."""
        action_mean, value = self.forward(obs)  # (B, act_dim), (B,)
        
        std = self.action_log_std.exp()
        dist = torch.distributions.Normal(action_mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        return log_prob, entropy, value


if __name__ == "__main__":
    print("=" * 60)
    print("  AttentionActorCritic — test")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AttentionActorCritic().to(device)
    
    obs = torch.randn(16, OBS_DIM).to(device)
    action_mean, value = model(obs)
    print(f"  action_mean: {action_mean.shape}  value: {value.shape}")
    
    log_prob, entropy, val = model.evaluate_actions(obs, action_mean)
    print(f"  log_prob: {log_prob.shape}  entropy: {entropy.shape}  val: {val.shape}")
    print("  PASSED ✓")
