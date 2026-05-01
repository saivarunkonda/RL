"""
trading_env.py - Custom Gymnasium trading environment for stocks + crypto.

KEY DESIGN: Stocks and crypto are treated DIFFERENTLY at every step:

  Stocks  : max single position = 30 % of portfolio
            transaction cost    = 0.1 %
            reward scaling      = 100× daily return
            action sensitivity  = moderate (smooth markets)

  Crypto  : max single position = 20 % of portfolio   (tighter — more volatile)
            transaction cost    = 0.2 %                (higher — wider spreads)
            reward scaling      = 80×  daily return    (lower   — wilder swings)
            action sensitivity  = dampened by 0.7×     (prevent over-trading)

Both asset classes share the same action / observation interfaces so the
PPO agent can learn a unified policy while still respecting the structural
differences between equities and digital assets.
"""

import os
import sys

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Allow running this file standalone
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import (
    ACT_DIM,
    ALL_TICKERS,
    EXT_FACTOR_DIM,
    INITIAL_BALANCE,
    LOOKBACK,
    MIN_PORTFOLIO_RATIO,
    N_ASSETS,
    N_FEAT,
    OBS_DIM,
    PORTFOLIO_DIM,
    REWARD_SCALING,
    SEQ_INPUT_DIM,
    TICKERS_CRYPTO,
    TICKERS_STOCKS,
)

# ─────────────────────────────────────────────────────────────────────────────
#  PER-ASSET-CLASS TRADING PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

STOCK_TC = 0.001  # 0.10 % transaction cost per trade
CRYPTO_TC = 0.002  # 0.20 % transaction cost per trade

STOCK_MAX_POS = 0.30  # max 30 % of portfolio in any single stock
CRYPTO_MAX_POS = 0.20  # max 20 % of portfolio in any single crypto

STOCK_REWARD_SCALE = 100.0
CRYPTO_REWARD_SCALE = 80.0  # scaled lower — wilder daily swings

CRYPTO_ACTION_DAMP = 0.70  # multiply crypto actions by this before execution
# prevents the agent from over-reacting to noise

HOLD_THRESHOLD = 0.05  # |action| < this → treat as HOLD (no trade)
MIN_TRADE_VALUE = 10.0  # ignore trades worth less than $10

# Per-asset lookups (populated once at module level)
_IS_CRYPTO = np.array([t in TICKERS_CRYPTO for t in ALL_TICKERS], dtype=bool)
_TC = np.where(_IS_CRYPTO, CRYPTO_TC, STOCK_TC).astype(np.float32)
_MAX_POS = np.where(_IS_CRYPTO, CRYPTO_MAX_POS, STOCK_MAX_POS).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  ENVIRONMENT
# ─────────────────────────────────────────────────────────────────────────────


class TradingEnv(gym.Env):
    """
    Multi-asset trading environment for 5 stocks + 5 crypto assets.

    Parameters
    ----------
    feature_arr  : np.ndarray  (T, N_ASSETS, N_FEAT)  — normalised features
    raw_prices   : np.ndarray  (T, N_ASSETS)           — un-normalised close prices
    dates        : list[str]   length T                — date strings
    mode         : 'train' | 'test'
        train → random episode start within the array
        test  → always starts at LOOKBACK (full deterministic replay)

    Observation space : Box(-inf, inf, (OBS_DIM,))  = (1411,)
        First  LOOKBACK * SEQ_INPUT_DIM = 1400 values → normalised feature sequence
        Last   PORTFOLIO_DIM = 14 values              → portfolio weights + cash + external factors

    Action space : Box(-1, 1, (ACT_DIM,))  = (10,)
        Positive  → buy   (fraction of available cash to spend on this asset)
        Negative  → sell  (fraction of current holding to liquidate)
        Near-zero → hold  (|a| < HOLD_THRESHOLD)
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        feature_arr: np.ndarray,
        raw_prices: np.ndarray,
        dates: list,
        mode: str = "train",
    ):
        super().__init__()

        assert feature_arr.shape[1] == N_ASSETS, (
            f"Expected {N_ASSETS} assets, got {feature_arr.shape[1]}"
        )
        assert feature_arr.shape[2] == N_FEAT, (
            f"Expected {N_FEAT} features, got {feature_arr.shape[2]}"
        )
        assert len(feature_arr) == len(raw_prices), (
            "feature_arr and raw_prices must have the same length"
        )

        self.feature_arr = feature_arr.astype(np.float32)
        self.raw_prices = raw_prices.astype(np.float32)
        self.dates = list(dates)
        self.mode = mode
        self.T = len(feature_arr)

        # Gymnasium spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32
        )

        # Episode tracking (initialised in reset)
        self.current_step = 0
        self.start_step = LOOKBACK
        self.end_step = self.T - 1
        self.cash = float(INITIAL_BALANCE)
        self.shares = np.zeros(N_ASSETS, dtype=np.float32)  # shares held
        self.portfolio_value_history: list[float] = []
        self.return_history: list[float] = []

        # Stock / crypto sub-portfolio value tracking (for split metrics)
        self.stock_value_history: list[float] = []
        self.crypto_value_history: list[float] = []

        self._prev_value = float(INITIAL_BALANCE)
        self._rng = np.random.default_rng(seed=None)

    # ─────────────────────────────────────────────────────────────────────
    #  RESET
    # ─────────────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Choose start index
        if self.mode == "train":
            # Random start: leave at least 252 steps (≈1 year) for the episode
            max_start = max(LOOKBACK + 1, self.T - 252)
            self.start_step = int(self._rng.integers(LOOKBACK, max_start + 1))
            self.current_step = self.start_step
            self.end_step = min(self.start_step + 252, self.T - 1)
        else:
            # Test: always replay from the beginning of the test array
            self.start_step = LOOKBACK
            self.current_step = LOOKBACK
            self.end_step = self.T - 1

        # Reset portfolio
        self.cash = float(INITIAL_BALANCE)
        self.shares = np.zeros(N_ASSETS, dtype=np.float32)

        # Reset history trackers
        self.portfolio_value_history = [float(INITIAL_BALANCE)]
        self.return_history = []
        # BUGFIX: Initialize with ACTUAL starting values (0.0) not division-by-near-zero trap
        # Stock sub-portfolio: sum of (shares × prices) for first 5 assets (always 0 at start)
        # Crypto sub-portfolio: sum of (shares × prices) for last 5 assets (always 0 at start)
        # BUT we must track the initial cash allocation to avoid returning NaN
        initial_stock_val = 0.0  # No shares allocated yet
        initial_crypto_val = 0.0  # No shares allocated yet
        self.stock_value_history = [initial_stock_val]
        self.crypto_value_history = [initial_crypto_val]
        self._stock_allocation = 0.0  # Track cash allocated to stocks
        self._crypto_allocation = 0.0  # Track cash allocated to crypto

        self._prev_value = float(INITIAL_BALANCE)

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    # ─────────────────────────────────────────────────────────────────────
    #  STEP
    # ─────────────────────────────────────────────────────────────────────

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # ── 1. Dampen crypto actions to reduce over-trading ───────────────
        crypto_mask = _IS_CRYPTO
        action[crypto_mask] *= CRYPTO_ACTION_DAMP

        # ── 2. Get current prices ─────────────────────────────────────────
        prices = self.raw_prices[self.current_step].copy()  # (N_ASSETS,)
        prices = np.where(prices <= 0, 1e-6, prices)  # guard zero prices

        portfolio_value_before = self._portfolio_value(prices)

        # ── 3. Execute trades (sells first, then buys) ────────────────────
        self._execute_sells(action, prices)
        self._execute_buys(action, prices)

        # ── 4. Advance time ───────────────────────────────────────────────
        self.current_step += 1
        new_prices = self.raw_prices[self.current_step].copy()
        new_prices = np.where(new_prices <= 0, 1e-6, new_prices)

        portfolio_value_after = self._portfolio_value(new_prices)

        # ── 5. Compute reward (separate scaling for stocks vs crypto) ─────
        reward = self._compute_reward(
            portfolio_value_before, portfolio_value_after, action
        )

        # ── 6. Track history ──────────────────────────────────────────────
        daily_return = (portfolio_value_after - self._prev_value) / (
            self._prev_value + 1e-10
        )
        self.portfolio_value_history.append(portfolio_value_after)
        self.return_history.append(daily_return)

        # Sub-portfolio values
        stock_val = float(np.dot(self.shares[:5], new_prices[:5]))
        crypto_val = float(np.dot(self.shares[5:], new_prices[5:]))
        self.stock_value_history.append(stock_val)
        self.crypto_value_history.append(crypto_val)

        self._prev_value = portfolio_value_after

        # ── 7. Termination conditions ─────────────────────────────────────
        min_value = INITIAL_BALANCE * MIN_PORTFOLIO_RATIO
        terminated = bool(portfolio_value_after < min_value)
        truncated = bool(self.current_step >= self.end_step)

        obs = self._get_obs()
        info = self._get_info(portfolio_value_after, daily_return, new_prices)

        return obs, float(reward), terminated, truncated, info

    # ─────────────────────────────────────────────────────────────────────
    #  TRADE EXECUTION HELPERS
    # ─────────────────────────────────────────────────────────────────────

    def _execute_sells(self, action: np.ndarray, prices: np.ndarray):
        """
        Sell phase: for each asset with action < -HOLD_THRESHOLD,
        sell  |action[i]| × current_shares[i]  shares.

        Transaction cost applied AFTER sale (deducted from cash received).
        """
        for i in range(N_ASSETS):
            if action[i] >= -HOLD_THRESHOLD:
                continue
            shares_to_sell = abs(action[i]) * self.shares[i]
            if shares_to_sell * prices[i] < MIN_TRADE_VALUE:
                continue

            proceeds = shares_to_sell * prices[i]
            tc = proceeds * _TC[i]
            self.shares[i] -= shares_to_sell
            self.cash += proceeds - tc

    def _execute_buys(self, action: np.ndarray, prices: np.ndarray):
        """
        Buy phase: for each asset with action > +HOLD_THRESHOLD,
        spend  action[i] × available_cash  on that asset.

        Position limits enforced: no single asset can exceed its class max.
        Transaction cost applied ON TOP of the purchase.
        """
        total_value = self._portfolio_value(prices)

        for i in range(N_ASSETS):
            if action[i] <= HOLD_THRESHOLD:
                continue
            if self.cash < MIN_TRADE_VALUE:
                break

            # How much cash to spend
            spend = action[i] * self.cash

            # Enforce position limit
            current_pos_value = self.shares[i] * prices[i]
            max_allowed_value = _MAX_POS[i] * total_value
            headroom = max_allowed_value - current_pos_value
            if headroom <= MIN_TRADE_VALUE:
                continue
            spend = min(spend, headroom, self.cash)
            if spend < MIN_TRADE_VALUE:
                continue

            tc = spend * _TC[i]
            net_spend = spend + tc  # total cash outflow
            net_spend = min(net_spend, self.cash)
            actual_spend = net_spend / (1.0 + _TC[i])

            shares_bought = actual_spend / prices[i]
            self.shares[i] += shares_bought
            self.cash -= net_spend
            self.cash = max(self.cash, 0.0)

    # ─────────────────────────────────────────────────────────────────────
    #  REWARD
    # ─────────────────────────────────────────────────────────────────────

    def _compute_reward(
        self,
        value_before: float,
        value_after: float,
        action: np.ndarray,
    ) -> float:
        """
        Composite reward with separate scaling for stocks vs crypto.

        Components
        ----------
        1. Stock sub-return  × STOCK_REWARD_SCALE
        2. Crypto sub-return × CRYPTO_REWARD_SCALE
        3. Volatility penalty  (applied every step using rolling std)
        4. Concentration penalty (penalises over-weighting any single asset)
        5. Inactivity bonus  (small reward for not trading = reducing costs)

        The use of separate reward scales means that a +1 % day for stocks
        and a +1 % day for crypto contribute differently to the gradient,
        helping the LSTM learn that the two asset classes need different
        risk-return trade-offs.
        """
        prices = self.raw_prices[self.current_step]
        total = self._portfolio_value(prices)

        # ── Sub-portfolio returns ─────────────────────────────────────────
        n_s = len(TICKERS_STOCKS)  # 5
        stock_val_now = float(np.dot(self.shares[:n_s], prices[:n_s]))
        crypto_val_now = float(np.dot(self.shares[n_s:], prices[n_s:]))

        # Approximate previous sub-values using history
        prev_stock = (
            self.stock_value_history[-1] if self.stock_value_history else stock_val_now
        )
        prev_crypto = (
            self.crypto_value_history[-1]
            if self.crypto_value_history
            else crypto_val_now
        )

        stock_ret = (stock_val_now - prev_stock) / (prev_stock + self.cash / 2 + 1e-10)
        crypto_ret = (crypto_val_now - prev_crypto) / (
            prev_crypto + self.cash / 2 + 1e-10
        )

        stock_reward = stock_ret * STOCK_REWARD_SCALE
        crypto_reward = crypto_ret * CRYPTO_REWARD_SCALE

        # ── Volatility penalty (only if we have enough history) ───────────
        vol_penalty = 0.0
        if len(self.return_history) >= 10:
            rolling_vol = float(np.std(self.return_history[-10:]))
            vol_penalty = -0.5 * rolling_vol * STOCK_REWARD_SCALE

        # ── Concentration penalty ─────────────────────────────────────────
        if total > 0:
            weights = (self.shares * prices) / total
            hhi = float(
                np.sum(weights**2)
            )  # Herfindahl index (0=diverse, 1=concentrated)
            conc_penalty = -0.2 * max(0.0, hhi - 0.3)  # penalise HHI > 0.3
        else:
            conc_penalty = 0.0

        # ── Inactivity bonus (small reward for holding — saves on tx costs) ─
        trading_volume = float(np.sum(np.abs(action)))
        hold_bonus = 0.01 * max(0.0, 1.0 - trading_volume / N_ASSETS)

        reward = stock_reward + crypto_reward + vol_penalty + conc_penalty + hold_bonus

        # Final clip to prevent gradient explosion from extreme market events
        return float(np.clip(reward, -20.0, 20.0))

    # ─────────────────────────────────────────────────────────────────────
    #  OBSERVATION BUILDER
    # ─────────────────────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """
        Build the flat observation vector of shape (OBS_DIM,) = (1414,).

        Layout:
          [0 : 1400]  → feature sequence: last LOOKBACK days × all assets × features
                        shape (LOOKBACK, N_ASSETS, N_FEAT) flattened row-major
          [1400:1414] → portfolio state: 10 asset weights + 1 cash weight + 3 external factors

        NaN / Inf Safety
        ----------------
        Technical indicators computed during the warmup period (RSI, MACD,
        Bollinger Bands) can leave NaN values in early rows of feature_arr.
        Any NaN that reaches the LSTM immediately propagates to every hidden
        state and produces NaN action_means — crashing training.

        We apply three layers of protection:
          1. Replace NaN / ±Inf in the raw window with 0.0
          2. Hard-clip every value to [-5, 5]  (consistent with preprocessor)
          3. Final np.nan_to_num on the assembled obs as a belt-and-braces check
        """
        # ── Feature sequence ──────────────────────────────────────────────
        start = max(0, self.current_step - LOOKBACK)
        end = self.current_step

        window = self.feature_arr[start:end].copy()  # (<=LOOKBACK, N_ASSETS, N_FEAT)

        # Layer 1: sanitize the raw feature window before flattening
        window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
        window = np.clip(window, -5.0, 5.0)

        # Pad with zeros at the front if we're near the beginning
        if len(window) < LOOKBACK:
            pad = np.zeros((LOOKBACK - len(window), N_ASSETS, N_FEAT), dtype=np.float32)
            window = np.concatenate([pad, window], axis=0)

        seq_flat = window.flatten()  # (LOOKBACK * N_ASSETS * N_FEAT,) = (1400,)

        # ── Portfolio weights ─────────────────────────────────────────────
        prices = self.raw_prices[self.current_step]
        # Guard against zero / NaN prices
        prices = np.nan_to_num(prices, nan=1.0, posinf=1.0, neginf=1.0)
        prices = np.where(prices <= 0, 1e-6, prices)

        total = self._portfolio_value(prices)
        if total > 1e-6:
            asset_weights = (self.shares * prices) / total
            cash_weight = self.cash / total
        else:
            asset_weights = np.zeros(N_ASSETS, dtype=np.float32)
            cash_weight = 1.0

        # Clamp weights to [0, 1] — rounding errors can push slightly outside
        asset_weights = np.clip(asset_weights, 0.0, 1.0)
        cash_weight = float(np.clip(cash_weight, 0.0, 1.0))

        external_state = self._compute_external_factor_state(self.current_step)
        portfolio_state = np.concatenate(
            [asset_weights, np.array([cash_weight], dtype=np.float32), external_state]
        ).astype(np.float32)

        obs = np.concatenate([seq_flat, portfolio_state]).astype(np.float32)

        # Layer 2: belt-and-braces final sanitize on the full obs vector
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        obs = np.clip(obs, -5.0, 5.0)

        assert obs.shape == (OBS_DIM,), f"Obs shape mismatch: {obs.shape} vs {OBS_DIM}"
        return obs

    def _compute_external_factor_state(self, step: int) -> np.ndarray:
        """
        Build lightweight external-factor channels for the observation.

        Returns a vector in [-1, 1] with shape (EXT_FACTOR_DIM,):
          0) stock_sent_trend   (proxy from stock momentum + return)
          1) crypto_sent_trend  (proxy from crypto momentum + return)
          2) market_risk_regime (inverse volatility proxy)
        """
        step = int(np.clip(step, 0, self.T - 1))
        feats = self.feature_arr[step]  # (N_ASSETS, N_FEAT)

        stock_idx = slice(0, len(TICKERS_STOCKS))
        crypto_idx = slice(len(TICKERS_STOCKS), N_ASSETS)

        # Feature index map from preprocessing pipeline
        ret_idx = 0
        mom_idx = 5
        vol_idx = 6

        stock_mom = float(np.mean(feats[stock_idx, mom_idx]))
        stock_ret = float(np.mean(feats[stock_idx, ret_idx]))
        crypto_mom = float(np.mean(feats[crypto_idx, mom_idx]))
        crypto_ret = float(np.mean(feats[crypto_idx, ret_idx]))
        market_vol = float(np.mean(feats[:, vol_idx]))

        stock_sent_trend = float(np.tanh(0.7 * stock_mom + 0.3 * stock_ret))
        crypto_sent_trend = float(np.tanh(0.7 * crypto_mom + 0.3 * crypto_ret))
        market_risk_regime = float(np.tanh(1.0 - market_vol))

        factors = np.array(
            [stock_sent_trend, crypto_sent_trend, market_risk_regime],
            dtype=np.float32,
        )
        factors = np.nan_to_num(factors, nan=0.0, posinf=0.0, neginf=0.0)
        factors = np.clip(factors, -1.0, 1.0)

        if EXT_FACTOR_DIM > 3:
            pad = np.zeros(EXT_FACTOR_DIM - 3, dtype=np.float32)
            factors = np.concatenate([factors, pad], axis=0)
        elif EXT_FACTOR_DIM < 3:
            factors = factors[:EXT_FACTOR_DIM]

        return factors

    # ─────────────────────────────────────────────────────────────────────
    #  INFO DICT  (used by simulation dashboard)
    # ─────────────────────────────────────────────────────────────────────

    def _get_info(
        self,
        portfolio_value: float | None = None,
        daily_return: float = 0.0,
        prices: np.ndarray | None = None,
    ) -> dict:
        if prices is None:
            prices = self.raw_prices[self.current_step]
        if portfolio_value is None:
            portfolio_value = self._portfolio_value(prices)

        holdings_value = self.shares * prices
        weights = np.zeros(N_ASSETS + 1, dtype=np.float32)
        if portfolio_value > 0:
            weights[:N_ASSETS] = (holdings_value / portfolio_value).astype(np.float32)
            weights[N_ASSETS] = float(self.cash / portfolio_value)

        date_str = (
            self.dates[self.current_step]
            if self.current_step < len(self.dates)
            else "?"
        )

        return {
            "portfolio_value": float(portfolio_value),
            "cash": float(self.cash),
            "daily_return": float(daily_return),
            "holdings_value": holdings_value.astype(np.float32),
            "positions": self.shares.copy(),
            "weights": weights,
            "prices": prices.copy(),
            "date": date_str,
            "step": int(self.current_step),
            "total_steps": int(self.end_step - self.start_step),
            # Separate stock / crypto sub-portfolio values
            "stock_value": float(np.dot(self.shares[:5], prices[:5])),
            "crypto_value": float(np.dot(self.shares[5:], prices[5:])),
            "external_factors": self._compute_external_factor_state(self.current_step),
            "tickers": ALL_TICKERS,
        }

    # ─────────────────────────────────────────────────────────────────────
    #  UTILITY
    # ─────────────────────────────────────────────────────────────────────

    def _portfolio_value(self, prices: np.ndarray) -> float:
        return float(self.cash + np.dot(self.shares, prices))

    def get_price_history(self, n: int = 30) -> np.ndarray:
        """
        Return raw close prices for the last n steps ending at current_step.

        Shape: (min(n, available_steps), N_ASSETS)
        Used by the simulation dashboard to draw price charts.
        """
        start = max(0, self.current_step - n)
        return self.raw_prices[start : self.current_step].copy()

    def get_current_prices(self) -> np.ndarray:
        """Return current close prices for all assets. Shape: (N_ASSETS,)"""
        return self.raw_prices[self.current_step].copy()

    def current_date(self) -> str:
        """Human-readable date string for the current step."""
        if self.current_step < len(self.dates):
            return self.dates[self.current_step]
        return "?"

    def progress(self) -> float:
        """Episode completion fraction in [0, 1]."""
        total = max(1, self.end_step - self.start_step)
        done = self.current_step - self.start_step
        return float(done / total)

    # ─────────────────────────────────────────────────────────────────────
    #  GYMNASIUM REQUIRED
    # ─────────────────────────────────────────────────────────────────────

    def render(self):
        """Text render for quick debugging."""
        prices = self.raw_prices[self.current_step]
        val = self._portfolio_value(prices)
        date = self.current_date()
        print(
            f"[TradingEnv] {date} | Value: ${val:,.2f} | "
            f"Cash: ${self.cash:,.2f} | Step: {self.current_step}"
        )

    def close(self):
        pass


# ─────────────────────────────────────────────────────────────────────────────
#  STANDALONE SANITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  TradingEnv — sanity check with random data")
    print("=" * 60)

    T = 500
    feat = np.random.randn(T, N_ASSETS, N_FEAT).astype(np.float32)
    prices = np.abs(np.random.randn(T, N_ASSETS).astype(np.float32) * 100 + 200)
    dates = [f"2023-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}" for i in range(T)]

    env = TradingEnv(feat, prices, dates, mode="test")
    obs, info = env.reset(seed=42)

    print(f"Obs shape   : {obs.shape}  (expected {OBS_DIM})")
    print(f"Action shape: {env.action_space.sample().shape}")
    print(f"Initial val : ${info['portfolio_value']:,.2f}")
    print(f"Start date  : {info['date']}")

    total_reward = 0.0
    for step in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if step % 10 == 9:
            print(
                f"  Step {step + 1:>3d} | Date: {info['date']} | "
                f"Value: ${info['portfolio_value']:,.2f} | "
                f"Reward: {reward:+.4f} | "
                f"Stock: ${info['stock_value']:,.2f} | "
                f"Crypto: ${info['crypto_value']:,.2f}"
            )
        if terminated or truncated:
            print(f"  Episode ended at step {step + 1}")
            break

    print(f"\nTotal reward over {step + 1} steps: {total_reward:.4f}")
    print(f"Stock  tx cost : {STOCK_TC:.3%}")
    print(f"Crypto tx cost : {CRYPTO_TC:.3%}")
    print(f"Stock  max pos : {STOCK_MAX_POS:.0%}")
    print(f"Crypto max pos : {CRYPTO_MAX_POS:.0%}")
    print("\nSanity check PASSED ✓")
