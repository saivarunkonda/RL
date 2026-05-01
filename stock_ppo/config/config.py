"""
config.py - Central configuration for the Stock & Crypto PPO Trading Simulator.

All shared constants (tickers, dimensions, hyperparameters, paths) live here.
Every other module imports from this file — never hard-code values elsewhere.
"""

import os

# ═══════════════════════════════════════════════════════════════════════════
#  ASSETS
# ═══════════════════════════════════════════════════════════════════════════

TICKERS_STOCKS = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
TICKERS_CRYPTO = ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "ADA-USD"]
ALL_TICKERS = TICKERS_STOCKS + TICKERS_CRYPTO  # 10 assets total

ASSET_LABELS = {  # short display names for the UI
    "AAPL": "Apple",
    "GOOGL": "Google",
    "MSFT": "Microsoft",
    "TSLA": "Tesla",
    "AMZN": "Amazon",
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
    "BNB-USD": "BNB",
    "SOL-USD": "Solana",
    "ADA-USD": "Cardano",
}

ASSET_COLORS = {  # per-asset colours used in charts
    "AAPL": (100, 200, 255),
    "GOOGL": (80, 200, 120),
    "MSFT": (0, 120, 215),
    "TSLA": (220, 50, 50),
    "AMZN": (255, 165, 0),
    "BTC-USD": (247, 147, 26),
    "ETH-USD": (98, 126, 234),
    "BNB-USD": (243, 186, 47),
    "SOL-USD": (20, 241, 149),
    "ADA-USD": (0, 51, 173),
}

N_ASSETS = len(ALL_TICKERS)  # 10

# Asset indices for masking
STOCK_INDICES = list(range(len(TICKERS_STOCKS)))  # [0, 1, 2, 3, 4]
CRYPTO_INDICES = list(range(len(TICKERS_STOCKS), len(ALL_TICKERS)))  # [5, 6, 7, 8, 9]

# ═══════════════════════════════════════════════════════════════════════════
#  OBSERVATION & ACTION DIMENSIONS
# ═══════════════════════════════════════════════════════════════════════════

LOOKBACK = 20  # days of price history fed to the LSTM
N_FEAT = 7  # features per asset per day:
#   [daily_return, vol_ratio, rsi_14,
#    macd_signal, bb_position, momentum_5, volatility_10]

# LSTM receives one vector per timestep: all assets × features
SEQ_INPUT_DIM = N_ASSETS * N_FEAT  # 70  (fed at each of LOOKBACK steps)

# External factors appended with portfolio state
EXT_FACTOR_DIM = 3  # [stock_sent_trend, crypto_sent_trend, market_risk_regime]

# Portfolio state appended after LSTM output
PORTFOLIO_DIM = N_ASSETS + 1 + EXT_FACTOR_DIM  # 14  (10 weights + cash + 3 factors)

# Total flat observation size
OBS_DIM = LOOKBACK * SEQ_INPUT_DIM + PORTFOLIO_DIM  # 20*70 + 14 = 1414

# Action: one continuous value per asset in [-1, +1]
#   +1 → allocate maximum cash to this asset
#   -1 → sell entire position in this asset
#    0 → hold
ACT_DIM = N_ASSETS  # 10

# ═══════════════════════════════════════════════════════════════════════════
#  TRADING ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════

INITIAL_BALANCE = 100_000.0  # starting capital ($)
TRANSACTION_COST = 0.001  # 0.1 % per trade (both buy and sell)
MIN_PORTFOLIO_RATIO = 0.10  # episode ends if value < 10 % of initial
MAX_POSITION_FRAC = 0.40  # max fraction of portfolio in one asset
REWARD_SCALING = 100.0  # multiply daily reward for gradient stability

# ═══════════════════════════════════════════════════════════════════════════
#  DATA DATES
# ═══════════════════════════════════════════════════════════════════════════

TRAIN_START = "2019-01-01"
TRAIN_END = "2022-12-31"
TEST_START = "2023-01-01"
TEST_END = "2024-12-31"

# ═══════════════════════════════════════════════════════════════════════════
#  NEURAL NETWORK ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════

LSTM_HIDDEN = 256  # hidden units per LSTM layer
LSTM_LAYERS = 2  # stacked LSTM layers
FC_HIDDEN = 128  # hidden units in Actor / Critic FC heads
LOG_STD_MIN = -4.0  # clamp log_std for numerical stability
LOG_STD_MAX = 0.5

# ═══════════════════════════════════════════════════════════════════════════
#  PPO HYPERPARAMETERS
# ═══════════════════════════════════════════════════════════════════════════
# BUGFIX (Apr 2026): Reduced entropy coef and clip eps to stabilize training
# - ENTROPY_COEF reduced from 0.01 to 0.001 (was causing policy to become MORE random)
# - CLIP_EPS reduced from 0.2 to 0.1 (27% clip fraction was too high)
# See BUG_ANALYSIS_AND_FIXES.md for full details

LR = 2e-4  # Adam learning rate (throughput profile: slightly lower for larger batches)
GAMMA = 0.99  # discount factor
GAE_LAMBDA = 0.95  # GAE smoothing parameter
CLIP_EPS = 0.1  # PPO clipping epsilon (FIXED: was 0.2, causing 27-39% clip fraction)
VALUE_COEF = 0.5  # critic loss weight
ENTROPY_COEF = 0.001  # entropy bonus (FIXED: was 0.01, causing entropy to increase)
MAX_GRAD_NORM = 0.5  # gradient clipping
N_STEPS = 2048  # environment steps collected per rollout (throughput profile)
BATCH_SIZE = 256  # mini-batch size for PPO updates (throughput profile)
N_EPOCHS = 6  # PPO update epochs per rollout (throughput profile)
TOTAL_TIMESTEPS = 1_000_000

# ═══════════════════════════════════════════════════════════════════════════
#  SIMULATION / UI
# ═══════════════════════════════════════════════════════════════════════════

SIM_WIN_W = 1280
SIM_WIN_H = 780
SIM_FPS = 60

# Palette
UI_BG = (10, 12, 22)
UI_PANEL_BG = (16, 18, 32)
UI_BORDER = (40, 44, 72)
UI_DIVIDER = (45, 50, 82)
UI_WHITE = (228, 230, 255)
UI_GRAY = (120, 124, 160)
UI_DARK_GRAY = (52, 56, 88)
UI_YELLOW = (255, 210, 0)
UI_CYAN = (0, 210, 255)
UI_GREEN = (48, 220, 90)
UI_RED = (220, 62, 62)
UI_ORANGE = (255, 148, 38)
UI_BLUE = (58, 118, 255)
UI_PURPLE = (160, 80, 255)

HUMAN_COLOR = (48, 220, 90)  # equity curve colour for human
AI_COLOR = (58, 118, 255)  # equity curve colour for AI
MARKET_COLOR = (160, 160, 200)  # equity curve colour for market benchmark

# ═══════════════════════════════════════════════════════════════════════════
#  FILE PATHS
# ═══════════════════════════════════════════════════════════════════════════

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CACHE_DIR = os.path.join(BASE_DIR, "data", "cache")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "ppo_trader.pth")
SCALER_PATH = os.path.join(DATA_CACHE_DIR, "scaler_params.npz")
TRAIN_CSV = os.path.join(DATA_CACHE_DIR, "train_data.csv")
TEST_CSV = os.path.join(DATA_CACHE_DIR, "test_data.csv")

# ═══════════════════════════════════════════════════════════════════════════
#  MISC
# ═══════════════════════════════════════════════════════════════════════════

RANDOM_SEED = 42
