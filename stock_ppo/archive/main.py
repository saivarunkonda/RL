"""
main.py - Entry point for the Stock & Crypto PPO Trading Simulator.

Usage
-----
    python main.py train        # Train the PPO agent from scratch
    python main.py train resume # Resume training from saved checkpoint
    python main.py demo         # Watch the trained AI trade (test data)
    python main.py play         # YOU trade vs the AI — interactive mode
    python main.py data         # Download & preprocess data only
    python main.py test         # Run sanity checks on all components
    python main.py              # Show this menu
"""

import os
import sys

# ── Make sure the project root is on the Python path ─────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ═══════════════════════════════════════════════════════════════════════════
#  BANNER
# ═══════════════════════════════════════════════════════════════════════════

BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║   Stock & Crypto Portfolio Simulator  —  PPO + LSTM          ║
║   10 Assets · 5 Stocks · 5 Crypto · Human vs AI             ║
╠══════════════════════════════════════════════════════════════╣
║  Stocks : AAPL  GOOGL  MSFT  TSLA  AMZN                      ║
║  Crypto : BTC   ETH   BNB   SOL   ADA                        ║
╚══════════════════════════════════════════════════════════════╝
"""

MENU = """
  Commands
  ─────────────────────────────────────────────
  train          Train PPO agent from scratch
  train resume   Resume from saved checkpoint
  demo           Watch AI trade on test data
  play           Human vs AI (interactive)
  data           Download & preprocess data
  test           Sanity-check all components
  ─────────────────────────────────────────────
"""


# ═══════════════════════════════════════════════════════════════════════════
#  MODE HANDLERS
# ═══════════════════════════════════════════════════════════════════════════


def run_train(resume: bool = False) -> None:
    """Launch the PPO training loop."""
    print("\n[Main] Starting training …\n")
    from train import train

    train(resume=resume)


def run_demo() -> None:
    """Launch the pygame simulation in AI-only demo mode."""
    print("\n[Main] Launching demo simulation …\n")
    _launch_simulation("demo")


def run_play() -> None:
    """Launch the pygame simulation in Human vs AI mode."""
    print("\n[Main] Launching Human vs AI simulation …\n")
    _launch_simulation("play")


def run_data() -> None:
    """Download and preprocess data only (no training)."""
    print("\n[Main] Running data pipeline …\n")
    from data.preprocessor import prepare_datasets

    train_arr, test_arr, train_prices, test_prices, train_dates, test_dates = (
        prepare_datasets()
    )
    print(f"\n  Train : {train_arr.shape}  ({train_dates[0]} → {train_dates[-1]})")
    print(f"  Test  : {test_arr.shape}  ({test_dates[0]} → {test_dates[-1]})")
    print("\n[Main] Data pipeline complete. ✓")


def run_tests() -> None:
    """Run quick sanity checks on all major components."""
    import traceback

    results = []

    checks = [
        ("Config import", _check_config),
        ("Data downloader", _check_downloader),
        ("Feature engineering", _check_features),
        ("Trading environment", _check_env),
        ("Actor-Critic network", _check_network),
        ("Rollout buffer", _check_buffer),
        ("PPO agent", _check_agent),
    ]

    print("\n[Main] Running component sanity checks …\n")
    bar = "─" * 44

    for name, fn in checks:
        print(f"  {name:<30s} … ", end="", flush=True)
        try:
            fn()
            print("✓ PASS")
            results.append((name, True, None))
        except Exception as exc:
            print(f"✗ FAIL")
            tb = traceback.format_exc()
            results.append((name, False, tb))

    print(f"\n{bar}")
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"  Results: {passed}/{len(results)} checks passed")
    print(bar)

    for name, ok, tb in results:
        if not ok:
            print(f"\n  FAILED: {name}")
            print(tb)

    if passed == len(results):
        print("\n  ALL CHECKS PASSED ✓\n")
    else:
        print(f"\n  {len(results) - passed} check(s) failed. See output above.\n")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════
#  SIMULATION LAUNCHER
# ═══════════════════════════════════════════════════════════════════════════


def _launch_simulation(mode: str) -> None:
    """
    Launch the pygame simulation as a subprocess so it runs in its own
    process and does not block or interfere with the Python import system.
    """
    import subprocess

    sim_path = os.path.join(ROOT, "simulation", "simulation.py")

    if not os.path.exists(sim_path):
        print(f"[Main] ERROR: simulation script not found at:\n  {sim_path}")
        sys.exit(1)

    cmd = [sys.executable, sim_path, mode]
    print(f"[Main] Running: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, cwd=ROOT)

    if result.returncode != 0:
        print(f"\n[Main] Simulation exited with code {result.returncode}.")


# ═══════════════════════════════════════════════════════════════════════════
#  SANITY CHECK HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _check_config() -> None:
    from config import (
        ACT_DIM,
        ALL_TICKERS,
        LOOKBACK,
        N_ASSETS,
        N_FEAT,
        OBS_DIM,
        PORTFOLIO_DIM,
        SEQ_INPUT_DIM,
    )

    assert len(ALL_TICKERS) == N_ASSETS == 10
    assert OBS_DIM == LOOKBACK * SEQ_INPUT_DIM + PORTFOLIO_DIM
    assert ACT_DIM == N_ASSETS


def _check_downloader() -> None:
    import os

    from config import DATA_CACHE_DIR

    # Just check the module imports cleanly and cache dir can be created
    from data.downloader import load_or_download_train  # noqa: F401

    os.makedirs(DATA_CACHE_DIR, exist_ok=True)


def _check_features() -> None:
    import numpy as np
    from data.features import (
        CRYPTO_PARAMS,
        FEATURE_NAMES,
        STOCK_PARAMS,
        compute_ticker_features,
    )

    assert len(FEATURE_NAMES) == 7
    assert "rsi_14" in FEATURE_NAMES
    # Quick compute on synthetic data
    import pandas as pd

    idx = pd.date_range("2020-01-01", periods=100, freq="B")
    close = pd.Series(100 + np.cumsum(np.random.randn(100)), index=idx)
    volume = pd.Series(np.abs(np.random.randn(100)) * 1e6 + 1e6, index=idx)
    df = compute_ticker_features(close, close, close, volume, "AAPL")
    assert df.shape[1] == 7, f"Expected 7 feature columns, got {df.shape[1]}"


def _check_env() -> None:
    import numpy as np
    from config import ACT_DIM, N_ASSETS, N_FEAT, OBS_DIM
    from env.trading_env import TradingEnv

    T = 300
    feat = np.random.randn(T, N_ASSETS, N_FEAT).astype("float32")
    prices = (np.abs(np.random.randn(T, N_ASSETS)) * 100 + 50).astype("float32")
    dates = [f"2023-01-{i % 28 + 1:02d}" for i in range(T)]

    env = TradingEnv(feat, prices, dates, mode="test")
    obs, info = env.reset(seed=42)
    assert obs.shape == (OBS_DIM,), f"obs shape {obs.shape}"

    action = env.action_space.sample()
    assert action.shape == (ACT_DIM,)

    obs2, reward, term, trunc, info2 = env.step(action)
    assert obs2.shape == (OBS_DIM,)
    assert isinstance(reward, float)
    assert "portfolio_value" in info2
    assert "stock_value" in info2
    assert "crypto_value" in info2


def _check_network() -> None:
    import numpy as np
    import torch
    from agent.actor_critic import DualBranchActorCritic
    from config import ACT_DIM, OBS_DIM

    net = DualBranchActorCritic()
    obs = torch.randn(4, OBS_DIM)
    mean, log_std, value = net(obs)
    assert mean.shape == (4, ACT_DIM)
    assert log_std.shape == (4, ACT_DIM)
    assert value.shape == (4,)

    # Single action
    obs1 = torch.randn(OBS_DIM)
    action, lp, v = net.get_action(obs1, deterministic=False)
    assert action.shape == (ACT_DIM,)
    assert all(-1.0 <= a <= 1.0 for a in action), "Action out of [-1, 1]"


def _check_buffer() -> None:
    import numpy as np
    from agent.rollout_buffer import RolloutBuffer
    from config import ACT_DIM, BATCH_SIZE, N_STEPS, OBS_DIM

    buf = RolloutBuffer(n_steps=N_STEPS, obs_dim=OBS_DIM, act_dim=ACT_DIM)
    rng = np.random.default_rng(0)
    for _ in range(N_STEPS):
        buf.add(
            rng.standard_normal(OBS_DIM).astype("float32"),
            rng.uniform(-1, 1, ACT_DIM).astype("float32"),
            float(rng.standard_normal()),
            bool(rng.random() < 0.02),
            float(rng.standard_normal()),
            float(rng.standard_normal()),
        )
    assert buf.full
    buf.compute_gae(last_value=0.0)
    batches = list(buf.get_batches(BATCH_SIZE))
    assert len(batches) >= 1
    buf.clear()
    assert buf.ptr == 0


def _check_agent() -> None:
    import numpy as np
    from agent.ppo_agent import PPOAgent
    from config import ACT_DIM, N_STEPS, OBS_DIM

    agent = PPOAgent()
    obs = np.random.randn(OBS_DIM).astype("float32")

    # Fill buffer
    for i in range(N_STEPS):
        action, lp, val = agent.get_action(obs)
        agent.store(obs, action, float(np.random.randn()), i == N_STEPS - 1, val, lp)
        obs = np.random.randn(OBS_DIM).astype("float32")

    assert agent.buffer_full()
    losses = agent.update()
    assert "actor_loss" in losses
    assert "crypto_grad_norm" in losses
    assert "stock_grad_norm" in losses


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════


def main() -> None:
    print(BANNER)

    args = [a.lower() for a in sys.argv[1:]]

    if not args:
        print(MENU)
        return

    cmd = args[0]

    if cmd == "train":
        resume = len(args) > 1 and args[1] == "resume"
        run_train(resume=resume)

    elif cmd == "demo":
        run_demo()

    elif cmd == "play":
        run_play()

    elif cmd == "data":
        run_data()

    elif cmd in ("test", "sanity"):
        run_tests()

    else:
        print(f"[Main] Unknown command: '{cmd}'")
        print(MENU)
        sys.exit(1)


if __name__ == "__main__":
    main()
