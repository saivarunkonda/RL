"""
live_signal_poll.py - Periodically run live PPO signal inference.

This utility is standalone and does not modify historical training files.
"""

import argparse
import time
from datetime import datetime

from config import MODEL_PATH
from live_signal import run_live_signal


def run_polling(
    checkpoint: str,
    history_days: int,
    deterministic: bool,
    interval_seconds: int,
    max_runs: int,
) -> int:
    if interval_seconds < 30:
        raise ValueError("interval_seconds must be >= 30 to avoid API spam.")
    if max_runs < 1:
        raise ValueError("max_runs must be >= 1.")

    print("\n" + "═" * 72)
    print("  LIVE DATA PPO POLLING")
    print("═" * 72)
    print(f"Checkpoint   : {checkpoint}")
    print(f"History days : {history_days}")
    print(f"Mode         : {'deterministic' if deterministic else 'stochastic'}")
    print(f"Interval     : {interval_seconds} sec")
    print(f"Max runs     : {max_runs}")

    for run_idx in range(1, max_runs + 1):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[Poll] Run {run_idx}/{max_runs} @ {stamp}")

        code = run_live_signal(
            checkpoint=checkpoint,
            history_days=history_days,
            deterministic=deterministic,
        )
        if code != 0:
            print(f"[Poll] Stopping due to non-zero return code: {code}")
            return code

        if run_idx < max_runs:
            print(f"[Poll] Sleeping for {interval_seconds} seconds …")
            time.sleep(interval_seconds)

    print("\n[Poll] Completed all scheduled runs.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Periodically run PPO live inference and print signals."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=MODEL_PATH,
        help=f"Path to PPO checkpoint (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--history-days",
        type=int,
        default=730,
        help="How many recent calendar days to download before feature building.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy sampling instead of deterministic action mean.",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=300,
        help="Sleep time between runs in seconds (default: 300).",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=12,
        help="How many runs to execute before exiting (default: 12).",
    )
    args = parser.parse_args()

    raise SystemExit(
        run_polling(
            checkpoint=args.checkpoint,
            history_days=args.history_days,
            deterministic=not args.stochastic,
            interval_seconds=args.interval_seconds,
            max_runs=args.max_runs,
        )
    )
