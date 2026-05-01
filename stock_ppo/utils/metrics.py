"""
metrics.py - Portfolio performance metrics for the Stock & Crypto PPO Simulator.

All functions accept a 1-D numpy array of daily portfolio values
(e.g. [100000, 101200, 99800, ...]) and return scalar floats.
"""

import numpy as np

# ═══════════════════════════════════════════════════════════════════════════
#  INDIVIDUAL METRICS
# ═══════════════════════════════════════════════════════════════════════════


def daily_returns(values: np.ndarray) -> np.ndarray:
    """Return array of day-over-day percentage returns."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.array([0.0])
    return np.diff(values) / (values[:-1] + 1e-10)


def annualised_return(values: np.ndarray, trading_days: int = 252) -> float:
    """
    Compound annualised growth rate (CAGR).

        CAGR = (end / start) ^ (252 / n_days) - 1
    """
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2 or values[0] <= 0:
        return 0.0
    n = len(values)
    return float((values[-1] / values[0]) ** (trading_days / n) - 1.0)


def sharpe_ratio(
    values: np.ndarray, risk_free: float = 0.04, trading_days: int = 252
) -> float:
    """
    Annualised Sharpe ratio.

        Sharpe = (mean_daily_return - daily_rf) / std_daily_return  *  sqrt(252)

    risk_free : annual risk-free rate (default 4 %)
    """
    rets = daily_returns(values)
    if len(rets) < 2:
        return 0.0
    daily_rf = risk_free / trading_days
    excess = rets - daily_rf
    std = np.std(excess, ddof=1)
    if std < 1e-10:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(trading_days))


def sortino_ratio(
    values: np.ndarray, risk_free: float = 0.04, trading_days: int = 252
) -> float:
    """
    Annualised Sortino ratio — like Sharpe but only penalises downside volatility.
    """
    rets = daily_returns(values)
    if len(rets) < 2:
        return 0.0
    daily_rf = risk_free / trading_days
    excess = rets - daily_rf
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf")
    downside_std = np.sqrt(np.mean(downside**2))
    if downside_std < 1e-10:
        return 0.0
    return float(np.mean(excess) / downside_std * np.sqrt(trading_days))


def max_drawdown(values: np.ndarray) -> float:
    """
    Maximum peak-to-trough drawdown (returned as a negative fraction).

        MDD = min over t of (value[t] - peak[t]) / peak[t]
    """
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return 0.0
    peak = np.maximum.accumulate(values)
    drawdowns = (values - peak) / (peak + 1e-10)
    return float(np.min(drawdowns))


def calmar_ratio(values: np.ndarray, trading_days: int = 252) -> float:
    """
    Calmar ratio = annualised return / abs(max drawdown).
    Returns 0 if max_drawdown is zero.
    """
    ar = annualised_return(values, trading_days)
    mdd = abs(max_drawdown(values))
    if mdd < 1e-10:
        return 0.0
    return float(ar / mdd)


def win_rate(values: np.ndarray) -> float:
    """Fraction of days with a positive return."""
    rets = daily_returns(values)
    if len(rets) == 0:
        return 0.0
    return float(np.mean(rets > 0))


def volatility(values: np.ndarray, trading_days: int = 252) -> float:
    """Annualised volatility of daily returns."""
    rets = daily_returns(values)
    if len(rets) < 2:
        return 0.0
    return float(np.std(rets, ddof=1) * np.sqrt(trading_days))


def profit_factor(values: np.ndarray) -> float:
    """
    Ratio of gross profits to gross losses.
    > 1 means profitable overall.
    """
    rets = daily_returns(values)
    gains = rets[rets > 0].sum()
    losses = abs(rets[rets < 0].sum())
    if losses < 1e-10:
        return float("inf") if gains > 0 else 1.0
    return float(gains / losses)


def total_return(values: np.ndarray) -> float:
    """Simple total return: (end - start) / start."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2 or values[0] <= 0:
        return 0.0
    return float((values[-1] - values[0]) / values[0])


# ═══════════════════════════════════════════════════════════════════════════
#  AGGREGATE HELPER
# ═══════════════════════════════════════════════════════════════════════════


def compute_all(values: np.ndarray, risk_free: float = 0.04) -> dict:
    """
    Compute every metric and return them in a single dict.

    Parameters
    ----------
    values      : 1-D array of daily portfolio values
    risk_free   : annual risk-free rate for Sharpe / Sortino

    Returns
    -------
    dict with keys:
        total_return, annualised_return, sharpe_ratio, sortino_ratio,
        max_drawdown, calmar_ratio, win_rate, volatility, profit_factor,
        final_value, n_days
    """
    values = np.asarray(values, dtype=np.float64)
    return {
        "total_return": round(total_return(values), 6),
        "annualised_return": round(annualised_return(values), 6),
        "sharpe_ratio": round(sharpe_ratio(values, risk_free), 4),
        "sortino_ratio": round(sortino_ratio(values, risk_free), 4),
        "max_drawdown": round(max_drawdown(values), 6),
        "calmar_ratio": round(calmar_ratio(values), 4),
        "win_rate": round(win_rate(values), 4),
        "volatility": round(volatility(values), 6),
        "profit_factor": round(profit_factor(values), 4),
        "final_value": round(float(values[-1]), 2) if len(values) > 0 else 0.0,
        "n_days": int(len(values)),
    }


def print_metrics(metrics: dict, title: str = "Performance Metrics") -> None:
    """Pretty-print a metrics dict returned by compute_all()."""
    bar = "═" * 46
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)
    labels = {
        "total_return": ("Total Return", ".2%"),
        "annualised_return": ("Annualised Return", ".2%"),
        "sharpe_ratio": ("Sharpe Ratio", ".3f"),
        "sortino_ratio": ("Sortino Ratio", ".3f"),
        "max_drawdown": ("Max Drawdown", ".2%"),
        "calmar_ratio": ("Calmar Ratio", ".3f"),
        "win_rate": ("Win Rate", ".1%"),
        "volatility": ("Ann. Volatility", ".2%"),
        "profit_factor": ("Profit Factor", ".3f"),
        "final_value": ("Final Portfolio $", ",.2f"),
        "n_days": ("Trading Days", "d"),
    }
    for key, (label, fmt) in labels.items():
        val = metrics.get(key, 0)
        try:
            formatted = format(val, fmt)
        except (ValueError, TypeError):
            formatted = str(val)
        print(f"  {label:<22s}: {formatted:>12s}")
    print(bar + "\n")


# ═══════════════════════════════════════════════════════════════════════════
#  STOCK vs CRYPTO SPLIT METRICS
# ═══════════════════════════════════════════════════════════════════════════


def compute_split_metrics(
    stock_values: np.ndarray,
    crypto_values: np.ndarray,
    risk_free: float = 0.04,
) -> dict:
    """
    Compute metrics separately for the stock sub-portfolio and
    the crypto sub-portfolio, then return both in one dict.

    Useful because stocks and crypto have very different volatility
    profiles and should be evaluated with different benchmarks.

    Parameters
    ----------
    stock_values  : 1-D daily value series for the stock portion
    crypto_values : 1-D daily value series for the crypto portion

    Returns
    -------
    dict with keys 'stocks' and 'crypto', each mapping to a compute_all dict.
    """
    return {
        "stocks": compute_all(stock_values, risk_free=risk_free),
        "crypto": compute_all(crypto_values, risk_free=risk_free),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  BENCHMARK COMPARISON
# ═══════════════════════════════════════════════════════════════════════════


def vs_benchmark(portfolio_values: np.ndarray, benchmark_values: np.ndarray) -> dict:
    """
    Compare portfolio performance against a benchmark (e.g. buy-and-hold S&P500).

    Returns
    -------
    dict with:
        alpha           : annualised excess return over benchmark
        beta            : portfolio beta relative to benchmark
        information_ratio : alpha / tracking_error
        outperforms    : bool — True if portfolio Sharpe > benchmark Sharpe
    """
    port_rets = daily_returns(portfolio_values)
    bench_rets = daily_returns(benchmark_values)

    # Align lengths
    n = min(len(port_rets), len(bench_rets))
    port_rets = port_rets[:n]
    bench_rets = bench_rets[:n]

    # Beta
    cov = np.cov(port_rets, bench_rets)
    beta = cov[0, 1] / (cov[1, 1] + 1e-10)

    # Alpha (Jensen's)
    daily_rf = 0.04 / 252
    alpha_daily = np.mean(port_rets) - (
        daily_rf + beta * (np.mean(bench_rets) - daily_rf)
    )
    alpha_ann = alpha_daily * 252

    # Tracking error & information ratio
    tracking_err = np.std(port_rets - bench_rets, ddof=1) * np.sqrt(252)
    ir = alpha_ann / (tracking_err + 1e-10)

    port_sharpe = sharpe_ratio(portfolio_values)
    bench_sharpe = sharpe_ratio(benchmark_values)

    return {
        "alpha": round(float(alpha_ann), 4),
        "beta": round(float(beta), 4),
        "tracking_error": round(float(tracking_err), 4),
        "information_ratio": round(float(ir), 4),
        "portfolio_sharpe": round(float(port_sharpe), 4),
        "benchmark_sharpe": round(float(bench_sharpe), 4),
        "outperforms": bool(port_sharpe > bench_sharpe),
    }


if __name__ == "__main__":
    # Quick smoke test with synthetic data
    rng = np.random.default_rng(42)
    n = 252
    prices = 100_000 * np.cumprod(1 + rng.normal(0.0005, 0.012, n))

    m = compute_all(prices)
    print_metrics(m, title="Synthetic Portfolio — Smoke Test")

    bench = 100_000 * np.cumprod(1 + rng.normal(0.0003, 0.010, n))
    bm = vs_benchmark(prices, bench)
    print("Vs benchmark:", bm)
