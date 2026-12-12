"""Backtest the baseline strategies on train and validation and write reports.

    uv run python -m advisor.backtest.run_baselines

Only "train" and "validation" are run. The test period stays locked.
"""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter
import pandas as pd

from advisor.backtest.engine import benchmark_returns, monthly_rate, run_backtest
from advisor.backtest.metrics import equity_curve, summarise
from advisor.config import load_settings, project_path
from advisor.strategies.baselines import all_baselines

logger = logging.getLogger("advisor.baselines")

PERIODS = ["train", "validation"]
NSEI_LABEL = "^NSEI (price index, reference only)"

PERCENT_COLUMNS = ["CAGR", "Volatility", "Max drawdown", "Avg monthly turnover",
                   "Total costs", "% positive months"]
RATIO_COLUMNS = ["Sharpe", "Sortino", "Calmar"]


def format_table(table: pd.DataFrame) -> str:
    """Metrics DataFrame -> markdown table with readable numbers."""
    header = "| Strategy | " + " | ".join(table.columns) + " |"
    lines = [header, "|---" * (len(table.columns) + 1) + "|"]
    for name, row in table.iterrows():
        cells = []
        for column, value in row.items():
            if pd.isna(value):
                cells.append("–")
            elif column in PERCENT_COLUMNS:
                cells.append(f"{value:.1%}")
            else:
                cells.append(f"{value:.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def readable_log_axis(ax) -> None:
    """Log-scale y-axis labelled with plain numbers (0.8, 1.0, 1.5, 2.0, ...)."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9), numticks=50))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_equity(curves: dict[str, pd.Series], start_date, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, returns in curves.items():
        curve = pd.concat([pd.Series([1.0], index=[start_date]), equity_curve(returns)])
        if name == NSEI_LABEL:
            ax.plot(curve.index, curve, label=name, color="grey", linestyle="--", linewidth=1.5)
        else:
            ax.plot(curve.index, curve, label=name, linewidth=1.8)
    readable_log_axis(ax)
    ax.set_title(title)
    ax.set_ylabel("Value of ₹1, after costs (log scale)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def assumptions_text(settings: dict) -> list[str]:
    return [
        "## Assumptions",
        "",
        "- **Period assignment:** a month belongs to the period in which its return is "
        "*earned*. The decision at month-end t earns the return to month-end t+1, so e.g. "
        "validation starts with the decision made on 2019-12-31 (earning January 2020).",
        f"- **Simple cost formula:** net = gross − cost, with cost = turnover × "
        f"{settings['cost_per_side']:.2%} per side.",
        "- **Entry cost:** the first rebalance (buying from all cash, turnover 1.0) is "
        "excluded from *average* monthly turnover but included in *total* costs.",
        "- **No exit cost:** positions are left open at the end of the period.",
        f"- **Cash** earns {settings['risk_free_annual']:.1%} p.a. (approximate Indian "
        "91-day T-bill), compounded monthly; the same rate is used for Sharpe and Sortino.",
        "- **Total costs** = sum of each month's cost as a fraction of portfolio value.",
        f"- **{NSEI_LABEL}:** month-end price returns only (no dividends, no costs); "
        "not a tradable strategy. EqualWeight is the fair benchmark.",
        "",
    ]


def run() -> None:
    settings = load_settings()
    processed = project_path(settings["paths"]["processed_dir"])
    reports = project_path(settings["paths"]["reports_dir"])
    panel = pd.read_parquet(processed / "features_monthly.parquet")
    benchmark_close = pd.read_parquet(processed / "benchmark_daily.parquet")["Close"]
    rf_m = monthly_rate(settings["risk_free_annual"])

    for period in PERIODS:
        rows, curves = {}, {}
        for strategy in all_baselines():
            result = run_backtest(strategy, panel, period, settings)
            rows[strategy.name] = summarise(result.returns_net, rf_m,
                                            result.turnover, result.costs)
            curves[strategy.name] = result.returns_net

        decisions = result.turnover.index
        earns = result.returns_net.index
        nsei = benchmark_returns(benchmark_close, decisions, earns)
        rows[NSEI_LABEL] = summarise(nsei, rf_m)
        curves[NSEI_LABEL] = nsei

        table = pd.DataFrame(rows).T
        span = f"{decisions[0].date()} to {earns[-1].date()} ({len(earns)} months)"
        title = f"Baselines – {period} period: {span}"

        png = reports / f"equity_curves_{period}.png"
        plot_equity(curves, decisions[0], title, png)

        md = [
            f"# Baseline strategies – {period}",
            "",
            f"First decision {decisions[0].date()}, last return earned {earns[-1].date()} "
            f"({len(earns)} monthly returns). All strategy returns are **net of costs**. "
            f"{len(panel.loc[decisions[0]])} stocks.",
            "",
            format_table(table),
            "",
            f"![Equity curves]({png.name})",
            "",
        ] + assumptions_text(settings)
        (reports / f"baselines_{period}.md").write_text("\n".join(md))
        logger.info("%s done: %s", period, span)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
