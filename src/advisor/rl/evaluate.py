"""Evaluate trained RL agents against the baselines on TRAIN and VALIDATION.

    uv run python -m advisor.rl.evaluate                 # models/  -> reports/
    uv run python -m advisor.rl.evaluate --quick         # models/quick/ -> reports/quick/

Writes rl_results.md and three PNG plots. The test period stays LOCKED.
"""

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from advisor.backtest.engine import monthly_rate, run_backtest
from advisor.backtest.metrics import bootstrap_sharpe_difference, equity_curve, summarise
from advisor.backtest.run_baselines import PERCENT_COLUMNS, readable_log_axis
from advisor.config import load_settings, project_path
from advisor.models.expected_return import fit_on_train, period_decision_dates
from advisor.rl.runs import load_runs, load_strategy, median_run
from advisor.strategies.baselines import all_baselines

logger = logging.getLogger("advisor.evaluate")

PERIODS = ["train", "validation"]
CHECKPOINTS = ["best", "final"]
CHECKPOINT_LABEL = {"best": "best ckpt (selected on validation)",
                    "final": "final ckpt (no selection)"}


def fmt(column: str, value: float) -> str:
    if pd.isna(value):
        return "–"
    return f"{value:.1%}" if column in PERCENT_COLUMNS else f"{value:.2f}"


def fmt_mean_std(column: str, values: list[float]) -> str:
    values = np.array(values, dtype=float)
    if len(values) == 1:
        return fmt(column, values[0])
    return f"{fmt(column, values.mean())} ± {fmt(column, values.std(ddof=1))}"


def markdown_table(first_header: str, rows: dict[str, dict[str, str]]) -> str:
    columns = list(next(iter(rows.values())))
    lines = [f"| {first_header} | " + " | ".join(columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(cells[c] for c in columns) + " |"
              for name, cells in rows.items()]
    return "\n".join(lines)


def plot_equity(rl_results, baseline_results, profiles, path):
    fig, axes = plt.subplots(1, len(profiles), figsize=(5 * len(profiles), 4.5), sharey=True)
    axes = np.atleast_1d(axes)
    ew_result = baseline_results[("EqualWeight", "validation")]
    start = ew_result.turnover.index[0]    # first decision date: every curve starts at 1.0

    def curve(returns):
        return pd.concat([pd.Series([1.0], index=[start]), equity_curve(returns)])

    ew_curve = curve(ew_result.returns_net)
    for ax, profile in zip(axes, profiles):
        seeds = sorted({s for (p, s, c, per) in rl_results if p == profile})
        for i, seed in enumerate(seeds):
            colour = f"C{i}"
            for ckpt, style in (("best", "-"), ("final", ":")):
                r = rl_results[(profile, seed, ckpt, "validation")][0].returns_net
                c = curve(r)
                ax.plot(c.index, c, color=colour, linestyle=style, linewidth=1.2,
                        label=f"seed {seed} ({ckpt})")
        ax.plot(ew_curve.index, ew_curve, color="black", linewidth=2.2, label="EqualWeight")
        readable_log_axis(ax)
        ax.set_title(f"RL {profile} vs EqualWeight")
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Value of ₹1, after costs (log scale)")
    fig.suptitle("Validation equity curves (solid = best checkpoint, dotted = final checkpoint)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_weights(result, title, path):
    average = result.weights.mean()
    top = average.nlargest(10).sort_values()
    cash = 1 - result.weights.sum(axis=1).mean()
    labels = ["Cash"] + [t.replace(".NS", "") for t in top.index]
    values = [cash] + list(top.values)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, values, color=["grey"] + ["C0"] * len(top))
    ax.axvline(1 / len(average), color="black", linestyle="--", linewidth=1, label="1/N (equal weight)")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Average weight over the validation period")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_turnover(series: dict[str, pd.Series], path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, turnover in series.items():
        style = {"color": "black", "linewidth": 2} if name == "EqualWeight" else {"linewidth": 1.4}
        ax.plot(turnover.index[1:], turnover.iloc[1:], label=name, **style)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Turnover (sum |Δweight|)")
    ax.set_title("Monthly turnover on validation (first entry month excluded)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(quick: bool = False) -> None:
    settings = load_settings()
    rf_m = monthly_rate(settings["risk_free_annual"])
    panel = pd.read_parquet(project_path(settings["paths"]["processed_dir"]) / "features_monthly.parquet")
    models_dir = project_path(settings["models_dir"]) / ("quick" if quick else "")
    out_dir = project_path(settings["paths"]["reports_dir"]) / ("quick" if quick else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles = list(settings["risk_profiles"])

    # Baselines
    baseline_results, baseline_metrics = {}, {}
    for strategy in all_baselines():
        for period in PERIODS:
            r = run_backtest(strategy, panel, period, settings)
            baseline_results[(strategy.name, period)] = r
            baseline_metrics[(strategy.name, period)] = summarise(r.returns_net, rf_m, r.turnover, r.costs)

    # RL: every profile, seed, checkpoint, period
    rl_results, runs_by_profile = {}, {}
    for profile in profiles:
        runs_by_profile[profile] = load_runs(models_dir, profile)
        for record in runs_by_profile[profile]:
            for ckpt in CHECKPOINTS:
                strategy = load_strategy(record, models_dir, settings, ckpt)
                for period in PERIODS:
                    r = run_backtest(strategy, panel, period, settings)
                    rl_results[(profile, record["seed"], ckpt, period)] = (
                        r, summarise(r.returns_net, rf_m, r.turnover, r.costs))
        logger.info("evaluated %s (%d seeds)", profile, len(runs_by_profile[profile]))

    metric_names = list(next(iter(baseline_metrics.values())))
    md = ["# RL agent results (train + validation; test period LOCKED)", ""]
    if quick:
        md += ["> **QUICK SMOKE TEST** (10k timesteps, 1 seed). Numbers are not meaningful.", ""]
    md += [
        "## Read this first: selection bias",
        "",
        "- The **best checkpoint** of each run is chosen by its *validation* Sharpe (early "
        "stopping), so its validation results are **optimistic**: validation is no longer "
        "unseen data for it.",
        "- The **final checkpoint** (the state when training ended) involves no checkpoint "
        "selection. Note that *when* training ended still depends on validation via early "
        "stopping, so it is less biased, not unbiased.",
        "- The median seed for the bootstrap is also picked using validation Sharpe.",
        "- **Only the locked test period (2022 onwards) can give an unbiased estimate.**",
        "",
    ]

    # Mean ± std tables
    for period in PERIODS:
        rows = {}
        for strategy in all_baselines():
            m = baseline_metrics[(strategy.name, period)]
            rows[strategy.name] = {c: fmt(c, m[c]) for c in metric_names}
        for profile in profiles:
            seeds = [r["seed"] for r in runs_by_profile[profile]]
            for ckpt in CHECKPOINTS:
                ms = [rl_results[(profile, s, ckpt, period)][1] for s in seeds]
                name = f"RL {profile} – {CHECKPOINT_LABEL[ckpt]}, {len(seeds)} seed(s)"
                rows[name] = {c: fmt_mean_std(c, [m[c] for m in ms]) for c in metric_names}
        md += [f"## {period.capitalize()}: mean ± std across seeds", "",
               markdown_table("Strategy", rows), ""]

    # Every seed individually on validation
    rows = {}
    for profile in profiles:
        for record in runs_by_profile[profile]:
            for ckpt in CHECKPOINTS:
                m = rl_results[(profile, record["seed"], ckpt, "validation")][1]
                rows[f"{profile} seed {record['seed']} – {ckpt}"] = {c: fmt(c, m[c]) for c in metric_names}
    md += ["## Validation: every seed individually", "", markdown_table("Run", rows), ""]

    # Bootstrap: RL moderate median seed vs EqualWeight, for best and final
    ew = baseline_results[("EqualWeight", "validation")].returns_net
    rows = {}
    for ckpt in CHECKPOINTS:
        median = median_run(runs_by_profile["moderate"], key=f"{ckpt}_val_sharpe")
        rl = rl_results[("moderate", median["seed"], ckpt, "validation")][0].returns_net
        b = bootstrap_sharpe_difference(rl, ew, rf_m)
        rows[f"moderate seed {median['seed']} – {CHECKPOINT_LABEL[ckpt]}"] = {
            "Sharpe diff (RL − EW)": f"{b['observed']:+.2f}",
            "95% CI": f"[{b['ci_low']:+.2f}, {b['ci_high']:+.2f}]",
            "p-value (one-sided)": f"{b['p_value']:.3f}",
            "Months": str(b["n_months"]),
        }
    md += [
        "## Bootstrap test: Sharpe(RL moderate, median seed) − Sharpe(EqualWeight), validation",
        "",
        "Paired bootstrap: 10,000 resamples of the 24 validation months (with replacement, "
        "same months for both strategies). p-value = share of resamples where RL's Sharpe is "
        "not higher.",
        "",
        markdown_table("RL run", rows),
        "",
        "**Low statistical power:** with only 24 monthly returns, even a large Sharpe "
        "difference is hard to distinguish from luck; a non-significant result does not show "
        "the strategies are equal. Resampling single months also ignores any autocorrelation. "
        "The best-checkpoint p-value is additionally biased in RL's favour (selection on "
        "validation).",
        "",
    ]

    # Expected-return model
    ridge = fit_on_train(panel, settings)
    ic_train = ridge.rank_ic(panel, period_decision_dates(panel, settings, "train"))
    ic_val = ridge.rank_ic(panel, period_decision_dates(panel, settings, "validation"))
    md += [
        "## Expected-return model (Ridge, used only for CLI 'expected move' text)",
        "",
        f"Fitted on train rows only ({len(ridge.fitted_dates)} month-ends). "
        "Rank IC = average monthly Spearman correlation between predicted and realised "
        "next-month returns.",
        "",
        "| Period | Rank IC |", "|---|---|",
        f"| train (in-sample) | {ic_train:.3f} |",
        f"| validation | {ic_val:.3f} |",
        "",
    ]

    # Plots
    plot_equity(rl_results, baseline_results, profiles, out_dir / "rl_equity_validation.png")
    median = median_run(runs_by_profile["moderate"], "best_val_sharpe")
    plot_weights(rl_results[("moderate", median["seed"], "best", "validation")][0],
                 f"RL moderate (seed {median['seed']}, best ckpt): top 10 average weights",
                 out_dir / "rl_weights_moderate.png")
    turnover = {}
    for profile in profiles:
        med = median_run(runs_by_profile[profile], "best_val_sharpe")
        turnover[f"RL {profile} (seed {med['seed']})"] = \
            rl_results[(profile, med["seed"], "best", "validation")][0].turnover
    turnover["EqualWeight"] = baseline_results[("EqualWeight", "validation")].turnover
    plot_turnover(turnover, out_dir / "rl_turnover_validation.png")

    md += [
        "## Plots",
        "",
        "![Validation equity curves](rl_equity_validation.png)",
        "",
        "![Average weights, moderate](rl_weights_moderate.png)",
        "",
        "![Monthly turnover](rl_turnover_validation.png)",
        "",
        "## Notes",
        "",
        "- All RL runs use the unchanged Phase 2 backtester (same costs, cash rate, period rule).",
        "- Training data: random 24-month episodes inside the train period only.",
        "- Hyperparameters and every run (including smoke tests) are logged in "
        "`reports/experiments.csv`.",
        "",
    ]
    (out_dir / "rl_results.md").write_text("\n".join(md))
    logger.info("wrote %s", out_dir / "rl_results.md")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate RL agents on train + validation.")
    parser.add_argument("--quick", action="store_true", help="evaluate models/quick/")
    args = parser.parse_args(argv)
    run(quick=args.quick)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
