"""Ridge regression estimate of next month's return.

Used ONLY for the "expected move" text in the CLI advice; the RL agent never
sees it. Inputs are the same cross-sectional z-scores the agent sees.
Fitted on TRAIN rows only (rows whose return is earned in the train period).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from advisor.backtest.engine import period_dates
from advisor.features.monthly import FEATURE_COLUMNS, TARGET_COLUMN
from advisor.features.standardise import zscore_across_stocks

RIDGE_ALPHA = 1.0


def zscored_rows(panel: pd.DataFrame, dates) -> pd.DataFrame:
    """Z-scored features (per date, across stocks) plus the target, for the given dates."""
    parts = []
    for date in dates:
        rows = panel.loc[date]
        z = zscore_across_stocks(rows[FEATURE_COLUMNS])
        z[TARGET_COLUMN] = rows[TARGET_COLUMN]
        z["date"] = date
        parts.append(z)
    return pd.concat(parts)


class ExpectedReturnModel:

    def __init__(self, alpha: float = RIDGE_ALPHA):
        self.ridge = Ridge(alpha=alpha)
        self.fitted_dates = None   # kept so tests can check no later data was used

    def fit(self, panel: pd.DataFrame, dates) -> "ExpectedReturnModel":
        data = zscored_rows(panel, dates)
        self.ridge.fit(data[FEATURE_COLUMNS].to_numpy(), data[TARGET_COLUMN].to_numpy())
        self.fitted_dates = pd.DatetimeIndex(sorted(set(data["date"])))
        return self

    def predict(self, features_at_t: pd.DataFrame) -> pd.Series:
        """Expected next-month return for each stock at one date."""
        z = zscore_across_stocks(features_at_t[FEATURE_COLUMNS])
        return pd.Series(self.ridge.predict(z.to_numpy()), index=features_at_t.index)

    def rank_ic(self, panel: pd.DataFrame, dates) -> float:
        """Average over months of the Spearman rank correlation between
        predicted and realised next-month returns."""
        monthly_ic = []
        for date in dates:
            rows = panel.loc[date]
            predicted = self.predict(rows)
            monthly_ic.append(predicted.corr(rows[TARGET_COLUMN], method="spearman"))
        return float(np.mean(monthly_ic))


def fit_on_train(panel: pd.DataFrame, settings: dict) -> ExpectedReturnModel:
    """Fit on train rows only: decisions whose return is earned inside train."""
    split = settings["splits"]["train"]
    all_dates = panel.index.get_level_values("date").unique().sort_values()
    decisions, _ = period_dates(all_dates, split["start"], split["end"])
    return ExpectedReturnModel().fit(panel, decisions)


def period_decision_dates(panel: pd.DataFrame, settings: dict, period: str):
    if period == "test":
        raise PermissionError("The test period is locked.")
    split = settings["splits"][period]
    all_dates = panel.index.get_level_values("date").unique().sort_values()
    return period_dates(all_dates, split["start"], split["end"])[0]
