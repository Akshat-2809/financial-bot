"""Cross-sectional standardisation: z-score each feature ACROSS stocks at one date.

Only one date's rows are used, so this can never look ahead in time.
"""

import pandas as pd


def zscore_across_stocks(features_at_t: pd.DataFrame) -> pd.DataFrame:
    """(value - mean over stocks) / std over stocks, per feature column.

    A feature with zero spread across stocks (std = 0) becomes 0 for every stock.
    """
    mean = features_at_t.mean()
    std = features_at_t.std(ddof=0)
    z = (features_at_t - mean) / std.where(std > 0)
    return z.fillna(0.0)
