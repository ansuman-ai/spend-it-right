"""Time-based train / val / test split with embargo gaps.

Posts are split by publish date. Between consecutive splits an embargo of
embargo_days is dropped, so no training label (which needs ~28 days to
mature) overlaps the period the model is evaluated on.
"""

from __future__ import annotations

import pandas as pd

DAY = pd.Timedelta(days=1)


def split_boundaries(published: pd.Series, fractions: list[float]) -> tuple[pd.Timestamp, ...]:
    q1 = fractions[0]
    q2 = fractions[0] + fractions[1]
    return published.quantile(q1), published.quantile(q2)


def assign_split(
    published: pd.Series, eligible: pd.Series, fractions: list[float], embargo_days: int
) -> tuple[pd.Series, dict[str, str]]:
    """Return a split label per row ('train'/'val'/'test'/'gap'/'excluded') and the boundaries."""
    pub_ok = published[eligible]
    if pub_ok.empty:
        return pd.Series("excluded", index=published.index), {}
    t1, t2 = split_boundaries(pub_ok, fractions)
    emb = embargo_days * DAY
    split = pd.Series("gap", index=published.index, dtype=object)
    split[published < t1 - emb] = "train"
    split[(published >= t1) & (published < t2 - emb)] = "val"
    split[published >= t2] = "test"
    split[~eligible] = "excluded"
    bounds = {
        "train_end": str(t1 - emb), "val_start": str(t1), "val_end": str(t2 - emb),
        "test_start": str(t2), "test_end": str(pub_ok.max()),
    }
    return split, bounds
