"""Time-based train / val / test split with embargo gaps.

Posts are split by publish date. Between consecutive splits an embargo of
embargo_days is dropped, so no training label (which needs ~28 days to
mature) overlaps the period the model is evaluated on.

Boundaries are carved backwards from the newest post: test takes the last
`f_test` share of eligible posts, then val takes its share of what is left
*after* the test embargo, then train is everything before the val embargo.
This keeps every split non-empty even when most posts are recent (creators
who post daily), where forward quantiles would leave val inside an embargo.
"""

from __future__ import annotations

import pandas as pd

DAY = pd.Timedelta(days=1)


class SplitError(ValueError):
    pass


def split_boundaries(
    published_ok: pd.Series, fractions: list[float], embargo_days: int
) -> dict[str, pd.Timestamp]:
    f_train, f_val, f_test = fractions
    emb = embargo_days * DAY
    test_start = published_ok.quantile(1 - f_test)
    before_test = published_ok[published_ok < test_start - emb]
    if before_test.empty:
        raise SplitError("not enough history before the test period for train/val")
    val_start = before_test.quantile(1 - f_val / (f_train + f_val))
    return {
        "train_end": val_start - emb,      # exclusive
        "val_start": val_start,
        "val_end": test_start - emb,       # exclusive
        "test_start": test_start,
        "test_end": published_ok.max(),
    }


def assign_split(
    published: pd.Series, eligible: pd.Series, fractions: list[float], embargo_days: int,
    bound_on: pd.Series | None = None,
) -> tuple[pd.Series, dict[str, str]]:
    """Return a split label per row ('train'/'val'/'test'/'gap'/'excluded') and the boundaries.

    bound_on: rows whose publish dates define the boundaries (default: all eligible rows).
    Eligible rows outside bound_on that fall in the test period become 'test_recent'
    (e.g. labels estimated with growth curves, reported separately from measured ones).
    """
    base = eligible if bound_on is None else (eligible & bound_on)
    pub_ok = published[base]
    if pub_ok.empty:
        return pd.Series("excluded", index=published.index), {}
    b = split_boundaries(pub_ok, fractions, embargo_days)
    split = pd.Series("gap", index=published.index, dtype=object)
    split[published < b["train_end"]] = "train"
    split[(published >= b["val_start"]) & (published < b["val_end"])] = "val"
    split[published >= b["test_start"]] = "test"
    split[~eligible] = "excluded"
    if bound_on is not None:
        split[eligible & ~bound_on & (published >= b["test_start"])] = "test_recent"
    counts = split.value_counts()
    missing = [s for s in ("train", "val", "test") if counts.get(s, 0) == 0]
    if missing:
        raise SplitError(f"empty split(s) {missing}; boundaries {b}")
    return split, {k: str(v) for k, v in b.items()}
