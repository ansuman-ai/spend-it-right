"""Point-in-time topic momentum from Wikipedia pageviews (a first Trend Scout signal).

For a post on day d in niche n, momentum averages, over the niche's articles,
the change in mean log pageviews between a recent window and the window
before it, using days up to d-1 only. Per-article levels cancel out, so big
articles do not drown small ones and no future data is needed to normalise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = {  # name: (recent days, previous days)
    "trend_short": (7, 28),
    "trend_long": (28, 90),
}


def niche_momentum(wiki: pd.DataFrame) -> pd.DataFrame:
    """Daily momentum per niche. Columns: niche, date, trend_short, trend_long."""
    if wiki.empty:
        return pd.DataFrame(columns=["niche", "date", *WINDOWS])
    w = wiki.assign(lv=np.log1p(wiki["views"].astype(float)))
    frames = []
    for niche, g in w.groupby("niche"):
        piv = g.pivot_table(index="date", columns="article", values="lv")
        full = pd.date_range(piv.index.min(), piv.index.max(), freq="D")
        piv = piv.reindex(full)
        res = pd.DataFrame(index=full)
        for name, (recent, prev) in WINDOWS.items():
            past = piv.shift(1)  # strictly before day d
            r = past.rolling(recent, min_periods=max(3, recent // 2)).mean()
            p = past.shift(recent).rolling(prev, min_periods=max(7, prev // 2)).mean()
            res[name] = (r - p).mean(axis=1, skipna=True)
        res["niche"] = niche
        frames.append(res.rename_axis("date").reset_index())
    return pd.concat(frames, ignore_index=True)


def trend_features(v: pd.DataFrame, wiki: pd.DataFrame) -> pd.DataFrame:
    mom = niche_momentum(wiki)
    day = v["published_at"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    key = pd.DataFrame({"niche": v["niche"].to_numpy(), "date": day.to_numpy()}, index=v.index)
    if mom.empty:
        return pd.DataFrame({k: np.nan for k in WINDOWS}, index=v.index)
    mom["date"] = pd.to_datetime(mom["date"]).astype(key["date"].dtype)
    merged = key.reset_index().merge(mom, on=["niche", "date"], how="left").set_index("index")
    return merged[list(WINDOWS)].reindex(v.index)
