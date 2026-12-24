"""Growth curves: how log views grow with video age, per format (Short / long).

Used to put every label on the same footing, "log views at 30 days", so posts
aged 3-27 days can be trained on too (more data, closer in time to the test
period) and older posts are not credited for views gathered after month one.

The curve is built from increments between fixed ages (edges):
1. Within-video increments from snapshots (and the collection-time count):
   the same video seen at two ages. Unconfounded, but only for young ages
   while snapshots have been running.
2. Cross-sectional fallback where snapshots do not reach: median of
   (log views - creator baseline) among posts of each age, differenced.
   Fitted as a monotone (isotonic) curve in log age. Confounded by creator
   growth over time, so it is used only where (1) has too little support.
Each interval records which source it came from (shown in the report).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DAY = 86400.0
EDGES = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 135, 200, 300, 400.0])
REF_AGE = 30.0


@dataclass
class GrowthCurve:
    edges: np.ndarray
    levels: dict[str, np.ndarray]           # format -> cumulative log growth at each edge
    sources: dict[str, list[str]] = field(default_factory=dict)
    support: dict[str, list[int]] = field(default_factory=dict)

    def offset(self, age_days, fmt) -> np.ndarray:
        """log views at `age` minus log views at 30 days (negative before 30 days)."""
        age = np.clip(np.asarray(age_days, float), self.edges[0], self.edges[-1])
        fmt = np.asarray(fmt, dtype=object)
        out = np.full(len(age), np.nan)
        la, le = np.log(age), np.log(self.edges)
        for f, lev in self.levels.items():
            m = fmt == f
            if m.any():
                ref = np.interp(np.log(REF_AGE), le, lev)
                out[m] = np.interp(la[m], le, lev) - ref
        return out

    def valid_from(self, fmt: str) -> float:
        """Youngest age from which every interval up to 30 days has a data source;
        labels of younger posts cannot be scaled honestly (inf if none)."""
        src = self.sources.get(fmt)
        if not src:
            return float(np.inf) if self.sources else float(self.edges[0])
        k_ref = int(np.searchsorted(self.edges, REF_AGE))
        k = k_ref
        while k > 0 and src[k - 1] != "none":
            k -= 1
        return float(self.edges[k]) if k < k_ref else float(np.inf)

    def to_json(self) -> dict:
        return {"edges": self.edges.tolist(), "ref_age": REF_AGE,
                "valid_from_days": {f: self.valid_from(f) for f in self.levels},
                "levels": {f: np.round(v, 4).tolist() for f, v in self.levels.items()},
                "sources": self.sources, "support": self.support}

    @classmethod
    def from_json(cls, d: dict) -> GrowthCurve:
        return cls(np.array(d["edges"]), {f: np.array(v) for f, v in d["levels"].items()},
                   d.get("sources", {}), d.get("support", {}))


def observations(snaps: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    """All (video, age, log views) observations: snapshots plus the collection-time count."""
    base = v[["video_id", "published_at", "format_group"]]
    parts = []
    if not snaps.empty:
        s = snaps.merge(base, on="video_id")
        s["age"] = (s["captured_at"] - s["published_at"]).dt.total_seconds() / DAY
        s["lv"] = np.log1p(s["view_count"].astype(float))
        parts.append(s[["video_id", "format_group", "age", "lv"]])
    f = v[["video_id", "format_group"]].copy()
    f["age"] = (v["stats_fetched_at"] - v["published_at"]).dt.total_seconds() / DAY
    f["lv"] = np.log1p(v["view_count"].astype(float))
    parts.append(f)
    obs = pd.concat(parts, ignore_index=True).dropna()
    return obs[obs["age"] > 0]


def _values_at_edges(ages: np.ndarray, lvs: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Log views at each edge, interpolated in log-age between observations that are
    close together (gap <= max(2 days, half the edge age)); NaN where no tight bracket."""
    out = np.full(len(edges), np.nan)
    j = np.searchsorted(ages, edges)  # first observation at or after the edge
    for k, e in enumerate(edges):
        a = j[k]
        if a < len(ages) and np.isclose(ages[a], e):
            out[k] = lvs[a]
        elif 0 < a < len(ages):
            lo, hi = ages[a - 1], ages[a]
            if hi - lo <= max(2.0, 0.5 * e):
                w = (np.log(e) - np.log(lo)) / (np.log(hi) - np.log(lo))
                out[k] = lvs[a - 1] + w * (lvs[a] - lvs[a - 1])
    return out


def snapshot_increments(obs: pd.DataFrame, edges=EDGES) -> pd.DataFrame:
    """Median within-video log-view increment for each (format, edge interval)."""
    rows = []
    multi = obs.groupby("video_id")["age"].transform("size") >= 2
    for (_, fmt), g in obs[multi].sort_values("age").groupby(["video_id", "format_group"]):
        ages = g["age"].to_numpy()
        lvs = np.maximum.accumulate(g["lv"].to_numpy())  # counts never go down
        vals = _values_at_edges(ages, lvs, edges)
        ok = np.isfinite(vals[:-1]) & np.isfinite(vals[1:])
        for k in np.nonzero(ok)[0]:
            rows.append((fmt, int(k), vals[k + 1] - vals[k]))
    if not rows:
        return pd.DataFrame(columns=["format_group", "interval", "inc", "n"])
    d = pd.DataFrame(rows, columns=["format_group", "interval", "inc"])
    return d.groupby(["format_group", "interval"])["inc"].agg(inc="median", n="size").reset_index()


def cross_sectional_levels(v: pd.DataFrame, rel: pd.Series, edges=EDGES,
                           min_n: int = 30) -> pd.DataFrame:
    """Monotone fit of (log views - baseline) against log age, per format, read at the edges
    that lie inside the observed age range (with at least min_n posts on each side)."""
    from sklearn.isotonic import IsotonicRegression

    age = (v["stats_fetched_at"] - v["published_at"]).dt.total_seconds() / DAY
    rows = []
    for fmt in v["format_group"].dropna().unique():
        m = (v["format_group"] == fmt) & rel.notna() & (age > 0)
        if m.sum() < 2 * min_n:
            continue
        d = pd.DataFrame({"la": np.log(age[m].to_numpy()), "r": rel[m].to_numpy()})
        # equal-count bins in log age -> robust medians -> monotone fit over the bins
        n_bins = int(np.clip(len(d) // max(min_n, len(d) // 25), 2, 25))
        d["bin"] = pd.qcut(d["la"], n_bins, labels=False, duplicates="drop")
        b = d.groupby("bin").agg(la=("la", "median"), r=("r", "median"), n=("r", "size"))
        iso = IsotonicRegression(increasing=True).fit(b["la"], b["r"], sample_weight=b["n"])
        fitted = iso.predict(b["la"])
        for i, e in enumerate(np.log(edges)):
            if b["la"].iloc[0] <= e <= b["la"].iloc[-1]:
                rows.append((fmt, i, float(np.interp(e, b["la"], fitted)), int(m.sum())))
    return pd.DataFrame(rows, columns=["format_group", "edge", "level", "n"])


def fit_growth_curve(snaps: pd.DataFrame, v: pd.DataFrame, rel: pd.Series,
                     min_n: int = 30, edges=EDGES) -> GrowthCurve:
    """rel: log views minus the creator's point-in-time baseline, aligned with v."""
    inc = snapshot_increments(observations(snaps, v), edges)
    xs = cross_sectional_levels(v, rel, edges, min_n)
    levels, sources, support = {}, {}, {}
    for fmt in sorted(v["format_group"].dropna().unique()):
        si = inc[(inc["format_group"] == fmt) & (inc["n"] >= min_n)].set_index("interval")
        xl = xs[xs["format_group"] == fmt].set_index("edge")["level"]
        steps, src, sup = [], [], []
        for k in range(len(edges) - 1):
            if k in si.index:
                steps.append(max(0.0, float(si.loc[k, "inc"])))
                src.append("snapshots")
                sup.append(int(si.loc[k, "n"]))
            elif k in xl.index and (k + 1) in xl.index:
                steps.append(max(0.0, float(xl[k + 1] - xl[k])))
                src.append("cross_section")
                sup.append(0)
            else:
                steps.append(0.0)
                src.append("none")
                sup.append(0)
        levels[fmt] = np.concatenate([[0.0], np.cumsum(steps)])
        sources[fmt], support[fmt] = src, sup
    return GrowthCurve(np.asarray(edges, float), levels, sources, support)


def curve_coverage(curve: GrowthCurve, max_age: float) -> float:
    """Share of intervals up to max_age that have a data source (for a sanity gate)."""
    k = int(np.searchsorted(curve.edges, max_age))
    vals = [s != "none" for src in curve.sources.values() for s in src[:k]]
    return float(np.mean(vals)) if vals else 0.0
