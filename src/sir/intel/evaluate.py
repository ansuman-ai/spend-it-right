"""Score every model on the same test rows, overall and by slice."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sir.intel.metrics import grouped_spearman, score_model

SLICES = ["label_source", "format_group", "size_band", "niche"]

LEAKAGE_NOTE = (
    "Test posts are the latest 15% by publish date, after a 28-day embargo; every feature "
    "uses only the creator's posts published 28+ days earlier. Disclosed leak: views of "
    "history posts were read at collection time, not at the post's publish time (mitigated "
    "by the 28-day gap: by then most of a video's views have arrived). Labels are log views "
    "at 30 days: measured for videos aged 28-400 days ('matured') or scaled from younger "
    "videos (3-27 days, 'adjusted') with growth curves fitted on all collected data, "
    "including the test period; results are reported for both label sources."
)


def model_names(pred: pd.DataFrame) -> list[str]:
    return sorted({c[: -len("_p50")] for c in pred.columns if c.endswith("_p50")})


def _score(part: pd.DataFrame, name: str, quantiles) -> dict:
    return score_model(part["y"].to_numpy(), part[f"{name}_p50"].to_numpy(),
                       part[f"{name}_p10"].to_numpy(), part[f"{name}_p90"].to_numpy(),
                       quantiles)


def evaluate_frame(pred: pd.DataFrame, quantiles=(0.1, 0.5, 0.9), min_slice: int = 30) -> dict:
    names = model_names(pred)
    out: dict = {"n_test": len(pred), "overall": {}, "slices": {}, "within_group_spearman": {}}
    for m in names:
        out["overall"][m] = _score(pred, m, quantiles)
        out["within_group_spearman"][m] = grouped_spearman(pred["y"], pred[f"{m}_p50"],
                                                           pred["rank_group"])
    if "ranker_score" in pred:
        out["within_group_spearman"]["ranker"] = grouped_spearman(
            pred["y"], pred["ranker_score"], pred["rank_group"])
    for s in SLICES:
        if s not in pred:
            continue
        out["slices"][s] = {}
        for val, part in pred.groupby(s):
            if len(part) < min_slice:
                continue
            out["slices"][s][str(val)] = {
                m: {k: round(v, 4) for k, v in _score(part, m, quantiles).items()
                    if k in ("n", "mae", "spearman", "coverage", "width")}
                for m in names
            }
    out["leakage_note"] = LEAKAGE_NOTE
    return out


def markdown_table(report: dict) -> str:
    rows = ["| Model | MAE | Spearman | Top-10% precision | 80% range coverage | Range width |",
            "|---|---|---|---|---|---|"]
    for m, s in sorted(report["overall"].items(), key=lambda kv: kv[1]["mae"]):
        rows.append(f"| {m} | {s['mae']:.3f} | {s['spearman']:.3f} | "
                    f"{s['top10_precision']:.3f} | {s.get('coverage', np.nan):.3f} | "
                    f"{s.get('width', np.nan):.2f} |")
    return "\n".join(rows)
