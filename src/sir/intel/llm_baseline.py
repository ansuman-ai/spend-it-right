"""Baseline B2: an LLM guesses each test post's views from what a planner would see.

The model gets the same point-in-time facts our trained model uses (the creator's
typical views, spread and momentum, the post's niche, format, type, timing and,
optionally, its title) and returns P10/P50/P90 views. It never sees the answer.

Cost control: a fixed sample of test posts (`n_posts`), many posts per request,
low effort, a `max_usd` hard stop checked before every request using the real
token usage so far, and results cached on disk so a re-run only asks about
posts not answered yet. `dry_run` prints the estimate without calling the API.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SYSTEM = (
    "You estimate YouTube view counts for posts by Indian creators, for a marketing planner. "
    "For each post you get facts known when it went live: the creator's typical views on "
    "earlier posts and the post's details. Estimate how many views it had at the stated age. "
    "Give P10, P50 and P90: a 10% chance it got fewer than P10, 50% fewer than P50, 10% more "
    "than P90. Answer for every post id, with plain numbers (no commas)."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "predictions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "p10": {"type": "number"},
                               "p50": {"type": "number"}, "p90": {"type": "number"}},
                "required": ["id", "p10", "p50", "p90"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["predictions"],
    "additionalProperties": False,
}

# Rough sizes for the up-front estimate; the running total uses real usage.
EST_OUTPUT_PER_POST = 45
EST_THINKING_PER_REQUEST = 1500
CHARS_PER_TOKEN = 3.0


def _views(log1p_value) -> str:
    if log1p_value is None or not np.isfinite(log1p_value):
        return "unknown"
    return f"{round(float(np.expm1(log1p_value))):,}"


def describe_post(row: pd.Series, include_title: bool) -> str:
    local = pd.Timestamp(row["published_at"]).tz_convert("Asia/Kolkata")
    trend = row.get("hist_trend")
    trend_txt = (f"{np.expm1(trend) * 100:+.0f}% (last 5 posts vs last 15)"
                 if trend is not None and np.isfinite(trend) else "unknown")
    lines = [
        f"niche: {row['niche']}",
        (f"format: {'Short' if row['is_short'] else 'long video'}, "
         f"{np.expm1(row['duration_log']) / 60:.1f} min"),
        f"content type: {row['content_type']}",
        f"sponsored: {'yes' if row['sponsored'] else 'no'}",
        f"posted: {local:%A %H:%M} IST",
        f"age when views were counted: {int(row['age_at_fetch_days'])} days",
        f"creator's typical views (median of recent earlier posts): {_views(row['hist_median'])}",
        f"creator's middle range (p25-p75): {_views(row['hist_p25'])} - {_views(row['hist_p75'])}",
        f"creator's best recent post: {_views(row['hist_max'])}",
        f"creator's momentum: {trend_txt}",
        f"creator's posts in the 30 days before: {int(row['posts_30d'])}",
    ]
    if include_title:
        lines.insert(0, f"title: {row['title']}")
    return "\n".join(lines)


def sample_posts(test: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    test = test[test["y_lift"].notna()]
    if len(test) <= n:
        return test
    # same share of each niche as the test split, fixed seed: same sample every run
    frac = n / len(test)
    parts = [g.sample(max(1, round(len(g) * frac)), random_state=seed)
             for _, g in test.groupby("niche")]
    return pd.concat(parts).sample(frac=1, random_state=seed).head(n)


def build_request(batch: pd.DataFrame, include_title: bool) -> tuple[str, dict[str, str]]:
    ids, blocks = {}, []
    for i, (_, row) in enumerate(batch.iterrows(), start=1):
        pid = f"p{i}"
        ids[pid] = row["video_id"]
        blocks.append(f"[{pid}]\n{describe_post(row, include_title)}")
    return "Posts:\n\n" + "\n\n".join(blocks), ids


@dataclass
class Cost:
    price_in: float
    price_out: float
    spent: float = 0.0
    calls: int = 0

    def of(self, tokens_in: float, tokens_out: float) -> float:
        return (tokens_in * self.price_in + tokens_out * self.price_out) / 1e6

    def estimate(self, prompt: str, n_posts: int) -> float:
        tin = (len(SYSTEM) + len(prompt)) / CHARS_PER_TOKEN + 300  # + schema overhead
        tout = n_posts * EST_OUTPUT_PER_POST + EST_THINKING_PER_REQUEST
        return self.of(tin, tout)


def parse_response(resp, ids: dict[str, str]) -> list[dict]:
    if resp.stop_reason != "end_turn":
        raise ValueError(f"no usable output (stop_reason={resp.stop_reason})")
    text = next(b.text for b in reversed(resp.content) if b.type == "text")
    out = []
    for p in json.loads(text)["predictions"]:
        vid = ids.get(p["id"])
        vals = sorted(float(p[k]) for k in ("p10", "p50", "p90"))
        if vid is None or not all(math.isfinite(v) and v >= 0 for v in vals):
            continue
        out.append({"video_id": vid, "llm_views_p10": vals[0], "llm_views_p50": vals[1],
                    "llm_views_p90": vals[2]})
    return out


def call_model(client, model: str, effort: str, prompt: str):
    return client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )


def run_llm_baseline(test: pd.DataFrame, cfg: dict, out_path: Path, client=None,
                     n_posts: int | None = None, max_usd: float | None = None,
                     dry_run: bool = False) -> dict:
    n_posts = n_posts or cfg["n_posts"]
    max_usd = cfg["max_usd"] if max_usd is None else max_usd
    sample = sample_posts(test, n_posts, cfg["seed"])
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(
        columns=["video_id"])
    todo = sample[~sample["video_id"].isin(done["video_id"])]
    cost = Cost(cfg["price_per_mtok"]["input"], cfg["price_per_mtok"]["output"])
    bs = cfg["batch_size"]
    batches = [todo.iloc[i:i + bs] for i in range(0, len(todo), bs)]
    requests = [build_request(b, cfg["include_titles"]) for b in batches]
    estimate = sum(cost.estimate(p, len(ids)) for p, ids in requests)
    summary = {"sample": len(sample), "already_done": int(sample["video_id"].isin(
        done["video_id"]).sum()), "to_ask": len(todo), "requests": len(requests),
        "estimated_usd": round(estimate, 2), "max_usd": max_usd, "model": cfg["model"]}
    if dry_run or not requests:
        return summary | {"dry_run": dry_run}

    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    rows, failed, stopped = [], 0, False
    for prompt, ids in requests:
        if cost.spent + cost.estimate(prompt, len(ids)) > max_usd:
            log.warning("cost cap $%.2f reached (spent $%.2f); stopping", max_usd, cost.spent)
            stopped = True
            break
        try:
            resp = call_model(client, cfg["model"], cfg["effort"], prompt)
        except Exception as e:  # noqa: BLE001 - one failed batch must not lose the others
            log.warning("request failed: %s", e)
            failed += 1
            continue
        cost.calls += 1
        cost.spent += cost.of(resp.usage.input_tokens, resp.usage.output_tokens)
        try:
            rows.extend(parse_response(resp, ids))
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            log.warning("unusable batch: %s", e)
            failed += 1
        log.info("LLM baseline: %d answers, $%.3f spent", len(rows), cost.spent)
        if rows:  # save as we go so a stop or crash keeps what was paid for
            new = pd.DataFrame(rows)
            pd.concat([done, new]).drop_duplicates("video_id").to_parquet(out_path, index=False)

    total = pd.read_parquet(out_path) if out_path.exists() else done
    return summary | {"answered_now": len(rows), "answered_total": len(total),
                      "failed_batches": failed, "calls": cost.calls,
                      "spent_usd": round(cost.spent, 3), "stopped_by_cap": stopped}


def as_lift(llm: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Join LLM view guesses to test predictions as lift columns (B2_llm_p10/p50/p90)."""
    m = pred.merge(llm, on="video_id", how="inner")
    for q in ("p10", "p50", "p90"):
        m[f"B2_llm_{q}"] = np.log1p(m[f"llm_views_{q}"]) - m["baseline"]
    return m.drop(columns=[c for c in m.columns if c.startswith("llm_views_")])
