"""Content classification for the Campaign Auditor (Day 9): what kind of video is it?

Title keywords alone left most creators as "other". This trains a classifier on the
multilingual e5 embeddings of title + tags (computed on the GPU by `make embed`), so a
title in Hindi, Hinglish or Tamil that names no keyword can still be read as a recipe
or a review.

Labels:
- weak labels from high-precision rules on title and tags, plus YouTube's own category
  for four unambiguous categories (Gaming, Music, Comedy, News);
- optional gold labels (`make content-gold`, paid and capped): an LLM labels a fixed
  sample. They add the "other" class the rules cannot give, and the held-out part is
  the honest test.

Evaluation never shares a creator between training and test (grouped split), so the
model cannot learn a channel's style and call it a content type. The final label per
video is the rule when one fires (transparent), else the model when it is confident,
else "other".
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CONTENT_VERSION = "content_v1"
OTHER = "other"

# First match wins. Devanagari without \b (combining marks break word boundaries).
RULES: list[tuple[str, re.Pattern]] = [(n, re.compile(p, re.IGNORECASE)) for n, p in [
    ("unboxing_haul", r"\bunbox(?:ing)?\b|\bhaul\b|अनबॉक्सिंग"),
    ("comparison", r"\bvs\.?\b|\bversus\b|\bcomparison\b|\bcompared\b|\bwhich is better\b"),
    ("review", (r"\breview\b|\bworth it\b|\bhonest opinion\b|\bpros (?:and|&) cons\b"
               r"|\bafter \d+ (?:days|months) of use\b|रिव्यू")),
    ("recipe", (r"\brecipe\b|\bbanane ka tarika\b|\bbanaye\b|\bghar par .{0,20}banaye"
               r"|रेसिपी|रेसिपि|बनाने का तरीका|बनाएं")),
    ("tutorial_howto", (r"\bhow to\b|\btutorial\b|\bstep by step\b|\bguide\b|\bkaise\b"
                       r"|\btips\b|\bhacks?\b|\bdiy\b|\bsetup\b|कैसे|सीखें|टिप्स")),
    ("podcast_interview", (r"\bpodcast\b|\binterview\b|\bin conversation\b|\bft\.? .{0,30}"
                          r"\bpodcast\b|पॉडकास्ट")),
    ("vlog", (r"\bvlog\b|\bday in (?:my|the) life\b|\bdaily routine\b|\bweekend\b.{0,20}\bvlog"
             r"|व्लॉग")),
    ("gameplay", (r"\bgameplay\b|\blive ?stream\b|\bwalkthrough\b|\bgaming\b|\bbgmi\b"
                 r"|\bfree ?fire\b|\bminecraft\b|\bgta\b|\bvalorant\b")),
    ("challenge", r"\bchallenge\b"),
    ("reaction", r"\breact(?:ion|ing|s)?\b"),
    ("listicle", r"\btop \d+\b|\b\d+ (?:best|tips|things|ways|mistakes|reasons)\b"),
    ("news_update", r"\bnews\b|\bbreaking\b|\blatest update\b|\bannounced\b|समाचार|खबर"),
    ("explainer", (r"\bexplained\b|\bwhat is\b|\bwhy (?:is|do|does|are)\b|\bkya hai\b"
                  r"|\bfull course\b|\blecture\b|\bclass \d+\b|\bchapter\b|क्या है")),
    ("comedy_sketch", r"\bcomedy\b|\bfunny\b|\bprank\b|\bsketch\b|\broast\b|\bmemes?\b"),
    ("music_dance", (r"\bsong\b|\bmusic video\b|\bcover\b|\bdance\b|\bchoreograph|\blyrics?\b"
                    r"|गाना")),
    ("motivation", r"\bmotivation(?:al)?\b|\bsuccess story\b|\bmindset\b"),
    ("shopping_deals", (r"\bdeals?\b|\bsale\b|\bunder (?:rs\.?|₹) ?\d+|\bbudget .{0,15}"
                       r"\b(?:buy|picks)\b|\bbest .{0,20} to buy\b")),
]]
LABELS = [n for n, _ in RULES]
# YouTube categories that name a content type without doubt
CATEGORY_HINTS = {"20": "gameplay", "10": "music_dance", "23": "comedy_sketch",
                  "25": "news_update"}


def _tags_text(tags_json) -> str:
    try:
        tags = json.loads(tags_json) if isinstance(tags_json, str) and tags_json else []
    except json.JSONDecodeError:
        tags = []
    return " ".join(map(str, tags[:15]))


def rule_label(title: str, tags_json: str | None = None) -> tuple[str | None, str]:
    """(label, source) from title, then tags; (None, "none") when no rule fires."""
    for text, src in ((title or "", "title rule"), (_tags_text(tags_json), "tag rule")):
        for name, pat in RULES:
            if pat.search(text):
                return name, src
    return None, "none"


def weak_labels(videos: pd.DataFrame) -> pd.DataFrame:
    lab = [rule_label(t, g) for t, g in zip(videos["title"], videos["tags_json"], strict=True)]
    out = pd.DataFrame(lab, columns=["weak_label", "weak_source"], index=videos.index)
    cat = videos["category_id"].astype(str).map(CATEGORY_HINTS)
    use_cat = out["weak_label"].isna() & cat.notna()
    out.loc[use_cat, "weak_label"] = cat[use_cat]
    out.loc[use_cat, "weak_source"] = "youtube category"
    return out


def features(videos: pd.DataFrame, emb: np.ndarray) -> np.ndarray:
    """Embedding + format + YouTube category (one-hot over the common categories)."""
    cats = ["1", "2", "10", "15", "17", "19", "20", "22", "23", "24", "25", "26", "27", "28"]
    c = videos["category_id"].astype(str)
    onehot = np.stack([(c == k).to_numpy(float) for k in cats], axis=1)
    dur = np.log1p(pd.to_numeric(videos["duration_s"], errors="coerce").fillna(0).to_numpy())
    short = (pd.to_numeric(videos["duration_s"], errors="coerce").fillna(0) <= 180).to_numpy()
    return np.hstack([emb, onehot, dur[:, None] / 10, short[:, None].astype(float)])


def _fit(X: np.ndarray, y: np.ndarray, C: float, seed: int):
    import inspect

    from sklearn.linear_model import LogisticRegression

    # newer scikit-learn takes alpha = 1/C; older versions only know C
    reg = ({"alpha": 1.0 / C} if "alpha" in inspect.signature(LogisticRegression).parameters
           else {"C": C})
    return LogisticRegression(**reg, max_iter=3000, class_weight="balanced",
                              random_state=seed).fit(X, y)


def _scores(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = sorted(set(y_true))
    return {"n": len(y_true), "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                             zero_division=0)), 3),
            "labelled_not_other": round(float(np.mean(y_pred != OTHER)), 3)}


def threshold_for_precision(proba: np.ndarray, classes: np.ndarray, y: np.ndarray,
                            target: float) -> float:
    """Smallest confidence at which the model's non-"other" answers reach the target
    precision on validation rows."""
    best = proba.max(axis=1)
    pred = classes[proba.argmax(axis=1)]
    keep = pred != OTHER
    for t in np.round(np.arange(0.2, 0.96, 0.025), 3):
        m = keep & (best >= t)
        if m.sum() >= 20 and np.mean(pred[m] == y[m]) >= target:
            return float(t)
    return 0.95


def predict_with_threshold(model, X: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    proba = model.predict_proba(X)
    pred = model.classes_[proba.argmax(axis=1)].astype(object)
    conf = proba.max(axis=1)
    pred[conf < t] = OTHER
    return pred, conf


def _split_creators(channels: np.ndarray, frac_test: float, frac_val: float,
                    seed: int) -> tuple[set, set]:
    rng = np.random.default_rng(seed)
    u = np.array(sorted(set(channels)))
    rng.shuffle(u)
    n_test, n_val = round(len(u) * frac_test), round(len(u) * frac_val)
    return set(u[:n_test]), set(u[n_test:n_test + n_val])


def run_content(videos: pd.DataFrame, emb: np.ndarray, cfg: dict, out_dir: Path,
                gold: pd.DataFrame | None = None) -> dict:
    """Train, evaluate on unseen creators, refit on everything, label every video."""
    v = videos.reset_index(drop=True).copy()
    v = pd.concat([v, weak_labels(v)], axis=1)
    if gold is not None and len(gold):
        v = v.merge(gold[["video_id", "gold_label"]], on="video_id", how="left")
    else:
        v["gold_label"] = None
    has_emb = np.isfinite(emb).all(axis=1)
    X = features(v, np.nan_to_num(emb))
    # training target: gold where present (it can say "other"), else the weak label
    v["target"] = v["gold_label"].where(v["gold_label"].notna(), v["weak_label"])
    test_c, val_c = _split_creators(v["channel_id"].to_numpy(), cfg["test_creators"],
                                    cfg["val_creators"], cfg["seed"])
    part = np.where(v["channel_id"].isin(test_c), "test",
                    np.where(v["channel_id"].isin(val_c), "val", "train"))
    lab = v["target"].notna().to_numpy() & has_emb
    tr, va, te = (lab & (part == p) for p in ("train", "val", "test"))
    if tr.sum() < 50 or v.loc[tr, "target"].nunique() < 2:
        raise ValueError("too few labelled videos to train the content classifier")
    model = _fit(X[tr], v.loc[tr, "target"].to_numpy(), cfg["C"], cfg["seed"])
    t = threshold_for_precision(model.predict_proba(X[va]), model.classes_,
                                v.loc[va, "target"].to_numpy(), cfg["target_precision"])

    metrics: dict = {"model_version": CONTENT_VERSION, "threshold": t,
                     "videos": len(v), "with_embedding": int(has_emb.sum()),
                     "weak_label_sources": v["weak_source"].value_counts().to_dict(),
                     "creators": {"train": len(set(v["channel_id"]) - test_c - val_c),
                                  "val": len(val_c), "test": len(test_c)}}
    # 1) held-out creators, weak labels (biased towards what rules can see: disclosed)
    wk = te & v["weak_label"].notna().to_numpy()
    if wk.sum():
        pred, _ = predict_with_threshold(model, X[wk], 0.0)
        metrics["test_weak_labels"] = _scores(v.loc[wk, "weak_label"], pred) | {
            "note": "held-out creators; labels come from rules, so this checks the model "
                    "learnt the rules' meaning, not keywords of one channel"}
    # 2) held-out creators, gold labels: rules vs model vs hybrid
    gd = te & v["gold_label"].notna().to_numpy()
    if gd.sum():
        y = v.loc[gd, "gold_label"].to_numpy()
        rules = v.loc[gd, "weak_label"].fillna(OTHER).to_numpy()
        model_only, _ = predict_with_threshold(model, X[gd], t)
        hybrid = np.where(v.loc[gd, "weak_source"].isin(["title rule", "tag rule"]),
                          rules, model_only)
        metrics["test_gold"] = {"rules only": _scores(y, rules),
                                "model only": _scores(y, model_only),
                                "rules then model (used)": _scores(y, hybrid)}
    # coverage on held-out creators, all videos
    allte = (part == "test") & has_emb
    mo, _ = predict_with_threshold(model, X[allte], t)
    rule_hit = v.loc[allte, "weak_source"].isin(["title rule", "tag rule"]).to_numpy()
    metrics["test_coverage"] = {
        "rules": round(float(v.loc[allte, "weak_label"].notna().mean()), 3),
        "rules then model": round(float(np.mean(rule_hit | (mo != OTHER))), 3)}

    # refit on every labelled row, label every video
    final = _fit(X[lab], v.loc[lab, "target"].to_numpy(), cfg["C"], cfg["seed"])
    pred, conf = predict_with_threshold(final, X, t)
    pred[~has_emb] = OTHER
    rule_hit = v["weak_source"].isin(["title rule", "tag rule"]).to_numpy()
    v["content_type"] = np.where(rule_hit, v["weak_label"], pred)
    v["content_source"] = np.where(rule_hit, v["weak_source"],
                                   np.where(pred != OTHER, "model", "unclear"))
    v["content_confidence"] = np.where(rule_hit, 1.0, conf.round(3))
    metrics["label_mix"] = v["content_type"].value_counts().head(20).to_dict()
    metrics["source_mix"] = v["content_source"].value_counts().to_dict()
    out_dir.mkdir(parents=True, exist_ok=True)
    v[["video_id", "channel_id", "content_type", "content_source", "content_confidence"]] \
        .to_parquet(out_dir / "video_content.parquet", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return metrics


# ---------------------------------------------------------------- gold labels (paid)
GOLD_SYSTEM = (
    "You label YouTube videos by Indian creators by content type, for a marketing team. "
    "Use only the title, tags and the first lines of the description. Pick exactly one "
    "label per video from the list; use 'other' when none fits clearly. Labels: "
    + ", ".join(LABELS + [OTHER]) + "."
)
GOLD_SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"},
                       "label": {"type": "string", "enum": LABELS + [OTHER]}},
        "required": ["id", "label"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False,
}


def gold_sample(videos: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Fixed sample, same share per niche, at most 8 videos per creator."""
    v = videos.sample(frac=1, random_state=seed).groupby("channel_id").head(8)
    frac = min(1.0, n / max(len(v), 1))
    parts = [g.sample(max(1, round(len(g) * frac)), random_state=seed)
             for _, g in v.groupby("niche")]
    return pd.concat(parts).head(n)


def _describe(r: pd.Series) -> str:
    desc = re.sub(r"https?://\S+", "", str(r.get("description") or ""))[:200]
    return f"title: {r['title']}\ntags: {_tags_text(r['tags_json'])}\ndescription: {desc}"


def run_gold(videos: pd.DataFrame, cfg: dict, out_path: Path, client=None,
             n: int | None = None, max_usd: float | None = None,
             dry_run: bool = False) -> dict:
    from sir.intel.llm_baseline import CHARS_PER_TOKEN, Cost

    n = n or cfg["gold_n"]
    max_usd = cfg["gold_max_usd"] if max_usd is None else max_usd
    sample = gold_sample(videos, n, cfg["seed"])
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(
        columns=["video_id", "gold_label"])
    todo = sample[~sample["video_id"].isin(done["video_id"])]
    cost = Cost(cfg["price_per_mtok"]["input"], cfg["price_per_mtok"]["output"])
    bs = cfg["gold_batch_size"]
    reqs = []
    for i in range(0, len(todo), bs):
        b = todo.iloc[i:i + bs]
        ids = {f"v{j}": vid for j, vid in enumerate(b["video_id"], start=1)}
        body = "\n\n".join(f"[v{j}]\n{_describe(r)}"
                           for j, (_, r) in enumerate(b.iterrows(), start=1))
        reqs.append((body, ids))

    def est(body: str, k: int) -> float:
        return cost.of((len(GOLD_SYSTEM) + len(body)) / CHARS_PER_TOKEN + 400, 15 * k + 1200)

    summary = {"sample": len(sample), "already_done": len(sample) - len(todo),
               "to_ask": len(todo), "requests": len(reqs),
               "estimated_usd": round(sum(est(b, len(i)) for b, i in reqs), 2),
               "max_usd": max_usd, "model": cfg["model"]}
    if dry_run or not reqs:
        return summary | {"dry_run": dry_run}
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    rows, failed, stopped = [], 0, False
    for body, ids in reqs:
        if cost.spent + est(body, len(ids)) > max_usd:
            stopped = True
            break
        try:
            resp = client.beta.messages.create(
                model=cfg["model"], max_tokens=8000, system=GOLD_SYSTEM,
                messages=[{"role": "user", "content": "Videos:\n\n" + body}],
                output_config={"effort": cfg["effort"],
                               "format": {"type": "json_schema", "schema": GOLD_SCHEMA}},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            cost.spent += cost.of(resp.usage.input_tokens, resp.usage.output_tokens)
            if resp.stop_reason != "end_turn":
                raise ValueError(f"stop_reason={resp.stop_reason}")
            text = next(b.text for b in reversed(resp.content) if b.type == "text")
            for x in json.loads(text)["labels"]:
                if x["id"] in ids and x["label"] in LABELS + [OTHER]:
                    rows.append({"video_id": ids[x["id"]], "gold_label": x["label"]})
        except Exception as e:  # noqa: BLE001 - one bad batch must not lose the rest
            log.warning("gold batch failed: %s", e)
            failed += 1
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([done, pd.DataFrame(rows)]).drop_duplicates("video_id") \
            .to_parquet(out_path, index=False)
    return summary | {"labelled_now": len(rows), "failed_batches": failed,
                      "spent_usd": round(cost.spent, 3), "stopped_by_cap": stopped}
