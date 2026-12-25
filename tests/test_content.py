"""Content classifier: rules, training on unseen creators, gold labels, auditor use."""

import json

import numpy as np
import pandas as pd

from sir.audit.content import (
    LABELS,
    OTHER,
    gold_sample,
    rule_label,
    run_content,
    run_gold,
    weak_labels,
)

CFG = {"C": 2.0, "target_precision": 0.8, "test_creators": 0.25, "val_creators": 0.15,
       "seed": 11, "gold_n": 120, "gold_batch_size": 40, "gold_max_usd": 1.0,
       "model": "claude-opus-5-6", "effort": "low",
       "price_per_mtok": {"input": 4.0, "output": 20.0}}

KEYWORD = {"recipe": "paneer recipe", "review": "phone review", "gameplay": "bgmi gameplay",
           "vlog": "goa vlog"}
PLAIN = {"recipe": "ghar ka khana", "review": "naya phone kaisa hai yaar",
         "gameplay": "aaj ka match", "vlog": "mera din"}


def world(n_creators=60, per=25, seed=0):
    """Each type has its own direction in embedding space; half the titles have no keyword."""
    rng = np.random.default_rng(seed)
    types = list(KEYWORD)
    centers = {t: rng.normal(size=64) for t in types}
    rows, emb = [], []
    for c in range(n_creators):
        for i in range(per):
            t = types[(c + i) % len(types)] if i % 3 else types[c % len(types)]
            title = KEYWORD[t] if rng.random() < 0.5 else PLAIN[t]
            rows.append({"video_id": f"v{c}_{i}", "channel_id": f"UC{c}",
                         "niche": ["food", "tech", "gaming"][c % 3], "title": title,
                         "tags_json": "[]", "category_id": "22", "duration_s": 600,
                         "description": "", "true_type": t})
            e = centers[t] + rng.normal(0, 0.6, 64)
            emb.append(e / np.linalg.norm(e))
    return pd.DataFrame(rows), np.array(emb)


def test_rules_title_then_tags_and_category_hint():
    assert rule_label("Paneer butter masala recipe")[0] == "recipe"
    assert rule_label("iPhone 16 vs Pixel 9")[0] == "comparison"
    assert rule_label("कैसे बनाएं", None)[0] in {"recipe", "tutorial_howto"}
    assert rule_label("Aaj ka din", json.dumps(["vlog", "travel"])) == ("vlog", "tag rule")
    assert rule_label("Aaj ka din", "[]") == (None, "none")
    v = pd.DataFrame({"title": ["kuch bhi"], "tags_json": ["[]"], "category_id": ["20"]})
    assert weak_labels(v).iloc[0].tolist() == ["gameplay", "youtube category"]


def test_classifier_labels_titles_without_keywords(tmp_path):
    v, emb = world()
    m = run_content(v, emb, CFG, tmp_path)
    assert m["test_weak_labels"]["macro_f1"] > 0.9
    assert m["test_coverage"]["rules then model"] > m["test_coverage"]["rules"] + 0.3
    out = pd.read_parquet(tmp_path / "video_content.parquet").merge(v, on="video_id")
    plain = out[out["content_source"].isin(["model", "unclear"])]
    assert len(plain) > 0.3 * len(out)
    labelled = plain[plain["content_type"] != OTHER]
    assert (labelled["content_type"] == labelled["true_type"]).mean() > 0.9


def test_gold_labels_compare_rules_model_and_hybrid(tmp_path):
    v, emb = world()
    gold = v.sample(400, random_state=1)[["video_id", "true_type"]] \
        .rename(columns={"true_type": "gold_label"})
    m = run_content(v, emb, CFG, tmp_path, gold)
    g = m["test_gold"]
    assert g["rules then model (used)"]["accuracy"] > g["rules only"]["accuracy"] + 0.2


class _Resp:
    def __init__(self, text):
        self.stop_reason = "end_turn"
        self.content = [type("B", (), {"type": "text", "text": text})()]
        self.usage = type("U", (), {"input_tokens": 3000, "output_tokens": 800})()


class _Client:
    def __init__(self):
        self.beta = self
        self.messages = self
        self.calls = 0

    def create(self, **kw):
        self.calls += 1
        ids = [line[1:-1] for line in kw["messages"][0]["content"].split("\n")
               if line.startswith("[v")]
        return _Resp(json.dumps({"labels": [{"id": i, "label": "recipe"} for i in ids]}))


def test_gold_run_is_capped_cached_and_dry_run_is_free(tmp_path):
    v, _ = world(n_creators=30, per=10)
    out = tmp_path / "gold.parquet"
    est = run_gold(v, CFG, out, client=None, dry_run=True)
    assert est["dry_run"] and est["estimated_usd"] > 0 and not out.exists()
    c = _Client()
    r = run_gold(v, CFG, out, client=c)
    assert r["labelled_now"] == len(gold_sample(v, 120, 11)) and r["spent_usd"] <= 1.0
    again = run_gold(v, CFG, out, client=c)
    assert again["to_ask"] == 0 and c.calls == r["requests"]
    assert set(pd.read_parquet(out)["gold_label"]) <= set(LABELS + [OTHER])
    tiny = run_gold(v, CFG | {"seed": 3}, tmp_path / "g2.parquet", client=_Client(),
                    max_usd=0.0001)
    assert tiny["stopped_by_cap"]


def test_auditor_uses_classifier_labels():
    from sir.audit.auditor import content_profile

    v = pd.DataFrame({"video_id": ["a", "b", "c"], "channel_id": ["UC1"] * 3,
                      "title": ["x", "y", "z"], "description": "", "tags_json": "[]",
                      "duration_s": 600, "has_paid_placement": 0, "made_for_kids": 0,
                      "caption": 0, "definition": "hd", "was_live": 0, "category_id": "22"})
    no_model = content_profile(v)
    assert no_model["main_content_type"].iloc[0] == "other"
    c = pd.DataFrame({"video_id": ["a", "b", "c"], "content_type": ["recipe", "recipe", OTHER]})
    prof = content_profile(v, c)
    assert prof["main_content_type"].iloc[0] == "recipe"
    assert prof["main_content_share"].iloc[0] == 0.67


def test_report_shows_content_classifier(tmp_path):
    from sir.report import build_report

    v, emb = world()
    gold = v.sample(400, random_state=1)[["video_id", "true_type"]] \
        .rename(columns={"true_type": "gold_label"})
    m = tmp_path / "models"
    run_content(v, emb, CFG, m / "content_v1", gold)
    (m / "audit_v1").mkdir(parents=True)
    pd.DataFrame({"anon_id": ["cr_a"], "review": ["no notes"],
                  "main_content_type": ["recipe"]}).to_parquet(
        m / "audit_v1" / "creator_audit.parquet")
    rep = build_report(m, tmp_path / "f")[0]
    assert "### Content classification" in rep and "| rules then model (used) |" in rep
