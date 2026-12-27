"""Command-line entry point: `python -m sir.cli <command>` (or `sir <command>`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date

import pandas as pd

from sir import db
from sir.config import get_settings, load_yaml
from sir.privacy import get_salt
from sir.youtube.client import YouTubeClient
from sir.youtube.quota import QuotaTracker


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _client(con, settings, *, use_reserve: bool = False) -> YouTubeClient:
    quota = QuotaTracker(con, settings.daily_quota, settings.quota_reserve)
    return YouTubeClient(settings.youtube_api_key or "", quota, use_reserve=use_reserve)


def cmd_init(args, settings, con) -> dict:
    get_salt(settings.data_dir)
    return {"db": str(settings.db_path), "data_dir": str(settings.data_dir),
            "api_key_set": bool(settings.youtube_api_key)}


def cmd_discover(args, settings, con) -> dict:
    from sir.ingest.discover import run_discovery

    cfg = load_yaml("niches.yaml")
    return run_discovery(con, _client(con, settings), cfg, max_calls=args.max_calls,
                         pages_per_query=args.pages)


def cmd_select(args, settings, con) -> dict:
    from sir.ingest.discover import fetch_candidate_channels, select_channels

    cfg = load_yaml("niches.yaml")
    fetched = fetch_candidate_channels(con, _client(con, settings), get_salt(settings.data_dir))
    counts = select_channels(con, cfg)
    total = sum(sum(t.values()) for t in counts.values())
    return {"channels_fetched": fetched, "selected": total, "by_niche": counts}


def cmd_ingest(args, settings, con) -> dict:
    from sir.ingest.videos import run_ingest

    return run_ingest(con, _client(con, settings), settings.raw_dir,
                      max_videos=args.max_videos, limit=args.limit)


def cmd_snapshot(args, settings, con) -> dict:
    from sir.ingest.snapshot import run_snapshot

    return run_snapshot(con, _client(con, settings, use_reserve=True),
                        window_days=args.window_days, max_videos=args.max_videos,
                        refresh_feeds=not args.no_feeds)


def cmd_wiki(args, settings, con) -> dict:
    from sir.ingest.wiki import run_wiki

    return run_wiki(con, load_yaml("trend_topics.yaml"), settings.wiki_user_agent,
                    date.fromisoformat(args.start))


def _features_dir(settings):
    return settings.data_dir / "features"


def cmd_features(args, settings, con) -> dict:
    from sir.features.build import build_dataset, save_dataset
    from sir.features.io import load_tables

    tables = load_tables(con)
    df, spec = build_dataset(tables, load_yaml("features.yaml"))
    return save_dataset(df, spec, _features_dir(settings))


def _load_dataset(settings):
    import pandas as pd

    path = _features_dir(settings) / "dataset_v1.parquet"
    if not path.exists():
        raise ValueError(f"{path} not found: run `sir features` first")
    return pd.read_parquet(path)


def cmd_embed(args, settings, con) -> dict:
    from sir.features.embed import run_embed

    cfg = load_yaml("features.yaml")["embedding"]
    return run_embed(_load_dataset(settings), _features_dir(settings) / "embeddings_v1.parquet",
                     args.model or cfg["model"], args.batch_size or cfg["batch_size"])


def cmd_topics(args, settings, con) -> dict:
    from sir.features.embed import load_embeddings
    from sir.features.topics import run_topics

    cfg = load_yaml("features.yaml")["topics"]
    ds = _load_dataset(settings)
    emb = load_embeddings(_features_dir(settings) / "embeddings_v1.parquet", ds["video_id"])
    return run_topics(ds, emb, _features_dir(settings), args.k or cfg["n_clusters"],
                      cfg["top_terms"])


def _models_dir(settings):
    return settings.data_dir / "models"


def _fingerprint(settings) -> str:
    spec = _features_dir(settings) / "spec_v1.json"
    return json.loads(spec.read_text()).get("fingerprint", "") if spec.exists() else ""


def _selection(settings, target: str, args) -> dict | None:
    if getattr(args, "no_selection", False):
        return None
    p = _models_dir(settings) / "selection" / f"{target}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_select_model(args, settings, con) -> dict:
    from sir.intel import gbm
    from sir.intel.creator import creator_feature_sets, creator_splits, niche_week_groups
    from sir.intel.data import TARGET, feature_set, load_frame
    from sir.intel.select import select_model
    from sir.intel.train import post_splits

    cfg = load_yaml("intel.yaml")
    scfg = dict(cfg["selection"])
    df, spec = load_frame(_features_dir(settings), cfg["features"]["use_topics"])
    drop = cfg["features"].get("drop") or []
    out = _models_dir(settings) / "selection"
    out.mkdir(parents=True, exist_ok=True)
    qs = sorted(cfg["quantiles"])
    res = {}
    if args.target in ("creator", "both"):
        w, train, es, cal, _, _ = creator_splits(df, spec, cfg)
        s = scfg | {"trials": args.trials if args.trials is not None else scfg["trials"]}
        sel = select_model(train, es, cal, "c_lift", creator_feature_sets(w, spec, drop), qs,
                           cfg["lgbm"], s, group_fn=niche_week_groups)
        (out / "creator.json").write_text(json.dumps(sel, indent=2, default=str))
        res["creator"] = sel
    if args.target in ("post", "both"):
        train, es, cal, _, _ = post_splits(df, cfg)
        s = scfg | {"trials": args.trials if args.trials is not None else scfg["trials_post"]}
        sel = select_model(train, es, cal, TARGET, {"post features": feature_set(df, spec, drop)},
                           qs, cfg["lgbm"], s, weight_col="label_weight",
                           group_fn=lambda p: gbm.rank_groups(p, "niche_week").to_numpy())
        (out / "post.json").write_text(json.dumps(sel, indent=2, default=str))
        res["post"] = sel
    return {t: {"chosen": r["chosen"], "tuning": r["tuning"],
                "variants": [(v["name"], v["calibration_half"]) for v in r["variants"]]}
            for t, r in res.items()}


def cmd_train(args, settings, con) -> dict:
    from sir.intel.data import load_frame
    from sir.intel.train import MODEL_VERSION, run_training

    cfg = load_yaml("intel.yaml")
    if args.drop:
        cfg["features"]["drop"] = args.drop
    df, spec = load_frame(_features_dir(settings), cfg["features"]["use_topics"])
    report = run_training(df, spec, cfg, _models_dir(settings) / MODEL_VERSION,
                          _fingerprint(settings), _selection(settings, "post", args))
    keep = ("rows", "trees", "ensemble", "warnings", "within_group_spearman",
            "calibration_coverage_raw")
    short = {m: {k: round(v, 4) for k, v in s.items()
                 if k in ("mae", "spearman", "top10_precision", "coverage", "width")}
             for m, s in report["overall"].items()}
    return {"dropped": cfg["features"].get("drop") or [], "overall": short,
            **{k: report[k] for k in keep}}


def cmd_train_creator(args, settings, con) -> dict:
    from sir.intel.creator import CREATOR_VERSION, run_creator_training
    from sir.intel.data import load_frame

    cfg = load_yaml("intel.yaml")
    df, spec = load_frame(_features_dir(settings), cfg["features"]["use_topics"])
    r = run_creator_training(df, spec, cfg, _models_dir(settings) / CREATOR_VERSION,
                             _selection(settings, "creator", args))
    short = {m: {k: round(v, 4) for k, v in s.items()
                 if k in ("mae", "spearman", "top10_precision", "coverage", "width")}
             for m, s in r["overall"].items()}
    return {"windows": r["windows"], "trees": r["trees"], "ensemble": r["ensemble"],
            "overall": short,
            "within_niche_week_spearman": r["within_niche_week_spearman"],
            "by_size": r["by_size"]}


def cmd_trend(args, settings, con) -> dict:
    from sir.features.io import load_tables
    from sir.trend.scout import TREND_VERSION, run_trend_scout

    cfg = load_yaml("scout.yaml")["trend"]
    lcfg = load_yaml("intel.yaml")["lgbm"]
    tables = load_tables(con)
    path = _features_dir(settings) / "dataset_v1.parquet"
    dataset = pd.read_parquet(path) if path.exists() else None
    r = run_trend_scout(tables.wiki, cfg, lcfg, _models_dir(settings) / TREND_VERSION, dataset)
    short = {h: {"lgbm_mae": round(m["T1_lgbm_cqr"]["mae"], 4),
                 "random_walk_mae": round(m["T0_random_walk"]["mae"], 4),
                 "seasonal_naive_mae": round(m["T0b_seasonal_naive"]["mae"], 4),
                 "coverage": round(m["T1_lgbm_cqr"]["coverage"], 4),
                 "direction_accuracy": round(m["direction_accuracy"], 4)}
             for h, m in r["by_horizon"].items()}
    return {"weeks": r["weeks"], "niches": r["niches"], "rows": r["rows"],
            "by_horizon": short, "creator_lift_check": r["creator_lift_check"],
            "outlook_4w": r["outlook_4w"]}


def cmd_audit(args, settings, con) -> dict:
    import pandas as pd

    from sir.audit.auditor import AUDIT_VERSION, load_audit_tables, run_audit
    from sir.audit.content import CONTENT_VERSION

    cfg = load_yaml("scout.yaml")["audit"]
    cp = _models_dir(settings) / CONTENT_VERSION / "video_content.parquet"
    content = pd.read_parquet(cp) if cp.exists() else None
    r = run_audit(load_audit_tables(con), cfg, _models_dir(settings) / AUDIT_VERSION, content)
    return {k: r[k] for k in ("creators", "review", "content_source", "main_content_types",
                              "signal_counts", "signal_coverage", "wording")}


def _content_inputs(settings, con):
    from sir.audit.auditor import load_audit_tables
    from sir.features.embed import load_embeddings

    t = load_audit_tables(con)
    v = t["videos"].merge(t["channels"][["channel_id", "niche"]], on="channel_id", how="left")
    ep = _features_dir(settings) / "embeddings_v1.parquet"
    if not ep.exists():
        raise ValueError(f"{ep} not found: run `make embed` first (GPU)")
    return v, load_embeddings(ep, v["video_id"])


def cmd_content_gold(args, settings, con) -> dict:
    import numpy as np

    from sir.audit.content import CONTENT_VERSION, run_gold

    v, emb = _content_inputs(settings, con)
    v = v[np.isfinite(emb).all(axis=1)]   # only videos the classifier can read
    return run_gold(v, load_yaml("scout.yaml")["content"],
                    _models_dir(settings) / CONTENT_VERSION / "gold_llm.parquet",
                    n=args.n, max_usd=args.max_usd, dry_run=args.dry_run)


def cmd_content(args, settings, con) -> dict:
    import pandas as pd

    from sir.audit.content import CONTENT_VERSION, run_content

    v, emb = _content_inputs(settings, con)
    out = _models_dir(settings) / CONTENT_VERSION
    gp = out / "gold_llm.parquet"
    gold = pd.read_parquet(gp) if gp.exists() else None
    m = run_content(v, emb, load_yaml("scout.yaml")["content"], out, gold)
    return {k: m[k] for k in ("threshold", "creators", "test_weak_labels", "test_gold",
                              "test_coverage", "source_mix", "label_mix") if k in m}


def cmd_realloc_backtest(args, settings, con) -> dict:
    from sir.features.growth import GrowthCurve
    from sir.plan.realloc import backtest, calibrate_sigma

    cfg = load_yaml("scout.yaml")["realloc"]
    fdir = _features_dir(settings)
    df = pd.read_parquet(fdir / "dataset_v1.parquet")
    spec = json.loads((fdir / "spec_v1.json").read_text())
    gc = spec.get("growth_curve")
    curve = GrowthCurve.from_json(gc) if gc else None
    cal = calibrate_sigma(df, curve)
    cfg["sigma"] = cal["sigma"]
    r = backtest(df, cfg, curve, n_campaigns=cfg["backtest_campaigns"])
    r["sigma_measured"] = cal["measured"]
    out = _models_dir(settings) / "realloc_v1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "backtest.json").write_text(json.dumps(r, indent=2))
    return r


def _subscribers(con) -> pd.DataFrame:
    return pd.read_sql_query("SELECT channel_id, subscriber_count FROM channels "
                             "WHERE selected = 1 AND COALESCE(hidden_subscriber_count, 0) = 0",
                             con)


def cmd_plan(args, settings, con) -> dict:
    from sir.plan.service import Planner

    cfg = load_yaml("plan.yaml")
    quotes = pd.read_csv(args.quotes) if args.quotes else None
    pl = Planner(settings.data_dir, cfg, _subscribers(con), quotes)
    brief = {"niches": args.niches.split(",") if args.niches else None, "format": args.format,
             "allow_flagged": args.allow_flagged}
    out = {"plan": pl.plan(args.budget, brief, args.risk)}
    if args.why_not:
        out["why_not"] = [pl.why_not(c) for c in args.why_not.split(",")]
    if args.budget_to:
        out["budget_change"] = pl.change_budget(args.budget_to)
        out["budget_change"].pop("plan")
    if args.curve:
        out["budget_curve"] = pl.budget_curve(
            [round(args.budget * f, -3) for f in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)])
    if args.sensitivity:
        out["price_sensitivity"] = pl.price_sensitivity()
    path = _models_dir(settings) / "plans"
    path.mkdir(parents=True, exist_ok=True)
    (path / "last_plan.json").write_text(json.dumps(out, indent=2, default=str))
    if not args.full:
        out["plan"]["allocation"] = out["plan"]["allocation"][:10]
    return out


def cmd_plan_backtest(args, settings, con) -> dict:
    from sir.intel.creator import CREATOR_VERSION
    from sir.plan.backtest import run_plan_backtest

    cfg = load_yaml("plan.yaml")
    mdir = _models_dir(settings) / CREATOR_VERSION
    pred = pd.read_parquet(mdir / "test_predictions.parquet")
    meta = json.loads((mdir / "conformal.json").read_text())
    if meta.get("residual_icc"):
        cfg["optimizer"]["rho"] = max(meta["residual_icc"], 0.05)
    cal_p = _models_dir(settings) / "plans" / "calibration.json"
    cal = json.loads(cal_p.read_text()) if cal_p.exists() else {}
    if cal.get("recommended_post_noise_quantiles"):   # same noise as the live planner
        cfg["optimizer"]["post_noise_quantiles"] = cal["recommended_post_noise_quantiles"]
    if cal.get("recommended_s_post") is not None:
        cfg["optimizer"]["s_post"] = cal["recommended_s_post"]
    b = cfg["backtest"]
    r = run_plan_backtest(pred, _subscribers(con), cfg, tuple(b["budget_fractions"]),
                          b["min_candidates"], window_days=b.get("window_days", 14))
    out = _models_dir(settings) / "plans"
    out.mkdir(parents=True, exist_ok=True)
    (out / "backtest.json").write_text(json.dumps(r, indent=2))
    return r


def cmd_plan_calibrate(args, settings, con) -> dict:
    from sir.intel.creator import CREATOR_VERSION
    from sir.intel.data import load_frame
    from sir.plan.calibrate import run_plan_calibration

    cfg = load_yaml("plan.yaml")
    mdir = _models_dir(settings) / CREATOR_VERSION
    pred = pd.read_parquet(mdir / "test_predictions.parquet")
    meta = json.loads((mdir / "conformal.json").read_text())
    rho = max(meta.get("residual_icc") or cfg["optimizer"]["rho"], 0.05)
    df, _ = load_frame(_features_dir(settings), use_topics=False)
    vp = mdir / "val_predictions.parquet"
    r = run_plan_calibration(df, pred, rho, cfg["optimizer"]["s_post"],
                             meta.get("horizon_days", 30),
                             val_pred=pd.read_parquet(vp) if vp.exists() else None)
    out = _models_dir(settings) / "plans"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(r, indent=2))
    return r


def cmd_export_demo(args, settings, con) -> dict:
    from pathlib import Path

    from sir.plan.service import Planner

    pl = Planner(settings.data_dir, load_yaml("plan.yaml"))   # no subscriber counts
    return pl.save_bundle(Path(args.out))


def cmd_report(args, settings, con) -> dict:
    from sir.report import write_report

    # reports/ sits next to data/ (the repo root in normal use)
    return write_report(_models_dir(settings), _features_dir(settings),
                        _models_dir(settings).parent.parent / "reports")


def cmd_paper(args, settings, con) -> dict:
    from sir.paper import write_paper

    reports = _models_dir(settings).parent.parent / "reports"
    if not (reports / "eval_report.json").exists():
        raise SystemExit("run `make report` first")
    return write_paper(reports / "eval_report.json", reports)


def cmd_chat(args, settings, con) -> dict:
    import anthropic

    from sir.copilot.agent import Copilot
    from sir.copilot.tools import Toolbox
    from sir.plan.service import Planner

    cfg = load_yaml("plan.yaml")
    pl = Planner(settings.data_dir, cfg, _subscribers(con))
    bot = Copilot(Toolbox(pl), anthropic.Anthropic(), cfg["copilot"])
    out = []
    for q in args.question:
        t = bot.ask(q)
        out.append({"question": q, "answer": t.answer,
                    "tools": [f"{c['tool']}({json.dumps(c['input'])})" for c in t.tool_calls],
                    "unsupported_numbers": t.unsupported_numbers, "usd": round(t.usd, 4)})
    return {"turns": out, "usd_total": round(bot.cost.spent, 4)}


def cmd_text_model(args, settings, con) -> dict:
    from sir.intel.data import load_frame
    from sir.intel.text_model import run_text_model

    cfg = load_yaml("intel.yaml")["text_model"]
    for key in ("learner", "folds", "epochs", "batch_size"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.fp32:
        cfg["precision"] = "fp32"
    df, _ = load_frame(_features_dir(settings), use_topics=False)
    df = df.drop(columns=["text_pred"], errors="ignore")
    return run_text_model(df, cfg, _models_dir(settings) / "text_v1",
                          max_train_rows=args.max_train_rows)


def _test_rows(settings):
    from sir.intel.data import load_frame, model_rows

    df, _ = load_frame(_features_dir(settings), use_topics=False)
    return model_rows(df, "test")


def cmd_llm_baseline(args, settings, con) -> dict:
    from sir.intel.llm_baseline import run_llm_baseline

    cfg = load_yaml("intel.yaml")["llm_baseline"]
    if args.no_titles:
        cfg["include_titles"] = False
    out = _models_dir(settings) / "llm_baseline_v1.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    return run_llm_baseline(_test_rows(settings), cfg, out, n_posts=args.n,
                            max_usd=args.max_usd, dry_run=args.dry_run)


def cmd_evaluate(args, settings, con) -> dict:
    import pandas as pd

    from sir.intel.evaluate import evaluate_frame, markdown_table, paired_mae_diff
    from sir.intel.llm_baseline import as_lift
    from sir.intel.train import MODEL_VERSION

    mdir = _models_dir(settings) / MODEL_VERSION
    pred_path = mdir / "test_predictions.parquet"
    if not pred_path.exists():
        raise ValueError(f"{pred_path} not found: run `sir train` first")
    pred = pd.read_parquet(pred_path)
    report = {"all_test": evaluate_frame(pred)}
    llm_path = _models_dir(settings) / "llm_baseline_v1.parquet"
    if llm_path.exists():
        # every model scored on the same posts the LLM answered: a fair comparison
        sub = as_lift(pd.read_parquet(llm_path), pred)
        report["llm_subset"] = evaluate_frame(sub)
        report["llm_subset"]["paired"] = [
            paired_mae_diff(sub, "M2_lgbm_cqr", o) for o in ("B2_llm", "B1_recent_median")
            if f"{o}_p50" in sub and "M2_lgbm_cqr_p50" in sub]
    md = ["## All test posts", markdown_table(report["all_test"])]
    if "llm_subset" in report:
        md += ["", f"## Posts the LLM answered (n={report['llm_subset']['n_test']})",
               markdown_table(report["llm_subset"])]
    (mdir / "evaluation.json").write_text(json.dumps(report, indent=2, default=str))
    (mdir / "evaluation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return {"written": [str(mdir / "evaluation.json"), str(mdir / "evaluation.md")]}


def cmd_data_check(args, settings, con) -> dict:
    """Is every model built on the data that is in the database now?"""
    from datetime import UTC, datetime

    import pandas as pd

    q = lambda sql: con.execute(sql).fetchone()[0]
    out: dict = {"database": {
        "channels_selected": q("SELECT COUNT(*) FROM channels WHERE selected = 1"),
        "channels_ingested": q("SELECT COUNT(*) FROM ingest_state WHERE status = 'done'"),
        "videos_of_selected": q("SELECT COUNT(*) FROM videos v JOIN channels c "
                                "ON c.channel_id = v.channel_id WHERE c.selected = 1"),
        "channels_with_videos": q("SELECT COUNT(DISTINCT v.channel_id) FROM videos v JOIN "
                                  "channels c ON c.channel_id = v.channel_id "
                                  "WHERE c.selected = 1"),
        "ingest_status": {r[0]: r[1] for r in con.execute(
            "SELECT COALESCE(s.status, 'not started'), COUNT(*) FROM channels c LEFT JOIN "
            "ingest_state s ON s.channel_id = c.channel_id WHERE c.selected = 1 "
            "GROUP BY 1")},
        "last_ingest": q("SELECT MAX(updated_at) FROM ingest_state")}}
    fdir, mdir = _features_dir(settings), _models_dir(settings)

    def built(p):
        return (datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat(timespec="minutes")
                if p.exists() else None)

    ds = fdir / "dataset_v1.parquet"
    if ds.exists():
        d = pd.read_parquet(ds, columns=["video_id", "channel_id", "baseline"])
        out["dataset"] = {"built": built(ds), "videos": len(d),
                          "channels": int(d["channel_id"].nunique()),
                          "channels_with_baseline": int(d.loc[d["baseline"].notna(),
                                                              "channel_id"].nunique())}
    ep = fdir / "embeddings_v1.parquet"
    if ep.exists():
        e = pd.read_parquet(ep, columns=["video_id"])
        out["embeddings"] = {"built": built(ep), "videos": len(e)}
    for name in ("intel_v1/metrics.json", "creator_v1/metrics.json", "audit_v1/metrics.json",
                 "content_v1/metrics.json", "plans/backtest.json"):
        out.setdefault("models_built", {})[name.split("/")[0]] = built(mdir / name)
    gp = mdir / "content_v1" / "gold_llm.parquet"
    if gp.exists() and ep.exists():
        g = pd.read_parquet(gp)
        out["gold_labels"] = {"rows": len(g),
                              "with_embedding": int(g["video_id"].isin(e["video_id"]).sum())}
    db_ch = out["database"]["channels_with_videos"]
    ds_ch = out.get("dataset", {}).get("channels", 0)
    left = out["database"]["channels_selected"] - out["database"]["channels_ingested"]
    out["verdict"] = (("models are behind the database: rebuild (make rebuild)"
                       if ds_ch < 0.9 * db_ch else "models use every channel in the database")
                      + (f"; {left} selected channels are not fully ingested yet "
                         "(keep running make ingest, then make rebuild)" if left > 0 else ""))
    return out


def cmd_status(args, settings, con) -> dict:
    q = lambda sql: con.execute(sql).fetchone()[0]
    quota = QuotaTracker(con, settings.daily_quota, settings.quota_reserve)
    by_niche = {
        r["niche"]: {"selected": r["n"], "ingested": r["done"]}
        for r in con.execute(
            "SELECT c.niche, COUNT(*) n, SUM(CASE WHEN s.status='done' THEN 1 ELSE 0 END) done "
            "FROM channels c LEFT JOIN ingest_state s ON s.channel_id = c.channel_id "
            "WHERE c.selected = 1 GROUP BY c.niche ORDER BY c.niche"
        )
    }
    return {
        "quota_used_today": quota.used(),
        "quota_limit": settings.daily_quota,
        "search_calls": q("SELECT COUNT(*) FROM search_log"),
        "candidate_channels": q("SELECT COUNT(DISTINCT channel_id) FROM channel_candidates"),
        "channels_fetched": q("SELECT COUNT(*) FROM channels"),
        "channels_selected": q("SELECT COUNT(*) FROM channels WHERE selected = 1"),
        "channels_ingested": q("SELECT COUNT(*) FROM ingest_state WHERE status = 'done'"),
        "channels_failed": q("SELECT COUNT(*) FROM ingest_state WHERE status IN ('failed','error')"),
        "videos": q("SELECT COUNT(*) FROM videos"),
        "video_snapshots": q("SELECT COUNT(*) FROM video_snapshots"),
        "snapshot_runs": q("SELECT COUNT(DISTINCT captured_at) FROM video_snapshots"),
        "channel_snapshot_days": q("SELECT COUNT(DISTINCT captured_date) FROM channel_snapshots"),
        "wiki_articles": q("SELECT COUNT(DISTINCT article) FROM wiki_pageviews"),
        "by_niche": by_niche,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sir", description="Spend It Right data pipeline")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create the warehouse and anonymisation salt")

    d = sub.add_parser("discover", help="search niche queries for active creators (100 units/call)")
    d.add_argument("--max-calls", type=int, default=80)
    d.add_argument("--pages", type=int, default=None, help="pages per query (default: config)")

    sub.add_parser("select", help="fetch candidate channel details and pick a balanced set")

    i = sub.add_parser("ingest", help="fetch recent videos of selected channels (resumable)")
    i.add_argument("--max-videos", type=int, default=250)
    i.add_argument("--limit", type=int, default=None, help="max channels this run")

    s = sub.add_parser("snapshot", help="RSS new uploads + stats snapshot of recent videos")
    s.add_argument("--window-days", type=int, default=21)
    s.add_argument("--max-videos", type=int, default=6000)
    s.add_argument("--no-feeds", action="store_true")

    w = sub.add_parser("wiki", help="Wikipedia daily pageviews for trend topics")
    w.add_argument("--start", default="2022-01-01")

    sub.add_parser("status", help="show collection progress and today's quota")

    sub.add_parser("features", help="build the point-in-time modelling dataset (v1)")
    e = sub.add_parser("embed", help="multilingual title embeddings on the GPU (incremental)")
    e.add_argument("--model", default=None)
    e.add_argument("--batch-size", type=int, default=None)
    t = sub.add_parser("topics", help="topic clusters fitted on the training split")
    t.add_argument("--k", type=int, default=None)

    tr = sub.add_parser("train", help="train Influencer Intel (quantile LightGBM + ranker + CQR)")
    tr.add_argument("--drop", nargs="+", default=None, metavar="FEATURE",
                    help="leave these features out (ablation), e.g. --drop topic")
    tr.add_argument("--no-selection", action="store_true",
                    help="ignore models/selection/post.json and train the plain config")
    sm = sub.add_parser("select-model",
                        help="tune + compare model variants on validation only (make tune)")
    sm.add_argument("--target", choices=["creator", "post", "both"], default="both")
    sm.add_argument("--trials", type=int, default=None, help="Optuna trials (config default)")
    tm = sub.add_parser("text-model", help="out-of-fold text model (mDeBERTa on GPU, or tfidf)")
    tm.add_argument("--learner", choices=["mdeberta", "tfidf"], default=None)
    tm.add_argument("--folds", type=int, default=None)
    tm.add_argument("--epochs", type=int, default=None)
    tm.add_argument("--batch-size", type=int, default=None)
    tm.add_argument("--max-train-rows", type=int, default=None)
    tm.add_argument("--fp32", action="store_true", help="full precision (slower, safest)")
    tc = sub.add_parser("train-creator", help="creator-level 30-day forecast (what a brand buys)")
    tc.add_argument("--no-selection", action="store_true",
                    help="ignore models/selection/creator.json and train the plain config")
    lb = sub.add_parser("llm-baseline",
                        help="baseline B2: Claude guesses test-post views (paid API, capped)")
    lb.add_argument("--n", type=int, default=None, help="test posts to ask about")
    lb.add_argument("--max-usd", type=float, default=None, help="hard cost cap for this run")
    lb.add_argument("--dry-run", action="store_true", help="only print the cost estimate")
    lb.add_argument("--no-titles", action="store_true")
    sub.add_parser("evaluate", help="compare the model with all baselines on the test split")
    sub.add_parser("trend", help="Trend Scout: 1-4 week niche interest forecasts with ranges")
    sub.add_parser("audit", help="Campaign Auditor: review notes and content profile per creator")
    sub.add_parser("realloc-backtest", help="replay mid-campaign reallocation on test posts")
    pp = sub.add_parser("plan", help="budget plan with arbitration, ranges and counterfactuals")
    pp.add_argument("--budget", type=float, default=1_000_000)
    pp.add_argument("--niches", default=None, help="comma-separated niche keys")
    pp.add_argument("--format", default="any", choices=["any", "long", "short"])
    pp.add_argument("--risk", type=float, default=None, help="0 expected views .. 1 bad case")
    pp.add_argument("--allow-flagged", action="store_true")
    pp.add_argument("--quotes", default=None, help="CSV with creator,cost (real prices)")
    pp.add_argument("--why-not", default=None, help="comma-separated cr_ ids")
    pp.add_argument("--budget-to", type=float, default=None, help="re-plan at this budget")
    pp.add_argument("--curve", action="store_true", help="views at 0.25x..2x the budget")
    pp.add_argument("--sensitivity", action="store_true", help="prices +-20%%")
    pp.add_argument("--full", action="store_true", help="print the whole allocation")
    sub.add_parser("plan-backtest", help="planner vs most-followed / most-viewed / random")
    sub.add_parser("report", help="reports/eval_report.md from every saved result")
    sub.add_parser("paper", help="the 5-page PDF report from reports/eval_report.json")
    sub.add_parser("data-check", help="are the models built on the data in the database now?")
    cg = sub.add_parser("content-gold", help="LLM labels a fixed sample (paid, capped)")
    cg.add_argument("--n", type=int, default=None)
    cg.add_argument("--max-usd", type=float, default=None)
    cg.add_argument("--dry-run", action="store_true")
    sub.add_parser("content", help="train the content classifier and label every video")
    ex = sub.add_parser("export-demo", help="pseudonymised planner bundle for the live demo")
    ex.add_argument("--out", default="deploy/bundle")
    sub.add_parser("plan-calibrate", help="s_post from training posts; plan-range coverage")
    ch = sub.add_parser("chat", help="ask the co-pilot (Claude API, paid, capped per run)")
    ch.add_argument("question", nargs="+", help="one or more questions, asked in order")
    return p


COMMANDS = {
    "init": cmd_init, "discover": cmd_discover, "select": cmd_select, "ingest": cmd_ingest,
    "snapshot": cmd_snapshot, "wiki": cmd_wiki, "status": cmd_status,
    "features": cmd_features, "embed": cmd_embed, "topics": cmd_topics,
    "train": cmd_train, "train-creator": cmd_train_creator, "select-model": cmd_select_model, "text-model": cmd_text_model, "llm-baseline": cmd_llm_baseline, "evaluate": cmd_evaluate,
    "trend": cmd_trend, "audit": cmd_audit, "realloc-backtest": cmd_realloc_backtest,
    "plan": cmd_plan, "plan-backtest": cmd_plan_backtest,
    "plan-calibrate": cmd_plan_calibrate, "report": cmd_report, "paper": cmd_paper,
    "export-demo": cmd_export_demo,
    "data-check": cmd_data_check, "content-gold": cmd_content_gold, "content": cmd_content, "chat": cmd_chat,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    settings = get_settings()
    con = db.connect(settings.db_path)
    try:
        result = COMMANDS[args.command](args, settings, con)
    except ValueError as exc:
        logging.getLogger("sir").error("%s", exc)
        return 2
    finally:
        con.close()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
