"""Model matrices from the v1 dataset: fixed feature list, train-fitted categories."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "y_lift"


@dataclass
class FeatureSet:
    numeric: list[str]
    categorical: list[str]
    categories: dict[str, list] = field(default_factory=dict)

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]

    def to_json(self) -> dict:
        return {"numeric": self.numeric, "categorical": self.categorical,
                "categories": self.categories}

    @classmethod
    def from_json(cls, d: dict) -> FeatureSet:
        return cls(d["numeric"], d["categorical"], d.get("categories", {}))


def load_frame(features_dir: Path, use_topics: bool = True) -> tuple[pd.DataFrame, dict]:
    ds_path = features_dir / "dataset_v1.parquet"
    if not ds_path.exists():
        raise ValueError(f"{ds_path} not found: run `sir features` first")
    df = pd.read_parquet(ds_path)
    spec = json.loads((features_dir / "spec_v1.json").read_text())
    topics = features_dir / "topics_v1.parquet"
    if use_topics and topics.exists():
        t = pd.read_parquet(topics)
        col = "topic_id" if "topic_id" in t else "topic"
        t = t[["video_id", col]].rename(columns={col: "topic"})
        t["topic"] = t["topic"].where(t["topic"] >= 0)  # -1 = unassigned
        df = df.merge(t, on="video_id", how="left")
    text = features_dir.parent / "models" / "text_v1" / "text_pred.parquet"
    if text.exists():
        df = df.merge(pd.read_parquet(text), on="video_id", how="left")
    return df, spec


def feature_set(df: pd.DataFrame, spec: dict, drop=()) -> FeatureSet:
    drop = set(drop)
    unknown = drop - set(df.columns)
    if unknown:
        raise ValueError(f"cannot drop unknown features {sorted(unknown)}")
    extra = ["text_pred"] if "text_pred" in df else []
    numeric = [c for c in [*spec["numeric"], *spec["measurement"], *extra]
               if c in df and c not in drop]
    categorical = [c for c in spec["categorical"] if c in df and c not in drop]
    if "topic" in df and "topic" not in drop:
        categorical.append("topic")
    return FeatureSet(numeric, categorical)


def fit_categories(fs: FeatureSet, train: pd.DataFrame, min_count: int = 5) -> FeatureSet:
    """Category levels seen at least min_count times in train; the rest map to missing."""
    cats = {}
    for c in fs.categorical:
        vc = train[c].astype(str).value_counts()
        cats[c] = sorted(vc[vc >= min_count].index.tolist())
    return FeatureSet(fs.numeric, fs.categorical, cats)


def matrix(df: pd.DataFrame, fs: FeatureSet) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in fs.numeric:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in fs.categorical:
        X[c] = pd.Categorical(df[c].astype(str), categories=fs.categories.get(c, []))
    return X


def model_rows(df: pd.DataFrame, split: str) -> pd.DataFrame:
    return df[(df["split"] == split) & df[TARGET].notna()].sort_values("published_at")


def size_band(hist_median: pd.Series) -> pd.Series:
    """Creator size from their point-in-time typical views (log1p)."""
    bins = [-np.inf, np.log1p(10_000), np.log1p(100_000), np.inf]
    return pd.cut(hist_median, bins, labels=["<10k views", "10k-100k", ">100k"]).astype(str)
