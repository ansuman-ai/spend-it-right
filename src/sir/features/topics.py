"""Topic clusters over title embeddings.

KMeans is fitted on training-split videos only and then assigns every video,
so test-period text never shapes the topics. Each topic gets keywords by
class-based TF-IDF over its titles. Topics give Trend Scout its unit of
analysis (topic volume over time) and the models a content feature.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def fit_topics(emb: np.ndarray, train_mask: np.ndarray, n_clusters: int, seed: int = 42):
    from sklearn.cluster import MiniBatchKMeans

    ok = ~np.isnan(emb).any(axis=1)
    fit_rows = ok & train_mask
    k = min(n_clusters, int(fit_rows.sum()))
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3)
    km.fit(emb[fit_rows])
    labels = np.full(len(emb), -1)
    labels[ok] = km.predict(emb[ok])
    return km, labels


def topic_keywords(titles: pd.Series, labels: np.ndarray, top_n: int) -> dict[int, list[str]]:
    from sklearn.feature_extraction.text import CountVectorizer

    docs = pd.Series(titles.fillna("").to_numpy()).groupby(labels).apply(" ".join)
    docs = docs[docs.index >= 0]
    vec = CountVectorizer(token_pattern=r"(?u)\b\w\w+\b", stop_words="english",
                          max_features=50000, min_df=2 if len(docs) >= 10 else 1)
    counts = vec.fit_transform(docs.to_list()).astype(float)
    tf = counts.multiply(1 / np.maximum(counts.sum(axis=1), 1))
    df = np.asarray((counts > 0).sum(axis=0)).ravel()
    idf = np.log(1 + len(docs) / np.maximum(df, 1))
    scores = tf.multiply(idf).tocsr()
    terms = np.array(vec.get_feature_names_out())
    out = {}
    for row, topic in enumerate(docs.index):
        r = scores.getrow(row).toarray().ravel()
        out[int(topic)] = terms[np.argsort(-r)[:top_n]].tolist()
    return out


def run_topics(dataset: pd.DataFrame, emb: np.ndarray, out_dir: Path, n_clusters: int,
               top_n: int) -> dict:
    train_mask = (dataset["split"] == "train").to_numpy()
    _, labels = fit_topics(emb, train_mask, n_clusters)
    kw = topic_keywords(dataset["title"], labels, top_n)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"video_id": dataset["video_id"].to_numpy(), "topic_id": labels}).to_parquet(
        out_dir / "topics_v1.parquet", index=False)
    sizes = pd.Series(labels).value_counts().to_dict()
    meta = {int(t): {"size": int(sizes.get(t, 0)), "keywords": words} for t, words in kw.items()}
    (out_dir / "topic_keywords_v1.json").write_text(json.dumps(meta, indent=2,
                                                               ensure_ascii=False))
    return {"topics": len(meta), "assigned": int((labels >= 0).sum())}
