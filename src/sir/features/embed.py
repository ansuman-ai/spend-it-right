"""Multilingual text embeddings of titles + tags (GPU), cached in Parquet.

Model: intfloat/multilingual-e5-base (768-d; Hindi, Tamil, Telugu, Bengali,
Marathi, English). Stored as float16. Only videos not yet embedded are
encoded, so the job can be re-run as ingestion adds data. These embeddings
feed topic clustering now and the content models later.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def video_text(title: pd.Series, tags_json: pd.Series, max_tags: int = 10) -> pd.Series:
    tags = tags_json.fillna("[]").map(lambda s: json.loads(s)[:max_tags] if s else [])
    return "passage: " + title.fillna("").astype(str) + " | " + tags.map(", ".join)


def encode(texts: list[str], model_name: str, batch_size: int) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("encoding %d texts with %s on %s", len(texts), model_name, device)
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model = model.half()
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True)
    return emb.astype(np.float16)


def run_embed(dataset: pd.DataFrame, out_path: Path, model_name: str, batch_size: int,
              encoder=encode) -> dict[str, int]:
    existing = pd.read_parquet(out_path) if out_path.exists() else None
    done = set(existing["video_id"]) if existing is not None else set()
    todo = dataset[~dataset["video_id"].isin(done)]
    if todo.empty:
        return {"embedded": 0, "total": len(done)}
    emb = encoder(video_text(todo["title"], todo["tags_json"]).tolist(), model_name, batch_size)
    new = pd.DataFrame({"video_id": todo["video_id"].to_numpy(), "embedding": list(emb)})
    out = pd.concat([existing, new], ignore_index=True) if existing is not None else new
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    return {"embedded": len(new), "total": len(out)}


def load_embeddings(path: Path, video_ids: pd.Series) -> np.ndarray:
    emb = pd.read_parquet(path).set_index("video_id")["embedding"]
    mat = np.stack(emb.reindex(video_ids).map(
        lambda e: e if isinstance(e, np.ndarray) else np.full(len(emb.iloc[0]), np.nan)
    ).to_list())
    return mat.astype(np.float32)
