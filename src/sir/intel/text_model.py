"""Text model: lift from what the post is about, as an out-of-fold feature.

Input text: niche | format | content type | title | first tags (never the
channel name). Learners: fine-tuned mDeBERTa-v3 (multilingual: English,
Hinglish, Hindi and other Indian languages; laptop GPU) or a TF-IDF ridge
(CPU, seconds; a quick check and a fallback).

Leakage rule: folds are grouped by creator. A training post's `text_pred`
comes from fold models that never saw any post of that creator, so the
downstream LightGBM cannot learn to trust a memorised value. Every other row
(val, test, unlabelled) gets the average of the fold models, all trained on
training posts only.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

log = logging.getLogger(__name__)


def post_text(df: pd.DataFrame) -> pd.Series:
    def tags(js):
        try:
            return ", ".join(json.loads(js)[:10]) if isinstance(js, str) else ""
        except (ValueError, TypeError):
            return ""

    fmt = np.where(df["is_short"].astype(bool), "Short", "long video")
    return (df["niche"].astype(str) + " | " + fmt + " | " + df["content_type"].astype(str)
            + " | " + df["title"].fillna("").astype(str) + " | "
            + df["tags_json"].map(tags))


class TfidfRidge:
    """Character n-gram TF-IDF + ridge: language-agnostic, fast."""

    name = "tfidf"

    def __init__(self, alpha: float = 3.0):
        self.alpha = alpha

    def fit(self, texts, y, sample_weight=None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import Ridge

        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                                   max_features=200_000, sublinear_tf=True)
        X = self.vec.fit_transform(list(texts))
        self.reg = Ridge(alpha=self.alpha).fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, texts) -> np.ndarray:
        return self.reg.predict(self.vec.transform(list(texts)))

    def save(self, path: Path) -> None:
        import joblib

        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vec": self.vec, "reg": self.reg}, path / "tfidf.joblib")


class HFRegressor:
    """Fine-tune a transformer encoder for regression (standardised target, Huber loss)."""

    name = "mdeberta"

    def __init__(self, model_name: str, max_len: int = 64, batch_size: int = 32,
                 epochs: int = 2, lr: float = 2e-5, seed: int = 42, precision: str = "bf16"):
        self.model_name, self.max_len, self.batch_size = model_name, max_len, batch_size
        self.epochs, self.lr, self.seed, self.precision = epochs, lr, seed, precision

    def _encode(self, texts):
        enc = self.tok(list(texts), truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    def fit(self, texts, y, sample_weight=None):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )

        torch.manual_seed(self.seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            log.warning("no GPU found: fine-tuning on CPU will be very slow")
        self.bf16 = (self.precision == "bf16" and self.device == "cuda"
                     and torch.cuda.is_bf16_supported())
        log.info("text model precision: %s", "bf16" if self.bf16 else "fp32")
        try:
            self.tok = AutoTokenizer.from_pretrained(self.model_name)
        except Exception as e:
            raise ValueError(
                f"could not load the {self.model_name} tokenizer ({str(e).splitlines()[0][:120]}). "
                "If the log mentions 'incompatible Protobuf Gencode/Runtime versions', run: "
                'uv pip install -U "protobuf>=7.36"') from e
        try:  # plain PyTorch layers: downloaded hub kernels are not needed and may not
            # support every GPU generation
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, num_labels=1, use_kernels=False)
        except TypeError:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, num_labels=1)
        self.model = self.model.float().to(self.device)
        y = np.asarray(y, dtype=np.float32)
        self.mu, self.sd = float(y.mean()), float(y.std() or 1.0)
        w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, np.float32)
        ids, mask = self._encode(texts)
        ds = TensorDataset(ids, mask, torch.tensor((y - self.mu) / self.sd), torch.tensor(w))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        steps = self.epochs * len(loader)
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
        self.model.train()
        t0, step = time.time(), 0
        for epoch in range(self.epochs):
            for b_ids, b_mask, b_y, b_w in loader:
                b_ids, b_mask = b_ids.to(self.device), b_mask.to(self.device)
                b_y, b_w = b_y.to(self.device), b_w.to(self.device)
                with torch.autocast(device_type=self.device, dtype=torch.bfloat16,
                                    enabled=self.bf16):
                    out = self.model(input_ids=b_ids, attention_mask=b_mask).logits.squeeze(-1)
                loss = (torch.nn.functional.huber_loss(out.float(), b_y, reduction="none")
                        * b_w).sum() / b_w.sum()
                if not torch.isfinite(loss):
                    raise ValueError(
                        f"text model loss became {loss.item()} at step {step + 1}/{steps} "
                        f"(precision {'bf16' if self.bf16 else 'fp32'}); retry with --fp32")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % max(1, min(200, steps // 10)) == 0:
                    rate = step / (time.time() - t0)
                    log.info("epoch %d step %d/%d loss %.4f (%.1f steps/s, ~%.0f min left)",
                             epoch + 1, step, steps, loss.item(), rate,
                             (steps - step) / rate / 60)
        self.model.eval()
        return self

    def predict(self, texts) -> np.ndarray:
        import torch

        ids, mask = self._encode(texts)
        out = []
        with torch.no_grad():
            for i in range(0, len(ids), self.batch_size * 4):
                b_ids = ids[i:i + self.batch_size * 4].to(self.device)
                b_mask = mask[i:i + self.batch_size * 4].to(self.device)
                with torch.autocast(device_type=self.device, dtype=torch.bfloat16,
                                    enabled=self.bf16):
                    logits = self.model(input_ids=b_ids, attention_mask=b_mask).logits
                out.append(logits.squeeze(-1).float().cpu().numpy())
        pred = np.concatenate(out) * self.sd + self.mu
        bad = ~np.isfinite(pred)
        if bad.any():
            raise ValueError(f"text model produced {int(bad.sum())} non-finite predictions "
                             f"of {len(pred)}; retry with --fp32")
        return pred

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.half().save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / "target_scale.json").write_text(json.dumps({"mu": self.mu, "sd": self.sd}))

    def release(self) -> None:
        import torch

        del self.model
        torch.cuda.empty_cache()


def make_learner(cfg: dict):
    if cfg["learner"] == "tfidf":
        return TfidfRidge()
    if cfg["learner"] == "mdeberta":
        return HFRegressor(cfg["model_name"], cfg["max_len"], cfg["batch_size"],
                           cfg["epochs"], cfg["lr"], precision=cfg.get("precision", "bf16"))
    raise ValueError(f"unknown text learner {cfg['learner']!r}")


def run_text_model(df: pd.DataFrame, cfg: dict, out_dir: Path, learner_factory=None,
                   max_train_rows: int | None = None) -> dict:
    factory = learner_factory or (lambda: make_learner(cfg))
    text = post_text(df)
    train = df[(df["split"] == "train") & df["y_lift"].notna()]
    if max_train_rows and len(train) > max_train_rows:
        train = train.sample(max_train_rows, random_state=0)
    others = df.index.difference(train.index)
    w = train["label_weight"].to_numpy() if "label_weight" in train else None
    folds = GroupKFold(n_splits=cfg["folds"])
    pred = pd.Series(np.nan, index=df.index)
    other_sum = np.zeros(len(others))
    log.info("text model (%s): %d training posts, %d other rows, %d folds",
             cfg["learner"], len(train), len(others), cfg["folds"])
    for k, (fit_idx, hold_idx) in enumerate(folds.split(train, groups=train["channel_id"])):
        t0 = time.time()
        part = train.iloc[fit_idx]
        model = factory().fit(text[part.index], part["y_lift"].to_numpy(),
                              None if w is None else w[fit_idx])
        hold = train.index[hold_idx]
        pred[hold] = model.predict(text[hold])
        other_sum += model.predict(text[others])
        if cfg.get("save_models", False) and hasattr(model, "save"):
            model.save(out_dir / f"fold_{k}")
        if hasattr(model, "release"):
            model.release()
        log.info("fold %d done in %.1f min", k + 1, (time.time() - t0) / 60)
    pred[others] = other_sum / cfg["folds"]

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"video_id": df["video_id"].to_numpy(), "text_pred": pred.to_numpy()}
                 ).to_parquet(out_dir / "text_pred.parquet", index=False)
    oof = train["y_lift"].to_numpy(), pred[train.index].to_numpy()
    if not np.isfinite(oof[1]).all():
        raise ValueError("text model left non-finite out-of-fold predictions")
    from scipy.stats import spearmanr

    summary = {"learner": cfg["learner"], "train_posts": len(train), "folds": cfg["folds"],
               "oof_spearman": round(float(spearmanr(*oof).statistic), 4),
               "oof_mae": round(float(np.mean(np.abs(oof[0] - oof[1]))), 4),
               "oof_mae_if_zero": round(float(np.mean(np.abs(oof[0]))), 4)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
