"""Hybrid product search: BM25 (character n-grams for Chinese, words for English) + multilingual-e5 embeddings.

The same ``SearchIndex`` object is used by the evaluation and by the API, so what is measured is what is served.

Result-set rule (what decides a zero-result page):
* BM25 returns a product only if it matches at least ``MIN_SHOULD_MATCH`` of the query's tokens (Elasticsearch-style
  ``minimum_should_match``; fixed at 0.5, not tuned).
* Dense returns a product only if its cosine similarity is at least ``tau`` (tuned on the dev queries).
* Hybrid returns the union, ranked by ``alpha * bm25_norm + (1 - alpha) * dense_norm`` (``alpha`` tuned on dev).
"""

from __future__ import annotations

import hashlib
import math
import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from shoprec import config as C
from shoprec.text import normalize, normalize_dense, normalize_lite, tokenize, translate_title

MIN_SHOULD_MATCH = 0.5
E5_SMALL = "intfloat/multilingual-e5-small"


def build_catalog_docs(catalog: pd.DataFrame) -> pd.DataFrame:
    """Add the generated zh-TW title and the text each product is indexed with (both titles + the stock code)."""
    out = catalog.copy()
    tr = [translate_title(t) for t in out["title_en"]]
    out["title_zh"] = [z for z, _ in tr]
    out["zh_coverage"] = [c for _, c in tr]
    out["doc_text"] = out["title_zh"] + " | " + out["title_en"].str.lower() + " | " + out["stock_code"].str.lower()
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75, norm=normalize):
        self.k1, self.b, self.norm = k1, b, norm
        toks = [tokenize(norm(d), normalized=True) for d in docs]
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, t in enumerate(toks):
            for term, tf in Counter(t).items():
                j = vocab.setdefault(term, len(vocab))
                rows.append(i)
                cols.append(j)
                vals.append(tf)
        self.vocab = vocab
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float64)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = dl.mean() if len(dl) else 1.0
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        # Pre-compute the saturated tf weight per (doc, term) once; a query is then a sparse column sum.
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avgdl)
        w = tf.data * (k1 + 1) / denom
        self.w = sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        self.n_docs = len(docs)

    def score(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (bm25 score, share of distinct query tokens matched) for every document."""
        qt = list(dict.fromkeys(tokenize(self.norm(query), normalized=True)))
        scores = np.zeros(self.n_docs)
        matched = np.zeros(self.n_docs)
        known = [self.vocab[t] for t in qt if t in self.vocab]
        if not qt:
            return scores, matched
        if known:
            sub = self.w[:, known]
            scores = np.asarray(sub @ self.idf[known]).ravel()
            matched = np.asarray((sub > 0).sum(axis=1)).ravel()
        return scores, matched / len(qt)


class DenseEncoder:
    """multilingual-e5 via sentence-transformers, with an on-disk cache of the catalog embeddings."""

    def __init__(self, model_name: str = E5_SMALL):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=os.environ.get("SHOPREC_DEVICE", "cpu"))

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        key = hashlib.sha256(("\n".join(texts) + self.model_name).encode("utf-8")).hexdigest()[:16]
        path = C.MODELS / f"doc_emb_{self.model_name.split('/')[-1]}_{key}.npy"
        if path.exists():
            return np.load(path)
        emb = self.model.encode([f"passage: {t}" for t in texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        C.MODELS.mkdir(exist_ok=True)
        np.save(path, emb.astype(np.float32))
        return emb.astype(np.float32)

    def encode_query(self, q: str) -> np.ndarray:
        return self.model.encode([f"query: {q}"], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)


@dataclass
class SearchIndex:
    docs: pd.DataFrame
    encoder: DenseEncoder | None = None
    alpha: float = 0.5
    tau: float = 0.0
    fusion: str = "convex"  # or "rrf"
    fields: str = "both"  # "both" | "zh" | "en": which title(s) are indexed (ablation)
    norm: str = "full"  # "full" | "lite" (lower-case only: the no-normalisation ablation)
    bm25: BM25 = field(init=False)
    emb: np.ndarray | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        texts = self._texts()
        self._norm = normalize if self.norm == "full" else normalize_lite
        self.bm25 = BM25(texts, norm=self._norm)
        if self.encoder is not None:
            self.emb = self.encoder.encode_docs(texts)

    def _texts(self) -> list[str]:
        d = self.docs
        if self.fields == "zh":
            return (d["title_zh"] + " | " + d["stock_code"].str.lower()).tolist()
        if self.fields == "en":
            return (d["title_en"].str.lower() + " | " + d["stock_code"].str.lower()).tolist()
        return d["doc_text"].tolist()

    def search(self, query: str, k: int = 10, mode: str = "hybrid") -> list[tuple[int, float]]:
        """Return up to k (row index into docs, score) pairs; an empty list is a zero-result page."""
        q = self._norm(query)
        if not q:
            return []
        bm, cover = self.bm25.score(query)
        lex_ok = cover >= MIN_SHOULD_MATCH
        if mode == "bm25" or self.emb is None:
            idx = np.flatnonzero(lex_ok & (bm > 0))
            return _top(idx, bm[idx], k)
        assert self.encoder is not None
        cos = self.emb @ self.encoder.encode_query(normalize_dense(query) if self.norm == "full" else q)
        dense_ok = cos >= self.tau
        if mode == "dense":
            idx = np.flatnonzero(dense_ok)
            return _top(idx, cos[idx], k)
        idx = np.flatnonzero((lex_ok & (bm > 0)) | dense_ok)
        if len(idx) == 0:
            return []
        if self.fusion == "rrf":
            s = _rrf(bm, cos, idx)
        else:
            bmn = bm[idx] / bm[idx].max() if bm[idx].max() > 0 else np.zeros(len(idx))
            lo, hi = cos[idx].min(), cos[idx].max()
            cn = (cos[idx] - lo) / (hi - lo) if hi > lo else np.ones(len(idx))
            s = self.alpha * bmn + (1 - self.alpha) * cn
        return _top(idx, s, k)


def _top(idx: np.ndarray, scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    if len(idx) == 0:
        return []
    order = np.lexsort((idx, -scores))[:k]  # ties broken by row index: deterministic
    return [(int(idx[o]), float(scores[o])) for o in order]


def _rrf(bm: np.ndarray, cos: np.ndarray, idx: np.ndarray, k: int = 60) -> np.ndarray:
    def ranks(x: np.ndarray) -> np.ndarray:
        order = np.argsort(-x, kind="stable")
        r = np.empty(len(x))
        r[order] = np.arange(1, len(x) + 1)
        return r

    rb = ranks(np.where(bm > 0, bm, -math.inf))
    rc = ranks(cos)
    return 1 / (k + rb[idx]) + 1 / (k + rc[idx])
