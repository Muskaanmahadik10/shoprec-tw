"""Ranking metrics, bootstrap confidence intervals and paired significance tests.

All per-unit metrics (per user or per query) are returned as arrays, so every reported mean can carry a bootstrap CI
and every model comparison can be paired on the same units.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def top_unique(ranked: Sequence, k: int) -> list:
    """The first k distinct ids, in order. A ranked list that repeats an id would otherwise count the same relevant
    item twice and push nDCG or AP above 1; the systems here never repeat ids, so this changes no reported number."""
    out: list = []
    seen: set = set()
    for r in ranked:
        if r not in seen:
            seen.add(r)
            out.append(r)
            if len(out) == k:
                break
    return out


# ---- recommendation (binary relevance) -------------------------------------------------------------------------
def recall_at_k(recs: Sequence, relevant: set, k: int) -> float:
    if not relevant:
        return float("nan")
    return len(set(top_unique(recs, k)) & relevant) / len(relevant)


def hit_at_k(recs: Sequence, relevant: set, k: int) -> float:
    return float(bool(set(top_unique(recs, k)) & relevant))


def ndcg_at_k(recs: Sequence, relevant: set, k: int) -> float:
    gains = [1.0 / np.log2(i + 2) for i, r in enumerate(top_unique(recs, k)) if r in relevant]
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return float(sum(gains) / ideal) if ideal > 0 else float("nan")


def ap_at_k(recs: Sequence, relevant: set, k: int) -> float:
    """Average precision at k, normalised by min(|relevant|, k) (the Recommenders / MAP@k convention)."""
    if not relevant:
        return float("nan")
    hits, s = 0, 0.0
    for i, r in enumerate(top_unique(recs, k)):
        if r in relevant:
            hits += 1
            s += hits / (i + 1)
    return s / min(len(relevant), k)


# ---- search (graded relevance 0/1/2) --------------------------------------------------------------------------
def graded_ndcg(ranked: Sequence, grades: dict, k: int) -> float:
    dcg = sum((2 ** grades.get(r, 0) - 1) / np.log2(i + 2) for i, r in enumerate(top_unique(ranked, k)))
    ideal_g = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / np.log2(i + 2) for i, g in enumerate(ideal_g))
    return float(dcg / idcg) if idcg > 0 else float("nan")


def mrr(ranked: Sequence, grades: dict, k: int, min_grade: int = 2) -> float:
    for i, r in enumerate(top_unique(ranked, k)):
        if grades.get(r, 0) >= min_grade:
            return 1.0 / (i + 1)
    return 0.0


# ---- uncertainty --------------------------------------------------------------------------------------------------
def bootstrap_ci(x: np.ndarray, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 0) -> dict:
    """Mean of (a - b) over shared units with a 95 % CI, and a two-sided bootstrap p-value for 'no difference'."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {
        "diff": float(d.mean()),
        "lo": float(np.quantile(means, 0.025)),
        "hi": float(np.quantile(means, 0.975)),
        "p": float(min(1.0, max(p, 1 / n))),
        "n": int(ok.sum()),
    }


def relative_lift(a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 0) -> dict:
    """mean(a) / mean(b) - 1 with a paired bootstrap CI (units resampled together)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    lifts = a[idx].mean(axis=1) / np.maximum(b[idx].mean(axis=1), 1e-12) - 1
    return {"lift": float(a.mean() / max(b.mean(), 1e-12) - 1), "lo": float(np.quantile(lifts, 0.025)), "hi": float(np.quantile(lifts, 0.975))}


def permutation_test(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = 0) -> float:
    """Paired sign-flip permutation test on the mean difference (two-sided)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n + 1))
