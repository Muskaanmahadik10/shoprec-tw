"""Bilingual search evaluation: labels, dev-set tuning, test metrics by language and query type, ablations, errors.

Labels are not hand-clicked per product. Every query carries a rule over the ORIGINAL English title + stock code
(``must`` patterns: grade 2; ``family`` patterns only: grade 1, "right product family, wrong model"). The rules are applied
to the whole catalog, so the labels do not depend on what any system retrieved (no pooling bias), and they are
written to data/queries/qrels.tsv so a reviewer can audit every judgement.

Split: every third query (0, 3, 6, ...) is dev, used to choose alpha / tau / fusion; the rest is test, scored once.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import numpy as np
import pandas as pd

from shoprec import config as C
from shoprec import data as D
from shoprec.metrics import bootstrap_ci, graded_ndcg, mrr, paired_bootstrap, permutation_test
from shoprec.search import E5_SMALL, DenseEncoder, SearchIndex, build_catalog_docs

QUERY_FILE = C.QUERIES / "search_queries.jsonl"
QRELS_FILE = C.QUERIES / "qrels.tsv"
K = 10
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TAUS = [0.76, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88]


def load_queries() -> pd.DataFrame:
    rows = [json.loads(line) for line in QUERY_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    q = pd.DataFrame(rows)
    q.insert(0, "qid", [f"q{i:03d}" for i in range(len(q))])
    q["split"] = np.where(np.arange(len(q)) % 3 == 0, "dev", "test")
    return q


def label(queries: pd.DataFrame, docs: pd.DataFrame) -> dict[str, dict[int, int]]:
    text = (docs["title_en"].str.upper() + " " + docs["stock_code"].str.upper()).tolist()
    qrels: dict[str, dict[int, int]] = {}
    for r in records(queries):
        g: dict[int, int] = {}
        if r["must"]:
            must = [re.compile(p) for p in r["must"]]
            fam = [re.compile(p) for p in (r["family"] or [])]
            for i, t in enumerate(text):
                if all(p.search(t) for p in must):
                    g[i] = 2
                elif fam and all(p.search(t) for p in fam):
                    g[i] = 1
        qrels[r["qid"]] = g
    return qrels


def check_labels(queries: pd.DataFrame, qrels: dict[str, dict[int, int]]) -> None:
    """Every in-catalog query must have at least one grade-2 product; otherwise its nDCG is NaN and silently dropped."""
    empty = [r["qid"] for r in records(queries) if r["type"] != "null" and not any(v == 2 for v in qrels[r["qid"]].values())]
    if empty:
        raise ValueError(f"queries without any grade-2 product (fix the rule): {empty}")


def overlap_sensitivity(queries: pd.DataFrame, qrels: dict[str, dict[int, int]], hybrid: pd.DataFrame, bm25: pd.DataFrame) -> dict:
    """Hybrid-vs-BM25 gain on test subsets that do not overlap with dev queries (exact relevant set, or any grade-2 product)."""
    dev = [r["qid"] for r in records(queries) if r["split"] == "dev" and r["type"] != "null"]
    vec = {q: tuple(sorted(g.items())) for q, g in qrels.items()}
    dev_vecs = {vec[q] for q in dev}
    dev_g2 = {i for q in dev for i, v in qrels[q].items() if v == 2}
    test = hybrid[~hybrid["null"]].reset_index(drop=True)
    base = bm25[~bm25["null"]].reset_index(drop=True)
    exact = test["qid"].map(lambda q: vec[q] in dev_vecs).to_numpy()
    shared = test["qid"].map(lambda q: any(v == 2 and i in dev_g2 for i, v in qrels[q].items())).to_numpy()
    out = {}
    for name, m in (("all", np.ones(len(test), bool)), ("exact_dev_overlap", exact), ("no_exact_dev_overlap", ~exact), ("no_shared_grade2_with_dev", ~shared)):
        h, b_ = test.loc[m, "ndcg"].to_numpy(), base.loc[m, "ndcg"].to_numpy()
        out[name] = {"hybrid": float(h.mean()), "bm25": float(b_.mean()), **paired_bootstrap(h, b_, n=C.BOOTSTRAP)}
    return out


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in r.items()} for r in df.to_dict("records")]


def write_qrels(qrels: dict[str, dict[int, int]], docs: pd.DataFrame) -> None:
    lines = ["qid\tstock_code\tgrade"]
    for qid, g in qrels.items():
        for i, grade in sorted(g.items()):
            lines.append(f"{qid}\t{docs['stock_code'].iat[i]}\t{grade}")
    QRELS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(index: SearchIndex, queries: pd.DataFrame, qrels: dict, mode: str) -> pd.DataFrame:
    rows = []
    for r in records(queries):
        t0 = time.perf_counter()
        res = index.search(r["q"], k=K, mode=mode)
        ms = (time.perf_counter() - t0) * 1000
        ranked = [i for i, _ in res]
        g = qrels[r["qid"]]
        is_null = r["type"] == "null"
        rows.append(
            {
                "qid": r["qid"],
                "split": r["split"],
                "lang": r["lang"],
                "type": r["type"],
                "null": is_null,
                "ndcg": np.nan if is_null else graded_ndcg(ranked, g, K),
                "mrr": np.nan if is_null else mrr(ranked, g, K),
                "zero_result": float(len(ranked) == 0),
                "top1_family_only": np.nan if is_null or not ranked else float(g.get(ranked[0], 0) == 1),
                "ranked": ranked,
                "ms": ms,
            }
        )
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, seed: int = 0) -> dict:
    nn = df[~df["null"]]
    out: dict[str, Any] = {}
    for m in ("ndcg", "mrr"):
        mean, lo, hi = bootstrap_ci(nn[m].to_numpy(), n=C.BOOTSTRAP, seed=seed)
        out[m] = {"mean": mean, "lo": lo, "hi": hi}
    out["zero_result_rate"] = float(nn["zero_result"].mean())
    out["family_confusion_rate"] = float(nn["top1_family_only"].mean())
    nulls = df[df["null"]]
    out["null_correctly_empty"] = float(nulls["zero_result"].mean()) if len(nulls) else float("nan")
    out["n_queries"] = int(len(nn))
    out["n_null"] = int(len(nulls))
    out["by_lang"] = {lang: _ci(g["ndcg"], seed) | {"mrr": float(g["mrr"].mean()), "n": int(len(g))} for lang, g in nn.groupby("lang")}
    out["by_type"] = {t: _ci(g["ndcg"], seed) | {"mrr": float(g["mrr"].mean()), "n": int(len(g))} for t, g in nn.groupby("type")}
    out["p50_ms"] = float(np.percentile(df["ms"], 50))
    return out


def _ci(x: pd.Series, seed: int) -> dict:
    mean, lo, hi = bootstrap_ci(x.to_numpy(), n=C.BOOTSTRAP, seed=seed)
    return {"ndcg": mean, "lo": lo, "hi": hi}


def tune(index: SearchIndex, dev: pd.DataFrame, qrels: dict) -> dict:
    """Pick tau (dense floor), fusion and alpha on dev only. Objective: mean nDCG@10 of in-catalog dev queries, with
    the constraint that the in-catalog zero-result rate stays at 0; ties go to the larger tau (fewer junk results)."""
    grid = []
    for tau in TAUS:
        index.tau = tau
        dense = run(index, dev, qrels, "dense")
        for fusion in ("convex", "rrf"):
            index.fusion = fusion
            for alpha in ALPHAS if fusion == "convex" else [None]:
                if alpha is not None:
                    index.alpha = alpha
                h = run(index, dev, qrels, "hybrid")
                nn = h[~h["null"]]
                grid.append(
                    {
                        "tau": tau,
                        "fusion": fusion,
                        "alpha": alpha,
                        "dev_ndcg": float(nn["ndcg"].mean()),
                        "dev_zero_result": float(nn["zero_result"].mean()),
                        "dev_null_empty": float(h[h["null"]]["zero_result"].mean()),
                        "dense_dev_ndcg": float(dense[~dense["null"]]["ndcg"].mean()),
                    }
                )
    g = pd.DataFrame(grid)
    ok = g[g["dev_zero_result"] == 0] if (g["dev_zero_result"] == 0).any() else g
    best = ok.sort_values(["dev_ndcg", "tau", "dev_null_empty"], ascending=[False, False, False]).iloc[0]
    # Inapplicable values (alpha under RRF) are NaN in the frame; write them as null so the JSON stays strict.
    grid_out = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()} for row in g.to_dict(orient="records")]
    return {"best": {k: (None if pd.isna(v) else v) for k, v in best.to_dict().items()}, "grid": grid_out}


def evaluate(model_name: str = E5_SMALL, encoder: DenseEncoder | None = None) -> dict:
    D.ensure()
    docs = build_catalog_docs(D.load_catalog())
    queries = load_queries()
    qrels = label(queries, docs)
    write_qrels(qrels, docs)
    check_labels(queries, qrels)
    enc = encoder or DenseEncoder(model_name)
    index = SearchIndex(docs, encoder=enc)
    dev, test = queries[queries["split"] == "dev"], queries[queries["split"] == "test"]
    tuned = tune(index, dev, qrels)
    b = tuned["best"]
    index.tau, index.fusion = float(b["tau"]), str(b["fusion"])
    if b["alpha"] is not None:
        index.alpha = float(b["alpha"])

    runs = {m: run(index, test, qrels, m) for m in ("bm25", "dense", "hybrid")}
    systems = {m: summarise(r) for m, r in runs.items()}

    def paired(a: str, b_: str) -> dict:
        x, y = runs[a], runs[b_]
        mask = ~x["null"]
        pb = paired_bootstrap(x.loc[mask, "ndcg"].to_numpy(), y.loc[mask, "ndcg"].to_numpy(), n=C.BOOTSTRAP)
        pb["perm_p"] = permutation_test(x.loc[mask, "ndcg"].to_numpy(), y.loc[mask, "ndcg"].to_numpy())
        return pb

    comparisons = {"hybrid_vs_bm25": paired("hybrid", "bm25"), "hybrid_vs_dense": paired("hybrid", "dense"), "dense_vs_bm25": paired("dense", "bm25")}
    by_lang_cmp = {}
    for lang in ("zh", "en", "mixed"):
        m = (~runs["hybrid"]["null"]) & (runs["hybrid"]["lang"] == lang)
        by_lang_cmp[lang] = paired_bootstrap(runs["hybrid"].loc[m, "ndcg"].to_numpy(), runs["bm25"].loc[m, "ndcg"].to_numpy(), n=C.BOOTSTRAP)

    # Ablations on test, one component removed at a time from the tuned hybrid (paired against it).
    ablations = {}
    full = runs["hybrid"]
    variants = {
        "no_normalisation (lower-case only)": SearchIndex(docs, encoder=enc, alpha=index.alpha, tau=index.tau, fusion=index.fusion, norm="lite"),
        "zh_title_only (no English title in index)": SearchIndex(docs, encoder=enc, alpha=index.alpha, tau=index.tau, fusion=index.fusion, fields="zh"),
        "en_title_only (no zh-TW title in index)": SearchIndex(docs, encoder=enc, alpha=index.alpha, tau=index.tau, fusion=index.fusion, fields="en"),
        "rrf_instead_of_convex" if index.fusion == "convex" else "convex_instead_of_rrf": SearchIndex(
            docs, encoder=enc, alpha=0.5 if index.fusion == "rrf" else index.alpha, tau=index.tau, fusion="rrf" if index.fusion == "convex" else "convex"
        ),
    }
    for name, ix in variants.items():
        r = run(ix, test, qrels, "hybrid")
        mask = ~r["null"]
        pb = paired_bootstrap(r.loc[mask, "ndcg"].to_numpy(), full.loc[mask, "ndcg"].to_numpy(), n=C.BOOTSTRAP)
        ablations[name] = {
            "ndcg": float(r.loc[mask, "ndcg"].mean()),
            "delta": pb,
            "zero_result_rate": float(r.loc[mask, "zero_result"].mean()),
            "by_type_ndcg": r[mask].groupby("type")["ndcg"].mean().round(4).to_dict(),
        }

    # Per-query table (for ERROR_ANALYSIS.md) with the top-3 titles and their grades.
    per_query = []
    for (_, qr), (_, hb), (_, bb) in zip(test.iterrows(), runs["hybrid"].iterrows(), runs["bm25"].iterrows(), strict=True):
        g = qrels[qr["qid"]]

        def top(ranked: list[int], g: dict = g) -> list[dict]:
            return [
                {"code": docs["stock_code"].iat[i], "title_en": docs["title_en"].iat[i], "title_zh": docs["title_zh"].iat[i], "grade": int(g.get(i, 0))}
                for i in ranked[:3]
            ]

        per_query.append(
            {
                "qid": qr["qid"],
                "q": qr["q"],
                "lang": qr["lang"],
                "type": qr["type"],
                "n_grade2": sum(v == 2 for v in g.values()),
                "n_grade1": sum(v == 1 for v in g.values()),
                "hybrid_ndcg": None if qr["type"] == "null" else round(float(hb["ndcg"]), 4),
                "bm25_ndcg": None if qr["type"] == "null" else round(float(bb["ndcg"]), 4),
                "hybrid_top3": top(hb["ranked"]),
                "bm25_top3": top(bb["ranked"]),
                "hybrid_zero": bool(hb["zero_result"]),
                "bm25_zero": bool(bb["zero_result"]),
            }
        )

    return {
        "encoder": enc.model_name,
        "k": K,
        "n_queries": {
            "dev": int(len(dev)),
            "test": int(len(test)),
            "by_lang_test": test["lang"].value_counts().to_dict(),
            "by_type_test": test["type"].value_counts().to_dict(),
        },
        "qrels_total": {
            "grade2": int(sum(sum(v == 2 for v in g.values()) for g in qrels.values())),
            "grade1": int(sum(sum(v == 1 for v in g.values()) for g in qrels.values())),
        },
        "translation_coverage": {"mean": float(docs["zh_coverage"].mean()), "fully_translated_share": float((docs["zh_coverage"] == 1).mean())},
        "tuned": tuned["best"],
        "tuning_grid": tuned["grid"],
        "systems": systems,
        "comparisons": comparisons,
        "hybrid_vs_bm25_by_lang": by_lang_cmp,
        "ablations": ablations,
        "dev_overlap_sensitivity": overlap_sensitivity(queries, qrels, runs["hybrid"], runs["bm25"]),
        "per_query": per_query,
    }


def main() -> None:
    res = evaluate()
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "search.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float, allow_nan=False), encoding="utf-8")
    s = res["systems"]
    for m in ("bm25", "dense", "hybrid"):
        print(
            m,
            {
                k: (round(v["mean"], 3) if isinstance(v, dict) and "mean" in v else v)
                for k, v in s[m].items()
                if k in ("ndcg", "mrr", "zero_result_rate", "family_confusion_rate", "null_correctly_empty")
            },
        )
    print("tuned", res["tuned"])
    print("hybrid vs bm25", res["comparisons"]["hybrid_vs_bm25"])


def smoke() -> dict:
    """CI check without the embedding model: labels build, every in-catalog query has a grade-2 product (the same
    precondition as the full evaluation), every in-catalog query gets a score, and BM25 quality is plausible.
    It does not exercise the dense model or the hybrid; the full evaluation does."""
    D.ensure()
    docs = build_catalog_docs(D.load_catalog())
    queries = load_queries()
    qrels = label(queries, docs)
    check_labels(queries, qrels)
    r = run(SearchIndex(docs), queries, qrels, "bm25")
    scored = r.loc[~r["null"], "ndcg"]
    assert scored.notna().all(), "an in-catalog query produced no nDCG"
    out = summarise(r)
    assert out["ndcg"]["mean"] > 0.5, out
    return {"bm25_ndcg_all_queries": out["ndcg"]["mean"], "n": len(queries)}


if __name__ == "__main__":
    main()
