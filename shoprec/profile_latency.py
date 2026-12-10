"""Single-request latency, in-process and one request at a time (no queueing): the diagnostic for the load test.

The load test measures what a user would see under 5 concurrent users. This measures the work per request, so the
difference between the two is queueing on the shared 2-core CPU.
"""

from __future__ import annotations

import json
import time

import numpy as np

from shoprec import config as C
from shoprec.search_eval import load_queries
from shoprec.serving import Recommender, load_search
from shoprec.text import normalize_dense


def main() -> dict:
    ix = load_search()
    rec = Recommender.load()
    queries = load_queries()["q"].tolist()
    customers = [int(u) for u in json.loads((C.RESULTS / "recsys_test_predictions_sample.json").read_text(encoding="utf-8"))]
    ix.search("warm up")
    parts: dict[str, list[float]] = {"search_total": [], "search_encode_query": [], "search_bm25": [], "recommend_total": []}
    for q in queries * 2:
        t = time.perf_counter()
        ix.encoder.encode_query(normalize_dense(q))  # type: ignore[union-attr]
        parts["search_encode_query"].append(time.perf_counter() - t)
        t = time.perf_counter()
        ix.bm25.score(q)
        parts["search_bm25"].append(time.perf_counter() - t)
        t = time.perf_counter()
        ix.search(q)
        parts["search_total"].append(time.perf_counter() - t)
    for u in customers:
        t = time.perf_counter()
        rec.recommend(u)
        parts["recommend_total"].append(time.perf_counter() - t)
    out = {
        k: {"p50_ms": round(float(np.percentile(v, 50)) * 1000, 1), "p95_ms": round(float(np.percentile(v, 95)) * 1000, 1), "n": len(v)}
        for k, v in parts.items()
    }
    (C.RESULTS / "latency_profile.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
