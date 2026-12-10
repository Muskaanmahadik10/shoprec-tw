from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from shoprec.abtest import n_per_arm, obf_constant, simulate


def test_power_analysis_matches_textbook_value():
    # 10 % -> 12 % conversion, alpha 0.05, power 0.8: the standard answer is ~3,841 per arm.
    assert 3800 <= n_per_arm(0.10, 0.20) <= 3900


def test_obf_constant_and_false_positive_rate():
    c = obf_constant(4, n_sim=50_000)
    assert 1.98 < c < 2.07  # published O'Brien-Fleming constant for 4 looks, two-sided 0.05: 2.024
    aa = simulate(0.03, 0.03, 40_000, 4, c, 4000, seed=0)
    assert aa["reject_rate_sequential"] < 0.07
    assert aa["reject_rate_naive_peeking"] > aa["reject_rate_sequential"]


@pytest.fixture()
def client(synth):
    """API with a small synthetic recommender and a BM25-only index (no model download)."""
    from shoprec import api
    from shoprec.recsys import RecParams, RecState, fit_ranker, training_frame
    from shoprec.search import SearchIndex
    from shoprec.serving import Recommender

    tx, cat = synth
    p = RecParams(als_factors=8, als_iters=3, n_als=10, n_ease=10, n_knn=10, n_pop=10, knn_neighbours=10, ease_lambda=10.0)
    state = RecState.fit(tx, cat, pd.Timestamp("2011-09-01"), p, seed=0)
    train = training_frame(tx, cat, pd.Timestamp("2011-08-01"), p, seed=0, max_users=None)
    booster, _ = fit_ranker(train, seed=0, n_trees=5)
    docs = cat.assign(title_zh="測試", doc_text=cat["title_en"].str.lower() + " | " + cat["stock_code"])

    class _Enc:
        model_name = "none (BM25-only test index)"

    index = SearchIndex(docs)
    index.encoder = _Enc()  # type: ignore[assignment]  # only read by /health; emb stays None so search is BM25
    api.STATE.update(rec=Recommender(state, booster, "test"), search=index, docs=docs)
    yield TestClient(api.app), state
    api.STATE.clear()


def test_recommend_known_and_cold(client):
    c, state = client
    u = sorted(state.user_index)[0]
    r = c.post("/recommend", json={"customer_id": u, "k": 5})
    assert r.status_code == 200 and r.json()["strategy"] == "two_stage" and len(r.json()["items"]) == 5
    r = c.post("/recommend", json={"customer_id": 1, "k": 3})
    assert r.json()["strategy"] == "cold_start_popularity"


def test_request_validation(client):
    c, _ = client
    assert c.post("/recommend", json={"customer_id": -1}).status_code == 422
    assert c.post("/recommend", json={"customer_id": 1, "k": 500}).status_code == 422
    assert c.get("/search", params={"q": ""}).status_code == 422
    assert c.get("/search", params={"q": "x", "mode": "sql"}).status_code == 422


def test_search_endpoint(client):
    c, _ = client
    r = c.get("/search", params={"q": "ＰＩＮＫ　ＡＬＡＲＭ"})
    body = r.json()
    assert r.status_code == 200 and body["items"] and "ALARM" in body["items"][0]["title_en"]
    assert c.get("/search", params={"q": "zzzz qqqq"}).json()["zero_result"] is True
    assert c.get("/health").json()["status"] == "ok"
