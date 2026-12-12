"""Recommender unit, leakage and behavioural tests on a small synthetic log (fast, no download)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shoprec.recsys import FEATURES, RecParams, RecState, candidates_and_features, fit_ranker, make_fold, rank_with, top_k_from_scores, training_frame

CUT = pd.Timestamp("2011-09-01")
P = RecParams(als_factors=8, als_iters=5, n_als=10, n_ease=10, n_knn=10, n_pop=10, knn_neighbours=10, ease_lambda=10.0)


@pytest.fixture(scope="module")
def state(synth):
    tx, cat = synth
    return RecState.fit(tx, cat, CUT, P, seed=0)


def test_fold_labels_are_new_items_only(synth):
    tx, _ = synth
    fold = make_fold(tx, CUT, 28)
    hist = tx[tx["ts"] < CUT]
    seen = set(zip(hist["customer_id"], hist["stock_code"], strict=True))
    for u, items in fold.labels.items():
        assert items and all((u, i) not in seen for i in items)
    assert set(fold.cold_users).isdisjoint(set(hist["customer_id"]))


def test_point_in_time_future_rows_change_nothing(synth):
    """Leakage audit: appending or deleting data after the cutoff must not change any feature or score."""
    tx, cat = synth
    s1 = RecState.fit(tx, cat, CUT, P, seed=0)
    s2 = RecState.fit(tx[tx["ts"] < CUT], cat, CUT, P, seed=0)
    users = sorted(s1.user_index)[:20]
    f1, f2 = candidates_and_features(s1, users), candidates_and_features(s2, users)
    pd.testing.assert_frame_equal(f1, f2)


def test_catalog_metadata_does_not_reach_features(synth):
    """The catalog is built from all rows (titles, median price, first_seen), so it holds future information. The
    recommender may use it only as the list of product codes: scrambling every other catalog column, or dropping
    catalog rows for products never sold before the cutoff, must leave features and scores unchanged."""
    tx, cat = synth
    users = sorted(RecState.fit(tx, cat, CUT, P, seed=0).user_index)[:20]
    base = candidates_and_features(RecState.fit(tx, cat, CUT, P, seed=0), users)
    scrambled = cat.copy()
    rng = np.random.default_rng(0)
    for col in [c for c in cat.columns if c not in ("stock_code", "item_idx")]:
        scrambled[col] = rng.permutation(scrambled[col].to_numpy())
    pd.testing.assert_frame_equal(base, candidates_and_features(RecState.fit(tx, scrambled, CUT, P, seed=0), users))
    sold_before = set(tx.loc[tx["ts"] < CUT, "stock_code"])
    known_only = cat[cat["stock_code"].isin(sold_before)].reset_index(drop=True)
    cut = candidates_and_features(RecState.fit(tx[tx["ts"] < CUT], known_only, CUT, P, seed=0), users)
    pd.testing.assert_frame_equal(base.reset_index(drop=True), cut.reset_index(drop=True))


def test_never_recommends_seen_or_future_items(synth, state):
    tx, _ = synth
    users = sorted(state.user_index)
    hist = tx[tx["ts"] < CUT]
    first_seen = tx.groupby("stock_code")["ts"].min()
    future = set(first_seen[first_seen >= CUT].index)
    df = candidates_and_features(state, users)
    seen = set(zip(hist["customer_id"], hist["stock_code"], strict=True))
    assert not any((u, i) in seen for u, i in zip(df["customer_id"], df["stock_code"], strict=True))
    assert future.isdisjoint(set(df["stock_code"]))
    for g in ("pop", "knn", "ease", "als"):
        recs = top_k_from_scores(state, users, g, 5)
        assert all((u, i) not in seen for u, r in recs.items() for i in r)


def test_batch_and_single_user_features_are_identical(state):
    """Training builds features for many users at once; the API builds them for one. They must agree exactly."""
    users = sorted(state.user_index)[:15]
    batch = candidates_and_features(state, users)
    single = pd.concat([candidates_and_features(state, [u]) for u in users], ignore_index=True)
    key = ["customer_id", "item"]
    pd.testing.assert_frame_equal(batch.sort_values(key).reset_index(drop=True), single.sort_values(key).reset_index(drop=True))


def test_directional_recent_purchase_raises_co_bought_items(synth):
    """Buying item X should raise the kNN / EASE scores of items bought together with X (directional expectation)."""
    tx, cat = synth
    hist = tx[tx["ts"] < CUT]
    u = int(hist["customer_id"].iloc[0])
    own = set(hist.loc[hist["customer_id"] == u, "stock_code"])
    other_cluster_user = int(hist.loc[hist["customer_id"] == u + 1, "customer_id"].iloc[0])
    x = hist.loc[hist["customer_id"] == other_cluster_user, "stock_code"].iloc[0]
    assert x not in own
    extra = pd.DataFrame(
        [{"invoice": "new", "customer_id": u, "stock_code": x, "quantity": 1, "price": 1.0, "ts": CUT - pd.Timedelta(hours=1), "country": "United Kingdom"}]
    )
    before = RecState.fit(tx, cat, CUT, P, seed=0)
    after = RecState.fit(pd.concat([tx, extra], ignore_index=True), cat, CUT, P, seed=0)
    idx = {c: i for i, c in enumerate(before.codes)}
    neighbours = [c for c in hist.loc[hist["customer_id"] == other_cluster_user, "stock_code"].unique() if c != x and c not in own]
    sb, sa = before.scores([u]), after.scores([u])
    for g in ("knn", "ease"):
        rise = [sa[g][0, idx[c]] - sb[g][0, idx[c]] for c in neighbours if np.isfinite(sa[g][0, idx[c]])]
        assert rise and np.mean(rise) > 0, g


def test_invariance_to_row_order(synth):
    tx, cat = synth
    shuffled = tx.sample(frac=1.0, random_state=3).reset_index(drop=True)
    a = RecState.fit(tx, cat, CUT, P, seed=0)
    b = RecState.fit(shuffled, cat, CUT, P, seed=0)
    users = sorted(a.user_index)[:10]
    assert top_k_from_scores(a, users, "ease", 5) == top_k_from_scores(b, users, "ease", 5)


def test_ranker_trains_and_serving_matches_offline(synth, state):
    from shoprec.serving import Recommender

    tx, cat = synth
    train = pd.concat(
        [training_frame(tx, cat, c, P, seed=0, max_users=None) for c in (pd.Timestamp("2011-07-01"), pd.Timestamp("2011-08-01"))], ignore_index=True
    )
    assert set(FEATURES) <= set(train.columns) and train["label"].sum() > 0
    booster, _ = fit_ranker(train, seed=0, n_trees=10)
    users = sorted(state.user_index)[:10]
    offline = rank_with(booster, candidates_and_features(state, users), 5)
    rec = Recommender(state, booster, "test")
    for u in users:
        served, strategy = rec.recommend(u, 5)
        assert strategy == "two_stage" and served == offline[u]
    cold, strategy = rec.recommend(999999, 5)
    assert strategy == "cold_start_popularity" and cold == state.popularity_list(5)


def test_frozen_popularity_list_matches_refreshed_at_the_same_cutoff(state):
    """Regression: the decay table's frozen list must get the same 'never bought before' filter as the live one."""
    from shoprec.recsys_eval import _unseen

    users = sorted(state.user_index)[:30]
    live = top_k_from_scores(state, users, "pop", 5)
    frozen = state.popularity_list(500)
    assert all(live[u] == _unseen(state, u, frozen, 5) for u in users)
