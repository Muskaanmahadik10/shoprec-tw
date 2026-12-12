from __future__ import annotations

import math

import numpy as np
import pytest

from shoprec.drift import psi
from shoprec.metrics import ap_at_k, bootstrap_ci, graded_ndcg, hit_at_k, mrr, ndcg_at_k, paired_bootstrap, permutation_test, recall_at_k, relative_lift


def test_recall_hit_ap():
    recs = ["a", "b", "c", "d"]
    rel = {"b", "d", "z"}
    assert recall_at_k(recs, rel, 4) == pytest.approx(2 / 3)
    assert recall_at_k(recs, rel, 1) == 0
    assert hit_at_k(recs, rel, 2) == 1.0
    assert ap_at_k(recs, rel, 4) == pytest.approx((1 / 2 + 2 / 4) / 3)
    assert math.isnan(recall_at_k(recs, set(), 4))


def test_ndcg_binary_perfect_and_order():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)
    worse = ndcg_at_k(["x", "a"], {"a"}, 2)
    assert worse == pytest.approx(1 / math.log2(3))


def test_graded_ndcg_prefers_exact_over_family():
    g = {1: 2, 2: 1}
    assert graded_ndcg([1, 2], g, 10) == pytest.approx(1.0)
    assert graded_ndcg([2, 1], g, 10) < graded_ndcg([1, 2], g, 10)
    assert mrr([5, 2, 1], g, 10) == pytest.approx(1 / 3)
    assert mrr([5, 2], g, 10) == 0.0


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    x = np.random.default_rng(0).normal(1, 1, 500)
    m, lo, hi = bootstrap_ci(x, n=500, seed=1)
    assert lo < m < hi
    assert bootstrap_ci(x, n=500, seed=1) == (m, lo, hi)


def test_paired_tests_detect_a_real_difference_and_not_a_null_one():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 300)
    b = a + 0.3 + rng.normal(0, 0.1, 300)
    res = paired_bootstrap(b, a, n=500)
    assert res["lo"] > 0 and res["p"] < 0.01
    assert permutation_test(b, a, n=500) < 0.01
    assert permutation_test(a, a.copy(), n=500) == 1.0
    lift = relative_lift(np.full(50, 1.2), np.full(50, 1.0), n=200)
    assert lift["lift"] == pytest.approx(0.2)


def test_psi():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    assert psi(x, rng.normal(0, 1, 5000)) < 0.02
    assert psi(x, rng.normal(1.0, 1, 5000)) > 0.2


def test_duplicate_ids_are_counted_once():
    """A ranked list that repeats an id must not score above 1 (unique-first policy)."""
    assert ndcg_at_k([7, 7], {7}, 2) == pytest.approx(1.0)
    assert ap_at_k([7, 7], {7}, 2) == pytest.approx(1.0)
    assert graded_ndcg([7, 7], {7: 2}, 2) == pytest.approx(1.0)
    assert recall_at_k([7, 7, 8], {7, 8}, 2) == pytest.approx(1.0)  # the 2 distinct ids are 7 and 8


def test_psi_constant_reference():
    """A constant reference used to return 0 even for a complete shift."""
    assert psi(np.zeros(100), np.zeros(100)) < 1e-6
    assert psi(np.zeros(100), np.full(100, 5.0)) > 0.2
