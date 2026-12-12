"""CheckList-style behavioural tests for bilingual search on the real catalog.

Invariance: full-width vs half-width, Simplified vs Traditional, 臺/台, case -> identical results.
Minimum functionality: hand-written queries that must put the right product family on top.
Typo / synonym robustness: the hybrid must still find the product (the BM25-only index is allowed to fail these;
that gap is the reason the hybrid exists, see README).
"""

from __future__ import annotations

import re

import pytest

from tests.conftest import needs_data, needs_dense


@pytest.fixture(scope="module")
def docs():
    from shoprec import data as D
    from shoprec.search import build_catalog_docs

    return build_catalog_docs(D.load_catalog())


@pytest.fixture(scope="module")
def bm25_index(docs):
    from shoprec.search import SearchIndex

    return SearchIndex(docs)


@pytest.fixture(scope="module")
def hybrid(docs):
    from shoprec.search import DenseEncoder, SearchIndex

    return SearchIndex(docs, encoder=DenseEncoder(), alpha=0.6, tau=0.8)


def titles(index, q, k=10, mode="hybrid"):
    return [index.docs["title_en"].iat[i] for i, _ in index.search(q, k=k, mode=mode)]


INVARIANT_PAIRS = [
    ("ＪＵＭＢＯ　ＢＡＧ　草莓", "jumbo bag 草莓"),
    ("８５１２３Ａ", "85123a"),
    ("３層蛋糕架", "3層蛋糕架"),
    ("热水袋 爱心", "熱水袋 愛心"),
    ("闹钟 绿色", "鬧鐘 綠色"),
    ("燭臺", "燭台"),
    ("檯燈", "台燈"),
    ("Hot Water Bottle", "hot water bottle"),
]


@needs_data
@pytest.mark.parametrize(("a", "b"), INVARIANT_PAIRS)
def test_invariance_bm25(bm25_index, a, b):
    ta = titles(bm25_index, a, mode="bm25")
    assert ta, "empty results would make the invariance check pass vacuously"
    assert ta == titles(bm25_index, b, mode="bm25")


@needs_dense
@pytest.mark.parametrize(("a", "b"), INVARIANT_PAIRS)
def test_invariance_hybrid(hybrid, a, b):
    ta = titles(hybrid, a)
    assert ta, "empty results would make the invariance check pass vacuously"
    assert ta == titles(hybrid, b)


MFT = [
    ("85123A", r"WHITE HANGING HEART T-LIGHT HOLDER", 1),
    ("鬧鐘", r"ALARM CLOCK", 5),
    ("熱水袋", r"HOT WATER BOTTLE", 5),
    ("便當盒", r"LUNCH BOX", 5),
    ("jumbo bag red retrospot", r"JUMBO BAG RED RETROSPOT", 1),
    ("粉紅色鬧鐘", r"ALARM CLOCK BAKELIKE PINK", 1),
    ("門墊 英國國旗", r"DOORMAT UNION", 2),  # the catalog has exactly two Union-flag doormats
]


@needs_data
@pytest.mark.parametrize(("q", "pattern", "k"), MFT)
def test_minimum_functionality_bm25(bm25_index, q, pattern, k):
    top = titles(bm25_index, q, k=k, mode="bm25")
    assert top and all(re.search(pattern, t) for t in top), top


@needs_dense
@pytest.mark.parametrize(("q", "pattern", "k"), MFT)
def test_minimum_functionality_hybrid(hybrid, q, pattern, k):
    top = titles(hybrid, q, k=k)
    assert top and all(re.search(pattern, t) for t in top), top


ROBUST = [
    ("hot water botle", r"HOT WATER BOTTLE"),  # English typo
    ("doormatt", r"DOORMAT"),
    ("熱水代", r"HOT WATER BOTTLE"),  # homophone typo 袋 -> 代
    ("暖水袋", r"HOT WATER BOTTLE"),  # synonym not in any title
    # Known miss, kept visible instead of deleted: the model ranks lunch BAGS above lunch boxes (docs/ERROR_ANALYSIS.md).
    pytest.param("午餐盒", r"LUNCH BOX", marks=pytest.mark.xfail(reason="known synonym miss, see ERROR_ANALYSIS.md", strict=True)),
]


@needs_dense
@pytest.mark.parametrize(("q", "pattern"), ROBUST)
def test_typo_and_synonym_robustness_hybrid(hybrid, q, pattern):
    assert any(re.search(pattern, t) for t in titles(hybrid, q, k=5))


@needs_dense
def test_directional_adding_a_colour_moves_that_colour_up(hybrid):
    plain = titles(hybrid, "alarm clock", k=5)
    pink = titles(hybrid, "pink alarm clock", k=5)
    assert sum("PINK" in t for t in pink) > sum("PINK" in t for t in plain)
    assert "PINK" in pink[0]


@needs_data
def test_label_check_rejects_an_ungradable_query():
    """A query whose rule matches no product must fail loudly, not become a NaN that the bootstrap drops."""
    import pandas as pd

    from shoprec.search_eval import check_labels

    q = pd.DataFrame([{"qid": "qx", "type": "exact", "split": "test"}, {"qid": "qn", "type": "null", "split": "test"}])
    with pytest.raises(ValueError, match="qx"):
        check_labels(q, {"qx": {}, "qn": {}})
    check_labels(q.iloc[[1]], {"qn": {}})  # out-of-catalog queries are allowed to have no relevant product
