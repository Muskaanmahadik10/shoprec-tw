from __future__ import annotations

from shoprec.text import glossary, normalize, normalize_dense, query_language, to_simplified, tokenize, translate_title


def test_fullwidth_folds_to_halfwidth():
    assert normalize("ＪＵＭＢＯ　ＢＡＧ　８５１２３Ａ") == "jumbo bag 85123a"


def test_simplified_and_traditional_share_one_key():
    assert normalize("热水袋") == normalize("熱水袋")
    assert normalize("闹钟") == normalize("鬧鐘")


def test_tai_variants_fold_to_one_form():
    assert normalize("燭臺") == normalize("燭台") == normalize("烛台")
    assert normalize("檯燈") == normalize("台灯") == normalize("臺燈")


def test_normalize_does_not_corrupt_correct_traditional_text():
    """Regression: the first version folded with s2t, which rewrote 托盤 -> 託盤 and 後背包 -> 後揹包."""
    for trad, simp in (("托盤", "托盘"), ("後背包", "后背包"), ("緞帶捲", "缎带卷"), ("鋅製", "锌制")):
        assert normalize(trad) == normalize(simp)


def test_dense_view_is_taiwan_traditional():
    assert normalize_dense("餐巾纸") == "餐巾紙"
    assert normalize_dense("ＬＵＮＣＨ") == "lunch"


def test_tokenize_chinese_unigrams_and_bigrams_and_words():
    toks = tokenize("鬧鐘 T-Light")
    assert {"闹", "钟", "闹钟", "t", "light", "tlight"} <= set(toks)  # matching keys are in Simplified


def test_query_language():
    assert query_language("熱水袋") == "zh"
    assert query_language("hot water bottle") == "en"
    assert query_language("retrospot 便當盒") == "mixed"
    assert query_language("８５１２３Ａ") == "en"


def test_translate_title_examples():
    assert translate_title("WHITE HANGING HEART T-LIGHT HOLDER")[0] == "白色吊掛愛心燭台"
    zh, cov = translate_title("PACK OF 72 RETROSPOT CAKE CASES")
    assert zh == "復古圓點蛋糕紙杯 72入" and cov == 1.0
    zh, cov = translate_title("LUNCH BAG SPACEBOY DESIGN")
    assert "SPACEBOY" in zh and "午餐袋" in zh  # design names stay in English on purpose


def test_glossary_has_no_conflicts_and_is_traditional():
    g = glossary()
    assert len(g) > 500
    # A shopper typing any glossary term in Simplified must hit the same matching key as the Traditional title.
    changed = [v for v in g.values() if normalize(to_simplified(v)) != normalize(v)]
    assert changed == []
