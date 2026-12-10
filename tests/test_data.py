"""Data contract (pandera) on the processed tables, checksums, query-set integrity and the time-split audit."""

from __future__ import annotations

import json

import pandas as pd
import pandera.pandas as pa
import pytest

from shoprec import config as C
from shoprec.data import PRODUCT_CODE
from tests.conftest import needs_data

TX_SCHEMA = pa.DataFrameSchema(
    {
        "invoice": pa.Column(str, pa.Check.str_matches(r"^\d{6}$")),  # cancellations ('C...') removed
        "customer_id": pa.Column(int, pa.Check.in_range(12000, 19000)),
        "stock_code": pa.Column(str, pa.Check.str_matches(PRODUCT_CODE.pattern)),
        "quantity": pa.Column(int, pa.Check.gt(0)),
        "price": pa.Column(float, pa.Check.in_range(0, 20000, include_min=False)),
        "ts": pa.Column("datetime64[ns]", pa.Check.in_range(pd.Timestamp("2009-12-01"), pd.Timestamp("2011-12-10"))),
        "country": pa.Column(str),
    },
    strict=True,
    coerce=False,
)

CAT_SCHEMA = pa.DataFrameSchema(
    {
        "stock_code": pa.Column(str, unique=True),
        "title_en": pa.Column(str, pa.Check.str_length(4, 60)),
        "price": pa.Column(float, pa.Check.gt(0)),
        "first_seen": pa.Column("datetime64[ns]"),
        "item_idx": pa.Column(int, unique=True),
    },
    strict=True,
)


@pytest.fixture(scope="module")
def tx():
    from shoprec import data as D

    return D.load_transactions()


@pytest.fixture(scope="module")
def cat():
    from shoprec import data as D

    return D.load_catalog()


@needs_data
def test_transactions_schema(tx):
    TX_SCHEMA.validate(tx.astype({"ts": "datetime64[ns]"}), lazy=True)


@needs_data
def test_catalog_schema(cat):
    CAT_SCHEMA.validate(cat.astype({"first_seen": "datetime64[ns]"}), lazy=True)


@needs_data
def test_no_duplicate_lines_and_every_code_in_catalog(tx, cat):
    assert not tx.duplicated(subset=["invoice", "stock_code", "quantity", "price", "customer_id"]).any()
    assert set(tx["stock_code"]) <= set(cat["stock_code"])


@needs_data
def test_overlapping_sheet_days_not_double_counted(tx):
    # 1-9 Dec 2010 appears in both Excel sheets; after de-duplication each invoice line appears once.
    dec = tx[(tx["ts"] >= "2010-12-01") & (tx["ts"] < "2010-12-10")]
    assert len(dec) > 0
    assert not dec.duplicated(subset=["invoice", "stock_code", "quantity", "price"]).any()


@needs_data
def test_recorded_checksums_match_config():
    s = json.loads((C.RESULTS / "data_summary.json").read_text(encoding="utf-8"))
    assert s["zip_sha256"] == C.ZIP_SHA256
    from shoprec.data import sha256

    assert sha256(C.RAW / C.ZIP_NAME) == C.ZIP_SHA256


def test_time_protocol_has_no_overlap():
    """Every ranker-training label window ends on or before the cutoff of the fold it is used for."""
    h = pd.Timedelta(days=C.HORIZON_DAYS)
    assert max(C.RANKER_TRAIN_CUTOFFS) + h <= C.VALID_CUTOFF
    assert max(C.FINAL_RANKER_TRAIN_CUTOFFS) + h <= C.TEST_CUTOFF
    assert C.VALID_CUTOFF + h <= C.TEST_CUTOFF
    assert max(C.BACKTEST_CUTOFFS) + h <= C.TEST_CUTOFF  # the backtest never sees the test window


def test_query_set_integrity():
    from shoprec.search_eval import load_queries

    q = load_queries()
    assert q["q"].is_unique
    assert set(q["lang"]) == {"zh", "en", "mixed"}
    assert {"exact", "synonym", "variant", "fullwidth", "simplified", "typo", "mixed", "code", "attribute", "null"} == set(q["type"])
    assert (q.loc[q["type"] == "null", "must"].map(len) == 0).all()
    assert (q.loc[q["type"] != "null", "must"].map(len) > 0).all()


@needs_data
def test_qrels_file_matches_rules():
    """The checked-in qrels.tsv is exactly what the rules produce (labels cannot drift silently)."""
    from shoprec import data as D
    from shoprec.search import build_catalog_docs
    from shoprec.search_eval import QRELS_FILE, label, load_queries

    docs = build_catalog_docs(D.load_catalog())
    qrels = label(load_queries(), docs)
    rows = sorted((qid, docs["stock_code"].iat[i], g) for qid, d in qrels.items() for i, g in d.items())
    on_disk = pd.read_csv(QRELS_FILE, sep="\t", dtype={"stock_code": str})
    assert rows == sorted(on_disk.itertuples(index=False, name=None))
