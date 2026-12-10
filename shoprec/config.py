"""Paths, time cutoffs and seeds. Everything that decides an experiment lives here, so it is logged with the results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
QUERIES = DATA / "queries"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

# UCI Online Retail II (CC BY 4.0). SHA-256 values recorded on download (10 Dec 2026) and checked on every run.
UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ZIP_NAME = "online_retail_ii.zip"
ZIP_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
XLSX_NAME = "online_retail_II.xlsx"

# ---- Forward-in-time protocol -------------------------------------------------------------------------------
# Each "fold" is a cutoff t: models see only invoices with InvoiceDate < t; labels are the items a customer buys in
# [t, t + HORIZON). Tuning uses the validation cutoffs only; TEST_CUTOFF is evaluated once, at the end.
HORIZON_DAYS = 28
BACKTEST_CUTOFFS = [pd.Timestamp(d) for d in ("2011-05-12", "2011-06-09", "2011-07-07", "2011-08-04", "2011-09-01", "2011-09-29")]
RANKER_TRAIN_CUTOFFS = [pd.Timestamp(d) for d in ("2011-08-04", "2011-09-01")]  # LambdaRank training groups
VALID_CUTOFF = pd.Timestamp("2011-09-29")  # model / hyper-parameter selection
TEST_CUTOFF = pd.Timestamp("2011-11-10")  # touched once; 30 days of labels to the end of the data (2011-12-09)
# The final ranker is refit on the same pattern shifted forward: its last label window ends exactly at TEST_CUTOFF.
FINAL_RANKER_TRAIN_CUTOFFS = [pd.Timestamp(d) for d in ("2011-09-01", "2011-09-29", "2011-10-13")]
TEST_HORIZON_DAYS = 30

K = 20  # recommendation list length (a home-page carousel)
N_CANDIDATES = 200  # retrieval depth handed to the ranker
SEEDS = [0, 1, 2, 3, 4]
BOOTSTRAP = 1000
