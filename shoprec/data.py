"""Download UCI Online Retail II, verify its SHA-256, and build the two tables everything else uses.

* ``transactions.parquet``: one row per (invoice, customer, item) purchase line, identified customers only.
* ``catalog.parquet``: one row per product (StockCode) with its canonical English title and median price.

Run ``python -m shoprec.data``. The cleaning rules are listed in docs/DATASET_CARD.md, with the row counts each one removes
(written to results/data_summary.json).
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import zipfile
from typing import Any

import pandas as pd

from shoprec import config as C

PRODUCT_CODE = re.compile(r"^\d{5}[A-Z]{0,2}$")  # real products; POST, DOT, M, BANK CHARGES, gift vouchers etc. are not


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    C.RAW.mkdir(parents=True, exist_ok=True)
    zpath = C.RAW / C.ZIP_NAME
    if not zpath.exists():
        print(f"downloading {C.UCI_URL}")
        urllib.request.urlretrieve(C.UCI_URL, zpath)  # noqa: S310 (fixed https URL)
    got = sha256(zpath)
    if got != C.ZIP_SHA256:
        raise RuntimeError(f"SHA-256 mismatch for {zpath}: {got} != {C.ZIP_SHA256}")
    if not (C.RAW / C.XLSX_NAME).exists():
        with zipfile.ZipFile(zpath) as z:
            z.extract(C.XLSX_NAME, C.RAW)


def load_raw() -> pd.DataFrame:
    """Both sheets, with the overlapping days (1-9 Dec 2010 appear in both) taken from the second sheet only."""
    cache = C.RAW / "raw_lines.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    sheets = pd.read_excel(C.RAW / C.XLSX_NAME, sheet_name=None, engine="openpyxl", dtype={"Invoice": str, "StockCode": str, "Description": str})
    a, b = list(sheets.values())
    a = a[a["InvoiceDate"] < b["InvoiceDate"].min()]
    raw = pd.concat([a, b], ignore_index=True)
    raw.columns = ["invoice", "stock_code", "description", "quantity", "ts", "price", "customer_id", "country"]
    raw.to_parquet(cache, index=False)
    return raw


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    log: dict[str, Any] = {"raw_lines": len(raw)}
    df = raw.copy()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["invoice"] = df["invoice"].astype(str)

    steps = [
        ("cancellations (invoice starts with C)", ~df["invoice"].str.startswith("C")),
        ("non-positive quantity", df["quantity"] > 0),
        ("non-positive price", df["price"] > 0),
        ("non-product codes (postage, fees, vouchers, tests)", df["stock_code"].str.match(PRODUCT_CODE)),
    ]
    for name, mask in steps:
        before = len(df)
        df = df[mask.reindex(df.index, fill_value=False)]
        log[f"removed: {name}"] = before - len(df)

    # Catalog from every valid sale (guest checkouts included): most frequent description per code, median price.
    desc = df.dropna(subset=["description"]).assign(description=lambda d: d["description"].str.strip().str.upper())
    desc = desc[desc["description"].str.len() > 3]
    title = desc.groupby("stock_code")["description"].agg(lambda s: s.value_counts().index[0])
    price = df.groupby("stock_code")["price"].median()
    first_seen = df.groupby("stock_code")["ts"].min()
    catalog = pd.DataFrame({"title_en": title, "price": price, "first_seen": first_seen}).dropna(subset=["title_en"])
    catalog = catalog.reset_index().rename(columns={"index": "stock_code"}).sort_values("stock_code").reset_index(drop=True)
    catalog["item_idx"] = range(len(catalog))

    before = len(df)
    df = df.dropna(subset=["customer_id"])
    log["removed: guest checkouts (no customer id)"] = before - len(df)
    before = len(df)
    df = df[df["stock_code"].isin(catalog["stock_code"])]
    log["removed: codes without a usable description"] = before - len(df)
    before = len(df)
    df = df.drop_duplicates(subset=["invoice", "stock_code", "quantity", "price", "customer_id"])
    log["removed: exact duplicate lines"] = before - len(df)

    df["customer_id"] = df["customer_id"].astype(int)
    tx = df[["invoice", "customer_id", "stock_code", "quantity", "price", "ts", "country"]].sort_values("ts").reset_index(drop=True)
    log["clean_lines"] = len(tx)
    log["customers"] = int(tx["customer_id"].nunique())
    log["items_in_catalog"] = len(catalog)
    log["items_bought_by_customers"] = int(tx["stock_code"].nunique())
    log["invoices"] = int(tx["invoice"].nunique())
    log["first_ts"] = str(tx["ts"].min())
    log["last_ts"] = str(tx["ts"].max())
    return tx, catalog, log


def build() -> dict:
    download()
    raw = load_raw()
    tx, catalog, log = clean(raw)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    tx.to_parquet(C.PROCESSED / "transactions.parquet", index=False)
    catalog.to_parquet(C.PROCESSED / "catalog.parquet", index=False)
    log["zip_sha256"] = C.ZIP_SHA256
    log["xlsx_sha256"] = sha256(C.RAW / C.XLSX_NAME)
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "data_summary.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return log


def load_transactions() -> pd.DataFrame:
    return pd.read_parquet(C.PROCESSED / "transactions.parquet")


def load_catalog() -> pd.DataFrame:
    return pd.read_parquet(C.PROCESSED / "catalog.parquet")


def ensure() -> None:
    if not (C.PROCESSED / "transactions.parquet").exists():
        build()


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, ensure_ascii=False))
