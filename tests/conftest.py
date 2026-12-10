from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shoprec import config as C


def synthetic(seed: int = 0, n_users: int = 80, n_items: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Small transaction log with three item clusters that are bought together, spread over 2011."""
    rng = np.random.default_rng(seed)
    codes = [f"{10000 + i}" for i in range(n_items)]
    clusters = [codes[i::3] for i in range(3)]
    rows = []
    start = pd.Timestamp("2011-01-03")
    for u in range(n_users):
        cl = clusters[u % 3]
        for inv in range(rng.integers(2, 8)):
            ts = start + pd.Timedelta(days=int(rng.integers(0, 330)), hours=int(rng.integers(8, 18)))
            for code in rng.choice(cl, size=rng.integers(1, 4), replace=False):
                rows.append(
                    (
                        f"{u}-{inv}",
                        20000 + u,
                        code,
                        int(rng.integers(1, 12)),
                        float(rng.choice([0.85, 1.25, 2.95, 4.95])),
                        ts,
                        "United Kingdom" if u % 4 else "France",
                    )
                )
    tx = pd.DataFrame(rows, columns=["invoice", "customer_id", "stock_code", "quantity", "price", "ts", "country"]).sort_values("ts").reset_index(drop=True)
    cat = pd.DataFrame(
        {
            "stock_code": codes,
            "title_en": [f"RED HEART BAG {i}" if i % 3 == 0 else (f"BLUE STAR MUG {i}" if i % 3 == 1 else f"PINK ALARM CLOCK {i}") for i in range(n_items)],
            "price": 1.0,
        }
    )
    cat["first_seen"] = cat["stock_code"].map(tx.groupby("stock_code")["ts"].min())
    cat["item_idx"] = range(n_items)
    return tx, cat


@pytest.fixture(scope="session")
def synth() -> tuple[pd.DataFrame, pd.DataFrame]:
    return synthetic()


def real_data_available() -> bool:
    return (C.PROCESSED / "transactions.parquet").exists() and (C.PROCESSED / "catalog.parquet").exists()


def dense_model_available() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return try_to_load_from_cache("intfloat/multilingual-e5-small", "config.json") not in (None,) and isinstance(
            try_to_load_from_cache("intfloat/multilingual-e5-small", "config.json"), str
        )
    except Exception:  # noqa: BLE001
        return False


needs_data = pytest.mark.skipif(not real_data_available(), reason="run `python -m shoprec.data` first")
needs_dense = pytest.mark.skipif(not (real_data_available() and dense_model_available()), reason="multilingual-e5-small not in the local Hugging Face cache")
