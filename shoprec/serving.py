"""Load the evaluated models and answer one request at a time (used by the API, the load test and the parity tests).

Versioning: the served recommender is the model scored on the test fold (state as of TEST_CUTOFF, seed 0). Its
version string is the cutoff plus the SHA-256 prefix of the ranker file, returned in every response.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property

import lightgbm as lgb
import pandas as pd

from shoprec import config as C
from shoprec import data as D
from shoprec.recsys import RecState, candidates_and_features, rank_with
from shoprec.search import DenseEncoder, SearchIndex, build_catalog_docs


@dataclass
class Recommender:
    state: RecState
    booster: lgb.Booster
    version: str

    @classmethod
    def load(cls) -> Recommender:
        import joblib

        state = joblib.load(C.MODELS / "rec_state.joblib")
        path = C.MODELS / "ranker.txt"
        booster = lgb.Booster(model_file=str(path))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        return cls(state, booster, f"two_stage@{state.cutoff.date()}#{digest}")

    @cached_property
    def _popular(self) -> list[str]:
        return self.state.popularity_list(50)

    def recommend(self, customer_id: int, k: int = C.K) -> tuple[list[str], str]:
        """Return (stock codes, strategy). Unknown customers get the popularity list (cold start)."""
        if not self.state.known(customer_id):
            return self._popular[:k], "cold_start_popularity"
        feats = candidates_and_features(self.state, [int(customer_id)])
        recs = rank_with(self.booster, feats, k)
        return recs.get(int(customer_id), []), "two_stage"


def load_search(encoder: DenseEncoder | None = None) -> SearchIndex:
    tuned = json.loads((C.RESULTS / "search.json").read_text(encoding="utf-8"))["tuned"]
    docs = build_catalog_docs(D.load_catalog())
    enc = encoder or DenseEncoder()
    return SearchIndex(
        docs, encoder=enc, alpha=float(tuned["alpha"] if tuned["alpha"] is not None else 0.5), tau=float(tuned["tau"]), fusion=str(tuned["fusion"])
    )


_CARDS: dict[int, dict[str, dict]] = {}


def product_cards(codes: list[str], docs: pd.DataFrame) -> list[dict]:
    """Product cards for the response; the lookup table is built once per catalog object."""
    table = _CARDS.get(id(docs))
    if table is None:
        table = {
            str(c): {"stock_code": str(c), "title_en": str(e), "title_zh": str(z), "price_gbp": round(float(p), 2)}
            for c, e, z, p in zip(docs["stock_code"], docs["title_en"], docs["title_zh"], docs["price"], strict=True)
        }
        _CARDS.clear()
        _CARDS[id(docs)] = table
    return [table[c] for c in codes]
