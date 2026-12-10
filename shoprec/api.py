"""FastAPI service: POST /recommend and GET /search, plus /health. Run: uvicorn shoprec.api:app --port 8000"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from shoprec import __version__
from shoprec.serving import Recommender, load_search, product_cards
from shoprec.text import query_language

STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["rec"] = Recommender.load()
    STATE["search"] = load_search()
    STATE["docs"] = STATE["search"].docs
    STATE["search"].search("warm up 熱水袋")  # load the encoder's weights before the first real request
    yield
    STATE.clear()


app = FastAPI(title="shoprec-tw", version=__version__, lifespan=lifespan)


class RecommendRequest(BaseModel):
    customer_id: int = Field(..., ge=0, description="Customer id from the dataset; unknown ids get the cold-start list")
    k: int = Field(20, ge=1, le=50)


class Product(BaseModel):
    stock_code: str
    title_en: str
    title_zh: str
    price_gbp: float


class RecommendResponse(BaseModel):
    customer_id: int
    strategy: str
    model_version: str
    items: list[Product]
    latency_ms: float


class SearchResponse(BaseModel):
    query: str
    language: str
    mode: str
    items: list[Product]
    zero_result: bool
    latency_ms: float


@app.get("/health")
def health() -> dict:
    if "rec" not in STATE:
        raise HTTPException(503, "models not loaded")
    return {"status": "ok", "recommender": STATE["rec"].version, "search_encoder": STATE["search"].encoder.model_name, "n_products": len(STATE["docs"])}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    t0 = time.perf_counter()
    codes, strategy = STATE["rec"].recommend(req.customer_id, req.k)
    items = [Product(**p) for p in product_cards(codes, STATE["docs"])]
    return RecommendResponse(
        customer_id=req.customer_id, strategy=strategy, model_version=STATE["rec"].version, items=items, latency_ms=(time.perf_counter() - t0) * 1000
    )


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, max_length=100), k: int = Query(10, ge=1, le=50), mode: str = Query("hybrid", pattern="^(hybrid|bm25|dense)$")
) -> SearchResponse:
    t0 = time.perf_counter()
    res = STATE["search"].search(q, k=k, mode=mode)
    codes = [STATE["docs"]["stock_code"].iat[i] for i, _ in res]
    items = [Product(**p) for p in product_cards(codes, STATE["docs"])]
    return SearchResponse(query=q, language=query_language(q), mode=mode, items=items, zero_result=not items, latency_ms=(time.perf_counter() - t0) * 1000)
