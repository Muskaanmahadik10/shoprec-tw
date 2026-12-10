"""Locust load test: a mix of /recommend (known and cold-start customers) and /search (the labelled query set)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from locust import HttpUser, between, task

ROOT = Path(__file__).resolve().parent.parent
QUERIES = [json.loads(line)["q"] for line in (ROOT / "data" / "queries" / "search_queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
CUSTOMERS = [int(u) for u in json.loads((ROOT / "results" / "recsys_test_predictions_sample.json").read_text(encoding="utf-8"))]


class Shopper(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(3)
    def recommend(self) -> None:
        cid = random.choice(CUSTOMERS) if random.random() < 0.9 else random.randint(90000, 99999)
        self.client.post("/recommend", json={"customer_id": cid, "k": 20}, name="/recommend")

    @task(3)
    def search(self) -> None:
        self.client.get("/search", params={"q": random.choice(QUERIES), "k": 10}, name="/search")
