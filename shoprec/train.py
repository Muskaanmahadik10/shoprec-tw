"""Rebuild the serving artifacts from the recipe recorded in results/recsys.json (used by Docker and by a fresh clone).

It refits exactly the evaluated test model (state as of TEST_CUTOFF, seed 0, ranker on FINAL_RANKER_TRAIN_CUTOFFS
with the tuned number of trees), saves it to models/, pre-computes the catalog embeddings, and checks the refit
against the experiment's saved test predictions (results/recsys_test_predictions_sample.json).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from shoprec import config as C
from shoprec import data as D
from shoprec.recsys import RecParams, RecState, candidates_and_features, fit_ranker, rank_with, training_frame

PARAM_KEYS = ("als_factors", "als_reg", "als_alpha", "als_iters", "ease_lambda", "knn_neighbours", "n_als", "n_ease", "n_knn", "n_pop")


def build() -> float:
    import joblib

    D.ensure()
    tx, cat = D.load_transactions(), D.load_catalog()
    rec = json.loads((C.RESULTS / "recsys.json").read_text(encoding="utf-8"))
    params = RecParams(**{k: rec["params"][k] for k in PARAM_KEYS})
    n_trees = int(rec["params"]["n_trees"])
    state = RecState.fit(tx, cat, C.TEST_CUTOFF, params, seed=0)
    train = pd.concat([training_frame(tx, cat, c, params, seed=0) for c in C.FINAL_RANKER_TRAIN_CUTOFFS], ignore_index=True)
    booster, _ = fit_ranker(train, seed=0, n_trees=n_trees)
    C.MODELS.mkdir(exist_ok=True)
    joblib.dump(state, C.MODELS / "rec_state.joblib", compress=3)
    booster.save_model(str(C.MODELS / "ranker.txt"))

    expected = json.loads((C.RESULTS / "recsys_test_predictions_sample.json").read_text(encoding="utf-8"))
    users = [int(u) for u in expected]
    got = rank_with(booster, candidates_and_features(state, users), C.K)
    overlap = float(np.mean([len(set(got[u]) & set(expected[str(u)])) / max(len(expected[str(u)]), 1) for u in users]))
    print(f"refit vs experiment test predictions: mean top-{C.K} overlap {overlap:.4f} over {len(users)} customers")

    from shoprec.serving import load_search

    load_search()  # downloads the encoder if needed and caches the catalog embeddings in models/
    return overlap


if __name__ == "__main__":
    ov = build()
    if "--check" in sys.argv and ov < 0.9:
        sys.exit(f"refit does not reproduce the evaluated model (overlap {ov:.3f} < 0.9)")
