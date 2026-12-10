"""Rebuild the serving artifacts from the recipe recorded in results/recsys.json (used by Docker and by a fresh clone).

It refits the evaluated test model (state as of TEST_CUTOFF, seed 0, ranker on FINAL_RANKER_TRAIN_CUTOFFS with the
tuned number of trees), saves it to models/ and pre-computes the catalog embeddings.

Check (`--check`): the refit's Recall@20 on the full test month must lie inside the reported 95 % CI. The top-20
overlap with the experiment's saved predictions is printed too. On the machine that ran the experiment it is 1.000;
on another platform it is lower (0.86 in the Linux Docker image), because implicit's float32 ALS training gives
slightly different factors per platform, which changes a few candidates and therefore the ranker's training rows.
EASE, item-kNN, popularity and every other feature are bit-identical across platforms (see docs/ERROR_ANALYSIS.md).
An identity check cannot survive that, so the gate checks quality instead.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from shoprec import config as C
from shoprec import data as D
from shoprec.recsys import RecParams, RecState, candidates_and_features, fit_ranker, make_fold, rank_with, training_frame
from shoprec.recsys_eval import per_user

PARAM_KEYS = ("als_factors", "als_reg", "als_alpha", "als_iters", "ease_lambda", "knn_neighbours", "n_als", "n_ease", "n_knn", "n_pop")


def build() -> tuple[float, float, dict]:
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

    fold = make_fold(tx, C.TEST_CUTOFF, C.TEST_HORIZON_DAYS)
    test_users = sorted(fold.labels)
    recall = float(per_user(rank_with(booster, candidates_and_features(state, test_users), C.K), fold.labels, test_users)["recall"].mean())
    reported = rec["ladder"]["two_stage"]["recall"]
    print(f"refit Recall@{C.K} on the test month: {recall:.4f} (reported {reported['mean']:.4f}, 95 % CI [{reported['lo']:.4f}, {reported['hi']:.4f}])")

    from shoprec.serving import load_search

    load_search()  # downloads the encoder if needed and caches the catalog embeddings in models/
    return overlap, recall, reported


if __name__ == "__main__":
    ov, rc, rep = build()
    if "--check" in sys.argv and not rep["lo"] <= rc <= rep["hi"]:
        sys.exit(f"refit Recall@{C.K} {rc:.4f} is outside the reported 95 % CI [{rep['lo']:.4f}, {rep['hi']:.4f}]")
