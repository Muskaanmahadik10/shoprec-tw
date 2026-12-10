"""Recommendation experiment: tune on the validation fold, then the test fold once, plus backtest, ablations, decay.

Writes results/recsys.json. Protocol (all cutoffs in shoprec/config.py):

1. ``tune``: ALS / EASE / item-kNN hyper-parameters chosen by Recall@20 on VALID_CUTOFF; the ranker's number of trees
   chosen by early stopping on the VALID_CUTOFF frame (ranker trained on RANKER_TRAIN_CUTOFFS).
2. ``test``: every rung of the baseline ladder fitted as of TEST_CUTOFF, 5 seeds, scored on the following 30 days.
3. ``backtest``: the same recipe re-run at six earlier monthly cutoffs (Meesho-style), lift over popularity per month.
4. ``decay``: a ranker frozen at the first backtest cutoff vs re-trained every month; feature PSI over time.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pandas as pd

from shoprec import config as C
from shoprec import data as D
from shoprec.drift import psi
from shoprec.metrics import ap_at_k, bootstrap_ci, hit_at_k, ndcg_at_k, paired_bootstrap, recall_at_k, relative_lift
from shoprec.recsys import (
    FEATURE_GROUPS,
    FEATURES,
    ITEM_FEATURES,
    RecParams,
    RecState,
    candidates_and_features,
    fit_ranker,
    make_fold,
    rank_with,
    top_k_from_scores,
    training_frame,
)

K = C.K
DAY = pd.Timedelta(days=1)
LADDER = ["popularity", "item_knn", "ease", "als", "two_stage"]
LADDER_LABEL = {
    "popularity": "1. Popularity (last 28 days)",
    "item_knn": "2. Item-kNN co-purchase (heuristic)",
    "ease": "3. EASE (linear item-item)",
    "als": "4. ALS matrix factorisation",
    "two_stage": "5. Two-stage: candidates -> LightGBM LambdaRank",
}


def per_user(recs: dict[int, list[str]], labels: dict[int, set[str]], users: list[int]) -> dict[str, np.ndarray]:
    return {
        "recall": np.array([recall_at_k(recs[u], labels[u], K) for u in users]),
        "ndcg": np.array([ndcg_at_k(recs[u], labels[u], K) for u in users]),
        "map": np.array([ap_at_k(recs[u], labels[u], K) for u in users]),
        "hit": np.array([hit_at_k(recs[u], labels[u], K) for u in users]),
    }


def list_stats(recs: dict[int, list[str]], state: RecState) -> dict[str, float]:
    """Catalog coverage and popularity bias of the recommended lists."""
    items = [i for r in recs.values() for i in r]
    n_avail = int(state.available.sum())
    pop = pd.Series(state.item_tab["i_pop_365d"].to_numpy(), index=state.codes)
    avail_pop = pop[state.available]
    pct = avail_pop.rank(pct=True)
    rec_pct = pct.reindex(items).to_numpy()
    counts = pd.Series(items).value_counts().to_numpy(float)
    full = np.concatenate([counts, np.zeros(n_avail - len(counts))]) if n_avail > len(counts) else counts
    full = np.sort(full)
    gini = float(1 - 2 * np.sum(np.cumsum(full) / full.sum()) / len(full) + 1 / len(full)) if full.sum() > 0 else float("nan")
    return {
        "coverage": len(set(items)) / n_avail,
        "mean_pop_percentile": float(np.nanmean(rec_pct)),
        "exposure_gini": gini,
        "share_in_top10pct_popular": float(np.nanmean(rec_pct >= 0.9)),
    }


def ladder_recs(
    state: RecState, users: list[int], booster=None, n_trees: int | None = None, feats_df: pd.DataFrame | None = None
) -> dict[str, dict[int, list[str]]]:
    out = {
        "popularity": top_k_from_scores(state, users, "pop", K),
        "item_knn": top_k_from_scores(state, users, "knn", K),
        "ease": top_k_from_scores(state, users, "ease", K),
        "als": top_k_from_scores(state, users, "als", K),
    }
    if booster is not None:
        df = feats_df if feats_df is not None else candidates_and_features(state, users)
        r = rank_with(booster, df, K)
        out["two_stage"] = {u: r.get(u, []) for u in users}
    return out


# ---- 1. tuning on the validation fold ---------------------------------------------------------------------------
def tune(tx: pd.DataFrame, cat: pd.DataFrame, log: list) -> tuple[RecParams, int, dict]:
    fold = make_fold(tx, C.VALID_CUTOFF)
    users = sorted(fold.labels)
    t0 = time.time()

    def rec(state: RecState, g: str) -> float:
        r = top_k_from_scores(state, users, g, K)
        return float(np.nanmean([recall_at_k(r[u], fold.labels[u], K) for u in users]))

    grid: dict[str, list] = {"als": [], "ease": [], "knn": []}
    best_als, best_v = None, -1.0
    for f in (32, 64, 128):
        for reg in (0.01, 0.1):
            for a in (2.0, 10.0, 40.0):
                p = RecParams(als_factors=f, als_reg=reg, als_alpha=a)
                st = RecState.fit(tx, cat, C.VALID_CUTOFF, p, seed=0, components=("als",))
                v = rec(st, "als")
                grid["als"].append({"factors": f, "reg": reg, "alpha": a, "valid_recall20": v})
                if v > best_v:
                    best_v, best_als = v, (f, reg, a)
    best_ease, best_e = None, -1.0
    for lam in (50.0, 200.0, 500.0, 1000.0, 3000.0):
        st = RecState.fit(tx, cat, C.VALID_CUTOFF, RecParams(ease_lambda=lam), seed=0, components=("ease",))
        v = rec(st, "ease")
        grid["ease"].append({"lambda": lam, "valid_recall20": v})
        if v > best_e:
            best_e, best_ease = v, lam
    best_knn, best_k = None, -1.0
    for nb in (20, 100, 400):
        st = RecState.fit(tx, cat, C.VALID_CUTOFF, RecParams(knn_neighbours=nb), seed=0, components=("knn",))
        v = rec(st, "knn")
        grid["knn"].append({"neighbours": nb, "valid_recall20": v})
        if v > best_k:
            best_k, best_knn = v, nb
    assert best_als is not None and best_ease is not None and best_knn is not None
    params = RecParams(als_factors=best_als[0], als_reg=best_als[1], als_alpha=best_als[2], ease_lambda=best_ease, knn_neighbours=best_knn)
    log.append(f"tuned generators in {time.time() - t0:.0f}s: {params}")

    t0 = time.time()
    train = pd.concat([training_frame(tx, cat, c, params, seed=0) for c in C.RANKER_TRAIN_CUTOFFS], ignore_index=True)
    valid = training_frame(tx, cat, C.VALID_CUTOFF, params, seed=0, max_users=None)
    _, best_iter = fit_ranker(train, seed=0, n_trees=1000, valid=valid)
    n_trees = max(best_iter, 50)
    log.append(f"ranker early-stopped at {best_iter} trees (used {n_trees}, floor 50) in {time.time() - t0:.0f}s")
    return params, n_trees, grid


# ---- 2. test fold (touched once), 5 seeds -----------------------------------------------------------------------
def summarise(metrics_by_seed: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in ("recall", "ndcg", "map", "hit"):
        seed_means = [float(np.nanmean(d[m])) for d in metrics_by_seed]
        avg = np.nanmean(np.vstack([d[m] for d in metrics_by_seed]), axis=0)
        mean, lo, hi = bootstrap_ci(avg, n=C.BOOTSTRAP)
        out[m] = {"mean": mean, "lo": lo, "hi": hi, "seed_std": float(np.std(seed_means)), "seed_means": seed_means}
    return out


def seed_avg(metrics_by_seed: list[dict[str, np.ndarray]], m: str) -> np.ndarray:
    return np.nanmean(np.vstack([d[m] for d in metrics_by_seed]), axis=0)


def test(tx: pd.DataFrame, cat: pd.DataFrame, params: RecParams, n_trees: int, log: list) -> tuple[dict, dict]:
    fold = make_fold(tx, C.TEST_CUTOFF, C.TEST_HORIZON_DAYS)
    users = sorted(fold.labels)
    per_model: dict[str, list[dict[str, np.ndarray]]] = {m: [] for m in LADDER}
    stats: dict[str, list[dict]] = {m: [] for m in LADDER}
    cand_recall = []
    keep: dict[str, Any] = {}
    for seed in C.SEEDS:
        t0 = time.time()
        state = RecState.fit(tx, cat, C.TEST_CUTOFF, params, seed=seed)
        train = pd.concat([training_frame(tx, cat, c, params, seed=seed) for c in C.FINAL_RANKER_TRAIN_CUTOFFS], ignore_index=True)
        booster, _ = fit_ranker(train, seed=seed, n_trees=n_trees)
        feats = candidates_and_features(state, users)
        lab = [int(i in fold.labels[u]) for u, i in zip(feats["customer_id"], feats["stock_code"], strict=True)]
        cand_recall.append(float(np.mean([s / len(fold.labels[u]) for u, s in zip(*_sum_by(lab, feats["customer_id"].to_numpy()), strict=True)])))
        recs = ladder_recs(state, users, booster, feats_df=feats)
        for m in LADDER:
            per_model[m].append(per_user(recs[m], fold.labels, users))
            stats[m].append(list_stats(recs[m], state))
        if seed == C.SEEDS[0]:
            keep = {"state": state, "booster": booster, "train": train, "feats": feats, "recs": recs}
        log.append(f"test seed {seed}: {time.time() - t0:.0f}s")

    res: dict[str, Any] = {
        "cutoff": str(C.TEST_CUTOFF.date()),
        "horizon_days": C.TEST_HORIZON_DAYS,
        "n_users": len(users),
        "n_cold_users": len(fold.cold_users),
        "label_pairs": fold.total_pairs,
        "unreachable_pairs": fold.unreachable_pairs,
        "candidate_recall": {"mean": float(np.mean(cand_recall)), "per_seed": cand_recall, "n_candidates_per_user": float(len(keep["feats"]) / len(users))},
        "ladder": {},
    }
    for m in LADDER:
        res["ladder"][m] = {"label": LADDER_LABEL[m], **summarise(per_model[m]), **{k: float(np.mean([s[k] for s in stats[m]])) for k in stats[m][0]}}

    # Paired comparisons on seed-averaged per-user metrics (same users).
    comps = {}
    for a, b in (
        ("two_stage", "popularity"),
        ("two_stage", "als"),
        ("two_stage", "ease"),
        ("ease", "als"),
        ("als", "item_knn"),
        ("item_knn", "popularity"),
        ("ease", "popularity"),
    ):
        comps[f"{a}_vs_{b}"] = {m: paired_bootstrap(seed_avg(per_model[a], m), seed_avg(per_model[b], m), n=C.BOOTSTRAP) for m in ("recall", "ndcg")}
    res["comparisons"] = comps
    res["lift_vs_popularity"] = {
        m: {met: relative_lift(seed_avg(per_model[m], met), seed_avg(per_model["popularity"], met), n=C.BOOTSTRAP) for met in ("recall", "ndcg", "hit")}
        for m in LADDER
        if m != "popularity"
    }

    # Slices: user activity, new-arrival items, cold-start users.
    st = keep["state"]
    n_inv = st.user_tab.loc[users, "u_n_invoices"].to_numpy()
    seg = np.where(n_inv <= 2, "light (1-2 orders)", np.where(n_inv <= 9, "medium (3-9 orders)", "heavy (10+ orders)"))
    slices: dict[str, Any] = {"user_activity": {}}
    for s in ("light (1-2 orders)", "medium (3-9 orders)", "heavy (10+ orders)"):
        mask = seg == s
        slices["user_activity"][s] = {"n": int(mask.sum()), **{m: _ci(seed_avg(per_model[m], "recall")[mask]) for m in LADDER}}
    age = pd.Series(st.item_tab["i_age_days"].to_numpy(), index=st.codes)
    new_items = set(age[(age >= 0) & (age < 30)].index)
    slices["new_arrival_items"] = _item_slice(keep["recs"], fold.labels, users, new_items)
    pop_list = st.popularity_list(K)
    cold = fold.cold_users
    slices["cold_start_users"] = {
        "n": len(cold),
        "note": "no purchase history: every model falls back to the popularity list",
        "popularity_recall": _ci(np.array([recall_at_k(pop_list, v, K) for v in cold.values()])),
    }
    res["slices"] = slices
    return res, keep


def _unseen(state: RecState, user: int, ranked: list[str], k: int) -> list[str]:
    seen = set(state.codes[state.X[state.user_index[int(user)]].indices])
    return [i for i in ranked if i not in seen][:k]


def _sum_by(values: list[int], keys: np.ndarray) -> tuple[list[int], list[int]]:
    s = pd.Series(values).groupby(keys).sum()
    return [int(str(k)) for k in s.index], [int(v) for v in s.to_numpy()]


def _ci(x: np.ndarray) -> dict:
    m, lo, hi = bootstrap_ci(x, n=C.BOOTSTRAP)
    return {"mean": m, "lo": lo, "hi": hi}


def _item_slice(recs: dict[str, dict[int, list[str]]], labels: dict[int, set[str]], users: list[int], items: set[str]) -> dict:
    """Share of the (user, item) label pairs with a new-arrival item that each model put in the user's top 20."""
    pairs = [(u, i) for u in users for i in labels[u] if i in items]
    out: dict[str, Any] = {"n_pairs": len(pairs), "share_of_all_pairs": len(pairs) / sum(len(labels[u]) for u in users)}
    for m, r in recs.items():
        out[m] = float(np.mean([i in set(r[u]) for u, i in pairs])) if pairs else float("nan")
    return out


# ---- ablations (seed 0, paired against the full two-stage model) --------------------------------------------------
def ablations(tx: pd.DataFrame, cat: pd.DataFrame, params: RecParams, n_trees: int, keep: dict, log: list) -> dict:
    fold = make_fold(tx, C.TEST_CUTOFF, C.TEST_HORIZON_DAYS)
    users = sorted(fold.labels)
    base = per_user(keep["recs"]["two_stage"], fold.labels, users)
    out = {}
    for group, cols in FEATURE_GROUPS.items():
        feats = [f for f in FEATURES if f not in cols]
        booster, _ = fit_ranker(keep["train"], seed=0, n_trees=n_trees, features=feats)
        r = rank_with(booster, keep["feats"], K, features=feats)
        pu = per_user({u: r.get(u, []) for u in users}, fold.labels, users)
        out[f"without feature group: {group}"] = {
            "recall": float(np.nanmean(pu["recall"])),
            "delta": paired_bootstrap(pu["recall"], base["recall"], n=C.BOOTSTRAP),
        }
    # Candidate generators: ALS-only retrieval, and no ALS in retrieval (features kept).
    for name, gens in (("ALS candidates only", ("als",)), ("no ALS candidates", ("ease", "knn", "pop"))):
        p2 = replace(params, use_generators=gens)
        st = replace(keep["state"], params=p2)
        df = candidates_and_features(st, users)
        r = rank_with(keep["booster"], df, K)
        pu = per_user({u: r.get(u, []) for u in users}, fold.labels, users)
        out[f"retrieval: {name}"] = {"recall": float(np.nanmean(pu["recall"])), "delta": paired_bootstrap(pu["recall"], base["recall"], n=C.BOOTSTRAP)}
    log.append("ablations done")
    return out


# ---- 3. backtest through time + 4. decay / drift ------------------------------------------------------------------
def backtest(tx: pd.DataFrame, cat: pd.DataFrame, params: RecParams, n_trees: int, log: list) -> tuple[list[dict], dict]:
    rows = []
    frozen = None
    frozen_pop: list[str] | None = None
    first_train_feats = None
    decay = []
    for c in C.BACKTEST_CUTOFFS:
        t0 = time.time()
        fold = make_fold(tx, c)
        users = sorted(fold.labels)
        state = RecState.fit(tx, cat, c, params, seed=0)
        train = pd.concat([training_frame(tx, cat, c - 56 * DAY, params, 0), training_frame(tx, cat, c - 28 * DAY, params, 0)], ignore_index=True)
        booster, _ = fit_ranker(train, seed=0, n_trees=n_trees)
        feats = candidates_and_features(state, users)
        recs = ladder_recs(state, users, booster, feats_df=feats)
        pu = {m: per_user(recs[m], fold.labels, users) for m in LADDER}
        row: dict[str, Any] = {"cutoff": str(c.date()), "n_users": len(users)}
        for m in LADDER:
            row[m] = float(np.nanmean(pu[m]["recall"]))
        row["lift_two_stage_vs_pop"] = relative_lift(pu["two_stage"]["recall"], pu["popularity"]["recall"], n=C.BOOTSTRAP)
        row["lift_als_vs_pop"] = relative_lift(pu["als"]["recall"], pu["popularity"]["recall"], n=C.BOOTSTRAP)
        if frozen is None:
            frozen, frozen_pop, first_train_feats = booster, state.popularity_list(500), train
        fr = rank_with(frozen, feats, K)
        frozen_recall = float(np.nanmean([recall_at_k(fr.get(u, []), fold.labels[u], K) for u in users]))
        assert frozen_pop is not None
        # The frozen list gets the same per-customer filter as every other model: never previously bought.
        frozen_pop_recall = float(np.nanmean([recall_at_k(_unseen(state, u, frozen_pop, K), fold.labels[u], K) for u in users]))
        assert first_train_feats is not None
        decay.append(
            {
                "cutoff": str(c.date()),
                "two_stage_retrained": row["two_stage"],
                "two_stage_frozen_ranker": frozen_recall,
                "popularity_refreshed": row["popularity"],
                "popularity_frozen_list": frozen_pop_recall,
                "psi": {
                    f: psi(first_train_feats[f].to_numpy(), feats[f].to_numpy())
                    for f in ITEM_FEATURES + ["als_score", "ease_score", "knn_score", "u_days_since_last", "u_n_invoices"]
                },
            }
        )
        rows.append(row)
        log.append(f"backtest {c.date()}: {time.time() - t0:.0f}s")
    return rows, {"months": decay}


def main(smoke: bool = False) -> dict:
    D.ensure()
    tx, cat = D.load_transactions(), D.load_catalog()
    log: list[str] = []
    t0 = time.time()
    if smoke:  # CI: a small real-data run that exercises every code path quickly (not reported anywhere)
        params, n_trees = RecParams(als_factors=16, als_iters=3, n_als=30, n_ease=20, n_knn=20, n_pop=20), 20
        old = (C.SEEDS, C.BACKTEST_CUTOFFS)
        C.SEEDS, C.BACKTEST_CUTOFFS = [0], C.BACKTEST_CUTOFFS[-1:]
        try:
            res, keep = test(tx, cat, params, n_trees, log)
            res["backtest"], res["decay"] = backtest(tx, cat, params, n_trees, log)
        finally:
            C.SEEDS, C.BACKTEST_CUTOFFS = old
        return res
    params, n_trees, grid = tune(tx, cat, log)
    res, keep = test(tx, cat, params, n_trees, log)
    res["ablations"] = ablations(tx, cat, params, n_trees, keep, log)
    res["backtest"], res["decay"] = backtest(tx, cat, params, n_trees, log)
    imp = keep["booster"].feature_importance("gain")
    res["feature_importance_gain"] = dict(sorted(zip(FEATURES, (imp / imp.sum()).round(4).tolist(), strict=True), key=lambda kv: -kv[1]))
    res["params"] = asdict(params) | {"n_trees": n_trees, "seeds": C.SEEDS, "k": K}
    res["tuning_grid"] = grid
    res["protocol"] = {
        "valid_cutoff": str(C.VALID_CUTOFF.date()),
        "ranker_train_cutoffs_for_tuning": [str(c.date()) for c in C.RANKER_TRAIN_CUTOFFS],
        "final_ranker_train_cutoffs": [str(c.date()) for c in C.FINAL_RANKER_TRAIN_CUTOFFS],
        "test_cutoff": str(C.TEST_CUTOFF.date()),
        "backtest_cutoffs": [str(c.date()) for c in C.BACKTEST_CUTOFFS],
        "horizon_days": C.HORIZON_DAYS,
    }
    res["log"] = log
    res["runtime_s"] = round(time.time() - t0, 1)
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "recsys.json").write_text(json.dumps(res, indent=2, default=_json), encoding="utf-8")
    _save_serving(keep, params, n_trees)
    return res


def _json(o: Any) -> Any:
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _save_serving(keep: dict, params: RecParams, n_trees: int) -> None:
    """The served model IS the evaluated test model (seed 0, as of TEST_CUTOFF): saved with its test predictions."""
    import joblib

    C.MODELS.mkdir(exist_ok=True)
    joblib.dump(keep["state"], C.MODELS / "rec_state.joblib", compress=3)
    keep["booster"].save_model(str(C.MODELS / "ranker.txt"))
    sample = sorted(keep["recs"]["two_stage"])[:200]
    (C.RESULTS / "recsys_test_predictions_sample.json").write_text(
        json.dumps({str(u): keep["recs"]["two_stage"][u] for u in sample}, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    import sys

    out = main(smoke="--smoke" in sys.argv)
    print(json.dumps({m: round(v["recall"]["mean"], 4) for m, v in out["ladder"].items()}, indent=1))
