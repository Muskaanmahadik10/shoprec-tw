"""Two-stage recommender: candidate retrieval (ALS, EASE, item-kNN, popularity) -> LightGBM LambdaRank.

Everything is fitted *as of a cutoff*: ``RecState.fit(tx, cutoff)`` only ever looks at invoices with ``ts < cutoff``.
The same ``RecState`` + ``build_features`` code produces the training rows, the evaluation rows and the API's rows, so
training and serving cannot disagree (tests/test_parity.py checks it).

Task: for a customer who shops in the next ``horizon`` days, rank the products they have *not bought before* (the
"discover something new" carousel). Repeat purchases are a different product surface (buy-again) and are excluded from
both the candidates and the labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse

from shoprec import config as C

DAY = pd.Timedelta(days=1)

ITEM_FEATURES = ["i_pop_7d", "i_pop_28d", "i_pop_365d", "i_trend", "i_age_days", "i_days_since_sale", "i_price", "i_pop_rank"]
USER_FEATURES = ["u_n_invoices", "u_n_items", "u_days_since_last", "u_days_since_first", "u_lines_per_invoice", "u_invoices_90d", "u_is_uk"]
PAIR_FEATURES = ["als_score", "als_rank", "ease_score", "ease_rank", "knn_score", "knn_rank", "price_ratio"]
FEATURES = PAIR_FEATURES + ITEM_FEATURES + USER_FEATURES
FEATURE_GROUPS = {
    "als": ["als_score", "als_rank"],
    "ease": ["ease_score", "ease_rank"],
    "knn": ["knn_score", "knn_rank"],
    "popularity_trend": ["i_pop_7d", "i_pop_28d", "i_pop_365d", "i_trend", "i_pop_rank"],
    "item_meta": ["i_age_days", "i_days_since_sale", "i_price", "price_ratio"],
    "user": USER_FEATURES,
}


@dataclass
class RecParams:
    als_factors: int = 64
    als_reg: float = 0.05
    als_alpha: float = 10.0
    als_iters: int = 15
    ease_lambda: float = 300.0
    knn_neighbours: int = 100
    n_als: int = 100
    n_ease: int = 50
    n_knn: int = 50
    n_pop: int = 50
    use_generators: tuple[str, ...] = ("als", "ease", "knn", "pop")


@dataclass
class RecState:
    cutoff: pd.Timestamp
    params: RecParams
    seed: int
    codes: np.ndarray  # stock_code per item index (whole catalog)
    available: np.ndarray  # bool per item: first sold before the cutoff
    user_index: dict[int, int]
    X: sparse.csr_matrix  # users x items, number of distinct invoices
    item_tab: pd.DataFrame
    user_tab: pd.DataFrame
    user_factors: np.ndarray = field(repr=False)
    item_factors: np.ndarray = field(repr=False)
    ease_B: np.ndarray = field(repr=False)
    knn_S: sparse.csr_matrix = field(repr=False)
    user_price: np.ndarray = field(repr=False)

    # ---------------------------------------------------------------------------------------------------------------
    @classmethod
    def fit(
        cls,
        tx: pd.DataFrame,
        catalog: pd.DataFrame,
        cutoff: pd.Timestamp,
        params: RecParams | None = None,
        seed: int = 0,
        components: tuple[str, ...] = ("als", "ease", "knn"),
    ) -> RecState:
        p = params or RecParams()
        hist = tx[tx["ts"] < cutoff]
        codes = catalog["stock_code"].to_numpy()
        code_idx = pd.Series(np.arange(len(codes)), index=codes)
        n_items = len(codes)
        first_seen = hist.groupby("stock_code")["ts"].min()
        available = np.zeros(n_items, bool)
        available[code_idx[first_seen.index].to_numpy()] = True

        users = np.sort(hist["customer_id"].unique())
        uidx = {int(u): i for i, u in enumerate(users)}
        pairs = hist.groupby(["customer_id", "stock_code"])["invoice"].nunique().reset_index()
        rows = pairs["customer_id"].map(uidx).to_numpy()
        cols = code_idx[pairs["stock_code"]].to_numpy()
        X = sparse.csr_matrix((pairs["invoice"].to_numpy(np.float32), (rows, cols)), shape=(len(users), n_items))

        item_tab = _item_table(hist, codes, code_idx, cutoff)
        user_tab = _user_table(hist, users, cutoff)
        # Median unit price the customer has paid (for the price_ratio feature).
        up = hist.groupby("customer_id")["price"].median().reindex(users).to_numpy()

        uf, itf = _fit_als(X, p, seed) if "als" in components else (np.zeros((len(users), 1), np.float32), np.zeros((n_items, 1), np.float32))
        B = _fit_ease(X, p.ease_lambda) if "ease" in components else np.zeros((1, 1), np.float32)
        S = _fit_knn(X, p.knn_neighbours) if "knn" in components else sparse.csr_matrix((n_items, n_items), dtype=np.float32)
        return cls(cutoff, p, seed, codes, available, uidx, X, item_tab, user_tab, uf, itf, B, S, up)

    # ---------------------------------------------------------------------------------------------------------------
    def known(self, user: int) -> bool:
        return int(user) in self.user_index

    def _mask(self, rows: np.ndarray) -> np.ndarray:
        """True where an item may be recommended: available at the cutoff and not bought before by the user."""
        m = np.broadcast_to(self.available, (len(rows), len(self.available))).copy()
        seen = self.X[rows]
        r, c = seen.nonzero()
        m[r, c] = False
        return m

    def scores(self, users: list[int]) -> dict[str, np.ndarray]:
        rows = np.array([self.user_index[int(u)] for u in users])
        Xu = self.X[rows]
        mask = self._mask(rows)
        # float64 + rounding: a float32 BLAS product gives different last bits for a batch of users (training) and a
        # single user (serving); tests/test_recsys.py caught that, and near-ties then flipped the ranking.
        out = {
            "als": np.round(self.user_factors[rows].astype(np.float64) @ self.item_factors.T.astype(np.float64), 9),
            "ease": (Xu @ self.ease_B) if self.ease_B.shape[0] > 1 else np.zeros(mask.shape, np.float32),
            "knn": np.asarray((Xu @ self.knn_S).todense()),
            "pop": np.broadcast_to(
                self.item_tab["i_pop_28d"].to_numpy(np.float32) + 1e-6 * self.item_tab["i_pop_365d"].to_numpy(np.float32), mask.shape
            ).copy(),
        }
        for k in out:
            out[k] = np.where(mask, np.round(np.asarray(out[k], dtype=np.float64), 9), -np.inf)
        return out

    def popularity_list(self, k: int) -> list[str]:
        s = self.item_tab["i_pop_28d"].to_numpy(float) + 1e-6 * self.item_tab["i_pop_365d"].to_numpy(float)
        s = np.where(self.available, s, -np.inf)
        return [self.codes[i] for i in np.argsort(-s, kind="stable")[:k]]


# -------------------------------------------------------------------------------------------------------------------
def _item_table(hist: pd.DataFrame, codes: np.ndarray, code_idx: pd.Series, cutoff: pd.Timestamp) -> pd.DataFrame:
    n = len(codes)

    def distinct_customers(days: int) -> np.ndarray:
        h = hist[hist["ts"] >= cutoff - days * DAY]
        s = h.groupby("stock_code")["customer_id"].nunique()
        v = np.zeros(n)
        v[code_idx[s.index].to_numpy()] = s.to_numpy()
        return v

    t = pd.DataFrame(index=np.arange(n))
    t["i_pop_7d"] = distinct_customers(7)
    t["i_pop_28d"] = distinct_customers(28)
    t["i_pop_365d"] = distinct_customers(365)
    t["i_trend"] = (4 * t["i_pop_7d"] + 1) / (t["i_pop_28d"] + 1)
    g = hist.groupby("stock_code")
    first, last, price = g["ts"].min(), g["ts"].max(), g["price"].median()
    for name, s, default in (("i_age_days", (cutoff - first).dt.days, -1.0), ("i_days_since_sale", (cutoff - last).dt.days, -1.0), ("i_price", price, np.nan)):
        v = np.full(n, default, dtype=float)
        v[code_idx[s.index].to_numpy()] = s.to_numpy(float)
        t[name] = v
    t["i_pop_rank"] = t["i_pop_28d"].rank(ascending=False, method="min")
    return t


def _user_table(hist: pd.DataFrame, users: np.ndarray, cutoff: pd.Timestamp) -> pd.DataFrame:
    g = hist.groupby("customer_id")
    t = pd.DataFrame(index=users)
    t["u_n_invoices"] = g["invoice"].nunique()
    t["u_n_items"] = g["stock_code"].nunique()
    t["u_days_since_last"] = (cutoff - g["ts"].max()).dt.days
    t["u_days_since_first"] = (cutoff - g["ts"].min()).dt.days
    t["u_lines_per_invoice"] = g.size() / t["u_n_invoices"]
    recent = hist[hist["ts"] >= cutoff - 90 * DAY].groupby("customer_id")["invoice"].nunique()
    t["u_invoices_90d"] = recent.reindex(users).fillna(0)
    t["u_is_uk"] = (g["country"].agg(lambda s: s.mode().iat[0]) == "United Kingdom").astype(float)
    return t.astype(float)


def _fit_als(X: sparse.csr_matrix, p: RecParams, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from implicit.cpu.als import AlternatingLeastSquares
    from threadpoolctl import threadpool_limits

    conf = X.copy()
    conf.data = (p.als_alpha * np.log1p(conf.data)).astype(np.float32)
    with threadpool_limits(1, "blas"):
        model = AlternatingLeastSquares(factors=p.als_factors, regularization=p.als_reg, iterations=p.als_iters, random_state=seed, num_threads=2)
        model.fit(conf, show_progress=False)
    return np.asarray(model.user_factors, np.float32), np.asarray(model.item_factors, np.float32)


def _fit_ease(X: sparse.csr_matrix, lam: float) -> np.ndarray:
    """EASE (Steck 2019): closed-form linear item-item model on the binary purchase matrix."""
    Xb = (X > 0).astype(np.float64)
    G = (Xb.T @ Xb).toarray()
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    B = -P / np.diag(P)
    B[np.diag_indices_from(B)] = 0.0
    return B.astype(np.float32)


def _fit_knn(X: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    """Item-item cosine on the binary purchase matrix ("customers who bought X also bought Y"), top-k per item."""
    Xb = (X > 0).astype(np.float32).tocsc()
    norms = np.sqrt(np.asarray(Xb.multiply(Xb).sum(axis=0)).ravel()) + 1e-9
    G = (Xb.T @ Xb).toarray() / np.outer(norms, norms)
    np.fill_diagonal(G, 0.0)
    if k < G.shape[1]:
        thr = -np.partition(-G, k, axis=1)[:, k][:, None]
        G = np.where(G > thr, G, 0.0)
    return sparse.csr_matrix(G.astype(np.float32))


# -------------------------------------------------------------------------------------------------------------------
def _rank_desc(s: np.ndarray) -> np.ndarray:
    order = np.argsort(-s, axis=1, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(1, s.shape[1] + 1)[None, :].repeat(s.shape[0], 0), axis=1)
    return r


def candidates_and_features(state: RecState, users: list[int]) -> pd.DataFrame:
    """Candidate union from the enabled generators, with every ranker feature. One row per (user, candidate item)."""
    p = state.params
    sc = state.scores(users)
    ranks = {k: _rank_desc(v) for k, v in sc.items() if k != "pop"}
    take = {"als": p.n_als, "ease": p.n_ease, "knn": p.n_knn, "pop": p.n_pop}
    cand = np.zeros(sc["als"].shape, bool)
    for g in p.use_generators:
        s = sc[g]
        top = np.argpartition(-s, take[g], axis=1)[:, : take[g]]
        ok = np.isfinite(np.take_along_axis(s, top, axis=1))
        r = np.repeat(np.arange(len(users)), take[g]).reshape(len(users), -1)
        cand[r[ok], top[ok]] = True
    ui, ii = np.nonzero(cand)
    df = pd.DataFrame({"customer_id": np.asarray(users)[ui], "item": ii})
    for g in ("als", "ease", "knn"):
        df[f"{g}_score"] = sc[g][ui, ii]
        df[f"{g}_rank"] = ranks[g][ui, ii].astype(float)
    it = state.item_tab.iloc[ii].reset_index(drop=True)
    for c in ITEM_FEATURES:
        df[c] = it[c].to_numpy()
    ut = state.user_tab.loc[df["customer_id"].to_numpy()].reset_index(drop=True)
    for c in USER_FEATURES:
        df[c] = ut[c].to_numpy()
    rows = np.array([state.user_index[int(u)] for u in users])
    df["price_ratio"] = df["i_price"].to_numpy() / np.maximum(state.user_price[rows][ui], 1e-6)
    df["stock_code"] = state.codes[ii]
    return df


def top_k_from_scores(state: RecState, users: list[int], generator: str, k: int) -> dict[int, list[str]]:
    s = state.scores(users)[generator]
    top = np.argsort(-s, axis=1, kind="stable")[:, :k]
    out = {}
    for row, u in enumerate(users):
        items = [state.codes[i] for i in top[row] if np.isfinite(s[row, i])]
        out[int(u)] = items
    return out


# -------------------------------------------------------------------------------------------------------------------
@dataclass
class Fold:
    cutoff: pd.Timestamp
    horizon_days: int
    labels: dict[int, set[str]]  # known users -> new-to-them items bought in the window (non-empty)
    cold_users: dict[int, set[str]]  # customers with no history before the cutoff -> items bought
    unreachable_pairs: int  # label pairs whose item was first sold on/after the cutoff (no model can recommend it)
    total_pairs: int


def make_fold(tx: pd.DataFrame, cutoff: pd.Timestamp, horizon_days: int = C.HORIZON_DAYS) -> Fold:
    hist = tx[tx["ts"] < cutoff]
    win = tx[(tx["ts"] >= cutoff) & (tx["ts"] < cutoff + horizon_days * DAY)]
    seen = set(zip(hist["customer_id"].to_numpy(), hist["stock_code"].to_numpy(), strict=True))
    known_users = set(hist["customer_id"].unique())
    known_items = set(hist["stock_code"].unique())
    pairs = win[["customer_id", "stock_code"]].drop_duplicates()
    labels: dict[int, set[str]] = {}
    cold: dict[int, set[str]] = {}
    unreachable = total = 0
    for u, i in zip(pairs["customer_id"].to_numpy(), pairs["stock_code"].to_numpy(), strict=True):
        u = int(u)
        if u not in known_users:
            cold.setdefault(u, set()).add(i)
            continue
        if (u, i) in seen:
            continue
        total += 1
        if i not in known_items:
            unreachable += 1
        labels.setdefault(u, set()).add(i)
    return Fold(cutoff, horizon_days, labels, cold, unreachable, total)


def training_frame(tx: pd.DataFrame, catalog: pd.DataFrame, cutoff: pd.Timestamp, params: RecParams, seed: int, max_users: int | None = 1200) -> pd.DataFrame:
    """Ranker training rows for one cutoff: features as of the cutoff, label = bought in the following window."""
    fold = make_fold(tx, cutoff)
    state = RecState.fit(tx, catalog, cutoff, params, seed)
    users = sorted(fold.labels)
    if max_users and len(users) > max_users:
        users = sorted(np.random.default_rng(seed).choice(users, max_users, replace=False).tolist())
    df = candidates_and_features(state, users)
    df["label"] = [int(i in fold.labels[u]) for u, i in zip(df["customer_id"], df["stock_code"], strict=True)]
    df["group"] = cutoff.strftime("%Y%m%d") + "_" + df["customer_id"].astype(str)
    return df


LGB_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [C.K],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambdarank_truncation_level": 40,
    "verbose": -1,
    "num_threads": 2,
}


def fit_ranker(train: pd.DataFrame, seed: int, n_trees: int, valid: pd.DataFrame | None = None, features: list[str] | None = None) -> tuple[lgb.Booster, int]:
    feats = features or FEATURES
    train = train[train.groupby("group")["label"].transform("max") > 0].sort_values("group", kind="stable")
    ds = lgb.Dataset(train[feats], train["label"], group=train.groupby("group", sort=False).size().to_numpy(), free_raw_data=False)
    params = LGB_PARAMS | {"seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}
    if valid is not None:
        valid = valid[valid.groupby("group")["label"].transform("max") > 0].sort_values("group", kind="stable")
        dv = lgb.Dataset(valid[feats], valid["label"], group=valid.groupby("group", sort=False).size().to_numpy(), reference=ds)
        booster = lgb.train(params, ds, num_boost_round=n_trees, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
        return booster, int(booster.best_iteration or n_trees)
    booster = lgb.train(params, ds, num_boost_round=n_trees)
    return booster, n_trees


def rank_with(booster: lgb.Booster, feats_df: pd.DataFrame, k: int, features: list[str] | None = None) -> dict[int, list[str]]:
    f = features or FEATURES
    s = booster.predict(feats_df[f], num_threads=2)
    d = feats_df[["customer_id", "stock_code", "item"]].assign(score=s)
    d = d.sort_values(["customer_id", "score", "item"], ascending=[True, False, True], kind="stable")
    return {int(str(u)): g["stock_code"].head(k).tolist() for u, g in d.groupby("customer_id", sort=False)}
