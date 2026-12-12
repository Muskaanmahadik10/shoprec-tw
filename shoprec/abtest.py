"""How the online A/B test would be sized and stopped. A SIMULATION OF THE DESIGN: no real users, no conversion data.

The offline backtest (results/recsys.json) says whether the new ranker is worth an experiment. This module answers the
next question a product team asks: how many sessions does the experiment need, when may we stop early, and which
guardrails block a launch. Every input is a parameter written in docs/PROBLEM.md before any result was seen.

* Power analysis: two-proportion z-test, sessions per arm for a baseline conversion and a relative MDE.
* Stopping rule: group-sequential test, 4 equally spaced looks, O'Brien-Fleming-shaped boundaries c * sqrt(K / k),
  with c calibrated by Monte Carlo so the overall two-sided false-positive rate is 5 %.
* Monte Carlo of the whole design: A/A (false-positive rate, with and without the stopping rule) and A/B at the MDE
  (power, expected sample size).
"""

from __future__ import annotations

import json
from math import ceil, sqrt
from typing import Any

import numpy as np
from scipy.stats import norm

from shoprec import config as C

DESIGN: dict[str, Any] = {
    "primary_metric": "carousel conversion: share of sessions that buy at least one recommended product",
    "assumed_baseline_conversion": 0.03,  # an assumption, NOT measured: this dataset has no sessions or impressions
    "relative_mde": 0.05,
    "alpha": 0.05,
    "power": 0.80,
    "looks": 4,
    "split": 0.5,
    "guardrails": {
        "search_zero_result_rate": "treatment must not exceed control by more than 1 percentage point",
        "catalog_coverage": "treatment coverage@20 must stay at or above control",
        "p95_latency_ms": "recommend p95 <= 150 ms and search p95 <= 250 ms (load test, this laptop)",
    },
}


N_VALIDATE = 100_000  # validation draws per scenario, on seeds not used to choose the sample size


def n_per_arm(p0: float, rel_mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    p1 = p0 * (1 + rel_mde)
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    pbar = (p0 + p1) / 2
    n = (za * sqrt(2 * pbar * (1 - pbar)) + zb * sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2 / (p1 - p0) ** 2
    return int(ceil(n))


def obf_constant(looks: int, alpha: float = 0.05, n_sim: int = 200_000, seed: int = 0) -> float:
    """c such that P(max_k |Z_k| / sqrt(K/k) >= c) = alpha under H0, Z_k the cumulative z-statistic at look k."""
    rng = np.random.default_rng(seed)
    incr = rng.standard_normal((n_sim, looks))
    z = np.cumsum(incr, axis=1) / np.sqrt(np.arange(1, looks + 1))
    stat = np.max(np.abs(z) / np.sqrt(looks / np.arange(1, looks + 1)), axis=1)
    return float(np.quantile(stat, 1 - alpha))


def simulate(p0: float, p1: float, n_max: int, looks: int, c: float, n_sim: int, seed: int) -> dict:
    """Run n_sim experiments with true conversions p0 (control) and p1 (treatment); n_max sessions per arm."""
    rng = np.random.default_rng(seed)
    step = n_max // looks
    xa = rng.binomial(step, p0, size=(n_sim, looks)).cumsum(axis=1)
    xb = rng.binomial(step, p1, size=(n_sim, looks)).cumsum(axis=1)
    n = step * np.arange(1, looks + 1)
    pa, pb = xa / n, xb / n
    pool = (xa + xb) / (2 * n)
    se = np.sqrt(np.maximum(pool * (1 - pool) * 2 / n, 1e-12))
    z = (pb - pa) / se
    bound = c * np.sqrt(looks / np.arange(1, looks + 1))
    crossed = np.abs(z) >= bound
    any_cross = crossed.any(axis=1)
    first = np.where(any_cross, crossed.argmax(axis=1), looks - 1)
    # A positive efficacy crossing. Guardrails are not simulated, so this is the ship rate only if every guardrail
    # passes; it is reported under that name, not as a ship-decision rate.
    win = any_cross & (z[np.arange(n_sim), first] > 0)
    naive = (np.abs(z) >= norm.ppf(0.975)).any(axis=1)  # peeking at every look with the fixed-horizon threshold
    return {
        "reject_rate_sequential": float(any_cross.mean()),
        "positive_crossing_rate": float(win.mean()),
        "reject_rate_naive_peeking": float(naive.mean()),
        "expected_sessions_per_arm": float(n[first].mean()),
        "stopped_early_share": float((any_cross & (first < looks - 1)).mean()),
    }


def run() -> dict:
    d = DESIGN
    p0, mde = d["assumed_baseline_conversion"], d["relative_mde"]
    n_fixed = n_per_arm(p0, mde, d["alpha"], d["power"])
    looks = d["looks"]
    c = obf_constant(looks, d["alpha"])
    # Group-sequential designs need a slightly larger maximum sample for the same power (inflation factor ~1.02 for
    # OBF with 4 looks); find it by simulation rather than quoting a table. These search draws (seed 3) are used only
    # to choose n_max; the rates reported below come from separate seeds, so the reported power is not the same draws
    # that picked the sample size.
    n_max = n_fixed
    for infl in np.arange(1.00, 1.10, 0.01):
        n_try = int(ceil(n_fixed * infl / looks) * looks)
        if simulate(p0, p0 * (1 + mde), n_try, looks, c, 20000, seed=3)["positive_crossing_rate"] >= d["power"]:
            n_max = n_try
            break
    sims = {
        "A/A (no true difference)": simulate(p0, p0, n_max, looks, c, N_VALIDATE, seed=102),
        "A/B at the MDE (+5 % relative)": simulate(p0, p0 * (1 + mde), n_max, looks, c, N_VALIDATE, seed=103),
        "A/B at half the MDE (+2.5 %)": simulate(p0, p0 * (1 + mde / 2), n_max, looks, c, N_VALIDATE, seed=104),
        "A/B harmful (-5 %)": simulate(p0, p0 * (1 - mde), n_max, looks, c, N_VALIDATE, seed=105),
    }
    table = {f"{p:.0%}": {f"{m:.0%}": n_per_arm(p, m) for m in (0.02, 0.05, 0.10)} for p in (0.01, 0.03, 0.05)}
    return {
        "note": "Simulation of the experiment design only. No users were exposed; nothing here is a measured conversion lift.",
        "guardrails_simulated": False,
        "n_sim_validation": N_VALIDATE,
        "design": d,
        "n_per_arm_fixed_horizon": n_fixed,
        "n_per_arm_max_sequential": n_max,
        "obf_constant": c,
        "boundaries_z": [float(c * sqrt(looks / k)) for k in range(1, looks + 1)],
        "power_table_sessions_per_arm": table,
        "simulations": sims,
        "stopping_rule": (
            f"Look after every {n_max // looks:,} sessions per arm. Stop and ship if z >= boundary at that look and every guardrail passes; "
            "stop and roll back if z <= -boundary or any guardrail fails; otherwise continue. At the last look, no crossing = no launch."
        ),
    }


def main() -> None:
    res = run()
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "abtest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_per_arm_fixed_horizon", "n_per_arm_max_sequential", "boundaries_z")}, indent=1))
    for k, v in res["simulations"].items():
        print(k, v)


if __name__ == "__main__":
    main()
