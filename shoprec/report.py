"""Generate the result tables in README.md and docs/*.md from results/*.json.

Each generated block sits between ``<!-- BEGIN:name -->`` and ``<!-- END:name -->``. ``python -m shoprec.report`` rewrites
them; ``python -m shoprec.report --check`` fails (exit 1) if any block differs from what results/*.json say. CI runs
the check, so no number in the README can drift from the experiment that produced it.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from shoprec import config as C

FILES = {"README.md": C.ROOT / "README.md", "ERROR_ANALYSIS.md": C.DOCS / "ERROR_ANALYSIS.md", "MODEL_CARD.md": C.DOCS / "MODEL_CARD.md"}


def load(name: str) -> dict | None:
    p = C.RESULTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f3(x: float) -> str:
    return f"{x:.3f}"


def ci(d: dict, key: str = "mean", digits: int = 3) -> str:
    return f"{d[key]:.{digits}f} [{d['lo']:.{digits}f}, {d['hi']:.{digits}f}]"


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f} %"


def pval(p: float, floor: float = 0.001) -> str:
    """Bootstrap p-values are floored at 1 / resamples (0.001 here), so the floor is reported as <= 0.001, not < 0.001.
    A permutation p below the floor is a real estimate and keeps the strict form."""
    if p < floor:
        return "< 0.001"
    if p <= floor:
        return "≤ 0.001"
    return f"{p:.3f}"


def latency_pass(e: dict | None, budget: float) -> bool:
    """Pass only on a real measurement: requests made, none failed, and a finite p95 within the budget. The stored
    within_budget flag is ignored, so a stale or hand-edited flag cannot turn a miss into a pass."""
    if not e:
        return False
    p95, n, fails = e.get("p95_ms"), e.get("requests", 0), e.get("failures", 0)
    return bool(isinstance(p95, (int, float)) and np.isfinite(p95) and n > 0 and fails == 0 and p95 <= budget)


def diff(d: dict, digits: int = 3) -> str:
    return f"{d['diff']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}]"


def lift(d: dict) -> str:
    return f"{100 * d['lift']:+.0f} % [{100 * d['lo']:+.0f}, {100 * d['hi']:+.0f}]"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


# ---- ship decisions ------------------------------------------------------------------------------------------------
def ship(rec: dict, srch: dict, lat: dict | None) -> list[dict]:
    L = rec["ladder"]
    best_single = max(("als", "ease", "item_knn"), key=lambda m: L[m]["recall"]["mean"])
    c_pop = rec["comparisons"]["two_stage_vs_popularity"]["recall"]
    c_best = rec["comparisons"].get(f"two_stage_vs_{best_single}", {}).get("recall")
    rows = [
        {"id": "R1", "what": "Two-stage beats popularity (Recall@20, paired 95 % CI above 0)", "value": diff(c_pop, 4), "pass": c_pop["lo"] > 0},
        {
            "id": "R2",
            "what": f"Two-stage beats the best single retriever ({best_single}) outside the CI",
            "value": diff(c_best, 4) if c_best else "n/a",
            "pass": bool(c_best and c_best["lo"] > 0),
        },
        {"id": "R3", "what": "Catalog coverage of the lists >= 10 %", "value": pct(L["two_stage"]["coverage"]), "pass": L["two_stage"]["coverage"] >= 0.10},
    ]
    s_h = srch["systems"]["hybrid"]
    c = srch["comparisons"]["hybrid_vs_bm25"]
    worst_lang = min(srch["hybrid_vs_bm25_by_lang"].items(), key=lambda kv: kv[1]["diff"])
    rows += [
        {"id": "S1", "what": "Hybrid beats BM25 (nDCG@10, paired 95 % CI above 0)", "value": diff(c), "pass": c["lo"] > 0},
        {
            "id": "S2",
            "what": "No language where hybrid trails BM25 by more than 0.02",
            "value": f"worst: {worst_lang[0]} {worst_lang[1]['diff']:+.3f}",
            "pass": worst_lang[1]["diff"] >= -0.02,
        },
        {
            "id": "S3",
            "what": "Zero-result rate on in-catalog test queries <= 2 %",
            "value": pct(s_h["zero_result_rate"]),
            "pass": s_h["zero_result_rate"] <= 0.02,
        },
    ]
    for rid, ep in (("R4", "/recommend"), ("S4", "/search")):
        e = (lat or {}).get("endpoints", {}).get(ep)
        budget = (lat or {}).get("budget_ms", {}).get(ep, 150.0 if ep == "/recommend" else 250.0)
        rows.append(
            {
                "id": rid,
                "what": f"`{ep}` p95 <= {budget:.0f} ms (5 users, 1 worker, this laptop)",
                "value": f"p95 {e['p95_ms']:.0f} ms" if e else "not measured",
                "pass": latency_pass(e, float(budget)),
            }
        )
    return rows


# ---- blocks -------------------------------------------------------------------------------------------------------
def blocks() -> dict[str, dict[str, str]]:
    rec, srch, ab, lat, data = load("recsys"), load("search"), load("abtest"), load("latency"), load("data_summary")
    prof = load("latency_profile")
    if rec is None or srch is None or ab is None or data is None:
        raise SystemExit("results/*.json missing: run `python -m shoprec.reproduce` first")
    L = rec["ladder"]
    S = srch["systems"]
    decisions = ship(rec, srch, lat)
    rec_ok = all(d["pass"] for d in decisions if d["id"].startswith("R"))
    srch_ok = all(d["pass"] for d in decisions if d["id"].startswith("S"))
    rec_fail = [d["id"] for d in decisions if d["id"].startswith("R") and not d["pass"]]
    srch_fail = [d["id"] for d in decisions if d["id"].startswith("S") and not d["pass"]]

    def verdict(ok: bool, failed: list[str]) -> str:
        return "**ship**" if ok else f"**not yet** (fails {', '.join(failed)})"

    b: dict[str, dict[str, str]] = {"README.md": {}, "ERROR_ANALYSIS.md": {}, "MODEL_CARD.md": {}}

    lp = rec["lift_vs_popularity"]["two_stage"]["recall"]
    hb = srch["comparisons"]["hybrid_vs_bm25"]
    sens = srch.get("dev_overlap_sensitivity")
    key = [
        "> **Key findings** (generated from `results/*.json`; 95 % bootstrap CIs; portfolio project on public data, no real users)",
        ">",
        f"> - **Recommendations:** the two-stage ranker's Recall@20 on new-to-customer products is {ci(L['two_stage']['recall'], digits=4)} "
        f"against {ci(L['popularity']['recall'], digits=4)} for the popularity list, a relative lift of {lift(lp)}, over {rec['n_users']:,} customers in the held-out "
        f"30 days after {rec['cutoff']} ({len(L['two_stage']['recall']['seed_means'])} seeds). Ship decision: {verdict(rec_ok, rec_fail)}.",
        f"> - **Bilingual search:** hybrid BM25 + multilingual-e5 nDCG@10 is {ci(S['hybrid']['ndcg'])} against {ci(S['bm25']['ndcg'])} for BM25 alone "
        f"({diff(hb)}, bootstrap p {pval(hb['p'])}, {hb['n']} in-catalog test queries"
        + (
            f"; {sens['no_exact_dev_overlap']['diff']:+.3f} [{sens['no_exact_dev_overlap']['lo']:+.3f}, {sens['no_exact_dev_overlap']['hi']:+.3f}] on the "
            f"{sens['no_exact_dev_overlap']['n']} whose relevant products do not exactly match a dev query's"
            if sens
            else ""
        )
        + f"). Ship decision: {verdict(srch_ok, srch_fail)}"
        + (": quality passes, but under 5 concurrent users on this 2-core laptop the p95 exceeds the budget (see Latency)." if srch_fail == ["S4"] else "."),
        f"> - **Honest gaps:** the hybrid still returns results for out-of-catalog queries (correctly empty for {pct(S['hybrid']['null_correctly_empty'], 0)} of them), "
        f"and the zh-TW titles are glossary-generated, not real Taiwanese listings.",
    ]
    b["README.md"]["KEYFINDING"] = "\n".join(key)

    b["README.md"]["SHIP"] = table(
        ["#", "Criterion (fixed in docs/PROBLEM.md before the run)", "Result", "Pass"],
        [[d["id"], d["what"], d["value"], "yes" if d["pass"] else "**no**"] for d in decisions],
    )

    b["README.md"]["DATA"] = table(
        ["Step", "Rows"],
        [["raw order lines (2 sheets, overlap removed)", f"{data['raw_lines']:,}"]]
        + [[k.replace("removed: ", "removed: "), f"-{v:,}"] for k, v in data.items() if k.startswith("removed:")]
        + [
            ["**clean purchase lines**", f"**{data['clean_lines']:,}**"],
            ["customers / products / invoices", f"{data['customers']:,} / {data['items_in_catalog']:,} / {data['invoices']:,}"],
            ["time span", f"{data['first_ts'][:10]} to {data['last_ts'][:10]}"],
        ],
    )

    rows = []
    for m in ("popularity", "item_knn", "ease", "als", "two_stage"):
        d = L[m]
        rows.append(
            [
                d["label"],
                ci(d["recall"], digits=4),
                f"± {d['recall']['seed_std']:.4f}",
                ci(d["ndcg"], digits=4),
                f3(d["map"]["mean"]),
                f3(d["hit"]["mean"]),
                pct(d["coverage"]),
                f"{d['mean_pop_percentile']:.2f}",
            ]
        )
    cr = rec["candidate_recall"]
    b["README.md"]["LADDER"] = (
        table(["Model (ladder rung)", "Recall@20 [95 % CI]", "seed std", "nDCG@20 [95 % CI]", "MAP@20", "HitRate@20", "Coverage", "Pop. percentile"], rows)
        + f"\n\nCustomers scored: {rec['n_users']:,}. Candidate recall of the retrieval stage ({cr['n_candidates_per_user']:.0f} candidates per customer): {cr['mean']:.3f}, "
        f"which is the ceiling for the ranker. {pct(rec['unreachable_pairs'] / rec['label_pairs'])} of the label pairs are products first sold after the cutoff, which no model can recommend. "
        "Pop. percentile = mean popularity percentile of recommended products (1.0 = only best-sellers)."
    )

    comp_rows = []
    for k, v in rec["comparisons"].items():
        a, bb = k.split("_vs_")
        comp_rows.append([f"{a} vs {bb}", diff(v["recall"], 4), pval(v["recall"]["p"]), diff(v["ndcg"], 4), pval(v["ndcg"]["p"])])
    lift_rows = [[m, lift(v["recall"]), lift(v["ndcg"]), lift(v["hit"])] for m, v in rec["lift_vs_popularity"].items()]
    b["README.md"]["RECS_COMPARE"] = (
        table(["Paired comparison (same customers)", "Δ Recall@20 [95 % CI]", "p", "Δ nDCG@20 [95 % CI]", "p"], comp_rows)
        + "\n\nRelative lift over the popularity list (Swiggy-style), paired bootstrap 95 % CI:\n\n"
        + table(["Model", "Recall@20 lift", "nDCG@20 lift", "HitRate@20 lift"], lift_rows)
    )

    sl = rec["slices"]
    rows = []
    for seg, v in sl["user_activity"].items():
        rows.append([seg, str(v["n"])] + [ci(v[m], digits=3) for m in ("popularity", "ease", "als", "two_stage")])
    ni = sl["new_arrival_items"]
    cs = sl["cold_start_users"]
    b["README.md"]["SLICES"] = (
        table(["Customer slice (orders before cutoff)", "n", "Popularity", "EASE", "ALS", "Two-stage"], rows)
        + f"\n\n- **New-arrival products** (first sold < 30 days before the cutoff): {ni['n_pairs']:,} label pairs ({pct(ni['share_of_all_pairs'])} of all). "
        + "Share put in the top 20: "
        + ", ".join(f"{m} {pct(ni[m])}" for m in ("popularity", "item_knn", "ease", "als", "two_stage"))
        + ".\n"
        + f"- **Cold-start customers** (no history, n = {cs['n']}): served the popularity list; Recall@20 {ci(cs['popularity_recall'], digits=3)}."
    )

    rows = [[k, f"{v['recall']:.4f}", diff(v["delta"], 4), pval(v["delta"]["p"])] for k, v in rec["ablations"].items()]
    b["README.md"]["REC_ABLATIONS"] = table(["Two-stage variant (seed 0, test fold)", "Recall@20", "Δ vs full [95 % CI]", "p"], rows)

    rows = []
    for r in rec["backtest"]:
        rows.append(
            [
                r["cutoff"],
                str(r["n_users"]),
                f"{r['popularity']:.4f}",
                f"{r['ease']:.4f}",
                f"{r['als']:.4f}",
                f"{r['two_stage']:.4f}",
                lift(r["lift_two_stage_vs_pop"]),
            ]
        )
    b["README.md"]["BACKTEST"] = table(
        ["Cutoff (next 28 days scored)", "Customers", "Popularity", "EASE", "ALS", "Two-stage", "Two-stage lift vs popularity [95 % CI]"], rows
    )

    rows = []
    for m in rec["decay"]["months"]:
        top_psi = sorted(m["psi"].items(), key=lambda kv: -kv[1])[:2]
        rows.append(
            [
                m["cutoff"],
                f"{m['two_stage_retrained']:.4f}",
                f"{m['two_stage_frozen_ranker']:.4f}",
                f"{m['popularity_refreshed']:.4f}",
                f"{m['popularity_frozen_list']:.4f}",
                ", ".join(f"{k} {v:.2f}" for k, v in top_psi),
            ]
        )
    b["README.md"]["DECAY"] = table(
        [
            "Cutoff",
            "Two-stage, ranker re-trained",
            "Two-stage, ranker frozen at first cutoff",
            "Popularity, refreshed",
            "Popularity list frozen",
            "Largest feature PSI vs first training month",
        ],
        rows,
    )

    rows = []
    for m in ("bm25", "dense", "hybrid"):
        s = S[m]
        rows.append([m, ci(s["ndcg"]), ci(s["mrr"]), pct(s["zero_result_rate"]), pct(s["family_confusion_rate"]), pct(s["null_correctly_empty"], 0)])
    t = srch["tuned"]
    b["README.md"]["SEARCH"] = (
        table(
            [
                "System",
                "nDCG@10 [95 % CI]",
                "MRR@10 [95 % CI]",
                "Zero-result rate",
                "Top-1 is right family, wrong model",
                "Out-of-catalog queries correctly empty",
            ],
            rows,
        )
        + f"\n\nTest queries: {srch['n_queries']['test']} ({', '.join(f'{k} {v}' for k, v in srch['n_queries']['by_lang_test'].items())}), of which "
        f"{srch['comparisons']['hybrid_vs_bm25']['n']} in-catalog queries are scored for nDCG and the rest are out-of-catalog; dev queries for tuning: {srch['n_queries']['dev']}. "
        f"Tuned on dev: fusion = {t['fusion']}, alpha (BM25 weight) = {t['alpha']}, dense floor tau = {t['tau']}. Encoder: `{srch['encoder']}` on CPU.\n\n"
        + table(
            ["Paired comparison", "Δ nDCG@10 [95 % CI]", "bootstrap p", "permutation p"],
            [[k.replace("_vs_", " vs "), diff(v), pval(v["p"]), pval(v["perm_p"])] for k, v in srch["comparisons"].items()],
        )
    )
    sens = srch.get("dev_overlap_sensitivity")
    if sens:
        labels = {
            "all": "All in-catalog test queries",
            "exact_dev_overlap": "Relevant set exactly equals a dev query's",
            "no_exact_dev_overlap": "No exact match with any dev query",
            "no_shared_grade2_with_dev": "Shares no grade-2 product with any dev query",
        }
        b["README.md"]["SEARCH"] += (
            "\n\n**Sensitivity: dev/test overlap.** The query split is every third query, so some dev and test queries ask for the "
            "same products (for example several hot-water-bottle queries). Tuning picked only fusion, alpha and tau on dev, but to bound "
            "any benefit from that overlap, the hybrid-vs-BM25 gain is recomputed on test queries that do not overlap with dev:\n\n"
            + table(
                ["Test subset", "n", "Hybrid nDCG@10", "BM25 nDCG@10", "Δ [95 % CI]"],
                [[labels[k], str(v["n"]), f3(v["hybrid"]), f3(v["bm25"]), diff(v)] for k, v in sens.items()],
            )
        )

    rows = []
    for lang in ("zh", "en", "mixed"):
        if lang not in S["hybrid"]["by_lang"]:
            continue
        d = srch["hybrid_vs_bm25_by_lang"][lang]
        rows.append(
            [
                lang,
                str(S["hybrid"]["by_lang"][lang]["n"]),
                f3(S["bm25"]["by_lang"][lang]["ndcg"]),
                f3(S["dense"]["by_lang"][lang]["ndcg"]),
                ci(S["hybrid"]["by_lang"][lang], "ndcg"),
                diff(d),
            ]
        )
    b["README.md"]["SEARCH_LANG"] = table(["Query language", "n", "BM25", "Dense", "Hybrid [95 % CI]", "Hybrid − BM25 [95 % CI]"], rows)

    rows = []
    for typ in sorted(S["hybrid"]["by_type"], key=lambda k: -S["hybrid"]["by_type"][k]["n"]):
        rows.append(
            [
                typ,
                str(S["hybrid"]["by_type"][typ]["n"]),
                f3(S["bm25"]["by_type"][typ]["ndcg"]),
                f3(S["dense"]["by_type"][typ]["ndcg"]),
                f3(S["hybrid"]["by_type"][typ]["ndcg"]),
            ]
        )
    b["README.md"]["SEARCH_TYPE"] = (
        table(["Query type", "n", "BM25", "Dense", "Hybrid"], rows) + "\n\nPer-type n is small (2-24 queries): read these as directions, not estimates."
    )

    rows = []
    for k, v in srch["ablations"].items():
        worst = sorted(v["by_type_ndcg"].items(), key=lambda kv: kv[1] - S["hybrid"]["by_type"].get(kv[0], {"ndcg": kv[1]})["ndcg"])[:2]
        hurt = ", ".join(f"{t} {val - S['hybrid']['by_type'][t]['ndcg']:+.2f}" for t, val in worst)
        rows.append([k, f3(v["ndcg"]), diff(v["delta"]), pval(v["delta"]["p"]), hurt])
    b["README.md"]["SEARCH_ABLATIONS"] = table(
        ["Hybrid with one component removed", "nDCG@10", "Δ vs full [95 % CI]", "p", "Most affected query types (Δ)"], rows
    )

    if lat:
        rows = [
            [
                ep,
                str(e["requests"]),
                str(e["failures"]),
                f"{e['p50_ms']:.0f}",
                f"{e['p95_ms']:.0f}",
                f"{e['p99_ms']:.0f}",
                f"{e['rps']}",
                f"{lat['budget_ms'][ep]:.0f}",
            ]
            for ep, e in lat["endpoints"].items()
        ]
        b["README.md"]["LATENCY"] = table(["Endpoint", "Requests", "Failures", "p50 ms", "p95 ms", "p99 ms", "req/s", "p95 budget ms"], rows) + (
            f"\n\nLocust, {lat['users']} concurrent users for {lat['seconds']} s, {lat['uvicorn_workers']} uvicorn worker. Hardware: {lat['hardware']}."
        )
        if prof:
            b["README.md"]["LATENCY"] += (
                f"\n\nSame code, one request at a time in-process (no queueing): search p50 {prof['search_total']['p50_ms']} / p95 {prof['search_total']['p95_ms']} ms, "
                f"of which the e5 query encoding is p50 {prof['search_encode_query']['p50_ms']} ms and BM25 {prof['search_bm25']['p50_ms']} ms; "
                f"recommend p50 {prof['recommend_total']['p50_ms']} / p95 {prof['recommend_total']['p95_ms']} ms. These are separate timings, not a "
                "breakdown of the load-test requests. The gap to the load-test p95 is not explained by measurement here; the working hypothesis is "
                "queueing (one worker, the query encoder and Locust itself share 2 physical cores), which per-request timestamps would have to confirm."
            )
    else:
        b["README.md"]["LATENCY"] = "Not measured yet: run `python -m shoprec.loadtest`."

    sims = ab["simulations"]
    b["README.md"]["ABTEST"] = (
        f"*{ab['note']}*\n\n"
        f"- Fixed-horizon size for {pct(ab['design']['assumed_baseline_conversion'], 0)} baseline conversion and a +{pct(ab['design']['relative_mde'], 0)} relative MDE "
        f"(α {ab['design']['alpha']}, power {ab['design']['power']}): **{ab['n_per_arm_fixed_horizon']:,} sessions per arm**. "
        f"With {ab['design']['looks']} O'Brien-Fleming looks the maximum is {ab['n_per_arm_max_sequential']:,} per arm. The z boundaries are "
        + ", ".join(f"{z:.2f}" for z in ab["boundaries_z"])
        + ".\n"
        f"- Stopping rule: {ab['stopping_rule']}\n\n"
        + table(
            [
                f"Simulated truth ({ab.get('n_sim_validation', 20000):,} runs each)",
                "Reject H0 (sequential)",
                "Positive crossing (= ship only if guardrails pass; not simulated)",
                "Reject H0 if peeking at 1.96 every look",
                "Mean sessions per arm",
                "Stopped early",
            ],
            [
                [
                    k,
                    pct(v["reject_rate_sequential"]),
                    pct(v.get("positive_crossing_rate", v.get("ship_rate_sequential", float("nan")))),
                    pct(v["reject_rate_naive_peeking"]),
                    f"{v['expected_sessions_per_arm']:,.0f}",
                    pct(v["stopped_early_share"]),
                ]
                for k, v in sims.items()
            ],
        )
        + "\n\nSessions per arm by baseline conversion (rows) and relative MDE (columns):\n\n"
        + table(
            ["Baseline"] + list(next(iter(ab["power_table_sessions_per_arm"].values())).keys()),
            [[p] + [f"{n:,}" for n in v.values()] for p, v in ab["power_table_sessions_per_arm"].items()],
        )
    )

    # ---- ERROR_ANALYSIS: generated lists of real misses ----------------------------------------------------------
    pq = [q for q in srch["per_query"] if q["type"] != "null"]
    worst = sorted(pq, key=lambda q: (q["hybrid_ndcg"], q["qid"]))[:12]
    lines = []
    for q in worst:
        tops = "; ".join(f"{t['title_zh']} / {t['title_en']} (grade {t['grade']})" for t in q["hybrid_top3"]) or "(no results)"
        lines.append(f"| {q['qid']} | {q['q']} | {q['lang']} / {q['type']} | {q['hybrid_ndcg']:.2f} | {q['bm25_ndcg']:.2f} | {tops} |")
    b["ERROR_ANALYSIS.md"]["SEARCH_WORST"] = (
        "| id | Query | Lang / type | Hybrid nDCG@10 | BM25 | Hybrid top 3 (zh-TW title / English title, grade) |\n|---|---|---|---|---|---|\n"
        + "\n".join(lines)
    )

    fam = [q for q in pq if q["hybrid_top3"] and q["hybrid_top3"][0]["grade"] == 1]
    lines = [f"| {q['qid']} | {q['q']} | {q['hybrid_top3'][0]['title_en']} | {q['n_grade2']} exact / {q['n_grade1']} family |" for q in fam]
    b["ERROR_ANALYSIS.md"]["FAMILY_CONFUSION"] = (
        "| id | Query | Hybrid top 1 (right family, wrong model) | Labelled products |\n|---|---|---|---|\n" + "\n".join(lines)
        if lines
        else "None in the test set."
    )

    nulls = [q for q in srch["per_query"] if q["type"] == "null"]
    lines = [
        f"| {q['q']} | {'empty' if q['bm25_zero'] else q['bm25_top3'][0]['title_en']} | {'empty' if q['hybrid_zero'] else q['hybrid_top3'][0]['title_en']} |"
        for q in nulls
    ]
    b["ERROR_ANALYSIS.md"]["NULL_QUERIES"] = "| Out-of-catalog query | BM25 top 1 | Hybrid top 1 |\n|---|---|---|\n" + "\n".join(lines)

    b["ERROR_ANALYSIS.md"]["REC_SLICES"] = b["README.md"]["SLICES"]

    imp = list(rec["feature_importance_gain"].items())[:8]
    meta = rec["ablations"]["without feature group: item_meta"]["delta"]
    b["MODEL_CARD.md"]["METRICS"] = (
        b["README.md"]["LADDER"]
        + "\n\nTop ranker features by gain share: "
        + ", ".join(f"{k} {v:.2f}" for k, v in imp)
        + ". Gain share is not the same as value: removing the item-metadata group (which holds `i_age_days`) changes "
        + f"Recall@20 by {meta['diff']:+.4f} [{meta['lo']:+.4f}, {meta['hi']:+.4f}], p = {meta['p']:.3f}, because "
        + "popularity and trend features carry much of the same information. The README ablation table is the better guide."
        + "\n\nSearch:\n\n"
        + b["README.md"]["SEARCH"].split("\n\nTest queries")[0]
    )
    return b


def render(text: str, name: str, content: str) -> str:
    pat = re.compile(rf"(<!-- BEGIN:{name} -->\n)(.*?)(<!-- END:{name} -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"marker {name} not found")
    return pat.sub(lambda m: m.group(1) + content.rstrip() + "\n" + m.group(3), text)


def main(check: bool = False) -> int:
    b = blocks()
    stale = []
    for fname, path in FILES.items():
        if not b[fname]:
            continue
        text = Path(path).read_text(encoding="utf-8")
        new = text
        for name, content in b[fname].items():
            new = render(new, name, content)
        if new != text:
            if check:
                stale.append(fname)
            else:
                Path(path).write_text(new, encoding="utf-8", newline="\n")
    if check and stale:
        print(f"generated sections are stale in: {', '.join(stale)}. Run `python -m shoprec.report`.")
        return 1
    print("report: up to date" if check else "report: written")
    return 0


if __name__ == "__main__":
    sys.exit(main(check="--check" in sys.argv))
