"""Regenerate every README number from the raw data: ``python -m shoprec.reproduce`` (or ``make reproduce``).

Steps: download + checksum + clean -> search evaluation -> recommender experiment (tuning, 5-seed test, ablations,
backtest, decay; saves the serving model) -> A/B design simulation -> load test -> README / docs tables.
About 35-45 minutes on a 2-core laptop CPU. ``--smoke`` runs a small real-data version of every step (what CI runs;
nothing is written to results/).
"""

from __future__ import annotations

import json
import sys
import time

from shoprec import abtest, data, recsys_eval, report, search_eval


def main() -> int:
    t0 = time.time()
    if "--smoke" in sys.argv:
        data.ensure()
        print("search smoke:", search_eval.smoke())
        res = recsys_eval.main(smoke=True)
        print("recsys smoke recall@20:", json.dumps({m: round(v["recall"]["mean"], 4) for m, v in res["ladder"].items()}))
        assert res["ladder"]["two_stage"]["recall"]["mean"] > 0
        print("abtest boundaries:", abtest.run()["boundaries_z"])
        print(f"smoke run ok in {time.time() - t0:.0f}s")
        return 0
    data.build()
    search_eval.main()
    recsys_eval.main()
    abtest.main()
    if "--skip-loadtest" not in sys.argv:
        from shoprec import loadtest

        sys.argv = [sys.argv[0]]
        loadtest.main()
        from shoprec import profile_latency

        profile_latency.main()
    report.main()
    print(f"reproduce done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
