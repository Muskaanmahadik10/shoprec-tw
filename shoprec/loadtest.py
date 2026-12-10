"""Start the API with one uvicorn worker, run Locust headless against it, write results/latency.json.

python -m shoprec.loadtest [--users 5] [--seconds 60]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from shoprec import config as C

BUDGET_MS = {"/recommend": 150.0, "/search": 250.0}


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=20)
            return out.stdout.strip() or platform.processor()
        except Exception:  # noqa: BLE001
            return platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=5)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    env = os.environ | {"PYTHONIOENCODING": "utf-8"}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "shoprec.api:app", "--port", str(a.port), "--workers", "1", "--log-level", "warning"], cwd=C.ROOT, env=env
    )
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2)
                break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        else:
            raise RuntimeError("API did not start")
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "lt")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "locust",
                    "-f",
                    str(C.ROOT / "loadtest" / "locustfile.py"),
                    "--headless",
                    "-u",
                    str(a.users),
                    "-r",
                    str(a.users),
                    "-t",
                    f"{a.seconds}s",
                    "--host",
                    f"http://127.0.0.1:{a.port}",
                    "--csv",
                    prefix,
                    "--only-summary",
                ],
                cwd=C.ROOT,
                env=env,
                check=True,
            )
            rows = list(csv.DictReader(open(prefix + "_stats.csv", encoding="utf-8")))
    finally:
        server.terminate()
        server.wait(timeout=30)
    out: dict = {
        "hardware": f"{cpu_name()}, {os.cpu_count()} logical CPUs; Locust and the API on the same machine",
        "users": a.users,
        "seconds": a.seconds,
        "uvicorn_workers": 1,
        "budget_ms": BUDGET_MS,
        "endpoints": {},
    }
    for r in rows:
        if r["Name"] in BUDGET_MS:
            out["endpoints"][r["Name"]] = {
                "requests": int(r["Request Count"]),
                "failures": int(r["Failure Count"]),
                "p50_ms": float(r["50%"]),
                "p95_ms": float(r["95%"]),
                "p99_ms": float(r["99%"]),
                "rps": round(float(r["Requests/s"]), 1),
                "within_budget": float(r["95%"]) <= BUDGET_MS[r["Name"]],
            }
    (C.RESULTS / "latency.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
