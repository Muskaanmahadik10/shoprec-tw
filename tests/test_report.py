"""Report formatting and ship gates: a stored flag must never turn a latency miss into a pass."""

from __future__ import annotations

import math

from shoprec.report import latency_pass, pval


def test_pval_uses_the_bootstrap_floor_honestly():
    assert pval(0.001) == "≤ 0.001"
    assert pval(0.0002) == "< 0.001"
    assert pval(0.0123) == "0.012"


def test_latency_gate_ignores_a_stale_flag():
    e = {"p95_ms": 320.0, "requests": 681, "failures": 0, "within_budget": True}
    assert not latency_pass(e, 250.0)


def test_latency_gate_needs_successful_requests_and_a_finite_p95():
    assert latency_pass({"p95_ms": 77.0, "requests": 695, "failures": 0}, 150.0)
    assert not latency_pass({"p95_ms": 77.0, "requests": 695, "failures": 695}, 150.0)
    assert not latency_pass({"p95_ms": 77.0, "requests": 0, "failures": 0}, 150.0)
    assert not latency_pass({"p95_ms": math.nan, "requests": 10, "failures": 0}, 150.0)
    assert not latency_pass(None, 150.0)
