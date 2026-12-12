"""Population Stability Index for feature drift between a reference window and a later window."""

from __future__ import annotations

import numpy as np

PSI_ALERT = 0.2  # the usual rule of thumb: < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant shift


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref = np.asarray(ref, float)
    cur = np.asarray(cur, float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        # Constant reference: quantile bins collapse. Compare the share at that value with the share elsewhere, so a
        # complete shift away from the constant still scores high instead of silently returning 0.
        v = edges[0]
        r2 = np.clip(np.array([1.0, 0.0]), 1e-4, None)
        c2 = np.clip(np.array([np.mean(cur == v), np.mean(cur != v)]), 1e-4, None)
        return float(np.sum((c2 - r2) * np.log(c2 / r2)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))
