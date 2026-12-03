"""Training-user-only weak labels, never fit on held-out or inference targets."""
from __future__ import annotations
import numpy as np


def fit_label(y):
    y = np.asarray(y, float)
    y = y[np.isfinite(y) & (y >= 0)]
    if len(y) < 32:
        return {"usable": False, "reason": "insufficient_samples", "n": int(len(y))}
    z = np.log1p(y)
    if np.std(z) < .05:
        return {"usable": False, "reason": "insufficient_variation", "n": int(len(y))}
    # Deterministic two-cluster split in log space; do not assume bimodality.
    centers = np.quantile(z, [.1, .9])
    if abs(centers[1]-centers[0]) < 1e-8:
        centers = np.array([z.min(), z.max()])
    for _ in range(50):
        group = np.abs(z[:, None] - centers).argmin(axis=1)
        if len(np.unique(group)) < 2:
            return {"usable": False, "reason": "single_cluster", "n": int(len(y))}
        new = np.array([z[group == i].mean() for i in range(2)])
        if np.allclose(new, centers):
            break
        centers = new
    centers.sort(); group = np.abs(z[:, None] - centers).argmin(axis=1)
    sizes = [int((group == i).sum()) for i in range(2)]
    std = [float(np.std(z[group == i])) for i in range(2)]
    separation = float((centers[1]-centers[0]) / max(np.mean(std), .05))
    usable = bool(min(sizes) >= 8 and min(sizes)/len(z) >= .02 and separation >= 2.)
    return {"usable": usable, "reason": "ok" if usable else "poor_separation_or_rare_state", "n": len(y),
            "log_centers": centers.tolist(), "separation": separation, "cluster_sizes": sizes}


def apply_label(y, model):
    y = np.asarray(y, float)
    out = np.full(len(y), np.nan)
    if not model.get("usable"):
        return out
    valid = np.isfinite(y) & (y >= 0)
    z = np.log1p(y[valid]); lo, hi = model["log_centers"]
    # Exclude the uncertain middle fifth rather than forcing a binary label.
    middle, margin = (lo + hi)/2, (hi-lo)*.1
    states = np.full(len(z), np.nan)
    states[z < middle-margin] = 0.; states[z > middle+margin] = 1.
    out[valid] = states
    return out
