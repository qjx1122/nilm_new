"""Deployment policies for pooled models (power and state-head paths are separate)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nilm.pooled_runtime.postprocess.state import postprocess_state


def policy_threshold(policy: dict, on_thr: float) -> float:
    """Resolve a model's saved power policy for a user without using labels."""
    if policy.get("threshold_mode") == "on_thr_ratio":
        ratio = float(policy["decision_thr_ratio"])
        if not np.isfinite(ratio) or ratio <= 0 or not np.isfinite(on_thr) or on_thr <= 0:
            raise ValueError("relative policy requires a positive finite ratio and on threshold")
        return ratio * float(on_thr)
    return float(policy["decision_thr_w"])


def postprocess_contiguous(values, index, threshold: float, min_on: int, fill_off: int):
    """Apply run-length filters independently to each contiguous 15-minute block.

    Preserve input order even when timestamps are out of order; duplicate timestamps
    and missing intervals break blocks rather than fabricating adjacent samples.
    """
    values = np.asarray(values).reshape(-1)
    index = pd.DatetimeIndex(index)
    if len(index) != len(values):
        raise ValueError("postprocess values and index must be row-aligned")
    if not len(values):
        return np.array([], dtype=bool)
    if index.hasnans:
        raise ValueError("postprocess timestamps cannot be NaT")
    times = index.to_numpy(dtype="datetime64[ns]").astype("int64")
    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_times) != pd.Timedelta(minutes=15).value) + 1, len(order)]
    out = np.empty(len(values), dtype=bool)
    for start, end in zip(starts[:-1], starts[1:]):
        ix = order[start:end]
        out[ix] = postprocess_state(values[ix], threshold, min_on, fill_off)
    return out
