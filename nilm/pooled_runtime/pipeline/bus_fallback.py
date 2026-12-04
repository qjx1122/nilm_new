"""Low-confidence, bus-only fallback for unavailable active-power scale.

Never use the held-out user's target to fit the reference scale or time prior.
A time-of-day prior is not a device measurement; callers must label it as such.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from nilm.pooled_runtime.preprocess.normalize import normalize_features, normalize_target


def resolve_fold_caps(pre, train_users):
    """Apply a train-user bus scale to users whose measured P95 is invalid.

    `pre` is never mutated. A legitimate cap=1 remains untouched when P95 is 1.
    """
    valid = []
    for user in train_users:
        row = pre[user]
        info = row.get("cap_diagnostics", {})
        cap = float(row["cap"])
        if not info.get("fallback_used", False) and np.isfinite(cap) and cap > 1e-9:
            valid.append(cap)
    if not valid:
        raise ValueError("no valid training-user bus cap; cannot build a bus-only reference")
    reference = float(np.median(valid))
    return {user: apply_reference_cap(row, reference) for user, row in pre.items()}, reference


def apply_reference_cap(row, reference):
    reference = float(reference)
    if not np.isfinite(reference) or reference <= 1e-9:
        raise ValueError("invalid training-user bus reference cap")
    copied = dict(row)
    info = dict(row.get("cap_diagnostics", {}))
    needs = bool(info.get("fallback_used", False))
    info.update({"effective_cap": reference if needs else float(row["cap"]),
                 "cap_source": "training_user_bus_median" if needs else "user_bus_quantile"})
    copied["cap_diagnostics"] = info
    if needs:
        # Input features were already normalized by their original cap.
        copied["feat"] = normalize_features(row["feat"], reference / float(row["cap"]))
        copied["cap"] = reference
        if row.get("y_phys") is not None:
            copied["y_norm"] = normalize_target(row["y_phys"], reference)
    return copied


def fit_time_prior(y, users, index, train_mask, thresholds):
    """Equal-user 96-slot on prevalence, trained strictly on train_mask."""
    y = np.asarray(y, float).reshape(-1); users = np.asarray(users)
    train = np.asarray(train_mask, bool); idx = pd.DatetimeIndex(index)
    slots = idx.hour * 4 + idx.minute // 15
    per_user = []; user_names = sorted(set(users[train].tolist()))
    for user in user_names:
        mask = train & (users == user) & np.isfinite(y)
        if not mask.any():
            continue
        truth = (y[mask] >= float(thresholds[user])).astype(float)
        overall = float(truth.mean()); slot = np.asarray(slots[mask], int)
        count = np.bincount(slot, minlength=96)
        on = np.bincount(slot, weights=truth, minlength=96)
        # Two effective observations shrink sparse slots toward each user's mean.
        per_user.append((on + 2.0*overall)/(count + 2.0))
    if not per_user:
        return {"available": False, "reason": "no_training_state_samples"}
    return {"available": True, "source": "training_users_train_days_only",
            "training_users": user_names, "slot_probability": np.mean(per_user, axis=0).tolist(),
            "threshold": .5, "threshold_source": "fixed_fallback",
            "post_min_on": 1, "post_fill_short_off": 0}


def time_prior_probability(prior, index):
    idx = pd.DatetimeIndex(index)
    probs = np.asarray(prior["slot_probability"], dtype=float)
    if probs.shape != (96,) or not np.isfinite(probs).all():
        raise ValueError("invalid saved time prior")
    return probs[np.asarray(idx.hour * 4 + idx.minute // 15, dtype=int)]
