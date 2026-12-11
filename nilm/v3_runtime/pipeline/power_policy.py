"""Training-validation-only power diagnostics and conservative fusion guard."""
import numpy as np


def power_diagnostics(y, pred, users, caps, thresholds):
    y, pred, users = np.asarray(y).reshape(-1), np.asarray(pred).reshape(-1), np.asarray(users)
    if not (len(y) == len(pred) == len(users)) or not len(y):
        raise ValueError("power diagnostics require nonempty aligned arrays")
    result = {}
    for user in sorted(set(users.tolist())):
        mask = users == user
        yy, pp = y[mask], pred[mask]
        cap = float(caps[user])
        if not np.isfinite(cap) or cap <= 0 or not np.isfinite(yy).all() or not np.isfinite(pp).all():
            raise ValueError("power diagnostics require finite values and positive cap")
        on = yy >= thresholds[user]
        high = on & (yy >= np.quantile(yy[on], .75)) if on.any() else on
        values = {"relative_mae": float(np.mean(np.abs(pp - yy)) / cap),
                  "relative_abs_bias": float(abs(np.mean(pp - yy)) / cap)}
        for name, block in (("off", ~on), ("on", on), ("high", high)):
            if block.any():
                values[name + "_relative_mae"] = float(np.mean(np.abs(pp[block] - yy[block])) / cap)
        result[user] = values
    return result


def fusion_is_safe(baseline, candidate, tolerance=.10, absolute_slack=.001):
    """Bound each user's MAE, total bias and state-band error, not just the mean."""
    if set(baseline) != set(candidate):
        return False
    return all(np.isfinite(candidate[u].get(k, np.nan)) and
               candidate[u][k] <= value * (1 + tolerance) + absolute_slack
               for u, metrics in baseline.items() for k, value in metrics.items())


def reweight_high_power(weights, y, users, thresholds, factor=1.):
    """Optional training-only top-quartile on-power weighting, preserving user mass."""
    if not np.isfinite(factor) or factor < 1:
        raise ValueError("high-power factor must be finite and >=1")
    weights, y, users = np.asarray(weights, float), np.asarray(y).reshape(-1), np.asarray(users)
    if not (len(weights) == len(y) == len(users)):
        raise ValueError("high-power weighting arrays must be aligned")
    out = weights.copy()
    for u in np.unique(users):
        mask = users == u
        on = mask & (y >= thresholds[u])
        if not on.any():
            continue
        high = on & (y >= np.quantile(y[on], .75))
        out[high] *= factor
        mass = out[mask].sum()
        if mass > 0:
            out[mask] *= weights[mask].sum() / mass
    return out
