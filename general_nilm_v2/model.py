"""Causal features, train-only weak labels and a small joint model (NumPy only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["bus_local", "bus_global", "delta_local", "mean4_local", "std4_local", "mean16_local",
            "phase_a", "phase_b", "phase_c", "current", "voltage", "pf", "hour_sin", "hour_cos"]


def causal_features(bus: pd.DataFrame, global_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features at each interval use current and earlier bus readings only."""
    if not np.isfinite(global_scale) or global_scale <= 0:
        raise ValueError("global_scale must be finite and positive")
    p = bus["bus_kw"].astype(float)
    valid = p.notna() & np.isfinite(p)
    contiguous = valid & valid.shift(1, fill_value=False) & (bus.index.to_series().diff() == pd.Timedelta(minutes=15)).to_numpy()
    segment = (~contiguous).cumsum()
    # Reset both scale and history after every gap. Only preceding values enter
    # the local scale; the training-only pooled fallback handles cold starts.
    scale = p.abs().where(valid).groupby(segment).transform(
        lambda v: v.expanding(min_periods=16).quantile(.95).shift(1))
    scale = scale.where(np.isfinite(scale) & (scale > 1e-9), global_scale).to_numpy(dtype=float)
    delta = p.groupby(segment).diff().fillna(0.)
    mean4 = p.groupby(segment).transform(lambda x: x.rolling(4, min_periods=1).mean())
    std4 = p.groupby(segment).transform(lambda x: x.rolling(4, min_periods=1).std().fillna(0.))
    mean16 = p.groupby(segment).transform(lambda x: x.rolling(16, min_periods=1).mean())
    cols = [p / scale, p / global_scale, delta / scale, mean4 / scale, std4 / scale, mean16 / scale]
    for key in ("pa", "pb", "pc"):
        cols.append(bus[key].astype(float) / scale if key in bus else pd.Series(0., index=bus.index))
    def present_mean(keys):
        names = [x for x in keys if x in bus]
        return bus[names].mean(axis=1) if names else pd.Series(0., index=bus.index)
    cols.append(present_mean(["ia", "ib", "ic"]))
    cols.append(present_mean(["ua", "ub", "uc"]))
    cols.append(present_mean(["pfa", "pfb", "pfc"]))
    hour = bus.index.hour.to_numpy() + bus.index.minute.to_numpy() / 60.
    cols.extend([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)])
    x = np.column_stack([np.asarray(c, dtype=float) for c in cols])
    x = np.nan_to_num(x, nan=0., posinf=0., neginf=0.)
    return x, scale, valid.to_numpy(dtype=bool)


def fit_weak_label(y: np.ndarray) -> dict:
    """Two-component log-power Gaussian mixture, fit exclusively on train targets.

    Weak labels are not evaluation truth; poorly separated cases are excluded.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    y = y[np.isfinite(y) & (y >= 0)]
    if len(y) < 32:
        return {"usable": False, "reason": "insufficient_training_targets"}
    z = np.log1p(y)
    if np.std(z) < 0.05:
        return {"usable": False, "reason": "insufficient_power_variation"}
    mu = np.quantile(z, [.2, .8]).astype(float)
    if abs(mu[1] - mu[0]) < 1e-6:
        mu = np.array([np.min(z), np.max(z)], dtype=float)
    var = np.full(2, max(float(np.var(z)), 0.02))
    mix = np.array([.5, .5])
    for _ in range(80):
        logp = np.log(np.maximum(mix, 1e-8))[None, :] - .5 * np.log(2 * np.pi * var)[None, :] - .5 * ((z[:, None] - mu) ** 2 / var)
        prob = np.exp(logp - logp.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        mass = prob.sum(axis=0) + 1e-9
        new_mu = (prob * z[:, None]).sum(axis=0) / mass
        new_var = np.maximum((prob * (z[:, None] - new_mu) ** 2).sum(axis=0) / mass, 0.0025)
        new_mix = mass / mass.sum()
        if np.max(np.abs(new_mu - mu)) < 1e-7:
            mu, var, mix = new_mu, new_var, new_mix
            break
        mu, var, mix = new_mu, new_var, new_mix
    order = np.argsort(mu); mu, var, mix = mu[order], var[order], mix[order]
    separation = float((mu[1] - mu[0]) / np.sqrt((var[0] + var[1]) / 2))
    usable = bool(separation >= 1.5 and min(mix) >= .02)
    return {"usable": usable, "reason": "ok" if usable else "poor_separation_or_rare_component",
            "log_means": mu.tolist(), "log_variances": var.tolist(), "mix": mix.tolist(),
            "separation": separation, "training_samples": int(len(y))}


def weak_probability(y: np.ndarray, label: dict) -> np.ndarray:
    y = np.asarray(y, dtype=float).reshape(-1)
    result = np.full(len(y), np.nan)
    if not label.get("usable"):
        return result
    valid = np.isfinite(y) & (y >= 0)
    z = np.log1p(y[valid]); mu = np.asarray(label["log_means"]); var = np.asarray(label["log_variances"]); mix = np.asarray(label["mix"])
    logp = np.log(np.maximum(mix, 1e-8))[None, :] - .5 * np.log(2 * np.pi * var)[None, :] - .5 * ((z[:, None] - mu) ** 2 / var)
    p = np.exp(logp - logp.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
    result[valid] = p[:, 1]
    return result


def sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -35., 35.)))


def ridge(x, y, weights, alpha=2.0):
    x, y, weights = np.asarray(x), np.asarray(y), np.asarray(weights)
    reg = np.eye(x.shape[1]) * alpha; reg[-1, -1] = 1e-6
    return np.linalg.solve(x.T @ (x * weights[:, None]) + reg, x.T @ (y * weights))


def _equal_user_weights(users):
    users = np.asarray(users)
    w = np.zeros(len(users), dtype=float)
    for user in np.unique(users):
        m = users == user
        w[m] = 1. / m.sum()
    return w * len(w) / w.sum()


def fit_joint(x, scales, y, users, weak, *, alpha=2.0, epochs=400):
    """Learn classifier and regime regressors; one fit, no inner LOO."""
    x = np.asarray(x, dtype=float); scales = np.asarray(scales, dtype=float)
    y = np.asarray(y, dtype=float); users = np.asarray(users); weak = np.asarray(weak, dtype=float)
    if len(y) < 32 or not (len(x) == len(scales) == len(y) == len(users) == len(weak)):
        raise ValueError("at least 32 aligned training samples required")
    w = _equal_user_weights(users)
    mu = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w)); sd[sd < 1e-8] = 1.
    xx = np.column_stack([(x - mu) / sd, np.ones(len(x))])
    yn = y / scales
    base = ridge(xx, yn, w, alpha)
    valid = np.isfinite(weak) & (np.abs(weak - .5) >= .25)
    # No state claim when the training pool cannot support both states.
    if valid.sum() < 32 or not (np.any(weak[valid] < .5) and np.any(weak[valid] >= .5)):
        return {"mean": mu, "std": sd, "base": base, "on": base, "off": base,
                "state_weights": np.zeros(xx.shape[1]), "state_available": False}
    xv = xx[valid]; yv = weak[valid]; wv = _equal_user_weights(users[valid])
    wv *= np.maximum(np.abs(yv - .5) * 2., .05)
    wv /= wv.sum()
    beta = np.zeros(xx.shape[1])
    for _ in range(int(epochs)):
        grad = xv.T @ (wv * (sigmoid(xv @ beta) - yv))
        grad[:-1] += 0.01 * beta[:-1]
        beta -= .15 * grad
    # Regime models use confident training targets only, balanced by user.
    on_w = wv * yv * len(yv); off_w = wv * (1 - yv) * len(yv)
    on = ridge(xv, yn[valid], on_w, alpha)
    off = ridge(xv, yn[valid], off_w, alpha)
    return {"mean": mu, "std": sd, "base": base, "on": on, "off": off,
            "state_weights": beta, "state_available": True}


def predict_joint(model, x, scales):
    x = np.asarray(x, dtype=float); scales = np.asarray(scales, dtype=float)
    xx = np.column_stack([(x - model["mean"]) / model["std"], np.ones(len(x))])
    if model["state_available"]:
        prob = sigmoid(xx @ model["state_weights"])
        yn = prob * np.maximum(xx @ model["on"], 0.) + (1 - prob) * np.maximum(xx @ model["off"], 0.)
    else:
        prob = np.full(len(x), np.nan)
        yn = np.maximum(xx @ model["base"], 0.)
    return np.maximum(yn * scales, 0.), prob
