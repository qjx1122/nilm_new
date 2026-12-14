"""V3-only power objectives. All context is from the current training/validation fold."""
import numpy as np


def user_power_score(truth, prediction, users):
    """Constraint-first validation rank in cap units; users contribute equally.

    This is validation selection, not a claim that all candidates are deployable.
    """
    truth = np.asarray(truth, float).reshape(-1)
    prediction = np.maximum(0., np.asarray(prediction, float).reshape(-1))
    users = np.asarray(users)
    if len(users) != len(truth) or len(prediction) != len(truth) or not len(truth):
        raise ValueError('invalid power validation coverage')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError('nonfinite power validation')
    metrics = {}
    for user in sorted(set(users)):
        y, p = truth[users == user], prediction[users == user]
        error = p-y
        mae = float(np.mean(np.abs(error)))
        sae = float(abs(error.sum()) / max(abs(y.sum()), 1e-9))
        sse = float(np.sum(error**2));sst = float(np.sum((y-y.mean())**2))
        r2 = (1-sse/sst if sst > 0 else (1. if sse == 0 else 0.)) if len(y) >= 2 else -1.
        metrics[str(user)] = dict(relative_mae=mae, sae=sae, r2=r2,
                                  signed_bias=float(error.mean()))
    return metrics


def constraint_rank(metrics, cfg=None):
    cfg = cfg or {}
    limits = [float(cfg.get('accept_max_relative_mae', .1)), float(cfg.get('accept_max_sae', .3))]
    r2min = float(cfg.get('accept_min_r2', 0.))
    if not metrics or not np.isfinite(limits+[r2min]).all() or min(limits) <= 0 or r2min >= 1:
        raise ValueError('invalid power constraints')
    values = list(metrics.values())
    def passed(v):
        return v['relative_mae'] <= limits[0] and v['sae'] <= limits[1] and v['r2'] >= r2min
    worst = max(max(v['relative_mae']/limits[0], v['sae']/limits[1],
                    (1-v['r2'])/(1-r2min)) for v in values)
    rank = (sum(not passed(v) for v in values), float(worst),
            float(np.mean([v['relative_mae'] for v in values])),
            float(np.mean([v['sae'] for v in values])))
    return rank, all(passed(v) for v in values)


def continuous_windows(context, length=16):
    """Nonoverlapping complete windows, never crossing user/day/gap boundaries."""
    import pandas as pd
    if length < 2:
        raise ValueError('energy window must contain at least two points')
    users = np.asarray(context['users'])
    index = pd.DatetimeIndex(context['index'])
    if len(users) != len(index) or index.hasnans:
        raise ValueError('invalid energy context')
    windows = []
    for user in sorted(set(users)):
        positions = np.flatnonzero(users == user)
        if len(positions) > 1 and np.any(np.diff(index[positions].asi8) <= 0):
            raise ValueError('energy timestamps must be strictly increasing per user')
        current = []
        for i in positions:
            if current and (index[i].normalize() != index[current[-1]].normalize() or
                            index[i]-index[current[-1]] != pd.Timedelta(minutes=15)):
                current = []
            current.append(i)
            if len(current) == length:
                windows.append(current)
                current = []
    return np.asarray(windows, dtype=int).reshape(-1, length)


def power_point_loss(pred, target, weight, params, mean, std, reference=None):
    import torch.nn.functional as F
    # Constraints/robustness apply to cap-domain power, NOT standardized z.
    u, y = pred*std+mean, target*std+mean
    kind = params.get('power_loss', 'mse')
    if kind == 'mse':
        point = (pred-target).square()
    elif kind == 'huber':
        delta = float(params.get('power_huber_delta', .05))
        if delta <= 0:
            raise ValueError('Huber delta must be positive')
        point = F.huber_loss(u, y, reduction='none', delta=delta)
    else:
        raise ValueError('unknown power_loss')
    loss = (point*weight[:, None]).mean()
    anchor = float(params.get('power_anchor_weight', 0.))
    if anchor < 0:
        raise ValueError('negative anchor weight')
    if anchor and reference is not None:
        loss = loss + anchor*((u-(reference*std+mean)).square()*weight[:, None]).mean()
    return loss
