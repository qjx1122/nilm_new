"""Joint state threshold/run-length calibration on training calibration days only."""
import numpy as np
import pandas as pd
from nilm.pooled_runtime.pipeline.pooled_policy import postprocess_contiguous
from nilm.pooled_runtime.pipeline.state_objective import state_quality_rank


def select_state_policy(y, probability, users, index, thresholds):
    y = np.asarray(y, float).reshape(-1)
    p = np.asarray(probability, float).reshape(-1)
    users = np.asarray(users)
    index = pd.DatetimeIndex(index)
    if not (len(y) == len(p) == len(users) == len(index)) or not len(y):
        raise ValueError('state calibration requires nonempty aligned arrays')
    if not np.isfinite(y).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('state calibration requires finite targets and probabilities in [0,1]')
    blocks = []
    has_two_class_user = False
    excluded = []
    for user in sorted(set(users.tolist())):
        mask = users == user
        user_truth = y[mask] >= thresholds[user]
        has_two_class_user |= bool(user_truth.any() and (~user_truth).any())
        days = sorted(set(index[mask].normalize()))
        halves = [days] if len(days) < 2 else [days[:len(days)//2], days[len(days)//2:]]
        for part, subset in enumerate(halves):
            ix = np.flatnonzero(mask & index.normalize().isin(subset))
            truth = y[ix] >= thresholds[user]
            name = f'{user}/block{part}'
            if len(truth):
                blocks.append((name, ix, truth))
            else:
                excluded.append(name)
    if not blocks or not has_two_class_user:
        return {'threshold': .5, 'post_min_on': 1, 'post_fill_short_off': 0,
                'source': 'no_two_class_calibration_blocks', 'calibration_users': sorted(set(users.tolist())),
                'excluded_blocks': excluded}
    candidates = []
    best = None
    for threshold in np.round(np.arange(.025, .976, .025), 3):
        for min_on in (1, 2, 3, 4):
            for fill_off in (0, 1, 2, 3):
                scores = {}
                block_metrics = {}
                for name, ix, truth in blocks:
                    pred = postprocess_contiguous(p[ix], index[ix], threshold, min_on, fill_off)
                    tp = np.sum(truth & pred); fp = np.sum(~truth & pred); fn = np.sum(truth & ~pred)
                    tn = np.sum(~truth & ~pred)
                    denom = 2 * tp + fp + fn
                    scores[name] = float(2 * tp / denom) if denom else None
                    block_metrics[name] = {'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
                                           'f1': scores[name] if scores[name] is not None else 0.}
                rank = state_quality_rank(block_metrics)
                key = (rank, -abs(float(threshold) - .5), -min_on, -fill_off)
                candidate = {'threshold': float(threshold), 'post_min_on': min_on,
                             'post_fill_short_off': fill_off, 'rank': rank}
                candidates.append(candidate)
                if best is None or key > best[0]:
                    best = (key, candidate, scores, block_metrics)
    return {**best[1], 'source': 'training_calibration_days_joint_temporal_blocks',
            'calibration_users': sorted(set(users.tolist())), 'block_f1': best[2], 'block_metrics': best[3],
            'excluded_blocks': excluded, 'n_candidates': len(candidates),
            'candidate_scores': candidates,
            'selection_objective': 'worst_block_omission_min_f1_specificity_shortfall_below_0.8'}
