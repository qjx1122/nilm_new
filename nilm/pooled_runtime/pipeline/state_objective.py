"""Training-only state policy ranking; no user-specific thresholds or test tuning."""
import numpy as np


def state_policy_rank(scores, target=0.8):
    """Prioritize worst user-omission shortfall, overall shortfall, macro, worst F1.

    Zero deficit means reaching the validation target, not a generalization
    guarantee. Callers must supply only independent training-user validation.
    """
    values = np.asarray(list(scores), dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("state policy scores must be nonempty and finite")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("F1 scores must be in [0, 1]")
    # Recompute the deficit after omitting each validation user. This prevents
    # one easy user from making a brittle pooled policy look safe. This is a
    # score stability check, not nested model retraining or an unbiased test.
    deficit = np.maximum(target - values, 0)
    worst_omission = max(float(np.delete(deficit, i).mean()) for i in range(len(values))) if len(values) > 1 else float(deficit[0])
    return (-worst_omission, -float(np.mean(deficit)),
            float(np.mean(values)), float(np.min(values)))


def state_quality_rank(per_user):
    """Guard off-state discrimination without replacing reported F1.

    For mixed blocks use min(F1,specificity); off-only blocks use specificity,
    on-only blocks use recall. This prevents an always-on policy winning merely
    because positives dominate. Only training calibration/policy data belong here.
    """
    scores = []
    for value in per_user.values():
        tp, fp, fn, tn = (float(value.get(k, 0)) for k in ('tp', 'fp', 'fn', 'tn'))
        if tp + fn > 0 and fp + tn > 0:
            scores.append(min(float(value['f1']), tn / (tn + fp)))
        elif fp + tn > 0:
            scores.append(tn / (tn + fp))
        elif tp + fn > 0:
            scores.append(tp / (tp + fn))
    return state_policy_rank(scores)
