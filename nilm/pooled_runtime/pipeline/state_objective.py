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
