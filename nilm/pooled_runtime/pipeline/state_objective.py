"""Training-only state policy ranking; no user-specific thresholds or test tuning."""
import numpy as np


def state_policy_rank(scores, target=0.8):
    """Prioritize aggregate per-user shortfall, then macro and worst F1.

    Zero deficit means reaching the validation target, not a generalization
    guarantee. Callers must supply only independent training-user validation.
    """
    values = np.asarray(list(scores), dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("state policy scores must be nonempty and finite")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("F1 scores must be in [0, 1]")
    return (-float(np.mean(np.maximum(target - values, 0))),
            float(np.mean(values)), float(np.min(values)))
