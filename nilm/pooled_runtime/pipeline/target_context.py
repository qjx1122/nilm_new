"""Expose configured target semantics without reading branch target values."""
import numpy as np


def with_target_context(row):
    """Append threshold/cap after cap resolution, preserving the caller's data.

    A shared state head otherwise sees different physical definitions of ON
    without knowing the configured threshold. Both values are bus/config-only.
    Old model bundles ignore this extra column when selecting saved features.
    """
    cap, threshold = float(row['cap']), float(row['on_thr_w'])
    if not np.isfinite(cap) or cap <= 0 or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('target context requires a positive finite cap and on threshold')
    result = dict(row)
    result['feat'] = row['feat'].copy()
    result['feat']['target_on_threshold_norm'] = threshold / cap
    result['feature_names'] = list(result['feat'].columns)
    return result
