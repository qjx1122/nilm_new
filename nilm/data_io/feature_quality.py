"""Shared native bus sample quality rules for all CSV runtimes."""
import logging

import pandas as pd

FEATURE87_ABS_LIMIT = 1000


def filter_feature87_outliers(frame, source):
    """Drop entire native rows whose numeric feature magnitude exceeds the limit."""
    if 'load_iden_data87' not in frame:
        return frame
    values = pd.to_numeric(frame['load_iden_data87'], errors='coerce')
    invalid = values.abs().gt(FEATURE87_ABS_LIMIT).fillna(False)
    if invalid.any():
        logging.getLogger('nilm.data_quality').warning(
            '%s: removed %d bus rows with |load_iden_data87| > %s',
            source, int(invalid.sum()), FEATURE87_ABS_LIMIT)
    result = frame.loc[~invalid].copy()
    result.attrs['feature87_outliers_removed'] = int(invalid.sum())
    result.attrs['feature87_outlier_times'] = list(frame.index[invalid])
    return result
