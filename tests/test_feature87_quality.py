import importlib

import pandas as pd
import pytest


@pytest.mark.parametrize('module', ['nilm.data_io.csv_source',
                                    'nilm.pooled_runtime.data_io.csv_source',
                                    'nilm.v3_runtime.data_io.csv_source'])
def test_bus_outliers_removed_before_processing(tmp_path, module):
    reader = importlib.import_module(module)
    path = tmp_path / 'bus.csv'
    pd.DataFrame({'event_time': pd.date_range('2026-01-01', periods=5, freq='5min'),
                  'load_iden_data87': [-1001, -1000, 0, 1000, 1001],
                  'other': [1, 2, 3, 4, 5]}).to_csv(path, index=False)
    frame = reader._read_ts(path, 'event_time')
    assert frame.other.tolist() == [2, 3, 4]
    assert frame.attrs['feature87_outliers_removed'] == 2
    branch = tmp_path / 'branch.csv'
    pd.DataFrame({'time': ['2026-01-01'], 'p1': [1001]}).to_csv(branch, index=False)
    assert len(reader._read_ts(branch, 'time')) == 1
