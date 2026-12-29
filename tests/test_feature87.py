import numpy as np
import pandas as pd

from nilm.analysis.feature87 import analyze_feature87, add_comparison_events, _references


def test_native_events_and_daily_comparisons(tmp_path):
    idx = pd.date_range('2026-03-02', periods=24, freq='5min')
    file = tmp_path / 'e241_123_456-Ch1-260302-260302.csv'
    x = np.full(len(idx), 10.)
    x[2], x[3], x[11] = -150, -180, -160
    pd.DataFrame({'event_time': idx, 'load_iden_data87': x}).to_csv(file, index=False)
    ti = pd.date_range('2026-03-02', periods=8, freq='15min')
    target = pd.Series([0, 5, 5, 0, 5, 0, 0, 0], index=ti)
    events = analyze_feature87([file], target, 1, tmp_path)
    assert events == [idx[3], idx[11]]
    metrics = pd.read_csv(tmp_path / 'feature87/matching_metrics.csv')
    assert metrics.loc[metrics.window_minutes == 15, 'tp'].iloc[0] == 2
    out = tmp_path / 'bus_baselines'
    out.mkdir()
    pd.DataFrame({'日期': ['2026-03-02', '2026-03-03'], '原列': ['a', 'b']}).to_csv(
        out / 'comparisons.csv', index=False)
    add_comparison_events(tmp_path, events)
    comp = pd.read_csv(out / 'comparisons.csv')
    assert comp['是否发生启动事件'].tolist() == [1, 0]
    assert comp.loc[0, '事件发生时刻'] == '00:15，00:55'
    assert comp['原列'].tolist() == ['a', 'b']


def test_reference_does_not_bridge_missing_slots():
    idx = pd.to_datetime(['2026-03-02 00:00', '2026-03-02 00:30'])
    assert _references(pd.Series([0, 5], index=idx), 1) == []


def test_no_feature_or_target(tmp_path):
    assert analyze_feature87([], None, None, tmp_path) == []
    metrics = pd.read_csv(tmp_path / 'feature87/matching_metrics.csv')
    assert metrics['tp'].isna().all()


def test_absolute_clusters_preserve_signed_values(tmp_path):
    idx = pd.date_range('2026-03-02', periods=12, freq='5min')
    file = tmp_path / 'e241_123_456-Ch1-260302-260302.csv'
    values = [0, 0, 150, -150, 0, 0, 20, -20, 0, 0, 0, 0]
    pd.DataFrame({'event_time': idx, 'load_iden_data87': values}).to_csv(file, index=False)
    events = analyze_feature87([file], None, None, tmp_path)
    aligned = pd.read_csv(tmp_path / 'feature87/aligned.csv')
    assert aligned.feature87.tolist() == values
    assert aligned.cluster_abs.iloc[2] == aligned.cluster_abs.iloc[3]
    assert events == [idx[2], idx[3]]
    assert (tmp_path / 'feature87/cluster_summary_abs.csv').exists()
