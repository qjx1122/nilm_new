import json

import numpy as np
import pandas as pd

from nilm.analysis.feature87_detector import _candidates, fit_profile, detect, run_detector


def test_dynamic_detector_profile_and_unknown():
    idx = pd.date_range('2026-03-02', periods=120, freq='5min')
    s = pd.Series(np.tile([-2., 2.], 60), index=idx)
    s.iloc[[30, 60, 90]] = -150
    refs = [idx[30], idx[60]]
    profile = fit_profile(s, refs)
    assert profile['positive_count'] == 2
    assert profile['background_count'] > 0
    accepted, detail = detect(s, profile)
    assert idx[30] in accepted
    assert {'dynamic_threshold', 'template_score', 'confidence'} <= set(detail.columns)
    profile['positive'] = None
    accepted, detail = detect(s, profile)
    assert accepted == []
    assert (detail.status == 'unknown').all()


def test_history_only_and_merge():
    idx = pd.date_range('2026-03-02', periods=40, freq='5min')
    s = pd.Series(0., index=idx)
    s.iloc[20:22] = [-100, -120]
    params = dict(window=24, min_history=6, k=6., scale_floor=1., merge_minutes=10)
    times, baseline, threshold = _candidates(s, params)
    assert times == [idx[21]]
    changed = s.copy()
    changed.iloc[30:] = -9999
    _, _, other = _candidates(changed, params)
    pd.testing.assert_series_equal(threshold.iloc[:30], other.iloc[:30])


def test_profile_is_reused_for_inference(tmp_path):
    out = tmp_path / 'feature87'
    out.mkdir()
    idx = pd.date_range('2026-03-02', periods=100, freq='5min')
    s = pd.Series(np.tile([-2., 2.], 50), index=idx, name='feature87')
    s.iloc[30] = -150
    s.to_csv(out / 'aligned.csv')
    run_detector(tmp_path, [idx[30]], train_index=idx.floor('15min').unique())
    profile = json.loads((out / 'detector_profile.json').read_text(encoding='utf-8'))
    assert profile['positive_count'] == 1
    result = run_detector(tmp_path, [], profile_path=out / 'detector_profile.json')
    assert idx[30] in result
