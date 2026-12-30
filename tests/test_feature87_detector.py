import json

import numpy as np
import pandas as pd

from nilm.analysis.feature87_detector import _candidates, _window, _partial_window, _multi_templates, _fit_magnitude_gate, _reference_gate, fit_profile, detect, run_detector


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
    profile['positive'] = {'up': None, 'down': None}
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


def test_two_directions_and_missing_direction():
    idx = pd.date_range('2026-03-02', periods=120, freq='5min')
    s = pd.Series(0., index=idx)
    s.iloc[[30, 60, 90]] = [150, -150, 140]
    profile = fit_profile(s, [idx[30], idx[60]])
    assert profile['direction_counts'] == {'up': 1, 'down': 1}
    accepted, details = detect(s, profile)
    assert idx[30] in accepted and idx[60] in accepted
    assert set(details.direction) == {'up', 'down'}
    profile['positive']['up'] = None
    accepted, details = detect(s, profile)
    assert idx[30] not in accepted and idx[60] in accepted
    assert details.loc[details.direction == 'up', 'status'].eq('unknown').all()


def test_opposite_directions_do_not_merge():
    idx = pd.date_range('2026-03-02', periods=40, freq='5min')
    s = pd.Series(0., index=idx)
    s.iloc[20:22] = [100, -100]
    params = dict(window=24, min_history=6, k=6., scale_floor=1., merge_minutes=10)
    assert _candidates(s, params)[0] == [idx[20], idx[21]]


def test_reflected_template_and_jitter():
    idx = pd.date_range('2026-03-02', periods=100, freq='5min')
    s = pd.Series(0., index=idx)
    s.iloc[30] = -150
    s.iloc[60] = 150
    profile = fit_profile(s.iloc[:50], [idx[30]])
    assert profile['direction_counts']['up'] == 0
    assert profile['template_sources']['up'] == 'reflected_down'
    assert idx[60] in detect(s, profile)[0]
    jitter = pd.Series([1., 2., 3.], index=pd.to_datetime([
        '2026-03-02 00:00:20', '2026-03-02 00:05:12', '2026-03-02 00:10:00']))
    assert _window(jitter, jitter.index[-1]).tolist() == [1., 2., 3.]
    assert _window(jitter.iloc[1:], jitter.index[-1]) is None


def test_magnitude_gate_rejects_local_spikes_without_refitting():
    idx = pd.date_range('2026-03-02', periods=120, freq='5min')
    s = pd.Series(np.tile([-2., 2.], 60), index=idx)
    s.iloc[[30, 60]] = [-150, 150]
    profile = fit_profile(s.iloc[:80], [idx[30], idx[60]])
    gate = profile['magnitude_gate']['threshold']
    s.iloc[[90, 100, 110]] = [22, 29, -160]
    accepted, detail = detect(s, profile)
    assert gate is not None and 29 < gate < 150
    assert idx[90] not in accepted and idx[100] not in accepted
    low = detail[detail.event_time.isin([idx[90], idx[100]])]
    assert low.decision_reason.eq('below_magnitude_gate').all() and len(low) == 2
    assert idx[110] in accepted
    assert profile['magnitude_gate']['threshold'] == gate


def test_unseparated_clusters_and_legacy_profile_are_not_accepted():
    idx = pd.date_range('2026-03-02', periods=60, freq='5min')
    s = pd.Series(np.tile([0., 1., 2.], 20), index=idx)
    assert _fit_magnitude_gate(s)['threshold'] is None
    s.iloc[30] = -150
    profile = fit_profile(s, [idx[30]])
    profile['version'] = 2
    accepted, detail = detect(s, profile)
    assert accepted == []
    assert detail.decision_reason.eq('magnitude_gate_unavailable').all()


def test_high_magnitude_bypasses_mad_but_requires_template():
    idx = pd.date_range('2026-03-02', periods=60, freq='5min')
    s = pd.Series(np.tile([-40., 40.], 30), index=idx)
    s.iloc[40] = -203
    profile = dict(version=3, params=dict(window=24, min_history=6, k=6.,
                   scale_floor=1., merge_minutes=10, min_score=.6),
                   magnitude_gate={'threshold': 100.},
                   positive={'down': [0., 0., -200.], 'up': None},
                   background=[0., 0., 0.])
    assert idx[40] not in detect(s, profile, magnitude_trigger=False)[0]
    events, detail = detect(s, profile)
    assert idx[40] in events
    assert detail.set_index('event_time').loc[idx[40], 'trigger_source'] == 'magnitude'
    profile['positive']['down'] = None
    assert idx[40] not in detect(s, profile)[0]


def test_partial_window_and_multiple_templates():
    idx = pd.date_range('2026-03-02', periods=40, freq='5min')
    s = pd.Series(0., index=idx).drop(idx[28])
    s.loc[idx[30]] = -150
    assert _window(s, idx[30]) is None
    assert _partial_window(s, idx[30]) is not None
    templates = _multi_templates([np.array([0., 0., -v]) for v in range(100, 112)])
    assert len(templates) == 3


def test_reference_fallback_requires_support():
    idx = pd.date_range('2026-03-02', periods=120, freq='5min')
    s = pd.Series(np.tile([-23., 32.], 60), index=idx)
    s.iloc[[30, 60, 90]] = -88
    gate = dict(threshold=None, centers=[23., 32., 88.], source='insufficient_separation')
    params = dict(window=24, min_history=6, k=6., scale_floor=1., merge_minutes=10, match_minutes=15)
    assert _reference_gate(s, [], gate, params)['threshold'] is None
    learned = _reference_gate(s, [idx[30], idx[60], idx[90]], gate, params)
    assert learned['source'] == 'reference_supported_fallback'
    assert learned['threshold'] == 60
