import json

import numpy as np
import pandas as pd

from nilm.analysis.feature87_unsupervised import fit_unsupervised_profile, run_unsupervised


def test_bus_only_profile_and_isolated_outputs(tmp_path):
    idx = pd.date_range('2026-01-01', periods=600, freq='5min')
    values = np.tile([-2., 20.], 300)
    values[[30, 120, 210, 300, 390, 480, 570]] = [-150, 150, -160, 160, -155, 155, -150]
    profile = fit_unsupervised_profile(pd.Series(values, index=idx))
    assert profile['mode'] == 'bus_unsupervised'
    assert profile['magnitude_gate']['threshold'] is not None
    bus = tmp_path / 'e241_123_456-Ch1-260101-260101.csv'
    pd.DataFrame({'event_time': idx, 'load_iden_data87': values}).to_csv(bus, index=False)
    original = tmp_path / 'feature87'
    original.mkdir()
    (original / 'detector_profile.json').write_text('unchanged')
    run_unsupervised(tmp_path, [bus], training=True)
    out = tmp_path / 'feature87_unsupervised'
    saved = json.loads((out / 'detector_profile.json').read_text())
    assert saved['mode'] == 'bus_unsupervised'
    assert (original / 'detector_profile.json').read_text() == 'unchanged'
    run_unsupervised(tmp_path, [bus], profile_path=out / 'detector_profile.json')
    assert (out / 'detected_events.csv').exists()
