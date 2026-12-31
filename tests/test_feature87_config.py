import json

import pandas as pd
import pytest

from nilm.analysis.feature87_unsupervised import load_config, fit_unsupervised_profile, _cluster_gate, _provisional_gate


def test_config_override_and_validation(tmp_path):
    path = tmp_path / 'override.json'
    path.write_text(json.dumps({'magnitude_quantile': .9, 'magnitude_mad_multiplier': 2}))
    cfg = load_config(path)
    s = pd.Series(range(100), index=pd.date_range('2026-01-01', periods=100, freq='5min'), dtype=float)
    profile = fit_unsupervised_profile(s, cfg)
    assert profile['magnitude_gate']['quantile'] == pytest.approx(89.1)
    assert profile['config']['magnitude_mad_multiplier'] == 2
    path.write_text(json.dumps({'min_score': 2}))
    with pytest.raises(ValueError):
        load_config(path)


def test_cluster_gate_separation_and_support(tmp_path):
    path = tmp_path / 'cluster.json'
    path.write_text(json.dumps({'magnitude_gate_mode': 'cluster_separation', 'cluster_min_days': 2}))
    cfg = load_config(path)
    idx = pd.date_range('2026-01-01', periods=600, freq='5min')
    s = pd.Series(([10.] * 50 + [25.] * 40 + [120.] * 10) * 6, index=idx)
    gate = _cluster_gate(s, cfg)
    assert gate['accepted'] and gate['proposed_threshold'] == 72.5
    assert fit_unsupervised_profile(s, cfg)['magnitude_gate']['source'] == 'bus_cluster_separation'
    cfg['cluster_min_samples'] = 100
    assert not _cluster_gate(s, cfg)['accepted']
    path.write_text(json.dumps({'typo': 1}))
    with pytest.raises(ValueError):
        load_config(path)


def test_provisional_only_for_sample_shortfall():
    cfg = load_config()
    diag = dict(checks=dict(center_ratio=True, gap=True, robust_separation=True,
                            samples=False, fraction=True, days=True), gap=10, high_count=2)
    assert _provisional_gate(diag, cfg)
    diag['checks']['days'] = False
    assert not _provisional_gate(diag, cfg)
    diag['checks']['days'] = True
    diag['high_count'] = 1
    assert not _provisional_gate(diag, cfg)
