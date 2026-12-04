import numpy as np
import pandas as pd
import pytest
from nilm.pooled_runtime.preprocess.bus_health import audit_bus_sources
from nilm.pooled_runtime.pipeline.power_policy import (
    power_diagnostics, fusion_is_safe, reweight_high_power,
)
from nilm.pooled_runtime.pipeline.state_objective import state_policy_rank


def test_bus_recovery_is_explicit_measured_and_non_mutating():
    bus = pd.DataFrame({'ptotal': [0.] * 100, 'pa': [1.] * 100,
                        'pb': [2.] * 100, 'pc': [3.] * 100})
    out, info = audit_bus_sources(bus)
    assert not info['available'] and not info['recovered']
    out, info = audit_bus_sources(bus, 'phase_sum_if_total_invalid')
    assert info['available'] and info['recovered']
    assert (out.ptotal == 6).all() and (bus.ptotal == 0).all()
    with pytest.raises(ValueError, match='unavailable'):
        audit_bus_sources(bus, 'strict')
    bus['pc'] = np.nan
    assert not audit_bus_sources(bus, 'phase_sum_if_total_invalid')[1]['available']


def test_valid_total_not_replaced_and_zero_phases_not_invented():
    bus = pd.DataFrame({'ptotal': [7.] * 100, 'pa': [0.] * 100,
                        'pb': [0.] * 100, 'pc': [0.] * 100})
    out, info = audit_bus_sources(bus, 'phase_sum_if_total_invalid')
    assert not info['recovered'] and info['available']
    assert (out.pa == 0).all() and (out.ptotal == 7).all()
    bus['ptotal'] = 0.
    assert not audit_bus_sources(bus, 'phase_sum_if_total_invalid')[1]['available']


def test_fusion_guard_blocks_per_user_and_high_band_regression():
    y = np.array([0., 0., 100., 200.] * 2)
    users = np.repeat(['a', 'b'], 4)
    caps = {'a': 200., 'b': 200.}; thr = {'a': 10., 'b': 10.}
    raw = np.array([30., 30., 100., 200.] * 2)
    baseline = power_diagnostics(y, raw, users, caps, thr)
    candidate = power_diagnostics(y, raw * .8, users, caps, thr)
    assert not fusion_is_safe(baseline, candidate)
    assert fusion_is_safe(baseline, baseline)
    assert not fusion_is_safe(baseline, {'a': baseline['a']})
    better = power_diagnostics(y, y, users, caps, thr)
    assert fusion_is_safe(baseline, better)


def test_high_power_training_weight_preserves_each_users_mass():
    users = np.repeat(['a', 'b'], 4)
    y = np.array([0., 10., 20., 100.] * 2)
    w = np.array([1.] * 4 + [2.] * 4)
    new = reweight_high_power(w, y, users, {'a': 5., 'b': 5.}, 2.)
    for u in ['a', 'b']:
        mask = users == u
        assert new[mask].sum() == pytest.approx(w[mask].sum())
        assert new[mask][-1] > w[mask][-1]
    assert np.allclose(reweight_high_power(w, y, users, {'a': 5., 'b': 5.}), w)
    with pytest.raises(ValueError):
        reweight_high_power(w, y, users, {'a': 5., 'b': 5.}, .5)


def test_state_score_omission_stability_and_order_invariance():
    rank = state_policy_rank([1., .8, .4])
    assert rank[0] == pytest.approx(-.2)
    assert rank == state_policy_rank([.4, 1., .8])
    assert state_policy_rank([.81] * 3) > rank
