import json
import numpy as np
import pandas as pd
import pytest
from nilm.pooled_runtime.pipeline.state_calibration import select_state_policy
from nilm.pooled_runtime.preprocess.bus_health import apply_active_power_polarity, audit_bus_sources
from test_pooled_bus_fallback import fixture_pre, config
from nilm.pipeline import pooled_task as task


def test_joint_calibration_fits_low_probabilities_and_temporal_blocks():
    idx = pd.date_range('2026-01-01', periods=96*4, freq='15min')
    truth = (idx.hour >= 10) & (idx.hour < 18)
    p = np.where(truth, .08, .01)
    a = select_state_policy(truth.astype(float), p, ['a']*len(idx), idx, {'a': .5})
    assert .01 < a['threshold'] <= .08
    assert len(a['block_f1']) == 2 and min(a['block_f1'].values()) == 1
    assert a['n_candidates'] == 39*16
    # Row order cannot change chronology or chosen calibration policy.
    order = np.arange(len(idx))[::-1]
    b = select_state_policy(truth[order].astype(float), p[order], ['a']*len(idx), idx[order], {'a': .5})
    assert a == b


def test_joint_calibration_fallback_and_bad_probability():
    idx = pd.date_range('2026-01-01', periods=10, freq='15min')
    a = select_state_policy(np.zeros(10), np.ones(10)*.2, ['a']*10, idx, {'a': 1})
    assert a['source'] == 'no_two_class_calibration_blocks'
    with pytest.raises(ValueError):
        select_state_policy(np.ones(10), np.ones(10)*2, ['a']*10, idx, {'a': 1})


def test_explicit_polarity_before_cleaning_never_autoflips():
    bus = pd.DataFrame({'pa': [-1.]*100, 'pb': [-2.]*100, 'pc': [-3.]*100, 'ia': [1.]*100})
    assert not audit_bus_sources(bus)[1]['available']
    fixed = apply_active_power_polarity(bus, -1)
    assert audit_bus_sources(fixed)[1]['available'] and (fixed.ia == 1).all()
    assert (bus.pa == -1).all()
    assert audit_bus_sources(bus)[1]['selected_before']['negative_fraction'] == 1
    with pytest.raises(ValueError):
        apply_active_power_polarity(bus, 0)


def test_unavailable_training_bus_excluded_but_test_is_retained(tmp_path):
    pre = fixture_pre(); keys = list(pre)
    # Broken third user is in training; healthy second user is held out.
    task._train_one_fold(pre, [keys[0], keys[2]], [keys[1]], config(), tmp_path, 'fold')
    meta = json.loads((tmp_path/'fold/meta.json').read_text())
    assert meta['signal_training_excluded_users'] == [keys[2]]
    assert meta['effective_signal_train_samples_by_user'][keys[2]] == 0
    assert keys[2] not in meta['postprocess_validation_calibration_by_model']['ridge']['calibrated_users']
    # Invalid-bus labels are allowed ONLY in the explicitly labelled time prior.
    assert keys[2] in meta['bus_fallback_policy']['time_prior']['training_users']
    rows = pd.read_csv(tmp_path/'fold/metrics_deployed_state_by_user.csv')
    assert keys[1] in set(rows[rows['split']=='test'].user_key)
    # Changing a bad training user's labels cannot change the fitted signal scaler.
    pre[keys[2]]['y_phys'][:] = 1e8
    pre[keys[2]]['y_norm'][:] = 1e8
    task._train_one_fold(pre, [keys[0], keys[2]], [keys[1]], config(), tmp_path, 'other')
    other = json.loads((tmp_path/'other/meta.json').read_text())
    assert meta['scaler'] == other['scaler']
    first = pd.read_csv(tmp_path/'fold/metrics_by_user.csv')
    second = pd.read_csv(tmp_path/'other/metrics_by_user.csv')
    a = first[(first.user_key == keys[1]) & (first['split'] == 'test')]
    b = second[(second.user_key == keys[1]) & (second['split'] == 'test')]
    np.testing.assert_allclose(a[['mae', 'rmse', 'f1']], b[['mae', 'rmse', 'f1']])
