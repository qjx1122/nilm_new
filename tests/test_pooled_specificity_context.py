import numpy as np
import pandas as pd
import pytest
from nilm.pooled_runtime.pipeline.state_objective import state_quality_rank
from nilm.pooled_runtime.pipeline.state_calibration import select_state_policy
from nilm.pooled_runtime.pipeline.target_context import with_target_context
from nilm.pipeline.pooled_task import _select_deployment_state_path


def metric(tp, fp, fn, tn):
    den = 2*tp+fp+fn
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'f1': 2*tp/den if den else 0.}


def test_all_on_cannot_win_on_positive_prevalence_alone():
    all_on = {'a': metric(90,10,0,0), 'b': metric(90,10,0,0)}
    useful = {'a': metric(80,1,10,9), 'b': metric(80,1,10,9)}
    assert all_on['a']['f1'] > useful['a']['f1']
    assert state_quality_rank(useful) > state_quality_rank(all_on)
    path, info = _select_deployment_state_path({'per_user': all_on}, {'per_user': useful})
    assert path == 'state_head'
    assert info['quality_scored_users'] == ['a','b']


def test_single_class_blocks_constrain_specificity_and_recall():
    assert state_quality_rank({'off': metric(0,0,0,10)}) > state_quality_rank({'off': metric(0,10,0,0)})
    assert state_quality_rank({'on': metric(10,0,0,0)}) > state_quality_rank({'on': metric(0,0,10,0)})


def test_calibration_keeps_off_only_half_and_avoids_always_on():
    idx = pd.date_range('2026-01-01', periods=96*4, freq='15min')
    truth = np.r_[np.zeros(96*2), np.ones(96*2)]
    prob = np.where(truth, .9, .6)
    result = select_state_policy(truth, prob, ['u']*len(idx), idx, {'u': .5})
    assert .6 < result['threshold'] <= .9
    assert result['block_metrics']['u/block0']['fp'] == 0
    assert result['block_metrics']['u/block0']['tn'] == 96*2
    assert result['block_metrics']['u/block1']['tp'] == 96*2


def test_target_context_is_configuration_only_and_uses_effective_cap():
    row = {'cap': 100., 'on_thr_w': 10., 'feat': pd.DataFrame({'pbus': [0.,1.]}),
           'feature_names': ['pbus'], 'y_phys': pd.Series([0.,1.])}
    out = with_target_context(row)
    assert out['feat'].target_on_threshold_norm.tolist() == [.1,.1]
    assert list(row['feat']) == ['pbus']
    row['y_phys'][:] = 1e8
    pd.testing.assert_frame_equal(out['feat'], with_target_context(row)['feat'])
    row['cap'] = 200.
    assert with_target_context(row)['feat'].target_on_threshold_norm.iloc[0] == .05
    row['cap'] = np.nan
    with pytest.raises(ValueError):
        with_target_context(row)
