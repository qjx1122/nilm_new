import numpy as np
import pandas as pd
import pytest
from nilm.pipeline.level_calibration import (
    calibration_training_days, freeze_level_threshold, reserve_calibration_masks)


def fixture():
    idx = pd.date_range('2026-01-01', periods=10 * 96, freq='15min')
    return pd.Series(np.tile([0., 500.], len(idx)//2), index=idx), {'split_ratios': [.6, .2, .2]}


def test_default_training_dates_frozen_no_eval_reads():
    target, cfg = fixture()
    calls = []
    def estimator(sample, **kwargs):
        calls.append(sample.copy())
        return 10., {'confidence': 'high'}
    threshold, audit, days = freeze_level_threshold(target, target, cfg, estimator)
    assert len(calls) == 1 and len(days) == 6 and len(calls[0]) == 6*96
    assert audit['frozen'] and audit['calibration_samples'] == 576
    changed = target.copy()
    changed.loc[changed.index >= '2026-01-07'] = 999999
    freeze_level_threshold(changed, changed, cfg, estimator)
    pd.testing.assert_series_equal(calls[0], calls[1])
    masks = {n: pd.Series(False, index=target.index) for n in ('train','val','test')}
    masks['val'].loc[:'2026-01-08'] = True
    masks['test'].loc['2026-01-09':] = True
    result = reserve_calibration_masks(masks, target.index, days)
    assert result['train'].sum() == 576
    assert not (result['train'] & (result['val'] | result['test'])).any()
    assert masks['train'].sum() == 0


def test_explicit_train_dates_and_eval_exclusion():
    target, cfg = fixture()
    cfg['splits'] = {'train': {'include': [['2026-01-02','2026-01-04']]},
                     'test': {'include': [['2026-01-04','2026-01-04']]}}
    days, source = calibration_training_days(target.index, cfg)
    assert list(days.day) == [2,3] and source == 'splits.train.include'


def test_low_confidence_empty_small_and_partial_fail():
    target, cfg = fixture()
    with pytest.raises(ValueError, match='低置信'):
        freeze_level_threshold(target, target, cfg,
                               lambda *a, **k: (10., {'confidence':'low'}))
    with pytest.raises(ValueError, match='不足96'):
        freeze_level_threshold(target.iloc[:80], target,
                               {**cfg, 'splits': {'train': {'include': [['2026-01-01','2026-01-01']]}}})
    cfg['splits'] = {'train': {'include': [['2026-01-01 12:00','2026-01-02']]}}
    with pytest.raises(ValueError, match='整日'):
        calibration_training_days(target.index,cfg)
    empty = {n: pd.Series(False,index=target.index) for n in ('train','val','test')}
    with pytest.raises(ValueError, match='为空'):
        reserve_calibration_masks(empty,target.index,target.index.normalize().unique()[:2])


def test_real_estimator_and_level_split_integration():
    from nilm.preprocess.splits import build_split_masks
    target, cfg = fixture()
    threshold, audit, days = freeze_level_threshold(target, target, cfg)
    assert audit['confidence'] == 'high'
    masks = build_split_masks(target.index, cfg['split_ratios'], 'stratified_by_level',
                              target=target, on_thr_w=threshold)
    masks = reserve_calibration_masks(masks, target.index, days)
    for name in ('val','test'):
        assert not masks[name].loc[target.index.normalize().isin(days)].any()
    assert all(sum(int(m.loc[stamp]) for m in masks.values()) == 1 for stamp in target.index)
