"""Synthetic split contracts only; no private data or model fitting."""
import numpy as np
import pandas as pd
import pytest

from nilm.preprocess.splits import initial_split
from nilm.v3_runtime.preprocess.pooled_splits import assign_pooled_splits
from nilm.v3_runtime.pipeline.group_oof import group_folds
from nilm.v3_runtime.pipeline.user_config import resolve_user_config


def fixture_frames():
    idx = pd.date_range('2026-01-01', periods=96*30, freq='15min')
    y = pd.Series(np.repeat([0.]*10+[200.]*10+[800.]*10, 96), index=idx)
    return idx, y, {'a': (idx, y, 10.), 'b': (idx, y*2, 10.), 'held': (idx, y*100, 10.)}


def test_v3_level_matches_single_user_same_ratios_and_strata():
    idx, y, frames = fixture_frames()
    audit = {}
    result = assign_pooled_splits(frames, ['a','b'], ['held'], .2, 'stratified_by_level', audit=audit)
    single = initial_split(idx, [.8,.2,0], 'stratified_by_level', target=y, on_thr_w=10.)
    for day, split in result['a'].items():
        assert single[split].loc[day].all()
    assert set(result['held'].values()) == {'test'}
    assert set(result['a'].values()) == {'train','val'}
    assert set(audit) == {'a','b'}
    assert all(v == {'train':8, 'val':2} for v in audit['a']['by_level'].values())
    assert audit['a']['levels'][0]['level_center_w'] == 200
    assert audit['b']['levels'][0]['level_center_w'] == 400


def test_held_labels_cannot_change_training_day_assignments():
    _, _, frames = fixture_frames()
    before = assign_pooled_splits(frames, ['a','b'], ['held'], .2, 'stratified_by_level')
    frames['held'] = (frames['held'][0], pd.Series(np.nan, index=frames['held'][0]), -1.)
    after = assign_pooled_splits(frames, ['a','b'], ['held'], .2, 'stratified_by_level')
    assert before == after
    for train, held, _ in group_folds(['a','b','held'], {'a':'g1','b':'g1','held':'g2'}, True):
        audit = {}
        result = assign_pooled_splits(frames, train, held, .2,
                                      {u: 'time' if u == 'held' else 'stratified_by_level' for u in train}, audit=audit)
        assert not set(audit) & set(held)
        assert all(set(result[u].values()) == {'test'} for u in held)


def test_level_options_sparse_all_off_missing_and_overlap_guard():
    idx = pd.date_range('2026-01-01', periods=96*4, freq='15min')
    y = pd.Series(np.repeat([0.,100.,500.,np.nan],96), index=idx)
    audit = {}
    assign_pooled_splits({'a':(idx,y,10.)}, ['a'], [], .2, 'stratified_by_level', audit=audit)
    assert '无有效目标' in audit['a']['by_level']
    assert '未开机' in audit['a']['by_level']
    assert audit['a']['warning']
    with pytest.raises(ValueError):
        assign_pooled_splits({'a':(idx,y,10.)}, ['a'], ['a'], .2, 'stratified_by_level')
    with pytest.raises(ValueError):
        assign_pooled_splits({'a':(idx,y,10.)}, ['a'], [], .2, 'stratified_by_level',
                             power_level_options={'a': {'unknown': 1}})
    key='800080270733_4206673297219'
    assert resolve_user_config(key, {key:{'split_strategy':'stratified_by_level'}})['split_strategy'] == 'stratified_by_level'


def test_pool_scope_ignores_extra_dates_and_no_target_errors():
    idx, y, frames = fixture_frames()
    future = pd.Series(10000., index=pd.date_range('2028-01-01', periods=96, freq='15min'))
    before = assign_pooled_splits(frames, ['a'], ['held'], .2, 'stratified_by_level')
    frames['a']=(idx,pd.concat([y,future]),10.)
    assert before == assign_pooled_splits(frames,['a'],['held'],.2,'stratified_by_level')
    with pytest.raises(ValueError):
        assign_pooled_splits({'a':(idx,y,0.)},['a'],[],.2,'stratified_by_level')
