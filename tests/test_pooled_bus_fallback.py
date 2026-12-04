"""General bus-scale fallback: no user-specific rules or held-out labels."""
import json
import numpy as np
import pandas as pd
import pytest

from nilm.pooled_runtime.preprocess.normalize import compute_cap_details
from nilm.pooled_runtime.pipeline.bus_fallback import resolve_fold_caps, fit_time_prior, time_prior_probability
from nilm.pipeline import pooled_task as task


def test_bus_cap_detects_invalid_without_treating_valid_one_as_failure():
    assert compute_cap_details(pd.Series([1., 1.]))['fallback_used'] is False
    assert compute_cap_details(pd.Series([1., 1.]))['cap'] == 1.
    for series in (pd.Series([0., 0.]), pd.Series([], dtype=float), pd.Series([np.nan, np.inf])):
        assert compute_cap_details(series)['fallback_used'] is True
    with pytest.raises(ValueError): compute_cap_details(pd.Series([1]), quantile=2)


def fixture_pre():
    idx=pd.date_range('2025-01-01', periods=96*12, freq='15min')
    on=((idx.hour>=8)&(idx.hour<18)).astype(float)
    target=pd.Series(on*50, index=idx)
    result={}
    for user, cap, broken in [('101_201',100.,False),('102_202',150.,False),('103_203',1.,True)]:
        bus_power=np.zeros(len(idx)) if broken else np.where(on,cap*.8,cap*.2)
        bus=pd.DataFrame({'pa':bus_power,'pb':0.,'pc':0.},index=idx)
        feat=pd.DataFrame({'pbus':bus_power/cap, 'slot':idx.hour*4+idx.minute//15,
                           'other':np.ones(len(idx))},index=idx)
        result[user]={'user_key':user,'feat':feat,'y_phys':target.copy(),'y_norm':target/cap,
                      'index':idx,'cap':cap,'cap_diagnostics':{'fallback_used':broken,
                          'bus_quantile': 0. if broken else cap*.8, 'reason':'nonpositive_bus_quantile' if broken else 'ok'},
                      'on_thr_w':10.,'feature_names':list(feat.columns),'bus_al':bus,
                      'target_cols':['p1'],'target_col_spec':'p1','target_component_count':1}
    return result


def config():
    return {'pooled':{'val_ratio':.4,'split_strategy':'time','pbus_mode':'raw',
                      'relative_threshold_enabled':False},
            'models':[{'name':'ridge','params':{'alpha':1.}}],
            'metrics':['mae','rmse','r2','sae','f1','accuracy','precision','recall','tp','fp','fn','tn'],
            'preprocess':{}}


def test_reference_cap_is_training_only_and_does_not_mutate_data():
    pre=fixture_pre(); train=['101_201','102_202']; out,ref=resolve_fold_caps(pre,train)
    assert ref==125 and out['103_203']['cap']==125 and pre['103_203']['cap']==1
    assert out['103_203']['y_norm'].max()==pytest.approx(.4)
    changed=fixture_pre(); changed['103_203']['y_phys'][:]=1e7
    _,ref2=resolve_fold_caps(changed,train)
    assert ref2==ref
    good=fixture_pre(); good['103_203']['cap_diagnostics']['fallback_used']=False
    assert resolve_fold_caps(good,train)[0]['103_203']['cap']==1
    for user in train: pre[user]['cap_diagnostics']['fallback_used']=True
    with pytest.raises(ValueError,match='no valid training-user'):
        resolve_fold_caps(pre,train)


def test_prior_ignores_all_test_labels():
    pre=fixture_pre(); keys=list(pre); idx=pre[keys[0]]['index']; times=idx.append(idx).append(idx)
    users=np.repeat(keys,len(idx)); y=np.concatenate([pre[k]['y_phys'].to_numpy() for k in keys])
    mask=users!=keys[2]; thr={k:10 for k in keys}
    a=fit_time_prior(y,users,times,mask,thr)
    y[~mask]=999999
    b=fit_time_prior(y,users,times,mask,thr)
    assert a==b and keys[2] not in a['training_users']
    np.testing.assert_array_equal(time_prior_probability(a,idx)>.5, pre[keys[0]]['y_phys'].to_numpy()>=10)


def test_loo_prior_replaces_all_off_and_matches_inference(tmp_path,monkeypatch):
    pre=fixture_pre(); keys=list(pre); train=keys[:2]; held=keys[2]; cfg=config()
    task._train_one_fold(pre,train,[held],cfg,tmp_path,'fold')
    fold=tmp_path/'fold'; meta=json.loads((fold/'meta.json').read_text())
    prior=meta['bus_fallback_policy']['time_prior']
    assert meta['bus_fallback_policy']['reference_cap']==125
    assert held not in prior['training_users'] and held not in prior.get('threshold_calibration',{}).get('calibration_users',[])
    assert meta['cap_diagnostics_by_user'][held]['cap_source']=='training_user_bus_median'
    rows=pd.read_csv(fold/'metrics_deployed_state_by_user.csv')
    test=rows[(rows['user_key']==held)&(rows['split']=='test')].iloc[0]
    assert test.state_path=='time_prior_bus_unavailable' and test.f1 > .99
    assert pre[held]['cap']==1  # reused folds retain original data
    # Changing held-out labels cannot change fitted fallback or trained scaler.
    other=fixture_pre(); other[held]['y_phys'][:]=0.; other[held]['y_norm'][:]=0.
    task._train_one_fold(other,train,[held],cfg,tmp_path,'other')
    meta2=json.loads((tmp_path/'other'/'meta.json').read_text())
    assert meta['bus_fallback_policy']==meta2['bus_fallback_policy'] and meta['scaler']==meta2['scaler']
    used_quantiles = []
    def load_pre(user, scan, user_cfg, base_cfg, **kwargs):
        used_quantiles.append(base_cfg['pooled']['cap_quantile'])
        return pre[held]
    monkeypatch.setattr(task, '_load_user_preprocessed', load_pre)
    cfg['pooled']['cap_quantile'] = .25  # Must use saved training value instead.
    result=task.run_pooled_infer(held,None,{'target_col':'p1','on_thr_w':10.},cfg,tmp_path/'infer',universal_dir=fold)
    assert used_quantiles == [.95]
    assert result.status=='OK', result.message
    idir=__import__('pathlib').Path(result.output_dir)
    inf=json.loads((idir/'meta.json').read_text()); metrics=json.loads((idir/'offline_postprocessed_metrics.json').read_text())
    assert inf['deployment_state_path']=='time_prior_bus_unavailable'
    assert inf['state_quality']=='low_confidence_training_time_prior' and inf['power_quality']=='unreliable_bus_cap'
    assert metrics['f1']==pytest.approx(test.f1)
    assert (idir/'offline_time_prior_metrics.json').exists() and not (idir/'offline_state_head_metrics.json').exists()
    # Old bundle has no reference or prior; do not silently produce misleading outputs.
    meta.pop('bus_fallback_policy'); (fold/'meta.json').write_text(json.dumps(meta))
    old=task.run_pooled_infer(held,None,{'target_col':'p1','on_thr_w':10.},cfg,tmp_path/'infer',universal_dir=fold)
    assert old.status=='FAILED' and '重新训练' in old.message
    # Old bundles still support a genuine positive cap of exactly one.
    pre[held]['cap_diagnostics'] = {'fallback_used': False, 'bus_quantile': 1., 'reason': 'ok'}
    old_valid = task.run_pooled_infer(held,None,{'target_col':'p1','on_thr_w':10.},cfg,tmp_path/'infer',universal_dir=fold)
    assert old_valid.status == 'OK', old_valid.message


def test_transformer_fallback_is_prior_not_all_off(tmp_path,monkeypatch):
    from nilm.pooled_runtime.models.base import BaseModel
    class AlwaysOffModel(BaseModel):
        def fit(self, *args, **kwargs): pass
        def predict(self, x, index=None): return np.full((len(x),1), .001)
        def predict_state_probability(self, x, index=None): return np.full(len(x), .001)
        def set_state_gate_threshold(self, threshold): pass
        def save(self, path): pass
    monkeypatch.setattr(task.MODEL_REGISTRY, 'create', lambda *a,**k: AlwaysOffModel())
    pre=fixture_pre(); keys=list(pre); cfg=config()
    cfg['models']=[{'name':'transformer','params':{'state_head_enabled':True,'user_balanced':True}}]
    task._train_one_fold(pre,keys[:2],keys[2:],cfg,tmp_path,'fold')
    rows=pd.read_csv(tmp_path/'fold'/'metrics_deployed_state_by_user.csv')
    test=rows[(rows.user_key==keys[2])&(rows['split']=='test')].iloc[0]
    assert test.state_path=='time_prior_bus_unavailable' and test.f1>.99
    head=pd.read_csv(tmp_path/'fold'/'metrics_state_head_by_user.csv')
    raw=head[(head.user_key==keys[2])&(head['split']=='test')].iloc[0]
    assert raw.f1==0  # no claim that the underlying state head has improved


def test_actual_transformer_prior_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    pre = fixture_pre(); keys = list(pre); cfg = config()
    cfg['models'] = [{'name': 'transformer', 'params': {
        'window': 4, 'epochs': 1, 'batch_size': 128, 'd_model': 8, 'nhead': 2,
        'num_layers': 1, 'device': 'cpu', 'user_balanced': True, 'state_head_enabled': True}}]
    task._train_one_fold(pre, keys[:2], keys[2:], cfg, tmp_path, 'fold')
    fold = tmp_path / 'fold'
    rows = pd.read_csv(fold / 'metrics_deployed_state_by_user.csv')
    row = rows[(rows.user_key == keys[2]) & (rows['split'] == 'test')].iloc[0]
    assert row.state_path == 'time_prior_bus_unavailable'
    monkeypatch.setattr(task, '_load_user_preprocessed', lambda *a, **k: pre[keys[2]])
    result = task.run_pooled_infer(keys[2], None, {'target_col': 'p1', 'on_thr_w': 10.},
                                   cfg, tmp_path / 'infer', universal_dir=fold)
    assert result.status == 'OK', result.message
    from pathlib import Path
    info = json.loads((Path(result.output_dir) / 'meta.json').read_text())
    metrics = json.loads((Path(result.output_dir) / 'offline_postprocessed_metrics.json').read_text())
    assert info['deployment_state_path'] == 'time_prior_bus_unavailable'
    assert metrics['f1'] == pytest.approx(row.f1)


def test_csv_preprocessing_loo_and_infer_on_zero_bus(tmp_path):
    """Exercise loaders, real feature construction, LOO and inference together."""
    import yaml
    from pathlib import Path
    from nilm.pooled_runtime.data_io.discovery import scan_root
    keys = ['800080270001_4200000000001', '800080270002_4200000000002',
            '800080270003_4200000000003']
    root = tmp_path / 'data' / 'trains'
    for i, key in enumerate(keys):
        device, user = key.split('_'); folder = root / key; folder.mkdir(parents=True)
        times = pd.date_range('2026-01-01', periods=288 * 8, freq='5min')
        on = (times.hour >= 8) & (times.hour < 18)
        power = np.where(on, 500e6, 20e6) * (i+1) if i != 2 else np.zeros(len(times))
        pd.DataFrame({'event_time': times.strftime('%Y-%m-%d %H:%M:%S'),
            'load_iden_data9': 220000., 'load_iden_data45': 220000., 'load_iden_data81': 220000.,
            'load_iden_data1': power/220000., 'load_iden_data37': 0., 'load_iden_data73': 0.,
            'load_iden_data7': power, 'load_iden_data43': 0., 'load_iden_data79': 0.,
            'load_iden_data8': .95, 'load_iden_data44': .95, 'load_iden_data80': .95
            }).to_csv(folder / f'e241_{device}_{user}-Ch1-260101-260108.csv',index=False)
        t = pd.date_range('2026-01-01', periods=96 * 8, freq='15min')
        pd.DataFrame({'time':t.strftime('%Y-%m-%d %H:%M:%S'),
                      'p1': np.where((t.hour>=8)&(t.hour<18), 400., 0.)
                      }).to_csv(folder / f'{user}-260101-260108.csv',index=False)
    cfg = yaml.safe_load(Path('configs/base_universal.yaml').read_text())
    cfg['models'] = [{'name':'ridge', 'params':{'alpha':1.}}]
    cfg['quality'].update(day_gate=False,min_days=1)
    cfg['preprocess']['min_overlap'] = .1
    cfg['pooled'].update(split_strategy='time', val_ratio=.4)
    scans = {s.user_key:s for s in scan_root(root,'train') if s.ok}
    configs = {k:{'target_col':'p1','on_thr_w':10.,'branch_scale':1.} for k in keys}
    result = task.run_pooled_train(keys, scans, configs, cfg, tmp_path/'outputs', target_col='p1', loo=True)
    assert result.status == 'OK', result.message
    fold = Path(result.output_dir)/f'loo_hold_{keys[2]}'
    meta = json.loads((fold/'meta.json').read_text())
    diag = meta['cap_diagnostics_by_user'][keys[2]]
    assert diag['fallback_used'] and diag['bus_quantile']==0 and diag['cap_source']=='training_user_bus_median'
    infer = task.run_pooled_infer(keys[2], scans[keys[2]], configs[keys[2]], cfg,
                                  tmp_path/'outputs', universal_dir=fold, target_col='p1')
    assert infer.status == 'OK', infer.message
    inferdir=Path(infer.output_dir)
    info=json.loads((inferdir/'meta.json').read_text())
    assert info['deployment_state_path']=='time_prior_bus_unavailable'
    rows=pd.read_csv(fold/'metrics_deployed_state_by_user.csv')
    row=rows[(rows['user_key']==keys[2]) & (rows['split']=='test')].iloc[0]
    metrics=json.loads((inferdir/'offline_postprocessed_metrics.json').read_text())
    assert metrics['f1']==pytest.approx(row.f1)
