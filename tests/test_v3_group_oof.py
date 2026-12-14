"""Actual refits and outer-label independence. Small CPU Ridge fixtures, not mocked scores."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from nilm.v3_runtime.pipeline.group_oof import (
    group_folds, fit_policies, select_state, select_power, separate_acceptance,
    apply_power_calibration, build_oof)
from nilm.v3_runtime import pooled_task as task


def fixture_pre():
    idx = pd.date_range('2025-01-01', periods=96 * 12, freq='15min')
    on = ((idx.hour >= 8) & (idx.hour < 18)).astype(float)
    target = pd.Series(on * 50, index=idx)
    result = {}
    for user, cap, broken in [('101_201', 100.0, False), ('102_202', 150.0, False), ('103_203', 1.0, True)]:
        bus_power = np.zeros(len(idx)) if broken else np.where(on, cap * 0.8, cap * 0.2)
        bus = pd.DataFrame({'pa': bus_power, 'pb': 0.0, 'pc': 0.0}, index=idx)
        feat = pd.DataFrame({'pbus': bus_power / cap, 'slot': idx.hour * 4 + idx.minute // 15, 'other': np.ones(len(idx))}, index=idx)
        result[user] = {'user_key': user, 'feat': feat, 'y_phys': target.copy(), 'y_norm': target / cap, 'index': idx, 'cap': cap, 'cap_diagnostics': {'fallback_used': broken, 'bus_quantile': 0.0 if broken else cap * 0.8, 'reason': 'nonpositive_bus_quantile' if broken else 'ok'}, 'on_thr_w': 10.0, 'feature_names': list(feat.columns), 'bus_al': bus, 'target_cols': ['p1'], 'target_col_spec': 'p1', 'target_component_count': 1}
    return result

def config():
    return {'pooled': {'val_ratio': 0.4, 'split_strategy': 'time', 'pbus_mode': 'raw', 'relative_threshold_enabled': False}, 'models': [{'name': 'ridge', 'params': {'alpha': 1.0}}], 'metrics': ['mae', 'rmse', 'r2', 'sae', 'f1', 'accuracy', 'precision', 'recall', 'tp', 'fp', 'fn', 'tn'], 'preprocess': {}}

def fixture():
    pre=fixture_pre(); pre.pop('103_203')
    template=deepcopy(pre['101_201'])
    for user in ['103_203','104_204']:
        pre[user]=deepcopy(template); pre[user]['user_key']=user
    cfg=config();cfg['pooled'].update(site_groups={u:u for u in pre},site_groups_confirmed=True,
        group_oof={'enabled':True,'state_f1_target':.9,'power_threshold_ratios':[.5,1,2],
                   'min_on_grid':[1],'fill_off_grid':[0],'power_gains':[.5,1,2],
                   'power_offsets_cap':[0]})
    return pre,cfg


def test_groups_require_confirmation_and_hold_shared_site_together():
    mapping={'a':'s1','b':'s1','c':'s2','d':'s3'}
    with pytest.raises(ValueError,match='confirmation'):group_folds(list(mapping),mapping)
    folds=group_folds(list(mapping),mapping,True)
    assert len(folds)==3
    assert next(test for tr,test,g in folds if g=='s1')==['a','b']
    for tr,te,g in folds:assert not {mapping[u] for u in tr}&{mapping[u] for u in te}
    with pytest.raises(ValueError,match='cover exactly'):group_folds(['a'],mapping,True)


def test_false_positive_guard_and_no_user_specific_rules():
    idx=pd.date_range('2026-01-01',periods=20,freq='15min')
    f=pd.DataFrame(dict(user_key=['any']*20, timestamp=idx, model='test',
        truth=[0]*10+[2]*10, raw_power=[1.2]*10+[4]*10, probability=[.4]*10+[.9]*10,
        cap=10.,on_threshold=1.))
    result=select_state(f,{'any':'s'},dict(state_f1_target=.9,max_fpr=.1,min_recall=.85,
                         min_on_grid=[1],fill_off_grid=[0]))
    assert result['per_user']['any']['fp']==0
    assert result['per_user']['any']['fn']==0
    renamed=f.copy();renamed['user_key']='709_not_special'
    b=select_state(renamed,{'709_not_special':'s'},dict(state_f1_target=.9,max_fpr=.1,min_recall=.85,
                         min_on_grid=[1],fill_off_grid=[0]))
    assert result['policy']==b['policy']


def test_power_is_separate_and_guarded():
    f=pd.DataFrame(dict(user_key=['a']*4,truth=[0.,2.,0.,2.],raw_power=[0.,4.,0.,4.],cap=10.,on_threshold=1.))
    policy=select_power(f,dict(power_gains=[.5,1,2],power_offsets_cap=[0]))
    assert policy['gain']==.5
    assert policy['per_user']['a']['relative_mae']==0
    np.testing.assert_allclose(apply_power_calibration(f.raw_power,f.cap,policy),f.truth)
    # Conflicting users prevent unsafe global adjustment.
    other=f.copy();other.user_key='b';other.raw_power=other.truth
    p=select_power(pd.concat([f,other],ignore_index=True),dict(power_gains=[.5,1],power_offsets_cap=[0],power_guard_slack=0))
    assert p['gain']==1
    with pytest.raises(ValueError):apply_power_calibration([1],1,dict(gain=0))


def test_separate_state_power_acceptance():
    s=[dict(user_key='a',split='test',f1=.95,tp=19,fp=1,fn=1,tn=19)]
    p=[dict(user_key='a',split='test',relative_mae=.05,sae=.8,r2=-1)]
    a=separate_acceptance(s,p,['a'],{})
    assert a['state']['passed'] and not a['power']['passed']
    s[0]['f1']=.9
    assert not separate_acceptance(s,p,['a'],{})['state']['passed']


def test_real_inner_refits_ignore_outer_test_labels_and_freeze_state(tmp_path):
    pre,cfg=fixture(); users=list(pre);held=users[-1]
    task._train_one_fold(pre,users[:-1],[held],cfg,tmp_path,'first')
    first=json.loads((tmp_path/'first/meta.json').read_text(encoding='utf-8'))
    frozen=first['group_oof_policy']
    assert len(frozen['refits'])==3
    assert held not in frozen['training_users']
    for fold in frozen['refits']:
        assert held not in fold['train_users']+fold['test_users']
    other=deepcopy(pre);other[held]['y_phys'][:]=100000;other[held]['y_norm'][:]=1000
    task._train_one_fold(other,users[:-1],[held],cfg,tmp_path,'second')
    second=json.loads((tmp_path/'second/meta.json').read_text(encoding='utf-8'))
    assert first['group_oof_policy']==second['group_oof_policy']
    assert first['selected_model_by_validation']==second['selected_model_by_validation']
    assert first['selected_power_model_by_validation']==second['selected_power_model_by_validation']
    assert first['scaler']==second['scaler']
    assert first['state_gate_calibration_by_model']==second['state_gate_calibration_by_model']
    assert (tmp_path/'first/metrics_calibrated_power_by_user.csv').exists()
    original=pd.read_csv(tmp_path/'first/metrics_deployed_state_by_user.csv')
    mutated=pd.read_csv(tmp_path/'second/metrics_deployed_state_by_user.csv')
    cols=['tp','fp','fn','tn']
    # Predictions must be label-independent; recover number of positive predictions.
    a=original[(original.user_key==held)&(original['split']=='test')].iloc[0]
    b=mutated[(mutated.user_key==held)&(mutated['split']=='test')].iloc[0]
    assert a.tp+a.fp==b.tp+b.fp


def test_real_outer_group_orchestrator_and_independent_reports(tmp_path,monkeypatch):
    pre,cfg=fixture();users=list(pre)
    cfg['pooled']['site_groups']={users[0]:'shared',users[1]:'shared',users[2]:'site2',users[3]:'site3'}
    # Outer 3 groups: inner 2 groups, one fold holds both shared-site users.
    monkeypatch.setattr(task,'_load_user_preprocessed',lambda u,*a,**kw:deepcopy(pre[u]))
    uc={u:{'target_col':'p1','target_semantic':'CAC_P','on_thr_w':10} for u in users}
    result=task.run_pooled_train(users,{u:None for u in users},uc,cfg,tmp_path,loo=True)
    assert result.status=='OK',result.message
    root=Path(result.output_dir)
    assert len(list(root.glob('loo_site_*')))==3
    meta=json.loads((root/'loo_site_shared/meta.json').read_text(encoding='utf-8'))
    assert set(meta['test_users'])==set(users[:2])
    report=json.loads((root/'separate_acceptance.json').read_text(encoding='utf-8'))
    assert len(report['state']['users'])==4 and len(report['power']['users'])==4
    assert len(pd.read_csv(root/'louo_selected_calibrated_power.csv'))==4


def test_frozen_bundle_inference_matches_state_and_power_report(tmp_path,monkeypatch):
    pre,cfg=fixture();users=list(pre);held=users[-1]
    task._train_one_fold(pre,users[:-1],[held],cfg,tmp_path,'fold')
    monkeypatch.setattr(task,'_load_user_preprocessed',lambda *a,**kw:deepcopy(pre[held]))
    result=task.run_pooled_infer(held,None,{'target_col':'p1','on_thr_w':10.},cfg,tmp_path/'infer',universal_dir=tmp_path/'fold')
    assert result.status=='OK', result.message
    offline=json.loads((Path(result.output_dir)/'offline_postprocessed_metrics.json').read_text(encoding='utf-8'))
    deployed=pd.read_csv(tmp_path/'fold/metrics_deployed_state_by_user.csv')
    row=deployed[(deployed.user_key==held)&(deployed['split']=='test')].iloc[0]
    for key in ['f1','tp','fp','fn','tn']:assert offline[key]==pytest.approx(row[key])
    predictions=pd.read_csv(Path(result.output_dir)/'predictions/inference_result.csv')
    power=pd.read_csv(tmp_path/'fold/metrics_calibrated_power_by_user.csv')
    power=power[(power.user_key==held)&(power['split']=='test')].iloc[0]
    assert np.mean(np.abs(predictions.pred-predictions.target))==pytest.approx(power.mae)
    # Changing the power calibrator cannot change final state decisions.
    path=tmp_path/'fold/meta.json';meta=json.loads(path.read_text(encoding='utf-8'))
    pm=meta['selected_power_model_by_validation'];meta['group_oof_policy']['power_by_model'][pm]['gain'] *= .5
    path.write_text(json.dumps(meta),encoding='utf-8')
    other=task.run_pooled_infer(held,None,{'target_col':'p1','on_thr_w':10.},cfg,tmp_path/'infer2',universal_dir=tmp_path/'fold')
    assert other.status=='OK',other.message
    other_pred=pd.read_csv(Path(other.output_dir)/'predictions/inference_result.csv')
    np.testing.assert_array_equal(predictions.pred_state,other_pred.pred_state)
    assert not np.allclose(predictions.pred,other_pred.pred)


def test_direct_fold_cannot_split_same_site(tmp_path):
    pre,cfg=fixture();users=list(pre)
    cfg['pooled']['site_groups'][users[-1]]=cfg['pooled']['site_groups'][users[0]]
    with pytest.raises(ValueError,match='physical groups overlap'):
        task._train_one_fold(pre,users[:-1],users[-1:],cfg,tmp_path,'fold')


def test_independent_power_model_loaded_without_affecting_state(tmp_path,monkeypatch):
    import shutil
    pre,cfg=fixture();users=list(pre);held=users[-1]
    task._train_one_fold(pre,users[:-1],[held],cfg,tmp_path,'fold')
    fold=tmp_path/'fold';meta=json.loads((fold/'meta.json').read_text(encoding='utf-8'))
    # Distinct model-file path exercises separate loading; use our own trained fixture pickle.
    shutil.copyfile(fold/'models/ridge.pkl',fold/'models/power_only.pkl')
    meta['selected_power_model_by_validation']='power_only'
    meta['group_oof_policy']['power_by_model']['power_only']=dict(gain=.5,offset_cap=0)
    (fold/'meta.json').write_text(json.dumps(meta),encoding='utf-8')
    monkeypatch.setattr(task,'_load_user_preprocessed',lambda *a,**kw:deepcopy(pre[held]))
    result=task.run_pooled_infer(held,None,{'target_col':'p1','on_thr_w':10.},cfg,tmp_path/'infer',universal_dir=fold)
    assert result.status=='OK',result.message
    inf=json.loads((Path(result.output_dir)/'meta.json').read_text(encoding='utf-8'))
    assert inf['model']=='ridge' and inf['power_model']=='power_only'


def test_bad_oof_probabilities_and_coverage_rejected():
    f=pd.DataFrame(dict(user_key=['a']*2,timestamp=pd.date_range('2026-01-01',periods=2,freq='15min'),
        model='m',truth=[0,1],raw_power=[0,1],cap=1.,on_threshold=.5,probability=[.1,np.inf]))
    with pytest.raises(ValueError,match='probabilities'):fit_policies(f,{'a':'s'}, {})
    f.probability=[.1,np.nan]
    with pytest.raises(ValueError,match='partially'):fit_policies(f,{'a':'s'}, {})
    s=[dict(user_key='extra',split='test',f1=1.)]
    assert not separate_acceptance(s,[],['a'],{})['state']['passed']


def test_state_and_power_model_choices_are_independent():
    rows=[]
    for user in ['a','b']:
        for model in ['z_state','a_power']:
            for i,t in enumerate(pd.date_range('2026-01-01',periods=20,freq='15min')):
                y=2. if i>=10 else 0.
                rows.append(dict(model=model,user_key=user,timestamp=t,truth=y,
                    raw_power=y if model=='a_power' else 3.,cap=10.,on_threshold=1.,
                    probability=(.99 if y else .01) if model=='z_state' else np.nan))
    policy=fit_policies(pd.DataFrame(rows),{'a':'s1','b':'s2'},dict(min_on_grid=[1],fill_off_grid=[0]))
    assert policy['selected_state_model']=='z_state'
    assert policy['selected_power_model']=='a_power'
    assert policy['state_by_model']['z_state']['policy']['path']=='state_head'


@pytest.mark.parametrize("reference", [False, True])
def test_transformer_inner_refit_smoke_when_torch_installed(tmp_path, reference):
    torch=pytest.importorskip('torch')
    torch.set_num_threads(1)
    pre,cfg=fixture();users=list(pre);held=users[-1]
    # Restrict deterministic fixture duration for this CPU smoke, not real experiments.
    for value in pre.values():
        index=value['index'][:96*3]
        value['index']=index
        for field in ['feat','y_phys','y_norm','bus_al']:value[field]=value[field].loc[index]
    cfg['models']=[{'name':'transformer','params':dict(window=4,d_model=8,nhead=2,num_layers=1,
        epochs=2,patience=2,batch_size=64,device='cpu',user_balanced=True,
        state_head_enabled=True,state_loss_weight=.5,state_gate_enabled=False,
        adapters_enabled=True,adapter_hidden=4,adapter_epochs=1,adapter_patience=1,
        freeze_state_decision=reference,power_validation='user_constraints' if reference else 'mse')}]
    task._train_one_fold(pre,users[:-1],[held],cfg,tmp_path,'fold')
    cache=pd.read_csv(tmp_path/'fold/inner_oof/oof_predictions.csv')
    assert np.isfinite(cache.probability).all()
    assert set(cache.user_key)==set(users[:-1])
    meta=json.loads((tmp_path/'fold/meta.json').read_text(encoding='utf-8'))
    assert meta['group_oof_policy']['source']=='actual_inner_group_refits'


def test_light_inner_matches_full_predictions(tmp_path):
    pre,cfg=fixture();users=list(pre)
    cfg['pooled']['group_oof']={'enabled':False}
    cfg['pooled']['export_oof_predictions']=True
    task._train_one_fold(pre,users[:-1],users[-1:],cfg,tmp_path,'full')
    cfg['pooled']['inner_lightweight']=True
    task._train_one_fold(pre,users[:-1],users[-1:],cfg,tmp_path,'light')
    a=pd.read_csv(tmp_path/'full/oof_predictions.csv')
    b=pd.read_csv(tmp_path/'light/oof_predictions.csv')
    pd.testing.assert_frame_equal(a,b)
    assert not (tmp_path/'light/metrics_daily.csv').exists()
    assert not (tmp_path/'light/models').exists()
    stages=[json.loads(x)['stage'] for x in (tmp_path/'light/timing.jsonl').read_text().splitlines()]
    assert 'model_fit' in stages and 'oof_prediction' in stages


def test_completed_outer_cache_and_corruption_recovery(tmp_path, monkeypatch):
    pre,cfg=fixture();users=list(pre)
    cfg['pooled']['fold_cache_root']=str(tmp_path)
    first=task._train_one_fold(pre,users[:-1],users[-1:],cfg,tmp_path,'outer')
    original=task._train_one_fold_impl
    def fail(*a,**kw):raise AssertionError('completed checkpoint should avoid fitting')
    monkeypatch.setattr(task,'_train_one_fold_impl',fail)
    cached=task._train_one_fold(pre,users[:-1],users[-1:],cfg,tmp_path,'outer')
    assert cached['selected_model_by_validation']==first['selected_model_by_validation']
    (tmp_path/'outer/metrics_deployed_state_by_user.csv').write_text('corrupt')
    with pytest.raises(AssertionError):task._train_one_fold(pre,users[:-1],users[-1:],cfg,tmp_path,'outer')
    monkeypatch.setattr(task,'_train_one_fold_impl',original)
    # Inner checkpoints are still available even when the outer fold is incomplete.
    task._train_one_fold(pre,users[:-1],users[-1:],cfg,tmp_path,'outer')
    assert any('cache_hit' in p.read_text() for p in (tmp_path/'outer/inner_oof').glob('*/timing.jsonl'))


def test_cache_invalidation_data_and_config(tmp_path):
    from nilm.v3_runtime.pipeline.fold_cache import fingerprint
    pre,cfg=fixture();users=list(pre)
    key=fingerprint(pre,users[:-1],users[-1:],cfg)
    other=deepcopy(cfg);other['seed']=123
    assert fingerprint(pre,users[:-1],users[-1:],other)!=key
    changed=deepcopy(pre);changed[users[0]]['y_phys'].iloc[0]+=1
    assert fingerprint(changed,users[:-1],users[-1:],cfg)!=key
    assert fingerprint(pre,users[1:],users[:1],cfg)!=key


@pytest.mark.parametrize('reference', [False, True])
def test_transformer_lightweight_prediction_equivalence(tmp_path, reference):
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    pre,cfg=fixture();users=list(pre)
    for value in pre.values():
        index=value['index'][:96*3];value['index']=index
        for field in ['feat','y_phys','y_norm','bus_al']:value[field]=value[field].loc[index]
    cfg['models']=[{'name':'transformer','params':dict(window=4,d_model=8,nhead=2,num_layers=1,
        epochs=2,patience=2,batch_size=64,device='cpu',user_balanced=True,
        state_head_enabled=True,state_loss_weight=.5,state_gate_enabled=False,
        adapters_enabled=True,adapter_hidden=4,adapter_epochs=1,adapter_patience=1,
        freeze_state_decision=reference,power_validation='user_constraints' if reference else 'mse')}]
    cfg['pooled'].update(group_oof={'enabled':False},export_oof_predictions=True)
    task._train_one_fold(pre,users[:-1],users[-1:],cfg,tmp_path,'full')
    cfg['pooled']['inner_lightweight']=True
    task._train_one_fold(pre,users[:-1],users[-1:],cfg,tmp_path,'light')
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/'full/oof_predictions.csv'),
                                  pd.read_csv(tmp_path/'light/oof_predictions.csv'),atol=1e-6,rtol=1e-6)
