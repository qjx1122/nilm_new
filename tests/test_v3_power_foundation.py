"""Mode B local tests: untuned B1 and immutable full-state baseline contract."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from nilm.v3_runtime.models.direct_power import DirectPower,PARAMS
from nilm.v3_runtime.pipeline.power_foundation import (
    dump,sha,load_reference,foundation_gate,verify_files,export_inputs)


def runner():
    spec=importlib.util.spec_from_file_location('foundation_runner',Path('scripts/run_v3_power_foundation.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def example():
    rows=[]
    for i in range(8):
        for j,y in enumerate([1.,3.,1.,3.]):
            rows.append(dict(user_key='u'+str(i),timestamp=str(j),truth=y,cap=10.,
                baseline_power=y+2.,ridge_power=y+.3,b1_power=y,pred_state=1,pred_prob=.9))
    return pd.DataFrame(rows), {'u'+str(i):'g'+str(i) for i in range(8)}


def test_untuned_parameters_and_user_mass():
    x=np.linspace(0,1,100).reshape(-1,1)
    y=x[:,0]*.2
    users=np.array(['a']*20+['b']*80)
    model=DirectPower().fit(x,y,users)
    assert model.weight_totals['a']==pytest.approx(model.weight_totals['b'])
    for k,v in PARAMS.items():
        assert model.parameters[k]==v
    assert np.isfinite(model.predict(x)).all()
    assert (model.predict(x)>=0).all()
    before=model.predict(x)
    # Labels are not a predict argument; modifying evaluation truth cannot affect it.
    y[:]=1e6
    np.testing.assert_array_equal(model.predict(x),before)


@pytest.mark.parametrize('x,y,users', [
    (np.ones((2,1)),[1.],['a','a']),
    (np.array([[np.nan]]),[1.],['a']),
    (np.ones((1,1)),[np.inf],['a'])])
def test_invalid_training_rejected(x,y,users):
    with pytest.raises(ValueError):DirectPower().fit(x,y,users)


def test_foundation_gate_requires_large_raw_gain_and_strong_reference():
    frame,mapping=example()
    report=foundation_gate(frame,mapping)
    assert report['foundation_passed']
    assert report['power_release_status']=='research_only' and not report['deployment_qualified']
    frame['b1_power']=frame.baseline_power
    assert not foundation_gate(frame,mapping)['foundation_passed']
    frame['b1_power']=frame.truth+.4
    result=foundation_gate(frame,mapping)
    assert not result['checks']['no_worse_ridge_sae']
    assert not result['foundation_passed']


def test_gate_rejects_missing_groups_duplicates_and_nonfinite():
    frame,mapping=example()
    assert not foundation_gate(frame[frame.user_key!='u0'],mapping)['foundation_passed']
    with pytest.raises(ValueError,match='exactly once'):
        foundation_gate(pd.concat([frame,frame.iloc[:1]]),mapping)
    frame.loc[0,'b1_power']=np.nan
    with pytest.raises(ValueError,match='common scoring'):
        foundation_gate(frame,mapping)


def test_original_pass_cannot_be_traded_away():
    frame,mapping=example()
    frame.loc[frame.user_key=='u0','baseline_power']=frame.truth
    frame.loc[frame.user_key=='u0','b1_power']=frame.truth+10
    assert not foundation_gate(frame,mapping)['checks']['retain_baseline_passes']


def test_formal_fold_export_is_opt_in_and_does_not_change_original_results(tmp_path,monkeypatch):
    from test_v3_group_oof import fixture
    from nilm.v3_runtime.pooled_task import _train_one_fold
    pre,cfg=fixture()
    users=list(pre)
    _train_one_fold(pre,users[:-1],[users[-1]],cfg,tmp_path,'before')
    changed=deepcopy(cfg)
    changed['pooled']['power_foundation_export']=True
    _train_one_fold(pre,users[:-1],[users[-1]],changed,tmp_path,'after')
    assert not (tmp_path/'before/foundation_inputs.npz').exists()
    manifest,arrays,trace=load_reference(tmp_path/'after')
    a=json.loads((tmp_path/'before/meta.json').read_text())
    b=json.loads((tmp_path/'after/meta.json').read_text())
    for key in ['scaler','group_oof_policy','state_gate_calibration_by_model',
                'state_power_fusion_by_model','selected_model_by_validation','selected_power_model_by_validation']:
        assert a[key]==b[key]
    left=pd.read_csv(tmp_path/'before/metrics_deployed_state_by_user.csv').drop(columns='fold')
    right=pd.read_csv(tmp_path/'after/metrics_deployed_state_by_user.csv').drop(columns='fold')
    pd.testing.assert_frame_equal(left,right)
    assert len(trace)==len(arrays['X_held'])
    assert set(arrays['users_train'])==set(users[:-1])
    assert manifest['standalone_inference_replay'] is False
    assert trace.pred_state.isin([0,1]).all()
    # Exercise the ORIGINAL inference entrypoint, not a replacement state head.
    from nilm.v3_runtime import pooled_task as task
    monkeypatch.setattr(task,'_load_user_preprocessed',lambda *a,**k:deepcopy(pre[users[-1]]))
    infer_cfg=deepcopy(cfg)
    infer_cfg['pooled']['allow_unqualified_power_infer']=True  # fixture-only diagnostic
    first=task.run_pooled_infer(users[-1],None,dict(target_col='p1',on_thr_w=10.),infer_cfg,
        tmp_path/'infer_before',universal_dir=tmp_path/'before')
    assert first.status=='OK', first.message
    DirectPower().fit(arrays['X_train'],arrays['y_train'],arrays['users_train']).predict(arrays['X_held'])
    second=task.run_pooled_infer(users[-1],None,dict(target_col='p1',on_thr_w=10.),infer_cfg,
        tmp_path/'infer_after',universal_dir=tmp_path/'after')
    assert second.status=='OK', second.message
    a=pd.read_csv(Path(first.output_dir)/'predictions/inference_result.csv')
    b=pd.read_csv(Path(second.output_dir)/'predictions/inference_result.csv')
    pd.testing.assert_frame_equal(a,b)
    np.testing.assert_array_equal(b.pred_state.to_numpy(),trace.pred_state.to_numpy())
    np.testing.assert_allclose(b.pred_prob.to_numpy(),np.round(trace.pred_prob.to_numpy(),6),rtol=0,atol=1e-12)
    np.testing.assert_allclose(b.pred.to_numpy(),trace.baseline_power.to_numpy(),rtol=1e-10,atol=1e-10)
    (tmp_path/'after/foundation_trace.csv').write_text('tampered')
    with pytest.raises(ValueError,match='SHA'):load_reference(tmp_path/'after')


def test_reference_trace_and_feature_files_cannot_escape_root(tmp_path):
    external=tmp_path/'external'
    external.write_text('test')
    root=tmp_path/'root'
    root.mkdir()
    with pytest.raises(ValueError,match='SHA'):
        verify_files(root,{'../external':sha(external)})


def test_research_reference_cannot_be_presented_as_formal(tmp_path):
    dump(tmp_path/'meta.json',dict(inner_lightweight=True,group_oof_policy=None))
    with pytest.raises(ValueError,match='formal'):
        export_inputs(tmp_path,None,None,None,None,[],[],None,None,{})


@pytest.mark.parametrize('stage', ['plan','prepare'])
def test_cli_context_refuses_before_training(tmp_path,stage):
    module=runner()
    if stage=='plan':
        with pytest.raises(ValueError,match='explicit'):
            module.plan(SimpleNamespace(reference_run=None,data_root=None,confirm_sites=False,held_groups=[]))
    else:
        with pytest.raises(ValueError,match='allow-reference-refits'):
            module.prepare(SimpleNamespace(allow_reference_refits=False),{})


def test_protocol_hash_edit_rejected(tmp_path):
    module=runner()
    from nilm.v3_runtime.pipeline.power_foundation import SCHEMA,GATES
    protocol=dict(schema=SCHEMA,gates=GATES,parameters=PARAMS,recipe_files={})
    dump(tmp_path/'protocol.json',protocol)
    (tmp_path/'protocol.sha256').write_text(sha(tmp_path/'protocol.json'))
    assert module.read_protocol(tmp_path)['gates']==GATES
    protocol['extra']='changed'
    dump(tmp_path/'protocol.json',protocol)
    with pytest.raises(ValueError,match='hash'):module.read_protocol(tmp_path)


def test_g1_end_to_end_and_portable_audit_without_models(tmp_path,monkeypatch):
    module=runner()
    from nilm.v3_runtime.pipeline.power_foundation import SCHEMA,GATES
    mapping={'u'+str(i):'g'+str(i) for i in range(9)}
    protocol=dict(schema=SCHEMA,gates=GATES,parameters=PARAMS,recipe_files={},
        held_groups=['g'+str(i) for i in range(8)],site_groups=mapping)
    dump(tmp_path/'protocol.json',protocol)
    (tmp_path/'protocol.sha256').write_text(sha(tmp_path/'protocol.json'))
    for i in range(8):
        folder=tmp_path/'references'/('hold_g'+str(i))
        folder.mkdir(parents=True)
        users=[u for u in mapping if u!='u'+str(i)]
        meta=dict(train_users=users,test_users=['u'+str(i)],selected_model_by_validation='ridge',
            selected_power_model_by_validation='ridge',group_oof_policy=dict(
                selected_state_model='ridge',selected_power_model='ridge',
                power_by_model={'ridge':dict(gain=1.,offset_cap=0.)},
                state_by_model={'ridge':dict(policy=dict(path='power',threshold_mode='absolute',threshold=5.,post_min_on=1,post_fill_short_off=0))}))
        dump(folder/'meta.json',meta)
        (folder/'models').mkdir()
        (folder/'models/ridge.pkl').write_bytes(b'opaque-reference-not-loaded')
        train_users=np.repeat(users,20)
        X=np.tile(np.arange(20,dtype=float),len(users)).reshape(-1,1)
        held=np.arange(20,dtype=float).reshape(-1,1)
        times=pd.date_range('2026-01-01',periods=20,freq='15min')
        data=dict(user=np.r_[train_users,['u'+str(i)]*20],
            index=pd.DatetimeIndex(list(times)*len(users)+list(times)),
            y_norm=np.r_[X[:,0]/100,held[:,0]/100].reshape(-1,1))
        train_mask=np.r_[np.ones(len(X),bool),np.zeros(20,bool)]
        test_mask=~train_mask
        states=[dict(model='ridge',user_key='u'+str(i),timestamp=t.isoformat(),
            pred_state=int(j>=5),pred_prob=.5,state_power=float(j),state_path='power') for j,t in enumerate(times)]
        powers=[dict(model='ridge',user_key='u'+str(i),timestamp=t.isoformat(),
            deployed_power=float(j),raw_power=float(j),truth=float(j),cap=100.,on_threshold=5.) for j,t in enumerate(times)]
        export_inputs(folder,data,np.vstack([X,held]),train_mask,test_mask,states,powers,'ridge','ridge',mapping)
    monkeypatch.setattr(module,'verify_execution',lambda *a:None)
    args=SimpleNamespace(root=tmp_path)
    module.run(args,protocol)
    report=json.loads((tmp_path/'foundation_report.json').read_text())
    assert report['state_trace_unchanged']
    assert not report['standalone_deployment_state_replayed']
    assert not report['foundation_passed']  # perfect baseline cannot rescue two users
    assert not report['deployment_qualified']
    # Portable ZIP can be checked without private features or any model pickle.
    import zipfile
    unpacked=tmp_path/'unpacked'
    with zipfile.ZipFile(tmp_path/'foundation_evidence.zip') as archive:
        assert not any(n.endswith(('.npz','.pkl','.pt')) for n in archive.namelist())
        archive.extractall(unpacked)
    module.audit(SimpleNamespace(root=unpacked),module.read_protocol(unpacked))
    assert json.loads((unpacked/'foundation_report.json').read_text())['state_trace_unchanged']
    state=unpacked/'results/hold_g0.state.csv'
    state.write_text('changed')
    with pytest.raises(ValueError,match='SHA'):
        module.audit(SimpleNamespace(root=unpacked),protocol)
