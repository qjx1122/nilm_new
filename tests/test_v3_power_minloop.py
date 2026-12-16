"""Mode B local tests. Fixed candidates never update a state model."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v3_power_minloop as runner
from power_minloop_core import (C1_PARAMS,C2_COLUMNS,EnergyShare,Background,
                                complete_days,weights,physical_counts,metrics,promote)


def fixture_frame():
    frames=[]
    for n in range(3):
        t=pd.date_range('2026-01-01',periods=96*3,freq='15min')
        bus=10+np.sin(np.arange(len(t))/7)+n
        f=pd.DataFrame(dict(user_key='u'+str(n),timestamp=t.astype(str),bus=bus,
            truth=bus*.3,cap=20.,pf=.9))
        for c in C2_COLUMNS:
            f[c]=bus/20 if c=='pbus' or c.startswith(('p_lag','roll_mean_p')) else .9
        frames.append(f)
    return pd.concat(frames,ignore_index=True)


def test_equal_user_training_mass():
    u=np.array(['a']*3+['b']*9)
    w=weights(u)
    assert w[u=='a'].sum()==pytest.approx(w[u=='b'].sum())


def test_complete_day_coverage_and_gap_rejection():
    f=fixture_frame()
    x,y,u=complete_days(f)
    assert x.shape==(9,10) and len(y)==9
    np.testing.assert_allclose(y,.3)
    with pytest.raises(ValueError,match='complete'):
        complete_days(f.iloc[[0]])
    # Any user's missing day must not be silently replaced with another user's.
    broken=f[~((f.user_key=='u0') & (pd.to_datetime(f.timestamp).dt.hour==1))]
    with pytest.raises(ValueError,match='per user'):
        complete_days(broken)


def test_c1_fixed_defaults_prediction_does_not_read_labels_or_future():
    f=fixture_frame()
    model=EnergyShare().fit(f)
    for k,v in C1_PARAMS.items():
        assert model.model.get_params()[k]==v
    held=f[f.user_key=='u0'].copy()
    without_labels=held.drop(columns='truth')
    a=model.predict(without_labels)
    future=without_labels.copy()
    future.loc[future.index[-5:],'bus']=1000
    b=model.predict(future)
    np.testing.assert_array_equal(a[:-5],b[:-5])
    np.testing.assert_allclose(a,model.predict(held.assign(truth=1e9)))
    assert (a>=0).all() and (a<=held.bus.to_numpy()).all()
    assert len(a)==len(held)  # prefixes retained, not dropped


def test_c2_prediction_label_independence_and_bounds():
    f=fixture_frame()
    model=Background().fit(f)
    assert model.model.alpha==1.
    a=model.predict(f.drop(columns='truth'))
    np.testing.assert_allclose(a,model.predict(f.assign(truth=1e9)))
    assert (a>=0).all() and (a<=f.bus).all()
    assert not physical_counts(f)['target_exceeds_bus']
    assert physical_counts(f.assign(truth=f.bus+1))['target_exceeds_bus']==len(f)


def test_sae_boundary_and_invalid_predictions():
    f=fixture_frame().iloc[:4].copy()
    score=metrics(f,f.truth.to_numpy()*1.3)
    assert score['u0']['sae']==pytest.approx(.3)
    with pytest.raises(ValueError,match='prediction'):
        metrics(f,[np.nan]*4)


def test_direction_gate_preserves_original_passes():
    base={str(i):dict(sae=.1 if i==0 else .5) for i in range(8)}
    good={str(i):dict(sae=.1) for i in range(8)}
    mapping={str(i):str(i) for i in range(8)}
    assert promote(good,base,base,mapping)['path_a_all_users_sae_passed']
    assert promote(good,base,base,mapping)['path_b_passed']
    good['0']['sae']=.4
    assert not promote(good,base,base,mapping)['path_b_checks']['retain_original_passes']


def test_explicit_fit_authorizations_precede_any_io():
    with pytest.raises(ValueError,match='allow-diagnostic-refits'):
        runner.diagnose(SimpleNamespace(allow_diagnostic_refits=False),{})
    with pytest.raises(ValueError,match='allow-candidate-fits'):
        runner.run(SimpleNamespace(allow_candidate_fits=False),{})
    with pytest.raises(ValueError,match='reference-root'):
        runner.plan(SimpleNamespace(reference_root=None,foundation=None,data_root=None,confirm_contained_target=False))


def test_protocol_detects_edits_before_training(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'sources',lambda:{})
    monkeypatch.setattr(runner,'env',lambda:{})
    evidence=tmp_path/'evidence.zip'
    evidence.write_bytes(b'opaque')
    p=dict(schema=runner.SCHEMA,source_sha256={},environment={},foundation=str(evidence),foundation_sha256=runner.sha(evidence))
    runner.dump(tmp_path/'protocol.json',p)
    (tmp_path/'protocol.sha256').write_text(runner.sha(tmp_path/'protocol.json'))
    args=SimpleNamespace(root=tmp_path)
    assert runner.protocol(args)['schema']==runner.SCHEMA
    p['edit']=True
    runner.dump(tmp_path/'protocol.json',p)
    with pytest.raises(ValueError,match='protocol changed'):
        runner.protocol(args)


@pytest.mark.parametrize('kind',[EnergyShare,Background])
def test_training_rejects_unsupported_physics(kind):
    f=fixture_frame()
    f['truth']=f.bus+1
    with pytest.raises(ValueError,match='physical prerequisite'):
        kind().fit(f)


def test_nested_run_locks_inner_choice_and_preserves_state_bytes(tmp_path,monkeypatch):
    """All 128 role ledgers and packaging, using deterministic fake estimators."""
    import joblib
    class Fixed:
        def fit(self,frame):
            self.value=float(frame.truth.mean())
            return self
        def predict(self,frame):
            assert 'truth' not in frame
            return np.full(len(frame),self.value)
    monkeypatch.setattr(runner,'EnergyShare',Fixed)
    monkeypatch.setattr(runner,'Background',Fixed)
    monkeypatch.setattr(runner,'check_ref',lambda p:None)
    monkeypatch.setattr(joblib,'dump',lambda model,path:Path(path).write_bytes(b'local-model-placeholder'))
    root=tmp_path/'experiment'
    ref=tmp_path/'original'
    root.mkdir()
    prepared=root/'prepared'
    prepared.mkdir()
    diagnostic=root/'diagnostic'
    diagnostic.mkdir()
    runner.dump(diagnostic/'report.json',dict(all_b1_held_reproduced=True))
    runner.write_manifest(diagnostic)
    mapping={'u'+str(i):'g'+str(i) for i in range(8)}
    groups=sorted(mapping.values())
    times=pd.date_range('2026-01-01',periods=96,freq='15min')
    applicability={}
    original_bytes={}
    for group in groups:
        held=[u for u,g in mapping.items() if g==group]
        train=[u for u in mapping if u not in held]
        rows=[]
        for user in train+held:
            f=pd.DataFrame(dict(user_key=user,timestamp=[t.isoformat() for t in times],
                split='test' if user in held else 'train',truth=3.,bus=10.,cap=20.,pf=.9,on_threshold=1.))
            for name in C2_COLUMNS:
                f[name]=.5
            rows.append(f)
        f=pd.concat(rows,ignore_index=True)
        f.to_csv(prepared/('hold_'+group+'.csv'),index=False)
        applicability[group]={split:physical_counts(f[f.split==split]) for split in ['train','val','test']}
        folder=ref/'references'/('hold_'+group)
        folder.mkdir(parents=True)
        trace=f[f.split=='test'][['user_key','timestamp','truth','cap','on_threshold']].copy()
        for col in ['baseline_power','raw_power','ridge_power','ridge_raw_power','state_power']:
            trace[col]=3.
        trace['pred_state']=1
        trace['pred_prob']=.9
        trace['state_path']='power'
        trace.to_csv(folder/'foundation_trace.csv',index=False)
        meta=dict(train_users=train,test_users=held,selected_model_by_validation='ridge',selected_power_model_by_validation='ridge',
            group_oof_policy=dict(selected_state_model='ridge',selected_power_model='ridge',
                power_by_model={'ridge':dict(gain=1.,offset_cap=0.)},
                state_by_model={'ridge':dict(policy=dict(path='power',threshold_mode='absolute',threshold=1.,post_min_on=1,post_fill_short_off=0))}))
        runner.dump(folder/'meta.json',meta)
        runner.dump(folder/'foundation_manifest.json',dict(files={n:runner.sha(folder/n) for n in ['meta.json','foundation_trace.csv']}))
        original_bytes[group]=(folder/'foundation_trace.csv').read_bytes()
    runner.dump(prepared/'physical_applicability.json',applicability)
    runner.write_manifest(prepared)
    p=dict(reference_root=str(ref),held_groups=groups,site_groups=mapping,contained_target_confirmed=True)
    runner.dump(root/'protocol.json',p)
    (root/'protocol.sha256').write_text(runner.sha(root/'protocol.json'))
    runner.run(SimpleNamespace(root=root,allow_candidate_fits=True),p)
    report=json.loads((root/'report.json').read_text())
    assert report['state_trace_unchanged']
    assert report['selected_power_foundation_passed']
    assert not report['deployment_qualified']
    for gate in report['gates'].values():
        assert all(type(v) is bool for v in gate['path_b_checks'].values())
        assert type(gate['nonworsening_groups']) is int
    json.dumps(report,allow_nan=False)
    ledger=json.loads((root/'results/fit_ledger.json').read_text())
    assert len(ledger)==128
    assert all(not set(r['train_users']) & set(r['held_users']) for r in ledger)
    choices=json.loads((root/'results/selection.json').read_text())
    assert all(v['selected']=='C1' for v in choices.values())
    for group in groups:
        assert (root/'results'/('hold_'+group+'.state.csv')).read_bytes()==original_bytes[group]
    import zipfile
    with zipfile.ZipFile(root/'minloop_evidence.zip') as archive:
        assert not any(n.endswith(('.npz','.joblib','.pkl')) for n in archive.namelist())
    changed=root/'results/hold_g0.state.csv'
    changed.write_text('tampered')
    with pytest.raises(ValueError,match='SHA'):
        runner.audit(SimpleNamespace(root=root),p)


def test_diagnostic_only_plan_cannot_start_candidates():
    with pytest.raises(ValueError,match='contained-target confirmation'):
        runner.run(SimpleNamespace(allow_candidate_fits=True),dict(contained_target_confirmed=False))


@pytest.mark.parametrize('sae',[.1,.5])
def test_promotion_report_is_strict_json_with_numpy_inputs(sae):
    candidate={str(i):dict(sae=np.float64(sae)) for i in range(8)}
    baseline={str(i):dict(sae=np.float64(.5)) for i in range(8)}
    mapping={str(i):str(i) for i in range(8)}
    gate=promote(candidate,baseline,baseline,mapping)
    assert all(type(v) is bool for v in gate['path_b_checks'].values())
    assert type(gate['path_a_all_users_sae_passed']) is bool
    assert type(gate['path_b_passed']) is bool
    assert type(gate['nonworsening_groups']) is int
    assert gate['nonworsening_groups']==8
    assert json.loads(json.dumps(gate,allow_nan=False))==gate
    assert gate['path_b_passed'] is (sae==.1)
