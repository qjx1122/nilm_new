"""Mode B: local synthetic tests; no real experiment run here."""
import sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v3_full64_energy as runner
from v3_relative_energy import RelativeEnergyLoss,RelativeEnergyBoost


def data():
    f=[];x=[]
    for j,u in enumerate(['a','b']):
        t=np.arange(96)
        xx=np.column_stack([np.sin(t/10),np.cos(t/10)])
        y=np.maximum(0,(xx[:,0]+.6)*(j+1)*.15)
        f.append(pd.DataFrame(dict(user_key=u,timestamp=pd.date_range('2026-07-01',periods=96,freq='15min').astype(str),truth=y*100,cap=100.)))
        x.append(xx)
    return pd.concat(f,ignore_index=True),np.vstack(x)


def config():
    c=runner.load_config();c['parameters']['iterations']=4;c['parameters']['min_samples_leaf']=5
    return c


def test_joint_loss_gradient_matches_finite_difference():
    f,x=data();c=config();loss=RelativeEnergyLoss(f,c['loss'])
    p=np.full(len(f),.2);q=np.array([.3,.7])
    grad,w=loss.gradient(p,q)
    for i in [0,40,96,150]:
        eps=1e-6;a=p.copy();b=p.copy();a[i]+=eps;b[i]-=eps
        numeric=(q@loss.risks(a)-q@loss.risks(b))/(4*eps)
        assert grad[i]==pytest.approx(numeric,rel=1e-5,abs=1e-7)
    assert (w>0).all()


def test_projection_objective_descent_no_state_or_held_calibration():
    f,x=data();before=f.copy(deep=True);model=RelativeEnergyBoost(config()).fit(x,f)
    p=model.predict(x)
    assert np.isfinite(p).all() and (p>=0).all() and len(p)==len(f)
    assert len(model.stages)>0
    for h in model.history:
        if h['accepted']:assert h['weighted_risk_after']<=h['weighted_risk_before']+1e-12
    np.testing.assert_array_equal(p,model.predict(x.copy()))
    pd.testing.assert_frame_equal(f,before)
    assert sum(model.train_summary['final_group_weights'])==pytest.approx(1.)
    with pytest.raises(ValueError,match='inference'):
        model.predict(np.zeros((1,3)))


def test_missing_days_invalid_targets_and_floor():
    f,x=data();c=config()
    with pytest.raises(ValueError,match='complete day'):
        RelativeEnergyLoss(f.iloc[1:].reset_index(drop=True),c['loss'])
    bad=f.copy();bad.loc[0,'cap']=0
    with pytest.raises(ValueError,match='caps'):
        RelativeEnergyLoss(bad,c['loss'])
    bad=f.copy();bad.loc[0,'truth']=-1
    with pytest.raises(ValueError,match='targets'):
        RelativeEnergyLoss(bad,c['loss'])
    f.truth=0
    loss=RelativeEnergyLoss(f,c['loss'])
    np.testing.assert_allclose(loss.mu,c['loss']['train_mean_floor_cap'])


def test_dry_run_zero_fits_and_primary_fixed(tmp_path,monkeypatch):
    f,x=data();root=tmp_path/'pm';root.mkdir();(root/'prepared').mkdir()
    rep=tmp_path/'representation';rep.mkdir()
    (root/'protocol.json').write_text('{}');(root/'prepared/manifest.json').write_text('{}');(rep/'manifest.json').write_text('{}')
    p=dict(held_groups=['g1','g2'],reference_root=str(tmp_path/'ref'),data_root=str(tmp_path/'raw'),foundation=str(tmp_path/'dummy.zip'))
    import zipfile
    with zipfile.ZipFile(p['foundation'],'w'):pass
    monkeypatch.setattr(runner,'prereqs',lambda args:p)
    names=['f'+str(i) for i in range(64)]
    def load(root,p,g):
        return f,f,{},pd.DataFrame(),tmp_path,names
    monkeypatch.setattr(runner,'fold_inputs',load)
    monkeypatch.setattr(runner,'read_control',lambda archive,g,held:np.zeros(len(held)))
    def nofit(*args,**kwargs):raise AssertionError('dry run fitted model')
    monkeypatch.setattr(RelativeEnergyBoost,'fit',nofit)
    from nilm.v3_runtime.models.direct_power import DirectPower
    monkeypatch.setattr(DirectPower,'fit',nofit)
    args=SimpleNamespace(root=root,representation=rep,out=tmp_path/'out',dry_run=True,allow_fits=False)
    runner.execute(args)
    plan=json.loads((args.out/'plan.json').read_text())
    assert plan['additional_fits']==0 and plan['planned_model_fit_calls']==2
    assert plan['primary_fixed_no_selection'] and plan['state_fits']==0
    with pytest.raises(ValueError,match='fresh output'):runner.execute(args)
    args.dry_run=False;args.allow_fits=True
    plan['binding']['source_sha256']={};(args.out/'plan.json').write_text(json.dumps(plan))
    with pytest.raises(ValueError,match='frozen'):runner.execute(args)
    assert not (args.out/'results').exists()


def test_two_arm_run_control_gate_and_complete_artifacts(tmp_path,monkeypatch):
    import zipfile
    f,x=data();f['on_threshold']=5.
    root=tmp_path/'pm';root.mkdir();(root/'prepared').mkdir()
    rep=tmp_path/'rep';rep.mkdir()
    (root/'protocol.json').write_text('{}');(root/'prepared/manifest.json').write_text('{}');(rep/'manifest.json').write_text('{}')
    mapping={'a':'g1','b':'g2'}
    p=dict(held_groups=['g1','g2'],site_groups=mapping,reference_root=str(tmp_path/'ref'),data_root=str(tmp_path/'raw'),foundation=str(tmp_path/'old.zip'))
    monkeypatch.setattr(runner,'prereqs',lambda args:p)
    c=config();monkeypatch.setattr(runner,'load_config',lambda:c)
    def load(root,p,g):
        train=f[f.user_key.map(mapping)!=g].reset_index(drop=True)
        held=f[f.user_key.map(mapping)==g].reset_index(drop=True)
        ix=f.user_key.map(mapping).to_numpy()==g
        a=dict(X_train=x[~ix],X_held=x[ix],y_train=(train.truth/train.cap).to_numpy(),users_train=train.user_key.to_numpy())
        trace=held.copy();trace['baseline_power']=trace.truth*.5;trace['ridge_power']=trace.truth*.4
        trace['pred_state']=(trace.truth>=trace.on_threshold).astype(int)
        folder=tmp_path/g;folder.mkdir(exist_ok=True)
        for n in ['foundation_trace.csv','meta.json','foundation_manifest.json']:(folder/n).write_text('original frozen state')
        return train,held,a,trace,folder,['f'+str(i) for i in range(64)]
    monkeypatch.setattr(runner,'fold_inputs',load)
    with zipfile.ZipFile(p['foundation'],'w') as z:
        for g in p['held_groups']:
            _,held,_,_,_,_=load(root,p,g)
            old=held[['user_key','timestamp']].copy();old['b1_power']=10.;old['ridge_control_power']=9.
            z.writestr('results/hold_'+g+'.csv',old.to_csv(index=False))
            z.writestr('results/hold_'+g+'.state.csv',held.to_csv(index=False))
    from nilm.v3_runtime.models.direct_power import DirectPower
    def no_control_refit(*args):raise AssertionError('must reuse control, no B1 refits')
    monkeypatch.setattr(DirectPower,'fit',no_control_refit)
    args=SimpleNamespace(root=root,representation=rep,out=tmp_path/'out',dry_run=True,allow_fits=False)
    runner.execute(args);args.dry_run=False;args.allow_fits=True
    runner.execute(args)
    r=json.loads((args.out/'results/report.json').read_text())
    assert r['control_reused'] and r['model_fit_calls']==2 and r['state_fit_calls']==0
    assert r['state_trace_bytes_preserved'] and not r['deployment_qualified']
    assert (args.out/'full64_energy_evidence.zip').exists()
    runner.verify_files(args.out/'results',json.loads((args.out/'results/manifest.json').read_text()))
    with pytest.raises(ValueError,match='results exist'):runner.execute(args)
    # Invalid reused control input must stop before any primary fitting.
    args.out=tmp_path/'failed_control';args.dry_run=True;args.allow_fits=False
    runner.execute(args);args.dry_run=False;args.allow_fits=True
    with zipfile.ZipFile(p['foundation'],'w') as z:
        for g in p['held_groups']:
            _,held,_,_,_,_=load(root,p,g)
            old=held[['user_key','timestamp']].copy();old['b1_power']=10.;old['ridge_control_power']=9.
            held=held.copy();held['truth']+=1
            z.writestr('results/hold_'+g+'.csv',old.to_csv(index=False))
            z.writestr('results/hold_'+g+'.state.csv',held.to_csv(index=False))
    monkeypatch.setattr(RelativeEnergyBoost,'fit',lambda *args:(_ for _ in ()).throw(AssertionError('primary fit despite failed control')))
    with pytest.raises(ValueError,match='control input mismatch'):runner.execute(args)
    assert not (args.out/'results/report.json').exists()
    args.out=tmp_path/'bad_dry_run';args.dry_run=True;args.allow_fits=False
    with pytest.raises(ValueError,match='control input mismatch'):runner.execute(args)
    assert not args.out.exists()


def test_real_archive_schema_and_corrupt_control_rejected(tmp_path):
    import zipfile
    f,_=data();held=f[f.user_key=='a'].reset_index(drop=True)
    path=tmp_path/'old.zip'
    def write(pred,labels=None):
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('results/hold_g.csv',pred.to_csv(index=False))
            if labels is not None:z.writestr('results/hold_g.state.csv',labels.to_csv(index=False))
    # Exactly the real historical four-column prediction schema: NO truth/cap.
    pred=held[['user_key','timestamp']].copy();pred['b1_power']=10.;pred['ridge_control_power']=9.
    write(pred,held)
    with zipfile.ZipFile(path) as z:np.testing.assert_array_equal(runner.read_control(z,'g',held),np.full(len(held),10.))
    write(pred,None)
    with zipfile.ZipFile(path) as z:
        with pytest.raises(ValueError,match='missing B1'):runner.read_control(z,'g',held)
    write(pred,held[['user_key','timestamp']])
    with zipfile.ZipFile(path) as z:
        with pytest.raises(ValueError,match='archive columns'):runner.read_control(z,'g',held)
    for bad in [held.iloc[::-1],pd.concat([held.iloc[:1],held.iloc[:-1]],ignore_index=True)]:
        write(pred,bad)
        with zipfile.ZipFile(path) as z:
            with pytest.raises(ValueError,match='row keys'):runner.read_control(z,'g',held)
    for value in [float('nan'),-1.]:
        bad=pred.copy();bad.loc[0,'b1_power']=value;write(bad,held)
        with zipfile.ZipFile(path) as z:
            with pytest.raises(ValueError,match='control input mismatch'):runner.read_control(z,'g',held)
