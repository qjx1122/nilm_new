"""Mode B: execute locally, no neural/state fitting."""
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v3_power_screen as screen
from v3_power_screen_models import PowerModel,user_weights


def frame():
    blocks=[]
    for j,u in enumerate(['a','b','c']):
        n=96
        t=pd.date_range('2026-07-01',periods=n,freq='15min')
        on=np.arange(n)%12<6
        f=pd.DataFrame(dict(user_key=u,timestamp=t.astype(str),cap=100.,truth=on*(30.+j),
                            on_threshold=10.,bus=20.,split='train'))
        for k in screen.C2_COLUMNS:
            f[k]=np.arange(n)%12/12+j*.1
        blocks.append(f)
    return pd.concat(blocks,ignore_index=True)


def test_feature_label_invariance_and_equal_user_weights():
    f=frame();g=f.copy();g.truth=1e9;g.on_threshold=-1
    np.testing.assert_array_equal(screen.features(f),screen.features(g))
    np.testing.assert_array_equal(screen.features(f),f[screen.C2_COLUMNS].to_numpy(float)) # no double cap normalization
    w=user_weights(np.array(['a','a','a','b']))
    assert w[:3].sum()==pytest.approx(w[3])
    assert len(screen.configs())==6
    assert all(c['freeze_state'] for c in screen.configs())


@pytest.mark.parametrize('config',screen.configs(),ids=lambda c:c['id'])
def test_six_models_finite_nonnegative_and_no_state_mutation(config):
    f=frame();before=f.copy(deep=True);x=screen.features(f)
    model=PowerModel(config).fit(x,f)
    p=model.predict(x)
    assert len(p)==len(f) and np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_array_equal(p,model.predict(x.copy()))
    pd.testing.assert_frame_equal(f,before)


def test_roles_reject_leaks_nonfinite_missing_users():
    mapping={'a':'g1','b':'g2','c':'g3'};f=frame()
    f.loc[f.user_key=='a','split']='test'
    # Need train/val coverage for every non-held user.
    f.loc[(f.user_key!='a') & (f.index%2==0),'split']='val'
    screen.role_checks(f,{'site_groups':mapping},'g1')
    bad=f.copy();bad.loc[0,'split']='train'
    with pytest.raises(ValueError,match='role'):
        screen.role_checks(bad,{'site_groups':mapping},'g1')
    bad=f.copy();bad.loc[0,'truth']=np.nan
    with pytest.raises(ValueError,match='nonfinite'):
        screen.role_checks(bad,{'site_groups':mapping},'g1')
    with pytest.raises(ValueError,match='missing'):
        screen.role_checks(f[f.user_key!='c'],{'site_groups':mapping},'g1')


def test_dry_run_never_fits_and_lock_then_nested_run(tmp_path,monkeypatch):
    from types import SimpleNamespace
    root=tmp_path/'pm';root.mkdir();(root/'prepared').mkdir()
    (root/'protocol.json').write_text('{}');(root/'prepared/manifest.json').write_text('{}')
    mapping={u:'g'+str(i) for i,u in enumerate(['a','b','c','d'])}
    ref=tmp_path/'ref';ref.mkdir()
    p=dict(site_groups=mapping,held_groups=list(mapping.values()),reference_root=str(ref),data_root=str(tmp_path/'data'))
    base=frame();extra=base[base.user_key=='c'].copy();extra.user_key='d'
    base=pd.concat([base,extra],ignore_index=True)
    def fold(root,p,g):
        f=base.copy();held=f.user_key.map(mapping)==g
        f['split']=np.where(held,'test','train')
        val=f[~held].copy();val.timestamp=(pd.to_datetime(val.timestamp)+pd.Timedelta(days=1)).astype(str);val['split']='val'
        f=pd.concat([f,val],ignore_index=True)
        tr=f[f.split=='test'][['user_key','timestamp','truth','cap','on_threshold']].copy()
        tr['baseline_power']=tr.truth*.5;tr['ridge_power']=tr.truth*.6
        tr['pred_state']=(tr.truth>=tr.on_threshold).astype(int)
        folder=ref/g;folder.mkdir(exist_ok=True)
        for n in ['foundation_trace.csv','meta.json','foundation_manifest.json']:
            (folder/n).write_text('immutable state evidence')
        return f,tr,folder
    monkeypatch.setattr(screen,'protocol',lambda args:p)
    monkeypatch.setattr(screen,'check_ref',lambda p:None)
    monkeypatch.setattr(screen,'prepared',lambda root:None)
    monkeypatch.setattr(screen,'load_fold',fold)
    def fail(*args):raise AssertionError('dry-run fit called')
    monkeypatch.setattr(PowerModel,'fit',fail)
    args=SimpleNamespace(root=root,out=tmp_path/'screen',dry_run=True,allow_fits=False)
    screen.execute(args)
    plan=json.loads((args.out/'plan.json').read_text())
    assert plan['additional_fits']==0 and plan['planned_estimator_fits']==112
    def fake_fit(self,x,f):return self
    monkeypatch.setattr(PowerModel,'fit',fake_fit)
    monkeypatch.setattr(PowerModel,'predict',lambda self,x:np.full(len(x),.1))
    args.dry_run=False;args.allow_fits=True
    screen.execute(args)
    report=json.loads((args.out/'results/report.json').read_text())
    assert report['estimator_fits']==112 and not report['deployment_qualified']
    assert report['state_trace_bytes_preserved']
    choices=json.loads((args.out/'results/selection.json').read_text())
    assert all(c['selected']=='candidate_01' for c in choices.values())
    with pytest.raises(ValueError,match='no overwrite'):
        screen.execute(args)
