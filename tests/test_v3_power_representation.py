"""Local Mode B tests for a strictly zero-fit representation audit."""
import sys
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import audit_v3_power_representation as a


def fixture():
    names=[*a.C2_COLUMNS,'d_p','hour_sin']
    raw=np.arange(5*len(names),dtype=float).reshape(5,len(names))*.01
    mean=np.arange(len(names))*.02;std=np.arange(len(names))*.1+1
    state=dict(cols=list(range(len(names))),mean=mean.tolist(),std=std.tolist())
    scaled=(raw-mean)/std
    f=pd.DataFrame(raw[:,:len(a.C2_COLUMNS)],columns=a.C2_COLUMNS)
    f['user_key']=['train']*3+['held']*2
    f['timestamp']=pd.date_range('2026-07-01',periods=5,freq='15min').astype(str)
    f['split']=['train']*3+['test']*2
    f['truth']=[1.,2.,3.,4.,5.];f['cap']=10.
    trace=f[f.split=='test'][['user_key','timestamp']].reset_index(drop=True)
    arrays=dict(X_train=scaled[:3],X_held=scaled[3:],users_train=np.array(['train']*3),y_train=np.array([.1,.2,.3]))
    return names,raw,state,f,trace,arrays


def test_inverse_roundtrip_no_mutation_and_invalid_scaler():
    names,raw,state,f,trace,arrays=fixture()
    before=arrays['X_train'].copy()
    np.testing.assert_allclose(a.inverse_features(before,state),raw[:3])
    np.testing.assert_array_equal(before,arrays['X_train'])
    for bad in [dict(state,std=[0.]*len(names)),dict(state,cols=[0]*len(names)),dict(state,mean=[np.nan]*len(names))]:
        with pytest.raises(ValueError,match='scaler'):
            a.inverse_features(before,bad)
    # The unscaled columns must be passed through, not transformed.
    partial=dict(cols=[0],mean=[2.],std=[3.])
    x=np.array([[1.,9.]])
    np.testing.assert_array_equal(a.inverse_features(x,partial),[[5.,9.]])


def test_alignment_rejects_double_normalization_and_label_order_errors():
    names,raw,state,f,trace,arrays=fixture()
    _,_,x,h=a.validate_alignment(f,arrays,trace,names,state)
    np.testing.assert_allclose(x,raw[:3]);np.testing.assert_allclose(h,raw[3:])
    bad=f.copy();bad['pbus']/=bad.cap
    with pytest.raises(ValueError,match='reduced columns'):
        a.validate_alignment(bad,arrays,trace,names,state)
    wrong=dict(arrays,y_train=np.zeros(3))
    with pytest.raises(ValueError,match='labels'):
        a.validate_alignment(f,wrong,trace,names,state)
    wrong=dict(arrays,users_train=np.array(['other']*3))
    with pytest.raises(ValueError,match='user order'):
        a.validate_alignment(f,wrong,trace,names,state)
    with pytest.raises(ValueError,match='key order'):
        a.validate_alignment(f,arrays,trace.iloc[::-1],names,state)


def test_constant_features_and_train_only_association():
    x=np.array([[1.,0.],[1.,1.],[1.,2.]])
    y=np.array([0.,1.,2.]);held=np.array([[1.,3.]])
    stats=a.column_stats(x,held,['ub','d_p'],y)
    assert stats[0]['train_constant'] and stats[0]['train_only_pearson'] is None
    assert stats[1]['train_only_pearson']==pytest.approx(1.)
    assert stats[1]['held_outside_train_range_fraction']==1.
    assert not stats[1]['in_reduced']
    assert a.family('hour_sin')=='calendar'
    assert a.family('imb_p')=='phase_structure'


def test_zero_fit_end_to_end_guards_and_manifest(tmp_path,monkeypatch):
    names,raw,state,f,trace,arrays=fixture()
    root=tmp_path/'pm';root.mkdir();(root/'prepared').mkdir()
    (root/'protocol.json').write_text('{}');(root/'prepared/manifest.json').write_text('{}')
    ref=tmp_path/'ref';folder=ref/'references/hold_g';folder.mkdir(parents=True)
    (folder/'meta.json').write_text(json.dumps(dict(feature_names=names,scaler=state)))
    for n in ['foundation_trace.csv','foundation_manifest.json']:(folder/n).write_text('original bytes')
    screen=tmp_path/'screen';results=screen/'results';results.mkdir(parents=True)
    for n in ['meta.json','foundation_trace.csv','foundation_manifest.json']:
        (results/('g.'+n)).write_bytes((folder/n).read_bytes())
    a.dump(results/'report.json',dict(clear_foundation_improvement=False))
    a.dump(results/'manifest.json',{p.name:a.sha(p) for p in results.iterdir()})
    a.dump(screen/'plan.json',dict(schema='v3_power_screen/1',protocol_sha256=a.sha(root/'protocol.json'),prepared_manifest_sha256=a.sha(root/'prepared/manifest.json'),source_config_sha256={}))
    p=dict(reference_root=str(ref),data_root=str(tmp_path/'raw'),held_groups=['g'])
    monkeypatch.setattr(a,'protocol',lambda args:p)
    monkeypatch.setattr(a,'check_ref',lambda p:None)
    monkeypatch.setattr(a,'prepared',lambda root:None)
    monkeypatch.setattr(a,'load_fold',lambda root,p,g:(f,trace,folder))
    monkeypatch.setattr(a,'load_reference',lambda folder:({},arrays,trace))
    from v3_power_screen_models import PowerModel
    from nilm.v3_runtime.preprocess.scaling import TrainFitScaler
    def no_fit(*args,**kwargs):raise AssertionError('audit must never fit')
    monkeypatch.setattr(PowerModel,'fit',no_fit)
    monkeypatch.setattr(TrainFitScaler,'fit',no_fit)
    args=SimpleNamespace(root=root,screen=screen,out=tmp_path/'audit')
    a.execute(args)
    report=json.loads((args.out/'report.json').read_text())
    assert report['additional_fits']==0 and report['all_reduced_columns_reproduced']
    assert report['omitted_features']==['d_p','hour_sin']
    assert report['original_state_assets_unchanged']
    a.verify_files(args.out,json.loads((args.out/'manifest.json').read_text()))
    assert (args.out/'representation_evidence.zip').exists()
    with pytest.raises(ValueError,match='fresh output'):
        a.execute(args)
    (results/'report.json').write_text('tampered')
    args.out=tmp_path/'audit2'
    with pytest.raises(ValueError,match='SHA mismatch'):
        a.execute(args)
    assert not args.out.exists()
