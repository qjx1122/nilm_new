import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from universal_load_model import __main__ as cli
from universal_load_model.config import load_config, resolve
from universal_load_model.data import load_bus, load_target
from universal_load_model.features import build
from universal_load_model.metrics import evaluate, events, energy
from universal_load_model.models import CausalTCN, _windows
from universal_load_model.runner import new_run

FIELD = Path('configs/universal_load_model/bus_fields.yaml')
USERS = ['101_201', '102_202', '103_203']


def fixture_data(tmp_path, users=USERS):
    root = tmp_path/'data'/'trains'; root.mkdir(parents=True)
    conf = {'_default': {'target_col': 'p1+p2', 'target_semantic': 'HVAC', 'pt_ratio': 1, 'ct_ratio': 1, 'branch_scale': 1}}
    for n, u in enumerate(users):
        device, user = u.split('_'); directory = root/u; directory.mkdir()
        times = pd.date_range('2025-01-01', periods=4*288, freq='5min')
        pos = np.arange(len(times)) // 3
        active = ((pos // 12 + n) % 2).astype(float)
        target = active*(12+n)
        bus = 20 + target + 3*np.sin(pos/14)
        # Each phase is in milli-watts in raw CSV; config multiplier 0.001 gives W.
        pd.DataFrame({'event_time': times, 'load_iden_data7': bus*1e6/3,
                      'load_iden_data43': bus*1e6/3, 'load_iden_data79': bus*1e6/3}).to_csv(
            directory/f'e241_{device}_{user}-Ch1-250101-250104.csv', index=False)
        ix = np.arange(0, len(times), 3)
        pd.DataFrame({'time': times[ix], 'p1': target[ix]*.4, 'p2': target[ix]*.6}).to_csv(
            directory/f'{user}-250101-250104.csv', index=False)
    config = tmp_path/'users.json'; config.write_text(json.dumps(conf), encoding='utf8')
    return root.parent, config


def test_config_forbidden_fields_are_ignored(tmp_path):
    data, cfg = fixture_data(tmp_path)
    raw, mapping = load_config(cfg, FIELD)
    a = resolve(raw, USERS[0], mapping)
    raw['_default'].update({'on_thr_w': object(), 'post_min_on': object(), 'post_fill_short_off': object(),
                            'decision_thr_w': object(), 'pbus_mode': object(), 'split_strategy': object()})
    assert resolve(raw, USERS[0], mapping) == a
    frame = load_bus(data/'trains'/USERS[0], a, mode='train')
    assert frame.bus_kw.iloc[12] == pytest.approx(32 + 3*np.sin(12/14))
    assert load_target(data/'trains'/USERS[0], a, frame.index).iloc[12] == pytest.approx(12)


def test_missing_component_not_summed_and_incomplete_bus(tmp_path):
    data, cfg = fixture_data(tmp_path); raw, mapping = load_config(cfg, FIELD); c=resolve(raw, USERS[0], mapping)
    folder=data/'trains'/USERS[0]; branch=next(folder.glob('201-*.csv'))
    b=pd.read_csv(branch); b.loc[0,'p2']=np.nan; b.to_csv(branch,index=False)
    bus=next(folder.glob('e241*.csv')); b=pd.read_csv(bus); b=b.drop(index=1); b.to_csv(bus,index=False)
    f=load_bus(folder,c,mode='train'); y=load_target(folder,c,f.index)
    assert np.isnan(y.iloc[0]) and np.isnan(f.bus_kw.iloc[0]) and f.valid_slots.iloc[0] == 2


def test_causal_features_and_network():
    idx=pd.date_range('2025-01-01',periods=150,freq='15min'); f=pd.DataFrame({'bus_kw':np.arange(150)+1.},index=idx)
    x, _, _, seg=build(f,100); f.iloc[100:,0] += 100000
    x2, _, _, seg2=build(f,100)
    np.testing.assert_allclose(x[:100],x2[:100])
    model=CausalTCN(x.shape[1],width=3,length=64)
    p,_=model.predict(x,seg); p2,_=model.predict(x2,seg2)
    np.testing.assert_allclose(p[:100],p2[:100])
    # A gap prevents a preceding regime leaking into the next sequence.
    f.loc[idx[90],'bus_kw']=np.nan; x, _, _, seg=build(f,100)
    w=_windows(x,seg,[91],64)
    assert np.all(w[0,:-1] == 0)


def test_metrics_truth_and_common_support():
    times=pd.date_range('2025-01-01',periods=5,freq='15min')
    pred=pd.DataFrame({'interval_start':times,'target_kw':[1.,2.,3.,4.,np.nan], 'state':pd.array([0,1,1,0,None],dtype='Int64')})
    report=evaluate(pred)
    assert report['power']['reason']=='power_truth_not_supplied'
    assert report['state']['reason']=='independent_state_truth_not_supplied'
    truth=np.array([0,1,1,0,np.nan]); r=evaluate(pred,np.array([1,3,3,4,5]),truth)
    assert r['power']['mae_kw']==pytest.approx(.25) and r['state']['f1']==1
    assert r['state']['start_events']['tp']==1 and r['state']['stop_events']['tp']==1
    assert len(events(pred))==1 and energy(pred,period='day').coverage.iloc[0]==4/96
    pred2=pred.copy(); pred2.loc[1,'target_kw']=np.nan
    reports, rows=cli._freeze_compare({'a':pred,'b':pred2},np.array([1,3,3,4,5]),truth,'u')
    assert reports['a']['power']['n']==reports['b']['power']['n']==3


def test_protected_output_and_unique_runs(tmp_path):
    with pytest.raises(ValueError): new_run('output_tmp','train')
    a=new_run(tmp_path,'train'); b=new_run(tmp_path,'train')
    assert a != b


def test_loo_and_inference_without_branch_reads(tmp_path, monkeypatch):
    data, cfg=fixture_data(tmp_path)
    output=tmp_path/'out'; output.mkdir(); (output/'keep.txt').write_text('untouched')
    args=['--data-root',str(data),'--user-config',str(cfg),'--output-root',str(output),'--models','linear','tree','tcn','transformer','--tcn-epochs','1','--transformer-epochs','1']
    assert cli.main(['--stage','loo',*args])==0
    loo=next(output.glob('loo_*')); rows=pd.read_csv(loo/'model_comparison.csv')
    assert len(rows)==12 and set(rows.model)=={'linear','tree','tcn','transformer'}
    assert all(rows.groupby('user_key').power_n.nunique()==1)
    assert (output/'keep.txt').read_text()=='untouched'
    for u in USERS:
        fold=loo/('loo_hold_'+u)
        assert (fold/'_PREDICTIONS_FROZEN').exists() and (fold/'_DONE').exists()
        for model in ('linear','tree','tcn','transformer'):
            meta=json.loads((fold/'models'/model/'model_meta.json').read_text())
            assert u not in meta['training_users']
            assert json.loads((fold/'models'/model/'metrics.json').read_text())['state']['reason']=='independent_state_truth_not_supplied'
    def no_truth(*args,**kwargs): raise AssertionError('inference attempted to load branch')
    monkeypatch.setattr(cli,'load_target',no_truth)
    assert cli.main(['--stage','infer','--user-key',USERS[0],'--model-root',str(loo/('loo_hold_'+USERS[0])/'models'),*args])==0
    infer=next(output.glob('infer_*'))
    for name in ('linear','tree','tcn','transformer'):
        assert json.loads((infer/'models'/name/'metrics.json').read_text())['power']['reason']=='power_truth_not_supplied'


def test_tcn_backprop_matches_finite_difference():
    rng=np.random.default_rng(7)
    model=CausalTCN(3,width=2,length=8); model.dilations=(1,2,4)
    model.state_available=True
    x=rng.normal(size=(5,8,3)); y=rng.uniform(0,2,5); truth=np.array([0.,1.,np.nan,0.,1.]); idx=np.arange(5)
    _, grad=model._loss_grad(x,y,truth,idx)
    for name in ('wi','bi','w0_0','w1_0','b_1','w0_2','w1_2','wp','bp','ws','bs'):
        param=model.params[name]
        for index in list(np.ndindex(param.shape))[:2]:
            old=param[index].copy(); eps=1e-5
            param[index]=old+eps; plus=model._loss_grad(x,y,truth,idx)[0]
            param[index]=old-eps; minus=model._loss_grad(x,y,truth,idx)[0]
            param[index]=old
            assert grad[name][index] == pytest.approx((plus-minus)/(2*eps),abs=2e-6,rel=2e-4), (name,index)


def test_train_infer_with_independent_state_and_frozen_optional_evaluation(tmp_path, monkeypatch):
    data,cfg=fixture_data(tmp_path)
    states=tmp_path/'states'; states.mkdir()
    idx=pd.date_range('2025-01-01',periods=384,freq='15min')
    for n,u in enumerate(USERS):
        pd.DataFrame({'interval_start':idx,'state':((np.arange(len(idx))//12+n)%2).astype(int)}).to_csv(states/(u+'.csv'),index=False)
    out=tmp_path/'out'
    base=['--data-root',str(data),'--user-config',str(cfg),'--output-root',str(out),'--models','linear','transformer', '--transformer-epochs','1', '--state-truth-root',str(states)]
    assert cli.main(['--stage','train',*base])==0
    train=next(out.glob('train_*'))
    summary=json.loads((train/'metrics_summary.json').read_text())
    assert summary['validation']['linear']['users_with_independent_state_f1']==3
    assert summary['validation']['transformer']['users_with_independent_state_f1']==3
    original=cli.load_target
    def check_frozen(*args,**kwargs):
        infer=next(out.glob('infer_*'))
        assert (infer/'_PREDICTIONS_FROZEN').is_file()
        return original(*args,**kwargs)
    monkeypatch.setattr(cli,'load_target',check_frozen)
    assert cli.main(['--stage','infer','--user-key',USERS[0],'--model-root',str(train/'models'), '--evaluate-branch','--bus-includes-target',*base])==0
    infer=next(out.glob('infer_*'))
    metrics=json.loads((infer/'models'/'linear'/'metrics.json').read_text())
    assert metrics['power']['status']=='ok' and metrics['state']['status']=='ok'
    trans=json.loads((infer/'models'/'transformer'/'metrics.json').read_text())
    assert trans['power']['status']=='ok' and trans['state']['status']=='ok'
    assert 'other_kwh' in pd.read_csv(infer/'models'/'linear'/'predictions_15min.csv').columns


def test_seven_user_loo_all_models(tmp_path):
    users=[f'{101+i}_{201+i}' for i in range(7)]
    data,cfg=fixture_data(tmp_path,users)
    out=tmp_path/'out'
    assert cli.main(['--stage','loo','--data-root',str(data),'--user-config',str(cfg),'--output-root',str(out),
                     '--models','linear','tree','tcn','transformer','--tcn-epochs','1','--transformer-epochs','1'])==0
    run=next(out.glob('loo_*')); rows=pd.read_csv(run/'model_comparison.csv')
    version=json.loads((run/'version.json').read_text())
    assert version['model_version']=='V2' and version['stage']=='loo'
    assert len(rows)==28 and len(rows.user_key.unique())==7
    assert all(rows.groupby('user_key').power_n.nunique()==1)
    for u in users:
        for model in ('linear','tree','tcn','transformer'):
            meta=json.loads((run/('loo_hold_'+u)/'models'/model/'model_meta.json').read_text())
            assert meta['provenance']==version
            assert json.loads((run/('loo_hold_'+u)/'version.json').read_text()) == version
            assert len(meta['training_users'])==6 and u not in meta['training_users']


def test_negative_and_partial_truth_are_excluded():
    idx=pd.date_range('2025-01-01',periods=4,freq='15min')
    p=pd.DataFrame({'interval_start':idx,'target_kw':[2.,2.,2.,2.], 'state':pd.array([0,1,0,1],dtype='Int64')})
    r=evaluate(p,np.array([-1.,np.nan,1.,3.]))
    assert r['power']['n']==2 and r['power']['mae_kw']==1 and r['power']['sae']==0


def test_heldout_labels_and_forbidden_settings_do_not_change_fold_predictions(tmp_path):
    data,cfg=fixture_data(tmp_path); out=tmp_path/'out'
    args=['--stage','loo','--data-root',str(data),'--user-config',str(cfg),'--output-root',str(out),'--models','linear','transformer','--transformer-epochs','1']
    assert cli.main(args)==0
    first=next(out.glob('loo_*'))
    pred1=pd.read_csv(first/('loo_hold_'+USERS[0])/'models'/'linear'/'predictions_15min.csv')
    meta1=json.loads((first/('loo_hold_'+USERS[0])/'models'/'linear'/'model_meta.json').read_text())
    trans1=pd.read_csv(first/('loo_hold_'+USERS[0])/'models'/'transformer'/'predictions_15min.csv')
    branch=next((data/'trains'/USERS[0]).glob('201-*.csv'))
    b=pd.read_csv(branch); b['p1']=10000; b['p2']=5000; b.to_csv(branch,index=False)
    raw=json.loads(cfg.read_text())
    raw['_default'].update({'on_thr_w': 99999, 'post_min_on': 999, 'post_fill_short_off': 777,
                            'decision_thr_w': 1234, 'pbus_mode': 'bad', 'split_strategy': 'invalid'})
    cfg.write_text(json.dumps(raw))
    assert cli.main(args)==0
    second=next(x for x in out.glob('loo_*') if x != first)
    pred2=pd.read_csv(second/('loo_hold_'+USERS[0])/'models'/'linear'/'predictions_15min.csv')
    meta2=json.loads((second/('loo_hold_'+USERS[0])/'models'/'linear'/'model_meta.json').read_text())
    pd.testing.assert_frame_equal(pred1,pred2)
    trans2=pd.read_csv(second/('loo_hold_'+USERS[0])/'models'/'transformer'/'predictions_15min.csv')
    pd.testing.assert_frame_equal(trans1,trans2)
    assert meta1==meta2
    r1=json.loads((first/('loo_hold_'+USERS[0])/'models'/'linear'/'metrics.json').read_text())
    r2=json.loads((second/('loo_hold_'+USERS[0])/'models'/'linear'/'metrics.json').read_text())
    assert r1['power']['mae_kw'] != r2['power']['mae_kw']


def test_pt_ct_and_power_factor_and_offset_bins(tmp_path):
    data,cfg=fixture_data(tmp_path); raw,mapping=load_config(cfg,FIELD)
    raw['_default'].update({'pt_ratio':2,'ct_ratio':3})
    c=resolve(raw,USERS[0],mapping); path=next((data/'trains'/USERS[0]).glob('e241*.csv'))
    b=pd.read_csv(path); b['event_time']=pd.to_datetime(b['event_time'])+pd.Timedelta(seconds=30)
    for col in ('load_iden_data9','load_iden_data45','load_iden_data81'): b[col]=100000
    for col in ('load_iden_data1','load_iden_data37','load_iden_data73'): b[col]=10000
    b.to_csv(path,index=False)
    f=load_bus(data/'trains'/USERS[0],c,mode='train')
    assert f.bus_kw.iloc[0] == pytest.approx(120)
    assert f.ua.iloc[0] == 200 and f.ia.iloc[0] == 30
    assert f.pfa.iloc[0] == pytest.approx(1)  # 40 kW/6 kVA clipped
    assert f.attrs['quality']['off_grid_timestamps']==len(b)


def test_tcn_daily_energy_gradient():
    rng=np.random.default_rng(9); model=CausalTCN(2,width=2,length=8)
    model.dilations=(1,2,4); x=rng.normal(size=(96,8,2)); y=rng.uniform(0,2,96)
    truth=np.full(96,np.nan); idx=np.arange(96); _,g=model._loss_grad(x,y,truth,idx)
    old=model.params['bp'].copy(); eps=1e-5
    model.params['bp'][...]=old+eps; plus=model._loss_grad(x,y,truth,idx)[0]
    model.params['bp'][...]=old-eps; minus=model._loss_grad(x,y,truth,idx)[0]
    model.params['bp'][...]=old
    assert g['bp'] == pytest.approx((plus-minus)/(2*eps),abs=1e-6)


def test_tcn_can_learn_simple_multitask_signal():
    from threadpoolctl import threadpool_limits
    n=288; x=np.ones((n,2)); x[:,0]=np.tile(np.r_[np.zeros(48),np.ones(48)],3)
    y=.1+x[:,0]; state=x[:,0].copy(); segment=np.zeros(n,dtype=int)
    rec={'train_mask':np.ones(n,bool),'x':x,'segment':segment,'y':y,'state':state,'days':np.repeat(np.arange(3),96)}
    model=CausalTCN(2,epochs=20,width=4,length=64,seed=4)
    before,_=model.predict(x,segment)
    with threadpool_limits(limits=1):
        model.fit([rec]); after, prob=model.predict(x,segment)
    assert np.mean((after-y)**2) < .2*np.mean((before-y)**2)
    assert np.mean((prob >= .5)==state) > .9


def test_transformer_gradients_with_padding_and_missing_labels():
    from universal_load_model.models import LightweightTransformer
    rng=np.random.default_rng(22)
    m=LightweightTransformer(3,width=4,length=8,heads=2); m.state_available=True
    x=rng.normal(size=(5,8,3)); mask=np.ones((5,8),bool); mask[:2,:4]=False
    y=rng.uniform(0,2,5); truth=np.array([0.,1.,np.nan,0.,1.]); idx=np.arange(5)
    _,grad=m._loss_grad((x,mask),y,truth,idx)
    assert set(grad)==set(m.params)
    for name, param in m.params.items():
        for index in list(np.ndindex(param.shape))[:3]:
            old=param[index].copy(); eps=1e-5
            param[index]=old+eps; plus=m._loss_grad((x,mask),y,truth,idx)[0]
            param[index]=old-eps; minus=m._loss_grad((x,mask),y,truth,idx)[0]
            param[index]=old
            assert grad[name][index] == pytest.approx((plus-minus)/(2*eps),abs=3e-6,rel=5e-4), (name,index)


def test_transformer_causal_gap_padding_and_learning():
    from universal_load_model.models import LightweightTransformer
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(5); x=rng.normal(size=(120,3)); seg=np.zeros(120,dtype=int); seg[70:]=1
    model=LightweightTransformer(3,width=8,length=32,heads=2)
    y,_=model.predict(x,seg)
    altered=x.copy(); altered[60:]+=1000
    y2,_=model.predict(altered,seg)
    np.testing.assert_allclose(y[:60],y2[:60])
    altered=x.copy(); altered[:70]+=1000
    y2,_=model.predict(altered,seg)
    np.testing.assert_allclose(y[70:],y2[70:])
    # Altering the masked padded contents does not change the prediction.
    window, mask=model._prepare(x,seg,[0,71]); changed=window.copy(); changed[~mask]=1e5
    np.testing.assert_allclose(model._forward((window,mask))[0],model._forward((changed,mask))[0])
    n=288; x=np.ones((n,2)); x[:,0]=np.tile(np.r_[np.zeros(48),np.ones(48)],3)
    target=.1+x[:,0]; state=x[:,0].copy(); segment=np.zeros(n,dtype=int)
    rec={'train_mask':np.ones(n,bool),'x':x,'segment':segment,'y':target,'state':state,'days':np.repeat(np.arange(3),96)}
    model=LightweightTransformer(2,epochs=20,width=8,length=32,seed=4)
    before,_=model.predict(x,segment)
    with threadpool_limits(limits=1): model.fit([rec]); after,prob=model.predict(x,segment)
    assert np.mean((after-target)**2) < .3*np.mean((before-target)**2)
    assert np.mean((prob >= .5)==state) > .9


def test_default_four_model_train_and_infer(tmp_path, monkeypatch):
    data, cfg=fixture_data(tmp_path); out=tmp_path/'out'
    base=['--data-root',str(data),'--user-config',str(cfg),'--output-root',str(out),
          '--tcn-epochs','1','--transformer-epochs','1']
    assert cli.main(['--stage','train',*base])==0
    train=next(out.glob('train_*'))
    version=json.loads((train/'version.json').read_text())
    assert version['model_version']=='V2' and version['stage']=='train' and version['git']['commit']
    assert json.loads((train/'models'/'transformer'/'model_meta.json').read_text())['provenance']==version
    assert {p.name for p in (train/'models').iterdir()}=={'linear','tree','tcn','transformer'}
    meta=json.loads((train/'models'/'transformer'/'model_meta.json').read_text())
    assert meta['transformer_architecture']['attention_heads']==2
    def no_branch(*args,**kwargs): raise AssertionError('no branch permitted during inference')
    monkeypatch.setattr(cli,'load_target',no_branch)
    assert cli.main(['--stage','infer','--user-key',USERS[0],'--model-root',str(train/'models'),*base])==0
    infer=next(out.glob('infer_*'))
    infer_version=json.loads((infer/'version.json').read_text())
    assert infer_version['stage']=='infer' and infer_version['training_provenance_by_model']['transformer']==version
    assert json.loads((infer/'run_manifest.json').read_text())['provenance']==infer_version
    assert set(pd.read_csv(infer/'model_comparison.csv').model)=={'linear','tree','tcn','transformer'}
    assert json.loads((infer/'models'/'transformer'/'metrics.json').read_text())['power']['reason']=='power_truth_not_supplied'
    # Reload serialized models in a separate interpreter with no branch files.
    import subprocess, sys
    for branch in (data/'trains'/USERS[0]).glob('201-*.csv'):
        branch.unlink()
    result=subprocess.run([sys.executable, '-m', 'universal_load_model', '--stage','infer', '--user-key',USERS[0],
                           '--model-root',str(train/'models'), *base], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['status']=='ok'


def test_v2_infer_old_model_without_provenance(tmp_path):
    import joblib
    data,cfg=fixture_data(tmp_path); out=tmp_path/'out'
    common=['--data-root',str(data),'--user-config',str(cfg),'--output-root',str(out),'--models','linear']
    assert cli.main(['--stage','train',*common]) == 0
    train=next(out.glob('train_*')); path=train/'models'/'linear'/'model.joblib'
    model=joblib.load(path); model['meta'].pop('provenance'); joblib.dump(model,path)
    assert cli.main(['--stage','infer','--user-key',USERS[0],'--model-root',str(train/'models'),*common]) == 0
    infer=next(out.glob('infer_*')); v=json.loads((infer/'version.json').read_text())
    assert v['training_provenance_by_model']['linear'] is None
    assert v['model_version']=='V2' and v['git']['commit']
