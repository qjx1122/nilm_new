"""Local-only tests for explicit research scope and non-nested execution."""
from copy import deepcopy
import json
import numpy as np
import pandas as pd
import pytest
from nilm.v3_runtime.pipeline.power_development import development_folds, run_development
from nilm.v3_runtime import pooled_task as task
from test_v3_group_oof import fixture


@pytest.mark.parametrize('mode,held,count', [('d0',['s0'],1),('d1',['s0','s1'],2),('d2',[],4)])
def test_explicit_plan(mode, held, count):
    mapping = {'a':'s0','b':'s0','c':'s1','d':'s2','e':'s3'}
    folds = development_folds(list(mapping), mapping, True, mode, held)
    assert len(folds) == count
    for train, dev, _ in folds:
        assert not set(train) & set(dev)
        assert not {mapping[u] for u in train} & {mapping[u] for u in dev}
    if 's0' in held:
        assert next(te for tr, te, tag in folds if tag == 'dev_hold_s0') == ['a','b']


@pytest.mark.parametrize('mode,held', [('d0',[]),('d0',['s0','s1']),('d1',['s0']),
    ('d1',['s0','s0']),('d2',['s0']),('d0',['unknown'])])
def test_invalid_plan_refused(mode, held):
    with pytest.raises(ValueError):
        development_folds(['a','b','c'], {'a':'s0','b':'s1','c':'s2'}, True, mode, held)


def dev_fixture():
    pre, cfg = fixture()
    held = list(pre)[-1]
    cfg['pooled'].update(power_development=dict(mode='d0', held_groups=[held]),
                         group_oof=dict(enabled=False), inner_lightweight=True)
    cfg['models'] = [dict(name='transformer', params=dict(window=4, d_model=8, nhead=2,
        num_layers=1, dim_feedforward=16, dropout=0., epochs=1, patience=1,
        batch_size=64, device='cpu', user_balanced=True, state_head_enabled=True, state_gate_enabled=False,
        freeze_state_decision=True, adapters_enabled=False, adapter_hidden=4,
        adapter_epochs=1, adapter_patience=1, power_validation='user_constraints'))]
    return pre, cfg, held


def test_research_orchestration_uses_only_planned_fits(tmp_path):
    pre, cfg, held = dev_fixture(); calls=[]
    def trainer(data, train, dev, config, out, tag, version):
        calls.append((train,dev))
        assert not config['pooled']['group_oof']['enabled']
        assert config['pooled']['inner_lightweight']
        assert set(data) == set(train+dev)
        p=out/tag; p.mkdir()
        pd.DataFrame([dict(model='transformer', split='development', user_key=held,
            truth=y, raw_power=y, cap=100.) for y in [0.,50.,0.,50.]]).to_csv(p/'development_predictions.csv',index=False)
    result=run_development(pre,list(pre),cfg,tmp_path,trainer,{'model_version':'V3'})
    assert len(calls)==1 and calls[0][1]==[held]
    assert result['power_release_status']=='research_only'
    assert json.loads((tmp_path/'meta.json').read_text())['automatic_model_selection'] is False
    assert not list(tmp_path.rglob('*.pkl'))
    assert (tmp_path/'development_summary.json').exists()


@pytest.mark.parametrize('change', ['nested','unfrozen','unbalanced','no_state_head','missing_user'])
def test_research_invalid_configuration_refused(tmp_path, change):
    pre,cfg,held=dev_fixture()
    if change=='nested':cfg['pooled']['group_oof']['enabled']=True
    if change=='unfrozen':cfg['models'][0]['params']['freeze_state_decision']=False
    if change=='unbalanced':cfg['models'][0]['params']['user_balanced']=False
    if change=='no_state_head':cfg['models'][0]['params']['state_head_enabled']=False
    if change=='missing_user':pre.pop(held)
    with pytest.raises(ValueError):run_development(pre,list(pre),cfg,tmp_path,lambda *a: pytest.fail('must not fit'),{})


def test_research_artifact_refused_even_with_override(tmp_path):
    folder=tmp_path/'bundle';folder.mkdir()
    (folder/'meta.json').write_text(json.dumps(dict(power_release_status='research_only')))
    result=task.run_pooled_infer('101_201',None,{},
        {'pooled':{'allow_unqualified_power_infer':True}},tmp_path/'infer',universal_dir=folder)
    assert result.status!='OK' and 'research_only' in result.message


def test_direct_fold_cannot_fall_back_to_nested_or_legacy(tmp_path):
    pre,cfg,held=dev_fixture();cfg['pooled']['inner_lightweight']=False
    with pytest.raises(ValueError,match='never legacy'):
        task._train_one_fold(pre,list(pre)[:-1],[held],cfg,tmp_path,'bad')


def test_cpu_research_reference_and_no_oof_or_weights(tmp_path, monkeypatch):
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    pre,cfg,held=dev_fixture();users=list(pre)
    monkeypatch.setattr(task,'build_oof',lambda *a,**k: pytest.fail('research must not nest'))
    task._train_one_fold(pre,users[:-1],[held],cfg,tmp_path,'off')
    on=deepcopy(cfg);on['models'][0]['params']['adapters_enabled']=True
    task._train_one_fold(pre,users[:-1],[held],on,tmp_path,'on')
    a=pd.read_csv(tmp_path/'off/development_predictions.csv')
    b=pd.read_csv(tmp_path/'on/development_predictions.csv')
    assert set(a['split']) >= {'train','validation_model','development'}
    pd.testing.assert_frame_equal(a.drop(columns='raw_power'),b.drop(columns='raw_power'))
    ia=json.loads((tmp_path/'off/transformer_fit_identity.json').read_text())
    ib=json.loads((tmp_path/'on/transformer_fit_identity.json').read_text())
    assert ia==ib
    assert not list(tmp_path.rglob('oof_predictions.csv'))
    assert not list(tmp_path.rglob('*.pkl'))
    # Development labels affect reported scores, never fitted/reference predictions.
    changed=deepcopy(pre);changed[held]['y_phys'] *= 3;changed[held]['y_norm'] *= 3
    task._train_one_fold(changed,users[:-1],[held],cfg,tmp_path,'changed')
    c=pd.read_csv(tmp_path/'changed/development_predictions.csv')
    pd.testing.assert_frame_equal(a.drop(columns='truth'),c.drop(columns='truth'))


def test_research_packaging_pointwise_opt_in(tmp_path):
    import importlib.util, zipfile
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('research_runner',Path('scripts/run_v3_group_oof.py'))
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    run=tmp_path/'run';run.mkdir()
    (run/'development_predictions.csv').write_text('truth,raw_power\n1,1\n')
    (run/'development_manifest.json').write_text('{}')
    (run/'weights.pkl').write_bytes(b'not a model')
    with zipfile.ZipFile(runner.package(run)) as z:
        assert 'development_predictions.csv' not in z.namelist()
        assert 'development_manifest.json' in z.namelist()
    with zipfile.ZipFile(runner.package(run,True)) as z:
        assert 'development_predictions.csv' in z.namelist()
        assert 'weights.pkl' not in z.namelist()


@pytest.mark.parametrize('tamper', [None,'reference','identity','inputs'])
def test_development_comparator_detects_tampering(tmp_path,tamper):
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('dev_compare',Path('scripts/compare_v3_development.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    paths=[]
    for name in ['off','on']:
        root=tmp_path/name;fold=root/'artifacts/folds/dev_hold_s';fold.mkdir(parents=True)
        for relative,data in {
            'input_manifest.json':{'files':{'a':'hash'}},
            'environment.json':{'python':'same','dependencies':{},'source_sha256':{}},
            'artifacts/folds/development_manifest.json':dict(schema='v3_power_development/1',
                evaluation_scope='development',power_release_status='research_only',mode='d0',
                calibration={'gain':1},automatic_model_selection=False,folds=[{'tag':'dev_hold_s'}]),
            'artifacts/folds/dev_hold_s/transformer_fit_identity.json':{'train':'same'},
            'artifacts/folds/dev_hold_s/meta.json':dict(feature_names=['x'],caps={'u':100},
                split_days_by_user={},validation_day_partitions={},train_users=['u'],test_users=['v'])
        }.items():
            (root/relative).write_text(json.dumps(data))
        pd.DataFrame([dict(model='transformer',split='development',user_key='v',timestamp='t',
            truth=50,raw_power=30 if name=='off' else 40,reference_power=30,
            probability=.5,pred_state=1)]).to_csv(fold/'development_predictions.csv',index=False)
        paths.append(root)
    if tamper=='reference':
        p=paths[1]/'artifacts/folds/dev_hold_s/development_predictions.csv'
        f=pd.read_csv(p);f['reference_power']=31;f.to_csv(p,index=False)
    if tamper=='identity':
        (paths[1]/'artifacts/folds/dev_hold_s/transformer_fit_identity.json').write_text('{}')
    if tamper=='inputs':(paths[1]/'input_manifest.json').write_text('{}')
    if tamper:
        with pytest.raises(ValueError):mod.compare(*paths)
    else:
        assert mod.compare(*paths)['reference_comparison_passed']


@pytest.mark.parametrize('extra', [
    ['--development','d0','--stage','final','--power-profile','safe'],
    ['--development','d0','--stage','loo','--power-profile','legacy'],
    ['--development','d0','--stage','loo','--power-profile','safe','--baseline'],
    ['--development','d0','--stage','loo','--power-profile','safe','--ridge-smoke'],
    ['--dev-groups','s0']])
def test_cli_rejects_invalid_development_before_loading_data(monkeypatch, extra):
    import importlib.util,sys
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('dev_cli',Path('scripts/run_v3_group_oof.py'))
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    monkeypatch.setattr(sys,'argv',['run_v3_group_oof.py',*extra])
    with pytest.raises(SystemExit) as error:runner.main()
    assert error.value.code==2


def test_formal_profiles_remain_nested():
    import yaml
    from pathlib import Path
    for name in ['epoch0','safe','robust','energy']:
        cfg=yaml.safe_load(Path(f'configs/base_v3_power_{name}.yaml').read_text())
        assert cfg['pooled']['group_oof']['enabled'] is True
        assert not cfg['pooled'].get('power_development')
        transformer=next(s['params'] for s in cfg['models'] if s['name']=='transformer')
        assert transformer['user_balanced'] is True
        assert transformer['state_head_enabled'] is True


@pytest.mark.parametrize('model,key,left,right,expected', [
    ('ridge','probability','','',True),
    ('ridge','probability','nan','',True),
    ('ridge','probability','','0.5',False),
    ('transformer','probability','0.5','0.5',True),
    ('transformer','reference_power','10','11',False)])
def test_comparator_handles_absent_ridge_probability(model,key,left,right,expected):
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('dev_comparison_values',Path('scripts/compare_v3_development.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    assert mod.equal_reference_value(key,left,right,model) is expected


@pytest.mark.parametrize('key,value', [('probability',''),('probability','nan'),('reference_power','inf')])
def test_comparator_rejects_missing_transformer_reference(key,value):
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('dev_comparison_nonfinite',Path('scripts/compare_v3_development.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    with pytest.raises(ValueError):mod.equal_reference_value(key,value,value,'transformer')


def test_identity_difference_diagnostics():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('dev_identity_diff', Path('scripts/compare_v3_development.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.identity_differences({'hash': 'same'}, {'hash': 'same'}) == []
    differences = mod.identity_differences(
        {'backbone_hash': 'a', 'nested': {'train_x': 'same'}, 'old': 1},
        {'backbone_hash': 'b', 'nested': {'train_x': 'changed'}})
    assert {r['field'] for r in differences} == {'backbone_hash', 'nested.train_x', 'old'}
    assert next(r for r in differences if r['field'] == 'old')['missing'] == 'on'
