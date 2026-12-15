"""Mode B local tests: no outer-label selection and bounded deployment-visible residual."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


def test_group_plan_preserves_shared_group_and_rejects_outer():
    from nilm.v3_runtime.pipeline.training_group_selection import selection_plan
    mapping = {'a':'s1','b':'s1','c':'s2','d':'s3','e':'s4','outer':'s5'}
    plan = selection_plan(['a','b','c','d','e'], ['outer'], mapping, ['s1','s2'])
    assert plan[0][1] == ['a','b']
    assert not set(plan[0][0]) & {'a','b'}
    for groups in [[], ['s5'], ['s1','s1'], ['unknown']]:
        with pytest.raises(ValueError):
            selection_plan(['a','b','c','d','e'], ['outer'], mapping, groups)


def test_selection_ties_keep_off_and_constraints_dominate_macro():
    from nilm.v3_runtime.pipeline.training_group_selection import choose_candidate
    good = {'u':dict(relative_mae=.05,sae=.1,r2=.5)}
    bad = {'u':dict(relative_mae=.01,sae=.5,r2=.9)}
    assert choose_candidate({'off':good,'residual':good}, {})[0] == 'off'
    assert choose_candidate({'off':good,'residual':bad}, {})[0] == 'off'
    assert choose_candidate({'off':bad,'residual':good}, {})[0] == 'residual'


@pytest.mark.parametrize('outer_truth', [0., 100000.])
def test_selection_is_frozen_before_outer_fit_and_never_sees_outer_data(tmp_path, outer_truth):
    from nilm.v3_runtime.pipeline.training_group_selection import run_selected_fold
    pre = {u: {'marker':u} for u in ['a','b','c','outer']}
    cfg = dict(models=[dict(name='transformer',params=dict(power_conditional_residual=True,power_objective_audit=True))],pooled=dict(
        site_groups={'a':'s1','b':'s2','c':'s3','outer':'s4'},
        power_development=dict(training_selection_groups=['s1'])))
    calls = []
    def trainer(data, tr, te, local, root, tag, version):
        calls.append((list(tr),list(te),tag))
        assert set(data) == set(tr+te)
        folder = Path(root)/tag
        folder.mkdir(parents=True)
        if 'outer' not in te:
            assert 'outer' not in data and 'outer' not in tr
        else:
            decision = json.loads((tmp_path/'dev_selection/training_group_selection.json').read_text())
            assert decision['selected'] == 'residual'
        params = local['models'][0]['params']
        read = params['pretraining_snapshot_mode']=='read'
        (folder/'transformer_fit_identity.json').write_text('{"shared":"yes"}')
        (folder/'transformer_pretraining_snapshot.json').write_text(json.dumps(dict(
            key='same',state_hash='same',mode='read' if read else 'write',pretraining_skipped=read)))
        value = outer_truth if 'outer' in te else 1.
        pd.DataFrame([dict(model='transformer',split='development',user_key=te[0],
            timestamp='2026-01-01',truth=value,raw_power=(1. if read else 2.),
            reference_power=2.,probability=.5,cap=10.,pred_state=1)]).to_csv(folder/'development_predictions.csv',index=False)
    run_selected_fold(pre,['a','b','c'],['outer'],cfg,tmp_path,'dev',trainer,None)
    decision = json.loads((tmp_path/'dev/training_group_selection.json').read_text())
    assert decision['selected']=='residual'
    assert all('outer' not in v['selection_users']+v['fit_users'] for v in decision['roles'])
    assert len(calls)==4
    assert calls[-1][1] == ['outer']


def test_conditional_residual_zero_init_cap_bound_and_frozen_state():
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    model = TransformerDisaggregator(d_model=8,nhead=2,num_layers=1,dim_feedforward=16,
        dropout=0.,window=4,adapters_enabled=True,state_head_enabled=True,
        freeze_state_decision=True,power_conditional_residual=True,power_residual_limit=.1)
    net=model._build_net(3,1)
    net.eval()
    net.power_residual_scale.fill_(.25)
    x=torch.randn(8,4,3)
    base,state=net.forward_reference(x)
    p,s=net(x)
    torch.testing.assert_close(p,base,rtol=0,atol=0)
    torch.testing.assert_close(s,state,rtol=0,atol=0)
    with torch.no_grad():
        net.power_residual[-1].bias.fill_(100.)
    p,s=net(x)
    assert float(((p-base)*.25).abs().max()) <= .100001
    torch.testing.assert_close(s,state,rtol=0,atol=0)


def test_residual_adaptation_updates_only_residual_and_freezes_reference():
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    from nilm.v3_runtime.models.audited_power import finetune_audited_power
    from nilm.v3_runtime.models.task_adapters import parameter_hash
    model = TransformerDisaggregator(d_model=8,nhead=2,num_layers=1,dim_feedforward=16,
        dropout=0.,window=4,adapters_enabled=True,state_head_enabled=True,
        freeze_state_decision=True,power_conditional_residual=True)
    net=model._build_net(3,1)
    net.eval()
    immutable=('proj.','pos','enc.','head.','state_head.','reference_','power_adapter.')
    before=parameter_hash(net,immutable)
    x=np.ones((8,4,3),np.float32)
    context=dict(users=['a']*8,index=pd.date_range('2026-01-01',periods=8,freq='15min'))
    params=dict(freeze_state_decision=True,power_validation='user_constraints',power_loss='normalized_huber',
        power_conditional_residual=True,power_residual_limit=.1,power_anchor_weight=.1,
        adapter_epochs=1,adapter_patience=1,batch_size=4)
    ledger=finetune_audited_power(net,params,x,np.ones((8,1),np.float32),np.ones(8,np.float32),
        torch.ones(8),torch.ones(8),Xw_val=x,power_val=torch.ones(8,1),
        state_val=torch.ones(8),power_context=context,power_val_context=context)
    assert parameter_hash(net,immutable)==before
    assert ledger['objective']['gradient_audit_parameter_scope']=='power_residual_only'
    assert ledger['objective']['optimizer_steps']==2


@pytest.mark.parametrize('extra', [
    ['--stage','loo','--power-profile','conditional_residual'],
    ['--stage','loo','--power-profile','safe','--training-selection-groups','s1'],
    ['--stage','loo','--development','d0','--power-profile','conditional_residual',
     '--training-selection-groups','s1','--no-adapters']])
def test_selection_cli_fails_before_data(monkeypatch, extra):
    import importlib.util, sys
    spec=importlib.util.spec_from_file_location('selection_cli',Path('scripts/run_v3_group_oof.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys,'argv',['run_v3_group_oof.py',*extra])
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code==2


def test_new_profile_is_explicit_and_energy_disabled():
    import yaml
    cfg=yaml.safe_load(Path('configs/base_v3_power_conditional_residual.yaml').read_text())
    p=next(s['params'] for s in cfg['models'] if s['name']=='transformer')
    assert p['power_conditional_residual'] is True
    assert p['power_objective_audit'] is True
    assert p['power_residual_limit']==.1
    assert p['power_anchor_weight']==.1
    assert p['power_energy_weight']==0
    for name in ['cap_mse','norm_huber','joint_energy','safe']:
        old=yaml.safe_load(Path(f'configs/base_v3_power_{name}.yaml').read_text())
        assert not next(s['params'] for s in old['models'] if s['name']=='transformer').get('power_conditional_residual',False)


def test_residual_snapshot_uses_same_key_as_off(tmp_path, monkeypatch):
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    common=dict(d_model=8,nhead=2,num_layers=1,dim_feedforward=16,dropout=0.,
        window=4,epochs=1,device='cpu',state_head_enabled=True,freeze_state_decision=True,
        power_conditional_residual=True,power_objective_audit=True,
        pretraining_snapshot_root=str(tmp_path),batch_size=8)
    x=np.random.default_rng(3).normal(size=(24,3)).astype(np.float32)
    y=x[:,:1]*.2+1
    index=pd.date_range('2026-01-01',periods=24,freq='15min')
    kwargs=dict(index=index,state_target=np.ones(24),X_val=x[:8],y_val=y[:8],
        val_index=index[:8],state_target_val=np.ones(8))
    off=TransformerDisaggregator(**common,adapters_enabled=False,pretraining_snapshot_mode='write')
    off.fit(x,y,**kwargs)
    monkeypatch.setattr('nilm.v3_runtime.models.task_adapters.finetune_tasks',lambda *a,**k: {})
    on=TransformerDisaggregator(**common,adapters_enabled=True,pretraining_snapshot_mode='read')
    on.fit(x,y,**kwargs)
    assert on.training_identity_==off.training_identity_
    assert on.pretraining_snapshot_['key']==off.pretraining_snapshot_['key']
