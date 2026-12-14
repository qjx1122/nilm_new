"""Mode B: run locally. New objective values/gradients and update semantics."""
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from test_v3_power_optimization import toy_net


def params(**extra):
    values=dict(power_objective_audit=True, power_loss='cap_mse',
        power_validation='user_constraints', freeze_state_decision=True,
        adapter_epochs=1, adapter_patience=1, adapter_lr=.001, batch_size=4,
        random_state=42, power_energy_window=4)
    values.update(extra)
    return values


def context(n):
    return dict(users=['a']*n,index=pd.date_range('2026-01-01',periods=n,freq='15min'))


def run(net, p, val=0.):
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.task_adapters import finetune_tasks
    x=np.ones((8,2,1),np.float32)
    return finetune_tasks(net,p,x,np.ones((8,1),np.float32),np.ones(8,np.float32),
        torch.zeros(8),torch.ones(8),Xw_val=x[:4],power_val=torch.full((4,1),float(val)),
        state_val=torch.zeros(4),power_context=context(8),power_val_context=context(4))


def test_cap_mse_has_explicit_value_and_gradient():
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.audited_power import point_terms
    pred=torch.ones((2,1),requires_grad=True)
    terms=point_terms(pred,torch.zeros_like(pred),torch.ones(2),params(),
        torch.tensor([.2]),torch.tensor([.5]),torch.zeros_like(pred))
    assert terms['point'].item()==pytest.approx(.25)
    terms['point'].backward()
    torch.testing.assert_close(pred.grad,torch.full_like(pred,.25))


def test_normalized_huber_value_and_slope_are_huber_div_delta():
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.audited_power import point_terms
    p=params();p.update(power_loss='normalized_huber',power_huber_delta=.05)
    pred=torch.tensor([[.01],[.2]],requires_grad=True)
    terms=point_terms(pred,torch.zeros_like(pred),torch.ones(2),p,
        torch.tensor([0.]),torch.tensor([1.]),torch.zeros_like(pred))
    assert terms['point'].item()==pytest.approx((.001+.175)/2)
    terms['point'].backward()
    torch.testing.assert_close(pred.grad,torch.tensor([[.1],[.5]]))


@pytest.mark.parametrize('delta',[0.,-1.,float('nan'),float('inf')])
def test_invalid_huber_delta_refused(delta):
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.audited_power import point_terms
    p=params();p.update(power_loss='normalized_huber',power_huber_delta=delta)
    with pytest.raises(ValueError):point_terms(torch.zeros(1,1),torch.zeros(1,1),torch.ones(1),p,torch.tensor([0.]),torch.tensor([1.]),torch.zeros(1,1))


def test_epoch0_audit_gradient_is_full_objective_not_mean_batch_norm():
    torch=pytest.importorskip('torch')
    net=toy_net()
    # All predictions=0 and all training targets=1, so dMSE/dhead.bias=-2.
    for name,value in net.named_parameters():
        value.requires_grad_(name.startswith(('head.','power_adapter.')))
    parameters=[v for v in net.parameters() if v.requires_grad]
    pred,_=net(torch.ones(8,2,1))
    gs=torch.autograd.grad((pred-1).square().mean(),parameters,allow_unused=True)
    expected=math.sqrt(sum(float(g.square().sum()) for g in gs if g is not None))
    ledger=run(net,params())
    a=ledger['tasks']['power']['epoch0_train_objective']
    assert a['gradient_norm_raw']['point']==pytest.approx(expected,rel=1e-5)
    assert a['raw']['point']==pytest.approx(1.)
    assert a['raw']['anchor']==pytest.approx(0.)
    assert a['total']==pytest.approx(1.)
    assert a['gradient_norm_raw']['point']>=2.
    assert a['gradient_norm_weighted']['anchor']==0.
    assert a['gradient_norm_total']==pytest.approx(a['gradient_norm_raw']['point'])
    assert not any(p.requires_grad for p in net.parameters())


def test_same_step_energy_has_no_extra_optimizer_steps(monkeypatch):
    torch=pytest.importorskip('torch')
    calls=[];original=torch.optim.Adam.step
    def counted(self,*a,**k):
        calls.append(1);return original(self,*a,**k)
    monkeypatch.setattr(torch.optim.Adam,'step',counted)
    ledger=run(toy_net(),params(power_energy_weight=.02),val=1.)
    task=ledger['tasks']['power']
    assert len(calls)==2 # ceil(8/4), never plus separate energy steps
    assert ledger['objective']['optimizer_steps']==2
    assert task['history'][0]['optimizer_steps']==2
    for audit in [task['epoch0_train_objective'],task['history'][0]['train_objective']]:
        assert audit['energy_windows']==2
        assert audit['total']==pytest.approx(audit['raw']['point']+.02*audit['raw']['energy'])
        assert audit['gradient_norm_weighted']['energy']==pytest.approx(.02*audit['gradient_norm_raw']['energy'])
        assert math.isfinite(audit['gradient_norm_total'])


def test_epoch0_rollback_and_other_task_hashes_preserved():
    pytest.importorskip('torch')
    from nilm.v3_runtime.models.task_adapters import parameter_hash
    net=toy_net();before=parameter_hash(net,('head.','power_adapter.','state_head.','state_adapter.','proj.'))
    ledger=run(net,params(),val=0.)
    p=ledger['tasks']['power']
    assert p['best_epoch']==0 and p['fallback_to_epoch0']
    assert p['selected_train_objective']['total']==pytest.approx(p['epoch0_train_objective']['total'])
    assert parameter_hash(net,('head.','power_adapter.','state_head.','state_adapter.','proj.'))==before
    assert ledger['backbone_before']==ledger['backbone_after']


def test_missing_validation_never_updates_weights():
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.task_adapters import finetune_tasks,parameter_hash
    net=toy_net();before=parameter_hash(net,('head.','power_adapter.'))
    x=np.ones((8,2,1),np.float32)
    result=finetune_tasks(net,params(),x,np.ones((8,1),np.float32),np.ones(8,np.float32),torch.zeros(8),torch.ones(8))
    assert result['tasks']['power']['reason']=='no_validation'
    assert result['objective']['optimizer_steps']==0
    assert parameter_hash(net,('head.','power_adapter.'))==before


def test_window_weights_are_user_equal_and_no_windows_fail():
    from nilm.v3_runtime.models.audited_power import window_plan
    c=dict(users=['a']*8+['b']*4,index=list(context(8)['index'])+list(context(4)['index']))
    windows,w=window_plan(c,4,True)
    assert len(windows)==3
    np.testing.assert_allclose(w,[.75,.75,1.5])
    with pytest.raises(ValueError,match='no complete'):window_plan(context(3),4,True)


def test_low_energy_floor_and_gradients_are_finite():
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.audited_power import energy_term
    p=torch.full((2,4,1),.01,requires_grad=True)
    loss=energy_term(p,torch.zeros_like(p),torch.ones(2),torch.tensor([0.]),torch.tensor([1.]),.01)
    assert torch.isfinite(loss)
    loss.backward();assert torch.isfinite(p.grad).all()


def test_new_profiles_only_change_objective_configuration():
    import yaml
    base=yaml.safe_load(Path('configs/base_v3_power_safe.yaml').read_text())
    for name in ['cap_mse','norm_huber','joint_energy']:
        cfg=yaml.safe_load(Path(f'configs/base_v3_power_{name}.yaml').read_text())
        assert cfg['pooled']==base['pooled']
        for key in ['data','preprocess','features','bus_field_map']:
            assert cfg[key]==base[key]
        p=cfg['models'][1]['params'];old=base['models'][1]['params']
        assert p['power_objective_audit'] is True
        assert p['power_anchor_weight']==0.
        changed={k for k in p if p[k]!=old.get(k)}
        assert changed <= {'power_loss','power_objective_audit','power_energy_weight'}


def test_audited_sequence_reference_roundtrip(tmp_path):
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    from nilm.v3_runtime.models.base import BaseModel
    x=np.random.default_rng(3).normal(size=(24,3));y=np.abs(x[:,:1])*.1
    index=context(24)['index'];state=(y[:,0]>.05).astype(float)
    p=dict(window=4,d_model=8,nhead=2,num_layers=1,dim_feedforward=16,dropout=0.,
        epochs=1,batch_size=8,device='cpu',state_head_enabled=True,adapters_enabled=True,
        adapter_epochs=1,adapter_patience=1,freeze_state_decision=True,power_validation='user_constraints',
        power_loss='normalized_huber',power_objective_audit=True,power_energy_weight=.02,power_energy_window=4)
    a=TransformerDisaggregator(**p);b=TransformerDisaggregator(**{**p,'adapters_enabled':False})
    common=dict(index=index,state_target=state,X_val=x[:8],y_val=y[:8],val_index=index[:8],state_target_val=state[:8])
    a.fit(x,y,**common,power_context=context(24),power_val_context=context(8));b.fit(x,y,**common)
    np.testing.assert_allclose(a.predict_state_power(x,index=index),b.predict(x,index=index),atol=1e-6)
    np.testing.assert_allclose(a.predict_state_probability(x,index=index),b.predict_state_probability(x,index=index),atol=1e-6)
    a.save(tmp_path/'a.pkl');restored=BaseModel.load(tmp_path/'a.pkl')
    np.testing.assert_allclose(a.predict(x,index=index),restored.predict(x,index=index),atol=1e-6)
    assert a.adapter_training_['objective']['optimizer_steps']>0


def test_validation_without_windows_is_not_reported_as_zero_energy():
    pytest.importorskip('torch')
    ledger=run(toy_net(),params(power_energy_weight=.02,power_energy_window=8),val=1.)
    a=ledger['tasks']['power']['epoch0_validation_objective']
    assert a['energy_available'] is False
    assert a['raw']['energy'] is None and a['total'] is None
    assert ledger['tasks']['power']['epoch0_rank'] is not None


def test_audit_does_not_populate_parameter_grad_buffers():
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.task_adapters import finetune_tasks
    net=toy_net();x=np.ones((4,2,1),np.float32)
    finetune_tasks(net,params(),x,np.ones((4,1),np.float32),np.ones(4,np.float32),torch.zeros(4),torch.ones(4))
    assert all(p.grad is None for p in net.parameters())


def test_nonzero_anchor_weight_is_a_separate_objective_component():
    pytest.importorskip('torch')
    ledger=run(toy_net(),params(power_anchor_weight=.01),val=1.)
    audit=ledger['tasks']['power']['history'][0]['train_objective']
    assert audit['raw']['anchor']>=0.
    assert audit['weighted']['anchor']==pytest.approx(.01*audit['raw']['anchor'])
    assert audit['total']==pytest.approx(audit['raw']['point']+.01*audit['raw']['anchor'])
    assert audit['gradient_norm_weighted']['anchor']==pytest.approx(.01*audit['gradient_norm_raw']['anchor'])
