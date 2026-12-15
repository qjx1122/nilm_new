"""Mode B: internal-group selection of predeclared residual epoch budgets."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


def test_checkpoint_rank_ties_prefer_off_then_shorter_budget():
    from nilm.v3_runtime.pipeline.training_group_selection import choose_checkpoint, checkpoint_candidates
    good={'u':dict(relative_mae=.02,sae=.1,r2=.7)}
    bad={'u':dict(relative_mae=.03,sae=.5,r2=.6)}
    assert choose_checkpoint({'off':good,'epoch_1':good,'epoch_3':good},{},[1,3])[0]=='off'
    assert choose_checkpoint({'off':bad,'epoch_1':good,'epoch_3':good},{},[1,3])[0]=='epoch_1'
    for epochs in [[],[0],[3,1],[1,1],[True],[1.5]]:
        with pytest.raises(ValueError): checkpoint_candidates(epochs)
    with pytest.raises(ValueError): choose_checkpoint({'off':good},{},[1])


@pytest.mark.parametrize('mode', ['full','latent_only'])
@pytest.mark.parametrize('fixed', [None,3])
def test_fixed_budget_does_not_silently_date_rollback_but_default_still_does(monkeypatch,fixed,mode):
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    from nilm.v3_runtime.models.audited_power import finetune_audited_power
    from nilm.v3_runtime.models.task_adapters import parameter_hash
    import nilm.v3_runtime.models.audited_power as audited
    model=TransformerDisaggregator(d_model=8,nhead=2,num_layers=1,dim_feedforward=16,
        dropout=0.,window=4,adapters_enabled=True,state_head_enabled=True,
        freeze_state_decision=True,power_conditional_residual=True,power_residual_condition=mode)
    net=model._build_net(3,1)
    net.eval()
    prefixes=('proj.','pos','enc.','head.','reference_','state_head.')
    before=parameter_hash(net,prefixes)
    calls=[]
    def worsening(metrics,cfg):
        rank=(len(calls),float(len(calls)+1),.05,.2)
        calls.append(rank)
        return rank,False
    monkeypatch.setattr(audited,'constraint_rank',worsening)
    context=dict(users=['a']*8,index=pd.date_range('2026-01-01',periods=8,freq='15min'))
    params=dict(freeze_state_decision=True,power_validation='user_constraints',power_loss='normalized_huber',
        power_conditional_residual=True,adapter_epochs=3,adapter_patience=1,batch_size=4,
        power_anchor_weight=.1,power_residual_condition=mode)
    if fixed is not None: params['power_fixed_epoch']=fixed
    x=np.ones((8,4,3),np.float32)
    ledger=finetune_audited_power(net,params,x,np.ones((8,1),np.float32),np.ones(8,np.float32),
        torch.ones(8),torch.ones(8),Xw_val=x,power_val=torch.ones(8,1),state_val=torch.ones(8),
        power_context=context,power_val_context=context)
    assert ledger['objective']['residual_condition']==mode
    task=ledger['tasks']['power']
    assert parameter_hash(net,prefixes)==before
    if fixed is None:
        assert task['best_epoch']==0 and task['fallback_to_epoch0']
        assert len(task['history'])==1
    else:
        assert task['best_epoch']==3 and not task['fallback_to_epoch0']
        assert len(task['history'])==3
        assert ledger['objective']['optimizer_steps']==6
        assert task['best_rank']>task['epoch0_rank']
        assert ledger['objective']['epoch_selection']=='predeclared_fixed_budget'


@pytest.mark.parametrize('independent',[False,True])
@pytest.mark.parametrize('outer_truth',[0.,100000.])
def test_fixed_epoch_choice_never_uses_outer_truth_and_refit_reuses_selected_budget(tmp_path,outer_truth,independent):
    from nilm.v3_runtime.pipeline.training_group_selection import run_selected_fold
    cfg=dict(models=[dict(name='transformer',params=dict(power_conditional_residual=True,power_objective_audit=True,power_independent_encoder=independent))],
        pooled=dict(site_groups={'a':'s1','b':'s2','c':'s3','outer':'s4'},
            power_development=dict(training_selection_groups=['s1'],selection_epochs=[1,3])))
    pre={u:{} for u in ['a','b','c','outer']}
    seen=[]
    def trainer(data,tr,te,local,root,tag,version):
        p=local['models'][0]['params']
        e=p.get('power_fixed_epoch',0)
        seen.append((tag,e))
        folder=Path(root)/tag
        folder.mkdir(parents=True)
        assert set(data)==set(tr+te)
        if 'outer' not in te:
            assert 'outer' not in data
        else:
            d=json.loads((tmp_path/'dev_selection/training_group_selection.json').read_text())
            assert d['selected']=='epoch_3' and d['selected_epoch']==3
        read=p['pretraining_snapshot_mode']=='read'
        (folder/'transformer_fit_identity.json').write_text('{"same":true}')
        (folder/'transformer_pretraining_snapshot.json').write_text(json.dumps(dict(key='same',state_hash='same',mode='read' if read else 'write',pretraining_skipped=read)))
        if e:
            (folder/'transformer_adapter_training.json').write_text(json.dumps(dict(objective=dict(fixed_epoch=e),
                tasks=dict(power=dict(best_epoch=e,history=[{}]*e,fallback_to_epoch0=False)))))
        pd.DataFrame([dict(model='transformer',split='development',user_key=te[0],timestamp=str(i),
            truth=outer_truth if 'outer' in te else float(1+i),raw_power=(2. if not e else 1.5 if e==1 else 1.)+i,
            reference_power=2.+i,probability=.5,cap=10.,pred_state=1) for i in range(2)]).to_csv(folder/'development_predictions.csv',index=False)
    run_selected_fold(pre,['a','b','c'],['outer'],cfg,tmp_path,'dev',trainer,None)
    d=json.loads((tmp_path/'dev/training_group_selection.json').read_text())
    assert d['independent_power_encoder'] is independent
    assert d['selection_epochs']==[1,3] and d['selected']=='epoch_3'
    assert len(seen)==5 and seen[-1]==('epoch_3',3)


@pytest.mark.parametrize('extra', [
    ['--selection-epochs','1','3'],
    ['--selection-epochs','3','1','--training-selection-groups','s1'],
    ['--selection-epochs','0','--training-selection-groups','s1']])
def test_bad_checkpoint_cli_stops_before_data(monkeypatch,extra):
    import sys,importlib.util
    spec=importlib.util.spec_from_file_location('checkpoint_cli',Path('scripts/run_v3_group_oof.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    monkeypatch.setattr(sys,'argv',['run_v3_group_oof.py',*extra])
    with pytest.raises(SystemExit) as exc: mod.main()
    assert exc.value.code==2
