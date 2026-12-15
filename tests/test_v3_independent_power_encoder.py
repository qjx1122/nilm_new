"""Mode B: execute locally; isolated power representation must not change state."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest


def model(**extra):
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    p = dict(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.,
        window=4, epochs=1, patience=1, batch_size=8, device='cpu',
        state_head_enabled=True, freeze_state_decision=True,
        adapters_enabled=True, power_objective_audit=True,
        power_validation='user_constraints', power_loss='normalized_huber',
        power_conditional_residual=True, power_independent_encoder=True,
        power_residual_limit=.1, power_anchor_weight=.1,
        adapter_epochs=1, adapter_patience=1)
    p.update(extra)
    return TransformerDisaggregator(**p)


def test_independent_tower_does_not_shift_baseline_rng_or_alias_parameters():
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.task_adapters import parameter_hash
    from nilm.v3_runtime.models.pretraining_snapshot import PREFIXES
    torch.manual_seed(42)
    a = model()._build_net(3,1)
    after = torch.get_rng_state().clone()
    torch.manual_seed(42)
    b = model(adapters_enabled=False)._build_net(3,1)
    assert torch.equal(after, torch.get_rng_state())
    assert parameter_hash(a, PREFIXES) == parameter_hash(b, PREFIXES)
    # Simulate baseline pretraining changing the original weights.
    with torch.no_grad():
        a.proj.weight.add_(.01)
        a.head.bias.add_(.02)
    a.capture_state_reference()
    assert torch.equal(a.power_tower.proj.weight, a.proj.weight)
    assert a.power_tower.proj.weight.data_ptr() != a.proj.weight.data_ptr()
    assert a.power_tower.pos.data_ptr() != a.pos.data_ptr()
    assert a.power_tower.enc.layers[0].linear1.weight.data_ptr() != a.enc.layers[0].linear1.weight.data_ptr()
    a.eval()
    for name, p in a.named_parameters():
        p.requires_grad_(name.startswith('power_tower.'))
    x = torch.randn(5,4,3)
    with torch.no_grad():
        ref = a.forward_reference(x)
        power, state = a(x)
    torch.testing.assert_close(power, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(state, ref[1], rtol=0, atol=0)
    immutable = ('proj.','pos','enc.','head.','state_head.','reference_')
    before = parameter_hash(a,immutable)
    power, _ = a(x)
    (power-.02-ref[0]).square().mean().backward()
    assert a.power_tower.proj.weight.grad is not None
    assert a.power_tower.proj.weight.grad.abs().sum() > 0
    assert a.power_tower.enc.layers[0].linear1.weight.grad.abs().sum() > 0
    assert a.proj.weight.grad is None and a.state_head.weight.grad is None
    optimizer = torch.optim.SGD([p for p in a.parameters() if p.requires_grad], lr=.01)
    optimizer.step()
    assert parameter_hash(a,immutable) == before
    with torch.no_grad():
        power, state = a(x)
        assert torch.equal(state,ref[1])
        assert all(torch.equal(v,w) for v,w in zip(ref,a.forward_reference(x)))
        assert ((power-ref[0]).abs() <= .100001).all()
        a.power_tower.head.bias.fill_(100.)
        assert ((a(x)[0]-ref[0]).abs() <= .100001).all()


def test_snapshot_refit_updates_power_encoder_preserves_all_state_outputs_and_roundtrip(tmp_path):
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.task_adapters import parameter_hash
    from nilm.v3_runtime.models.base import BaseModel
    x = np.random.default_rng(42).normal(size=(24,3)).astype(np.float32)
    y = (x[:,:1]*.02+.2).astype(np.float32)
    states = (x[:,0] > 0).astype(np.float32)
    index = pd.date_range('2026-01-01', periods=len(x), freq='15min')
    context = dict(users=['a']*len(x), index=index)
    kw = dict(index=index, X_val=x, y_val=y, val_index=index,
        state_target=states, state_target_val=states,
        power_context=context, power_val_context=context)
    off = model(adapters_enabled=False, pretraining_snapshot_mode='write',
                pretraining_snapshot_root=str(tmp_path/'cache'))
    off.fit(x,y,**kw)
    on = model(power_fixed_epoch=1, pretraining_snapshot_mode='read',
               pretraining_snapshot_root=str(tmp_path/'cache'))
    on.fit(x,y,**kw)
    assert off.training_identity_ == on.training_identity_
    assert on.pretraining_snapshot_['pretraining_skipped']
    assert off.pretraining_snapshot_['key'] == on.pretraining_snapshot_['key']
    np.testing.assert_array_equal(off.predict_state_power(x,index=index), on.predict_state_power(x,index=index))
    np.testing.assert_array_equal(off.predict_state_probability(x,index=index), on.predict_state_probability(x,index=index))
    ledger = on.adapter_training_
    guard = ledger['state_output_guard']
    assert guard['passed'] and guard['before'] == guard['after']
    assert ledger['objective']['gradient_audit_parameter_scope'] == 'power_tower_only'
    task = ledger['tasks']['power']
    assert task['best_epoch'] == 1 and not task['fallback_to_epoch0']
    assert task['task_before'] != task['task_hash']
    assert ledger['objective']['optimizer_steps'] == 3
    # Encoder, not only its output bias, actually changed.
    assert parameter_hash(on._net.power_tower, ('proj.','enc.')) != parameter_hash(on._net, ('proj.','enc.'))
    assert ledger['backbone_before'] == ledger['backbone_after']
    cap_delta = (on.predict(x,index=index)-off.predict(x,index=index)).reshape(-1)
    assert np.max(np.abs(cap_delta)) <= .100001
    path = tmp_path/'model.pkl'
    on.save(path)
    restored = BaseModel.load(path)
    np.testing.assert_array_equal(restored.predict_state_power(x,index=index), on.predict_state_power(x,index=index))
    np.testing.assert_array_equal(restored.predict_state_probability(x,index=index), on.predict_state_probability(x,index=index))
    np.testing.assert_allclose(restored.predict(x,index=index), on.predict(x,index=index), rtol=0, atol=1e-7)


def test_strict_pair_rejects_even_tiny_state_probability_change(tmp_path):
    from nilm.v3_runtime.pipeline.training_group_selection import verify_pair
    for name, mode in [('off','write'), ('on','read')]:
        root = tmp_path/name
        root.mkdir()
        (root/'transformer_fit_identity.json').write_text('{}')
        (root/'transformer_pretraining_snapshot.json').write_text(json.dumps(dict(
            mode=mode, pretraining_skipped=mode=='read', key='same', state_hash='same')))
        pd.DataFrame([dict(model='transformer', split='development', truth=1., raw_power=1.,
            reference_power=1., probability=.5+(1e-10 if name=='on' else 0), cap=10.)]).to_csv(root/'development_predictions.csv',index=False)
    verify_pair(tmp_path/'off',tmp_path/'on')
    with pytest.raises(ValueError, match='state/reference'):
        verify_pair(tmp_path/'off',tmp_path/'on', strict_state=True)


@pytest.mark.parametrize('extra,expected_error', [
    ([], 'independent_encoder requires training-pool selection and fixed epochs'),
    (['--selection-epochs','1','3'], 'selection epochs require --training-selection-groups'),
    (['--training-selection-groups','s1'], 'independent_encoder requires training-pool selection and fixed epochs'),
    (['--stage','final','--training-selection-groups','s1','--selection-epochs','1','3'],
     'training group selection requires new bounded-power development LOO; no resume/no-adapters/external snapshot flags')])
def test_independent_profile_rejects_missing_or_formal_context(extra,expected_error):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable,str(root/'scripts/run_v3_group_oof.py'),
        '--power-profile','independent_encoder', *extra], capture_output=True,text=True)
    # Require the intended argparse guard, not an unrelated import/data failure.
    assert result.returncode == 2
    assert 'error: '+expected_error in result.stderr


def test_direct_pipeline_cannot_bypass_research_guard(tmp_path):
    from nilm.v3_runtime.pooled_task import _train_one_fold_impl
    with pytest.raises(ValueError, match='research-only'):
        _train_one_fold_impl({},[],[],dict(models=[dict(name='transformer',
            params=dict(power_independent_encoder=True))]),tmp_path,'test')


def test_only_new_profile_enables_independent_encoder():
    import yaml
    for path in Path('configs').glob('base_v3*.yaml'):
        cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
        for spec in cfg.get('models',[]):
            if spec['name']=='transformer':
                assert bool(spec['params'].get('power_independent_encoder')) == (path.name=='base_v3_power_independent_encoder.yaml')


def test_new_encoder_requires_real_held_rescue_not_only_rank_tie_break():
    from nilm.v3_runtime.pipeline.training_group_selection import choose_independent_checkpoint
    good = dict(relative_mae=.02,sae=.1,r2=.8)
    bad = dict(relative_mae=.08,sae=.8,r2=.1)
    better_but_bad = dict(relative_mae=.04,sae=.4,r2=.5)
    baseline = {'a':good, 'b':bad}
    scores = dict(off=baseline,epoch_1={'a':good,'b':better_but_bad},epoch_3={'a':good,'b':good})
    assert choose_independent_checkpoint(scores,{},[1,3])[0] == 'epoch_3'
    scores['epoch_3'] = scores['epoch_1']
    assert choose_independent_checkpoint(scores,{},[1,3])[0] == 'off'
    # Reject rescuing b at the expense of a, even if aggregate rank improves.
    scores['epoch_3'] = {'a':dict(relative_mae=.03,sae=.31,r2=.5),'b':good}
    assert choose_independent_checkpoint(scores,{},[1,3])[0] == 'off'


def test_independent_encoder_rejects_condition_ablation_mix():
    pytest.importorskip('torch')
    with pytest.raises(ValueError,match='cannot mix'):
        model(power_residual_condition='latent_only')._build_net(3,1)
