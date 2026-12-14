"""Mode B: user-run CPU fixtures, not evidence of real-data model improvement."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


def toy_net():
    torch = pytest.importorskip('torch')
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(1, 1)
            self.head = torch.nn.Linear(1, 1)
            self.power_adapter = torch.nn.Linear(1, 1)
            self.state_adapter = torch.nn.Linear(1, 1)
            self.state_head = torch.nn.Linear(1, 1)
            torch.nn.init.zeros_(self.head.weight); torch.nn.init.zeros_(self.head.bias)
            self.adapters_active = True
        def forward(self, x):
            h = self.proj(x[:, -1])
            return self.head(h+self.power_adapter(h)), self.state_head(h+self.state_adapter(h)).squeeze(-1)
    return Net()


def test_epoch0_restores_initial_power_when_all_updates_worse():
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.task_adapters import finetune_tasks, parameter_hash
    net = toy_net(); before = parameter_hash(net, ('head.', 'power_adapter.'))
    x = np.ones((8, 2, 1), np.float32)
    ledger = finetune_tasks(net, dict(adapter_epochs=3, adapter_patience=1, adapter_lr=.01,
        batch_size=4, random_state=42, freeze_state_decision=True), x,
        np.ones((8, 1), np.float32)*10, np.ones(8, np.float32), torch.zeros(8), torch.ones(8),
        Xw_val=x[:4], power_val=torch.zeros(4, 1), state_val=torch.zeros(4))
    power = ledger['tasks']['power']
    assert power['best_epoch'] == 0 and power['fallback_to_epoch0']
    assert power['epoch0_rank'] == [0.]
    assert parameter_hash(net, ('head.', 'power_adapter.')) == before
    assert ledger['backbone_before'] == ledger['backbone_after']


def test_missing_validation_does_not_silently_train():
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.task_adapters import finetune_tasks, parameter_hash
    net = toy_net(); before = parameter_hash(net, ('head.', 'state_head.', 'power_adapter.', 'state_adapter.'))
    ledger = finetune_tasks(net, dict(adapter_epochs=2, random_state=42),
        np.ones((4, 2, 1), np.float32), np.ones((4, 1), np.float32), np.ones(4, np.float32),
        torch.zeros(4), torch.ones(4))
    assert all(t['best_epoch'] == 0 and t['reason'] == 'no_validation' for t in ledger['tasks'].values())
    assert parameter_hash(net, ('head.', 'state_head.', 'power_adapter.', 'state_adapter.')) == before


def test_reference_power_probability_and_roundtrip_are_immutable(tmp_path):
    torch = pytest.importorskip('torch'); torch.set_num_threads(1)
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    from nilm.v3_runtime.models.base import BaseModel
    x = np.random.default_rng(2).normal(size=(24, 3))
    y = np.abs(x[:, :1])*.1; state = (y[:, 0] > .05).astype(float)
    index = pd.date_range('2026-01-01', periods=24, freq='15min')
    m = TransformerDisaggregator(d_model=8, nhead=2, num_layers=1, dim_feedforward=16,
        dropout=0., window=4, epochs=1, batch_size=8, device='cpu', state_head_enabled=True,
        adapters_enabled=True, adapter_epochs=1, freeze_state_decision=True,
        power_validation='user_constraints')
    m.fit(x, y, index=index, state_target=state, X_val=x[:8], y_val=y[:8],
        val_index=index[:8], state_target_val=state[:8],
        power_context=dict(users=np.repeat('a', 24), index=index),
        power_val_context=dict(users=np.repeat('a', 8), index=index[:8]))
    baseline = TransformerDisaggregator(**{**m.params, 'adapters_enabled': False})
    baseline.fit(x, y, index=index, state_target=state, X_val=x[:8], y_val=y[:8],
        val_index=index[:8], state_target_val=state[:8])
    np.testing.assert_allclose(m.predict_state_power(x, index=index),
                               baseline.predict(x, index=index), atol=1e-6, rtol=1e-6)
    reference = m.predict_state_power(x, index=index)
    probability = m.predict_state_probability(x, index=index)
    with torch.no_grad():
        m._net.head.bias.add_(10)
        m._net.power_adapter[-1].bias.add_(1)
    np.testing.assert_array_equal(reference, m.predict_state_power(x, index=index))
    np.testing.assert_array_equal(probability, m.predict_state_probability(x, index=index))
    assert not np.allclose(reference, m.predict(x, index=index))
    m.save(tmp_path/'model.pkl'); restored = BaseModel.load(tmp_path/'model.pkl')
    np.testing.assert_allclose(restored.predict_state_power(x, index=index), reference)
    np.testing.assert_allclose(restored.predict_state_probability(x, index=index), probability)
    np.testing.assert_allclose(restored.predict(x, index=index), m.predict(x, index=index))


def test_continuous_energy_windows_never_cross_users_days_or_gaps():
    from nilm.v3_runtime.models.power_objective import continuous_windows
    index = pd.to_datetime(['2026-01-01 23:30', '2026-01-01 23:45',
        '2026-01-02 00:00', '2026-01-02 00:30', '2026-01-02 00:45',
        '2026-01-02 00:00', '2026-01-02 00:15'])
    users = np.array(['a']*5+['b']*2)
    windows = continuous_windows(dict(users=users, index=index), 2)
    assert windows.tolist() == [[0, 1], [3, 4], [5, 6]]
    with pytest.raises(ValueError, match='strictly increasing'):
        continuous_windows(dict(users=['a', 'a'], index=[index[0], index[0]]), 2)


def test_validation_users_are_macro_weighted():
    from nilm.v3_runtime.models.power_objective import user_power_score, constraint_rank
    a = user_power_score([0, 1, 0, 1], [.1, 1.1, .2, 1.2], ['a', 'a', 'b', 'b'])
    b = user_power_score([0, 1]*10+[0, 1], [.1, 1.1]*10+[.2, 1.2], ['a']*20+['b']*2)
    np.testing.assert_allclose(constraint_rank(a)[0], constraint_rank(b)[0])


def test_constraints_prefer_qualified_candidate_not_lower_macro_mae():
    from nilm.v3_runtime.models.power_objective import constraint_rank
    bad = {'a': dict(relative_mae=.01, sae=1., r2=-1.)}
    good = {'a': dict(relative_mae=.09, sae=.2, r2=.1)}
    assert constraint_rank(good)[0] < constraint_rank(bad)[0]
    assert constraint_rank(good)[1] and not constraint_rank(bad)[1]


def test_state_policy_uses_reference_cache_not_optimized_power():
    from nilm.v3_runtime.pipeline.group_oof import fit_policies
    frame = pd.DataFrame(dict(model=['a']*4, user_key=['u']*4,
        timestamp=pd.date_range('2026-01-01', periods=4, freq='15min'),
        truth=[0., 2., 0., 2.], raw_power=[0., 2., 0., 2.],
        state_raw_power=[0., 2., 0., 2.], cap=10., on_threshold=1., probability=np.nan))
    cfg = dict(power_selection='constraints', power_gains=[1.], power_offsets_cap=[0.],
               min_on_grid=[1], fill_off_grid=[0])
    first = fit_policies(frame, {'u': 'g'}, cfg)
    changed = frame.copy(); changed.raw_power = [20., 0., 20., 0.]
    second = fit_policies(changed, {'u': 'g'}, cfg)
    assert first['state_by_model'] == second['state_by_model']
    assert first['power_release_status'] == 'eligible_inner_only'
    assert second['power_release_status'] == 'not_qualified'


def test_robust_loss_backward_in_cap_domain():
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.power_objective import power_point_loss
    p = torch.tensor([[-1.], [2.]], requires_grad=True)
    loss = power_point_loss(p, torch.zeros_like(p), torch.ones(2),
        dict(power_loss='huber', power_anchor_weight=.01), torch.tensor([.2]),
        torch.tensor([.5]), torch.zeros_like(p))
    assert torch.isfinite(loss)
    loss.backward(); assert torch.isfinite(p.grad).all()


def test_new_profiles_preserve_data_features_and_physical_groups():
    import yaml
    baseline = yaml.safe_load(Path('configs/base_v3_group_oof.yaml').read_text(encoding='utf-8'))
    for profile in ['epoch0', 'safe', 'robust', 'energy']:
        cfg = yaml.safe_load(Path(f'configs/base_v3_power_{profile}.yaml').read_text(encoding='utf-8'))
        for key in ['data', 'features', 'preprocess', 'bus_field_map']:
            assert cfg[key] == baseline[key]
        assert cfg['pooled'].get('site_groups') == baseline['pooled'].get('site_groups')
        params = next(m['params'] for m in cfg['models'] if m['name'] == 'transformer')
        assert params['freeze_state_decision'] and not params['state_gate_enabled']


def test_packaging_oof_is_opt_in(tmp_path):
    from scripts.run_v3_group_oof import package
    import zipfile
    run = tmp_path/'run'; run.mkdir()
    (run/'oof_predictions.csv').write_text('truth,raw_power\n0,1\n')
    (run/'model.pkl').write_bytes(b'not-a-model')
    with zipfile.ZipFile(package(run)) as z:
        assert 'oof_predictions.csv' not in z.namelist()
    with zipfile.ZipFile(package(run, include_oof=True)) as z:
        assert 'oof_predictions.csv' in z.namelist() and 'model.pkl' not in z.namelist()


def test_energy_training_has_complete_window_ledger_and_epoch0_fallback():
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.task_adapters import finetune_tasks
    net = toy_net(); x = np.ones((8, 2, 1), np.float32)
    ledger = finetune_tasks(net, dict(adapter_epochs=1, adapter_patience=1, adapter_lr=.001,
        batch_size=4, random_state=42, freeze_state_decision=True,
        power_loss='huber', power_energy_weight=.02, power_energy_window=4),
        x, np.ones((8, 1), np.float32), np.ones(8, np.float32), torch.zeros(8), torch.ones(8),
        Xw_val=x[:4], power_val=torch.zeros(4, 1), state_val=torch.zeros(4),
        power_context=dict(users=['a']*8, index=pd.date_range('2026-01-01', periods=8, freq='15min')))
    assert ledger['energy_window_count'] == 2
    assert np.isfinite(ledger['tasks']['power']['history'][0]['energy_loss'])
    assert ledger['tasks']['power']['best_epoch'] == 0


def test_nested_power_update_preserves_state_and_bundle_inference(tmp_path, monkeypatch):
    from copy import deepcopy
    torch = pytest.importorskip('torch'); torch.set_num_threads(1)
    from test_v3_group_oof import fixture
    from nilm.v3_runtime import pooled_task as task
    pre, cfg = fixture(); users = list(pre); held = users[-1]
    cfg['models'] = [dict(name='transformer', params=dict(window=4, d_model=8, nhead=2,
        num_layers=1, dim_feedforward=16, dropout=0., epochs=1, patience=1,
        batch_size=64, device='cpu', user_balanced=True, state_head_enabled=True,
        state_gate_enabled=False, freeze_state_decision=True, adapters_enabled=True,
        adapter_hidden=4, adapter_epochs=1, adapter_patience=1, power_validation='user_constraints'))]
    cfg['pooled']['group_oof'].update(power_selection='constraints', power_gains=[1.], power_offsets_cap=[0.])
    off = deepcopy(cfg); off['models'][0]['params']['adapters_enabled'] = False
    task._train_one_fold(pre, users[:-1], [held], off, tmp_path, 'off')
    task._train_one_fold(pre, users[:-1], [held], cfg, tmp_path, 'on')
    a = json.loads((tmp_path/'off/meta.json').read_text(encoding='utf-8'))
    b = json.loads((tmp_path/'on/meta.json').read_text(encoding='utf-8'))
    assert a['group_oof_policy']['state_by_model'] == b['group_oof_policy']['state_by_model']
    # Fold is a run label, not a state metric: only that column may differ.
    state_off = pd.read_csv(tmp_path/'off/metrics_deployed_state_by_user.csv')
    state_on = pd.read_csv(tmp_path/'on/metrics_deployed_state_by_user.csv')
    assert state_off['fold'].eq('off').all()
    assert state_on['fold'].eq('on').all()
    pd.testing.assert_frame_equal(state_off.drop(columns='fold'), state_on.drop(columns='fold'))
    monkeypatch.setattr(task, '_load_user_preprocessed', lambda *a, **k: deepcopy(pre[held]))
    cfg['pooled']['allow_unqualified_power_infer'] = True  # explicit research replay
    result = task.run_pooled_infer(held, None, {'target_col': 'p1', 'on_thr_w': 10.}, cfg,
        tmp_path/'infer', universal_dir=tmp_path/'on')
    assert result.status == 'OK', result.message
    offline = json.loads((Path(result.output_dir)/'offline_postprocessed_metrics.json').read_text(encoding='utf-8'))
    selected = pd.read_csv(tmp_path/'on/metrics_deployed_state_by_user.csv')
    expected = selected[(selected.user_key == held) & (selected['split'] == 'test')].iloc[0]
    assert offline['f1'] == pytest.approx(expected.f1)


def test_unqualified_bundle_refused_without_research_override(tmp_path, monkeypatch):
    from copy import deepcopy
    from test_v3_group_oof import fixture
    from nilm.v3_runtime import pooled_task as task
    pre, cfg = fixture(); users = list(pre); held = users[-1]
    task._train_one_fold(pre, users[:-1], [held], cfg, tmp_path, 'fold')
    path = tmp_path/'fold/meta.json'
    meta = json.loads(path.read_text(encoding='utf-8'))
    meta['group_oof_policy']['power_release_status'] = 'not_qualified'
    path.write_text(json.dumps(meta), encoding='utf-8')
    monkeypatch.setattr(task, '_load_user_preprocessed', lambda *a, **k: deepcopy(pre[held]))
    result = task.run_pooled_infer(held, None, {'target_col': 'p1', 'on_thr_w': 10.}, cfg,
        tmp_path/'infer', universal_dir=tmp_path/'fold')
    assert result.status != 'OK' and 'not qualified' in result.message
