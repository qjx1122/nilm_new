"""Mode B local tests for exact shared frozen pretraining reuse."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest


def model(**extra):
    pytest.importorskip('torch')
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    p = dict(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.,
             window=4, epochs=1, batch_size=8, device='cpu', state_head_enabled=True,
             freeze_state_decision=True, adapter_hidden=4)
    p.update(extra)
    return TransformerDisaggregator(**p)


def test_off_snapshot_reader_skips_pretraining_and_matches_identity(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    import pandas as pd
    from nilm.v3_runtime.models.pretraining_snapshot import shared_state, state_hash
    x = np.random.default_rng(1).normal(size=(24, 3)).astype('float32')
    y = x[:, :1] * .2 + 1
    states = (x[:, 0] > 0).astype('float32')
    index = pd.date_range('2026-01-01', periods=24, freq='15min')
    kwargs = dict(index=index, X_val=x[:8], y_val=y[:8], val_index=index[:8],
                  state_target=states, state_target_val=states[:8])
    off = model(adapters_enabled=False, pretraining_snapshot_root=str(tmp_path), pretraining_snapshot_mode='write')
    off.fit(x, y, **kwargs)
    assert off.pretraining_snapshot_['pretraining_skipped'] is False
    # Isolate snapshot reader from the subsequent intentional adaptation stage.
    monkeypatch.setattr('nilm.v3_runtime.models.task_adapters.finetune_tasks', lambda *a, **k: {})
    def forbidden(*a, **k):
        raise AssertionError('Reader performed pretraining update')
    monkeypatch.setattr(torch.optim.Adam, 'step', forbidden)
    for loss in ['cap_mse', 'normalized_huber']:
        on = model(adapters_enabled=True, power_loss=loss, power_energy_weight=.02,
                   pretraining_snapshot_root=str(tmp_path), pretraining_snapshot_mode='read')
        on.fit(x, y, **kwargs)
        assert on.training_identity_ == off.training_identity_
        assert on.pretraining_snapshot_['key'] == off.pretraining_snapshot_['key']
        assert on.pretraining_snapshot_['pretraining_skipped'] is True
        assert state_hash(shared_state(on._net)) == state_hash(shared_state(off._net))
        np.testing.assert_allclose(on.predict(x, index=index), off.predict(x, index=index), rtol=0, atol=0)
    bad = model(adapters_enabled=True, pretraining_snapshot_root=str(tmp_path), pretraining_snapshot_mode='read')
    with pytest.raises(FileNotFoundError):
        bad.fit(x + .01, y, **kwargs)
    duplicate = model(adapters_enabled=False, pretraining_snapshot_root=str(tmp_path), pretraining_snapshot_mode='write')
    with pytest.raises(ValueError, match='already exists'):
        duplicate.fit(x, y, **kwargs)


def test_snapshot_state_integrity_and_no_overwrite(tmp_path):
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.pretraining_snapshot import publish, restore
    torch.manual_seed(42)
    net = model()._build_net(3, 1)
    path = tmp_path/'frozen.pt'
    digest = publish(path, 'key', net)
    assert restore(path, 'key', net) == digest
    with pytest.raises(ValueError, match='already exists'):
        publish(path, 'key', net)
    with pytest.raises(ValueError, match='identity mismatch'):
        restore(path, 'wrong', net)
    data = torch.load(path, weights_only=True)
    data['state']['head.bias'] += 1
    torch.save(data, path)
    with pytest.raises(ValueError, match='integrity mismatch'):
        restore(path, 'key', net)


@pytest.mark.parametrize('extra', [
    ['--pretraining-snapshot-mode','read'],
    ['--pretraining-snapshot-root','cache'],
    ['--pretraining-snapshot-root','cache','--pretraining-snapshot-mode','read'],
    ['--stage','loo','--development','d1','--power-profile','cap_mse',
     '--pretraining-snapshot-root','cache','--pretraining-snapshot-mode','write']])
def test_snapshot_invalid_cli_rejected_before_data(monkeypatch, extra):
    import sys
    spec = importlib.util.spec_from_file_location('snapshot_runner', Path('scripts/run_v3_group_oof.py'))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(sys, 'argv', ['run_v3_group_oof.py', *extra])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2


def test_key_excludes_only_adaptation_and_includes_training_context():
    torch = pytest.importorskip('torch')
    from nilm.v3_runtime.models.pretraining_snapshot import snapshot_key
    torch.manual_seed(42)
    net = model()._build_net(3, 1)
    arrays = {'train_x': np.ones((2, 3), np.float32), 'val_y': np.ones((1, 1), np.float32)}
    p = dict(epochs=1, random_state=42, power_loss='cap_mse', adapters_enabled=False)
    key = snapshot_key(p, arrays, ['a','b','c'], 'cpu', net)
    q = dict(p, power_loss='normalized_huber', power_energy_weight=.02, adapter_hidden=16,
             adapters_enabled=True, pretraining_snapshot_mode='read')
    assert snapshot_key(q, arrays, ['a','b','c'], 'cpu', net) == key
    for changed in [dict(p, epochs=2), dict(p, random_state=43)]:
        assert snapshot_key(changed, arrays, ['a','b','c'], 'cpu', net) != key
    assert snapshot_key(p, dict(arrays, val_y=np.zeros((1,1),np.float32)), ['a','b','c'], 'cpu', net) != key
    assert snapshot_key(p, arrays, ['b','a','c'], 'cpu', net) != key


def test_snapshot_receipt_packaged_but_cache_weights_excluded(tmp_path):
    import zipfile
    spec = importlib.util.spec_from_file_location('snapshot_package', Path('scripts/run_v3_group_oof.py'))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    run = tmp_path/'run'
    run.mkdir()
    (run/'transformer_pretraining_snapshot.json').write_text('{"mode":"read"}')
    (run/'frozen.pt').write_bytes(b'never export weights')
    with zipfile.ZipFile(runner.package(run, True)) as z:
        assert 'transformer_pretraining_snapshot.json' in z.namelist()
        assert 'frozen.pt' not in z.namelist()
