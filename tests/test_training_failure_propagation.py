import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import auto_run_steps2to5 as single
from scripts import run_batch_users as batch
from nilm.pipeline.level_calibration import freeze_level_threshold, CalibrationRejected


def test_batch_failure_exit_and_empty_batch(monkeypatch):
    for statuses, expected in [(['OK'],0),(['SKIPPED_RESUME'],0),(['OK','CALIBRATION_REJECTED'],1),([],1)]:
        monkeypatch.setattr(batch, 'run_batch', lambda *a, **kw: dict(
            rows=[SimpleNamespace(status=s) for s in statuses],summary={},status_csv='mock'))
        assert batch.main(['--time-filter-config','mock.json','--stage','train']) == expected


def test_force_old_done_is_not_new_success(tmp_path, monkeypatch):
    old = tmp_path/'user/train/old'
    old.mkdir(parents=True)
    (old/'_DONE').touch(); (old/'meta.json').write_text('{}')
    monkeypatch.setattr(single,'sh',lambda *a,**k: None)
    with pytest.raises(SystemExit,match='禁止回退'):
        single.step2_train('user',Path('cfg'),Path('base'),Path('data'),tmp_path,True)
    assert single.step2_train('user',Path('cfg'),Path('base'),Path('data'),tmp_path,False) == old


def test_rejected_train_stops_before_sync_and_config_save(tmp_path,monkeypatch):
    key = '800080270789_4206680982373'
    cfg = tmp_path/'cfg.json';cfg.write_text(json.dumps({key:{}}))
    original = cfg.read_bytes()
    def failed(*a,**kw):
        raise SystemExit(1)
    monkeypatch.setattr(single,'sh',failed)
    def forbidden(*a,**kw):
        pytest.fail('failed training must not check/sync/save')
    monkeypatch.setattr(single,'step3_window_check',forbidden)
    monkeypatch.setattr(single,'step_sync_decision_thr',forbidden)
    with pytest.raises(SystemExit):
        single.main(['--user-key',key,'--time-filter-config',str(cfg),
                     '--output-root',str(tmp_path/'out'),'--on-thr','auto',
                     '--split-strategy','stratified_by_level','--stage','train','--force','--save-config'])
    assert cfg.read_bytes() == original
    assert not list(tmp_path.glob('*.bak*'))


def test_rejected_calibration_is_not_frozen():
    import numpy as np
    import pandas as pd
    index = pd.date_range('2026-01-01',periods=960,freq='15min')
    target = pd.Series(np.tile([0.,500.],480), index=index)
    with pytest.raises(CalibrationRejected) as caught:
        freeze_level_threshold(target,target,{'split_ratios':[.6,.2,.2]},
                               lambda *a,**kw: (59.598,{'confidence':'low','stage':'auto_bimodal'}))
    audit = caught.value.decision
    assert audit['frozen'] is False and audit['status'] == 'rejected'
    assert audit['resolved_on_thr_w'] == 59.598
