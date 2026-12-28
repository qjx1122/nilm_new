"""Explicit multi-user selection contracts; no model fitting."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import run_batch_users as cli
from scripts import auto_run_steps2to5 as single
from nilm.pipeline import batch as pipeline

KEYS = ['800080270753_4206666832809','800080270789_4206680982373']
EXTRA = '800080270734_4206814826241'


@pytest.mark.parametrize('stage,stages',[('train',('train',)),('infer',('infer',)),('all',('train','infer'))])
def test_direct_cli_forwards_only_deduplicated_selected_users(monkeypatch,stage,stages):
    captured=[]
    def fake(*a,**kw):
        captured.append(kw)
        return dict(rows=[SimpleNamespace(status='OK')],summary={},status_csv='mock.csv')
    monkeypatch.setattr(cli,'run_batch',fake)
    assert cli.main(['--time-filter-config','cfg.json','--stage',stage,
                     '--user-keys',*KEYS,KEYS[0]]) == 0
    assert captured[0]['user_keys'] == KEYS
    assert captured[0]['stages'] == stages


@pytest.mark.parametrize('stage',['train','infer','all'])
def test_parameterized_path_only_runs_selected_users(tmp_path,monkeypatch,stage):
    cfg=tmp_path/'users.json';cfg.write_text(json.dumps({key:{} for key in [*KEYS,EXTRA]}))
    calls=[]
    def fake(argv):
        key=argv[argv.index('--user-key')+1]
        calls.append(key)
        assert argv[argv.index('--on-thr')+1]=='auto'
        modes=('train','infer') if stage=='all' else (stage,)
        records=[]
        for mode in modes:
            out=tmp_path/'out'/key/mode/'new';out.mkdir(parents=True)
            (out/'_DONE').touch()
            records.append(dict(user_key=key,mode=mode,status='OK',output_dir=str(out)))
        handoff=Path(single._batch_child_options.get()[1])
        (handoff/'result.json').write_text(json.dumps(records))
        return 0
    monkeypatch.setattr(single,'main',fake)
    assert cli.main(['--time-filter-config',str(cfg),'--data-root',str(tmp_path/'data'),
                     '--output-root',str(tmp_path/'out'),'--stage',stage,
                     '--user-keys',*KEYS,KEYS[0],'--on-thr','auto','--save-config']) == 0
    assert calls == KEYS
    assert len(list((tmp_path/'out/batch').iterdir())) == 1


def test_selection_validation_before_work(monkeypatch):
    monkeypatch.setattr(cli,'run_batch',lambda *a,**kw: pytest.fail('must reject before execution'))
    for extra in [['--user-keys'], ['--user-keys','not-a-key'],
                  ['--user-key',KEYS[0],'--user-keys',KEYS[1]]]:
        with pytest.raises(SystemExit):
            cli.main(['--time-filter-config','cfg.json',*extra])


def test_parameterized_config_only_checks_all_selected_before_execution(tmp_path,monkeypatch):
    cfg=tmp_path/'cfg.json';cfg.write_text(json.dumps({KEYS[0]:{}}))
    monkeypatch.setattr(single,'main',lambda *a: pytest.fail('must validate all users first'))
    with pytest.raises(ValueError,match=KEYS[1]):
        cli.main(['--time-filter-config',str(cfg),'--config-users-only','--user-keys',*KEYS,
                  '--on-thr','auto','--output-root',str(tmp_path/'out')])
    assert not list(tmp_path.glob('*.bak*'))


@pytest.mark.parametrize('stages',[('train',),('infer',),('train','infer')])
def test_backend_reports_missing_selected_users_and_filters_extras(tmp_path,monkeypatch,stages):
    cfg=tmp_path/'cfg.json';cfg.write_text('{}')
    base=tmp_path/'base.yaml';base.write_text('seed: 42')
    monkeypatch.setattr(pipeline,'scan_root',lambda *a: [SimpleNamespace(user_key=key,ok=True)
                                                       for key in [KEYS[0],EXTRA]])
    calls=[]
    # Keep mode faithful independently of execution ordering.
    for mode in ('train','infer'):
        def task(key,*a,_mode=mode):
            calls.append(key)
            return SimpleNamespace(user_key=key,mode=_mode,status='OK',message='',output_dir='')
        monkeypatch.setattr(pipeline,'run_user_'+mode,task)
    info=pipeline.run_batch(cfg,base_config_path=base,data_root=tmp_path/'data',
                            output_root=tmp_path/'out',user_keys=KEYS,stages=stages,
                            force=True,write_reports=False)
    assert calls == [KEYS[0]]*len(stages)
    assert {(row.user_key,row.mode) for row in info['rows']} == {(key,mode) for key in KEYS for mode in stages}
    assert all(row.status=='DATA_MISSING_BUS' for row in info['rows'] if row.user_key==KEYS[1])
