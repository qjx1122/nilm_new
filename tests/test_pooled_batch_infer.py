"""Batch CLI, pinned bundle, per-user windows and partial failure handling."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from test_pooled_time_filter import inputs
from nilm.pipeline import pooled_task as task


def call(*args):
    return subprocess.run([sys.executable, '-X', 'utf8', 'scripts/run_pooled.py', *map(str,args)],
                          capture_output=True, text=True, encoding='utf-8', timeout=60)


def test_real_batch_matches_single_and_continues_after_missing_user(inputs,tmp_path):
    first,scan,cfg,base=inputs
    pre=task._load_user_preprocessed(first,scan,cfg,base,stage='train')
    task._train_one_fold({first:pre},[first],[],base,tmp_path,'bundle')
    second='800080270856_4206810972139'
    missing='800080270999_4200000000999'
    # Put second user under infers/ without labels, first falls back to trains/.
    second_folder=tmp_path/'data'/'infers'/second;second_folder.mkdir(parents=True)
    a,b=first.split('_');c,d=second.split('_')
    for path in scan.bus_files:
        shutil.copy(path,second_folder/path.name.replace(a,c).replace(b,d))
    users={first:{k:cfg[k] for k in ['target_col','on_thr_w','train','infer']},
           second:{'target_col':'p7','on_thr_w':10.,
                   'train':{'include':[['2026-07-10','2026-07-15']]},
                   'infer':{'include':[['2026-07-28','2026-07-31']]}}}
    cp=tmp_path/'users.json';cp.write_text(json.dumps(users),encoding='utf-8')
    bp=tmp_path/'base.yaml';bp.write_text(yaml.safe_dump(base),encoding='utf-8')
    common=['--stage','infer','--base-config',bp,'--time-filter-config',cp,
            '--data-root',tmp_path/'data','--universal-dir',tmp_path/'bundle']
    single=call(*common,'--output-root',tmp_path/'single','--user-key',first)
    assert single.returncode==0,single.stdout+single.stderr
    batch=call(*common,'--output-root',tmp_path/'batch','--user-keys',first,missing,second,first)
    assert batch.returncode==1,batch.stdout+batch.stderr
    paths=list((tmp_path/'batch'/'batch_infer').glob('*/summary.json'))
    assert len(paths)==1
    report=json.loads(paths[0].read_text(encoding='utf-8'))
    assert report['complete'] and not report['execution_succeeded']
    assert report['n_requested']==3 and report['n_succeeded']==2 and report['n_failed']==1
    assert report['universal_dir']==str((tmp_path/'bundle').resolve())
    rows=report['users']
    assert [r['user_key'] for r in rows]==[first,missing,second]
    assert rows[1]['status']=='FAILED' and rows[1]['output_dir'] is None
    assert rows[2]['status']=='OK' and rows[2]['metrics']['status']=='not_scored'
    assert rows[2]['metrics']['deployed_state'] is None
    one=pd.read_csv(next((tmp_path/'single').rglob('inference_result.csv')))
    multi=pd.read_csv(Path(rows[0]['output_dir'])/'predictions/inference_result.csv')
    pd.testing.assert_frame_equal(one,multi)
    other=pd.read_csv(Path(rows[2]['output_dir'])/'predictions/inference_result.csv',parse_dates=['timestamp'])
    assert other.timestamp.min()>=pd.Timestamp('2026-07-28')
    assert not other.evaluation_scored.any()
    assert not (pd.to_datetime(multi.timestamp).dt.normalize()==pd.Timestamp('2026-07-29')).any()
    flat=pd.read_csv(paths[0].with_suffix('.csv'),encoding='utf-8-sig')
    assert len(flat)==3 and pd.isna(flat.iloc[2].f1)
    assert flat.iloc[0].f1==pytest.approx(rows[0]['metrics']['deployed_state']['f1'])
    success=call(*common,'--output-root',tmp_path/'success','--user-keys',first,second)
    assert success.returncode==0,success.stdout+success.stderr
    ok=json.loads(next((tmp_path/'success'/'batch_infer').glob('*/summary.json')).read_text())
    assert ok['execution_succeeded'] and ok['n_failed']==0


@pytest.mark.parametrize('extra',[
    ['--user-keys','a'],
    ['--user-key','a','--user-keys','b','--universal-dir','bundle'],
    ['--user-keys'],
])
def test_batch_argument_validation(extra):
    result=call('--stage','infer','--time-filter-config','unused.json',*extra)
    assert result.returncode==2


def test_batch_config_error_does_not_stop_later_users(monkeypatch,tmp_path):
    from scripts import run_pooled as cli
    from types import SimpleNamespace
    scans={u:SimpleNamespace(ok=True) for u in ['bad','raised','good']}
    def resolve(user,config):
        if user=='bad':raise ValueError('bad configuration')
        return {}
    def infer(user,*args,**kwargs):
        if user=='raised':raise RuntimeError('model failed')
        return SimpleNamespace(status='OK',message='done',output_dir='out',metrics=None)
    monkeypatch.setattr(cli,'resolve_user_config',resolve)
    monkeypatch.setattr(cli,'run_pooled_infer',infer)
    assert cli.run_batch_infer(list(scans),scans,{}, {},tmp_path,Path('bundle'),'p7')==1
    report=json.loads(next(tmp_path.glob('batch_infer/*/summary.json')).read_text())
    assert [r['status'] for r in report['users']]==['FAILED','FAILED','OK']
