"""Real CSV preprocessing and fixed Ridge inference with disjoint date windows."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from nilm.pipeline import pooled_task as task
from nilm.pooled_runtime.data_io.discovery import scan_root
from nilm.pooled_runtime.pipeline.user_config import resolve_user_config


@pytest.fixture
def inputs(tmp_path):
    key='800080270712_4206880368269'
    device,user=key.split('_')
    root=tmp_path/'data'/'trains';folder=root/key;folder.mkdir(parents=True)
    t=pd.date_range('2026-07-10',periods=288*22,freq='5min')
    power=np.where((t.hour>=8)&(t.hour<18),500e6,20e6)
    pd.DataFrame({'event_time':t.strftime('%Y-%m-%d %H:%M:%S'),
        'load_iden_data9':220000.,'load_iden_data45':220000.,'load_iden_data81':220000.,
        'load_iden_data1':power/220000.,'load_iden_data37':0.,'load_iden_data73':0.,
        'load_iden_data7':power,'load_iden_data43':0.,'load_iden_data79':0.,
        'load_iden_data8':.95,'load_iden_data44':.95,'load_iden_data80':.95
    }).to_csv(folder/f'e241_{device}_{user}-Ch1-260710-260731.csv',index=False)
    t=pd.date_range('2026-07-10',periods=96*22,freq='15min')
    pd.DataFrame({'time':t.strftime('%Y-%m-%d %H:%M:%S'),
        'p7':np.where((t.hour>=8)&(t.hour<18),400.,0.)
    }).to_csv(folder/f'{user}-260710-260731.csv',index=False)
    scan=next(s for s in scan_root(root,'train') if s.ok)
    base=yaml.safe_load(Path('configs/base_universal.yaml').read_text(encoding='utf-8'))
    base['models']=[{'name':'ridge','params':{'alpha':1.}}]
    base['quality'].update(day_gate=False,min_days=1)
    base['preprocess']['min_overlap']=.1
    base['pooled'].update(split_strategy='time',val_ratio=.4)
    raw={key:dict(target_col='p7',on_thr_w=10.,
        train={'include':[['2026-07-10','2026-07-15']]},
        infer={'include':[['2026-07-27','2026-07-31']],
               'exclude':[['2026-07-29','2026-07-29']]})}
    return key,scan,resolve_user_config(key,raw),base


def test_explicit_stage_dates_and_default_training_unchanged(inputs):
    key,scan,cfg,base=inputs
    train=task._load_user_preprocessed(key,scan,cfg,base)
    explicit=task._load_user_preprocessed(key,scan,cfg,base,stage='train')
    infer=task._load_user_preprocessed(key,scan,cfg,base,need_branch=False,stage='infer')
    pd.testing.assert_frame_equal(train['feat'],explicit['feat'])
    assert train['index'].max()<pd.Timestamp('2026-07-16')
    assert infer['index'].min()>=pd.Timestamp('2026-07-27')
    assert infer['index'].max()==pd.Timestamp('2026-07-31 23:45')
    assert not (infer['index'].normalize()==pd.Timestamp('2026-07-29')).any()
    assert not train['index'].intersection(infer['index']).size
    audit=infer['time_filter_audit']
    assert audit['stage']=='infer' and audit['filtered_bus']['n_points']==96*4
    assert audit['output']['n_points']==len(infer['index'])


def test_infer_no_train_fallback_empty_and_missing_spec(inputs):
    key,scan,cfg,base=inputs
    cfg=deepcopy(cfg);cfg['infer']={'include':[['2027-01-01','2027-01-05']]}
    with pytest.raises(task.PooledTaskError,match='infer 时间过滤后无母线数据'):
        task._load_user_preprocessed(key,scan,cfg,base,need_branch=False,stage='infer')
    # Missing or explicit empty infer means all input dates, NOT train dates.
    for spec in [None,{}]:
        cfg['infer']=spec
        pre=task._load_user_preprocessed(key,scan,cfg,base,need_branch=False,stage='infer')
        assert pre['index'].max()==pd.Timestamp('2026-07-31 23:45')
        assert pre['time_filter_audit']['include']==[]
    with pytest.raises(ValueError,match='invalid pooled preprocessing stage'):
        task._load_user_preprocessed(key,scan,cfg,base,stage='test')


def test_fixed_model_inference_uses_infer_even_with_train_scan(inputs,tmp_path):
    key,scan,cfg,base=inputs
    pre=task._load_user_preprocessed(key,scan,cfg,base,stage='train')
    # A single-user development pool suffices to verify the real deployment path.
    task._train_one_fold({key:pre},[key],[],base,tmp_path,'bundle')
    result=task.run_pooled_infer(key,scan,cfg,base,tmp_path/'eval',
                               universal_dir=tmp_path/'bundle',target_col='p7')
    assert result.status=='OK',result.message
    out=Path(result.output_dir)
    rows=pd.read_csv(out/'predictions/inference_result.csv',parse_dates=['timestamp'])
    assert rows.timestamp.min()>=pd.Timestamp('2026-07-27')
    assert rows.timestamp.max()==pd.Timestamp('2026-07-31 23:45')
    assert not (rows.timestamp.dt.normalize()==pd.Timestamp('2026-07-29')).any()
    info=json.loads((out/'meta.json').read_text(encoding='utf-8'))
    assert info['time_filter_audit']['stage']=='infer'
    assert info['time_filter_audit']['output']['n_points']==len(rows)
    assert (out/'offline_postprocessed_metrics.json').exists()

    # Exercise the user's actual CLI, including config parsing and trains/ fallback.
    import subprocess
    import sys
    config_path=tmp_path/'users.json'
    config_path.write_text(json.dumps({key:{k:cfg[k] for k in ['target_col','on_thr_w','train','infer']}}),encoding='utf-8')
    base_path=tmp_path/'base.yaml'
    base_path.write_text(yaml.safe_dump(base),encoding='utf-8')
    command=[sys.executable,'-X','utf8','scripts/run_pooled.py','--stage','infer',
             '--base-config',str(base_path),'--time-filter-config',str(config_path),
             '--data-root',str(tmp_path/'data'),'--output-root',str(tmp_path/'cli_eval'),
             '--universal-dir',str(tmp_path/'bundle'),'--user-key',key]
    process=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',timeout=60)
    assert process.returncode==0,process.stdout+process.stderr
    csvs=list((tmp_path/'cli_eval').rglob('inference_result.csv'))
    assert len(csvs)==1
    cli_rows=pd.read_csv(csvs[0],parse_dates=['timestamp'])
    pd.testing.assert_frame_equal(rows,cli_rows)


def test_bus_only_inference_filter(inputs):
    key,scan,cfg,base=inputs
    scan=deepcopy(scan);scan.branch_files=[]
    pre=task._load_user_preprocessed(key,scan,cfg,base,need_branch=False,stage='infer')
    assert pre['y_phys'] is None
    assert pre['index'].min()>=pd.Timestamp('2026-07-27')
    assert not (pre['index'].normalize()==pd.Timestamp('2026-07-29')).any()
