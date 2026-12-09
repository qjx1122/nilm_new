"""Opt-in expansion is gated by the pinned bundle's actual training membership."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from test_pooled_time_filter import inputs
from nilm.pipeline import pooled_task as task
from nilm.pooled_runtime.pipeline.inference_windows import select_windows, training_users


def test_union_preserves_each_sections_excludes(inputs):
    user,scan,cfg,base=inputs
    cfg=deepcopy(cfg)
    cfg['train']['exclude']=[['2026-07-16','2026-12-31'],['2026-07-12','2026-07-12']]
    selected=select_windows(user,cfg,{'other_user'})
    pre=task._load_user_preprocessed(user,scan,selected,base,stage='infer')
    days=set(pre['index'].strftime('%Y-%m-%d'))
    assert '2026-07-10' in days and '2026-07-31' in days
    assert '2026-07-12' not in days and '2026-07-29' not in days
    assert '2026-07-20' not in days
    assert pre['time_filter_audit']['selection']['mode']=='train_infer_union'
    assert pre['time_filter_audit']['include'] is None
    # Training and normal infer config were not mutated.
    assert '_inference_time_windows' not in cfg
    normal=task._load_user_preprocessed(user,scan,select_windows(user,cfg,{user}),base,stage='infer')
    assert normal['index'].min()>=pd.Timestamp('2026-07-27')


def test_training_membership_must_be_explicit(tmp_path):
    for metadata in [{},{'train_users':[]},{'train_users':'a'},{'train_users':[None]}]:
        (tmp_path/'meta.json').write_text(json.dumps(metadata))
        with pytest.raises(ValueError,match='train_users'):training_users(tmp_path)
    (tmp_path/'meta.json').write_text(json.dumps({'train_users':['exact_user']}))
    assert training_users(tmp_path)=={'exact_user'}
    with pytest.raises(ValueError,match='No train/infer'):
        select_windows('new',{}, {'exact_user'})


def test_cli_expands_only_nontraining_and_merges_both_data_roots(inputs,tmp_path):
    known,scan,cfg,base=inputs
    pre=task._load_user_preprocessed(known,scan,cfg,base,stage='train')
    task._train_one_fold({known:pre},[known],[],base,tmp_path,'bundle')
    new='800080270856_4206810972139'
    a,b=known.split('_');c,d=new.split('_')
    # A new user has historical data ONLY under trains/ and future ONLY under infers/.
    for kind,start,end in [('trains','2026-07-10','2026-07-15'),('infers','2026-07-27','2026-07-31')]:
        folder=tmp_path/'data'/kind/new;folder.mkdir(parents=True)
        for path,column in [(scan.bus_files[0],'event_time'),(scan.branch_files[0],'time')]:
            frame=pd.read_csv(path)
            frame=frame[frame[column].between(start,end+' 23:59:59')]
            frame.to_csv(folder/path.name.replace(a,c).replace(b,d),index=False)
    spec={k:cfg[k] for k in ['target_col','on_thr_w','train','infer']}
    # Important: train exclusions must not veto the separate infer interval.
    spec=deepcopy(spec);spec['train']['exclude']=[['2026-07-16','2026-12-31']]
    cp=tmp_path/'users.json';cp.write_text(json.dumps({known:spec,new:spec}),encoding='utf-8')
    bp=tmp_path/'base.yaml';bp.write_text(yaml.safe_dump(base),encoding='utf-8')
    def run(name,extra):
        result=subprocess.run([sys.executable,'scripts/run_pooled.py','--stage','infer',
            '--base-config',str(bp),'--time-filter-config',str(cp),'--data-root',str(tmp_path/'data'),
            '--output-root',str(tmp_path/name),'--universal-dir',str(tmp_path/'bundle'),
            '--user-keys',known,new,*extra],capture_output=True,text=True,encoding='utf-8',timeout=60)
        assert result.returncode==0,result.stdout+result.stderr
        summary=json.loads(next((tmp_path/name).glob('batch_infer/*/summary.json')).read_text())
        return summary['users']
    normal=run('normal',[])
    expanded=run('expanded',['--nontraining-train-and-infer'])
    for row in normal:
        df=pd.read_csv(Path(row['output_dir'])/'predictions/inference_result.csv')
        assert df.timestamp.min()>='2026-07-27'
    known_normal=pd.read_csv(Path(normal[0]['output_dir'])/'predictions/inference_result.csv')
    known_expanded=pd.read_csv(Path(expanded[0]['output_dir'])/'predictions/inference_result.csv')
    pd.testing.assert_frame_equal(known_normal,known_expanded)
    row=expanded[1]
    assert expanded[0]['is_training_user'] and expanded[0]['time_window_mode']=='infer_only'
    assert not row['is_training_user'] and row['time_window_mode']=='train_infer_union'
    output=Path(row['output_dir'])
    df=pd.read_csv(output/'predictions/inference_result.csv')
    assert df.timestamp.min().startswith('2026-07-10')
    assert df.timestamp.max().startswith('2026-07-31')
    assert not df.timestamp.str.startswith('2026-07-29').any()
    audit=json.loads((output/'meta.json').read_text())['time_filter_audit']
    assert len(audit['source_bus_files'])==2 and len(audit['source_branch_files'])==2
    assert audit['windows'][0]['section']=='train'
    assert (tmp_path/'bundle/meta.json').exists()


def test_merged_overlapping_sources_prefer_infers_stably(inputs,tmp_path):
    from nilm.pooled_runtime.pipeline.inference_windows import merge_scans
    from nilm.pooled_runtime.data_io.csv_source import CsvBusLoader, CsvBranchLoader
    user,secondary,cfg,base=inputs
    primary=deepcopy(secondary)
    folder=tmp_path/'infers_copy';folder.mkdir()
    primary.bus_files=[];primary.branch_files=[]
    for path in secondary.bus_files:
        frame=pd.read_csv(path);frame['load_iden_data7']=777e6
        dest=folder/path.name;frame.to_csv(dest,index=False);primary.bus_files.append(dest)
    for path in secondary.branch_files:
        frame=pd.read_csv(path);frame['p7']=999.
        dest=folder/path.name;frame.to_csv(dest,index=False);primary.branch_files.append(dest)
    merged=merge_scans(primary,secondary)
    bus=CsvBusLoader()
    expected,_=bus.load(primary.bus_files,base['bus_field_map'])
    actual,_=bus.load(merged.bus_files,base['bus_field_map'])
    pd.testing.assert_frame_equal(expected,actual)
    branch=CsvBranchLoader()
    expected,_=branch.load(primary.branch_files)
    actual,_=branch.load(merged.branch_files)
    pd.testing.assert_frame_equal(expected,actual)
    assert len(merge_scans(secondary,secondary).bus_files)==len(secondary.bus_files)
