"""Inference labels must never affect frozen predictions or their sample grid."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from test_pooled_time_filter import inputs
from nilm.pipeline import pooled_task as task
from nilm.pooled_runtime.evaluation.inference import score


def test_state_and_power_are_separate_and_interpolation_not_scored():
    report,mask=score([0,20,0,20,20],[1,1,1,1,0],np.zeros(5),[0,1,0,1,1],10,100,{'status':'labels_loaded'})
    assert report['deployed_state']['f1']==1
    assert report['power_threshold_diagnostics']['f1']==0
    assert report['power']['mae']==10
    assert report['power']['relative_mae']==.1
    assert 'f1' not in report['power']
    assert mask.tolist()==[True,True,True,True,False]
    assert report['coverage']['n_interpolated_labels']==1
    assert report['coverage']['n_scored']==4
    assert report['coverage']['n_on']==report['coverage']['n_off']==2


@pytest.mark.parametrize('model',['ridge','transformer'])
def test_label_changes_do_not_change_any_prediction(inputs,tmp_path,model):
    key,scan,cfg,base=inputs
    if model=='transformer':
        torch=pytest.importorskip('torch');torch.set_num_threads(1)
        base['models']=[{'name':'transformer','params':dict(window=4,d_model=8,nhead=2,
            num_layers=1,epochs=2,patience=2,batch_size=64,device='cpu',
            user_balanced=True,state_head_enabled=True,state_loss_weight=.5,state_gate_enabled=False)}]
    # Exercise a branch-dependent day gate setting: inference must ignore it.
    base['quality']['day_gate']=True
    trainbase=deepcopy(base);trainbase['quality']['day_gate']=False
    pre=task._load_user_preprocessed(key,scan,cfg,trainbase,stage='train')
    task._train_one_fold({key:pre},[key],[],trainbase,tmp_path,'bundle')
    original=pd.read_csv(scan.branch_files[0])
    def infer(label,s):
        result=task.run_pooled_infer(key,s,cfg,base,tmp_path/label,
                                   universal_dir=tmp_path/'bundle',target_col='p7')
        assert result.status=='OK',result.message
        out=Path(result.output_dir)
        df=pd.read_csv(out/'predictions/inference_result.csv')
        assert result.metrics==json.loads((out/'offline_evaluation.json').read_text())
        return df,result.metrics,out
    first,metrics,out=infer('complete',scan)
    blindscan=deepcopy(scan);blindscan.branch_files=[]
    blind,none,_=infer('blind',blindscan)
    assert none['power'] is None and none['deployed_state'] is None
    assert none['label_info']['status']=='no_labels'
    assert not blind.evaluation_scored.any()
    frames=[blind]
    changed=original.copy();changed.loc[:,'p7']=0
    changed.to_csv(scan.branch_files[0],index=False)
    df,other,_=infer('changed',scan);frames.append(df)
    assert other['coverage']['n_on']==0
    missing=original.copy()
    missing.loc[missing.time.str.startswith('2026-07-30'),'p7']=np.nan
    # One short gap should be counted, but excluded from primary scores.
    missing.loc[missing.time=='2026-07-28 12:00:00','p7']=np.nan
    missing.to_csv(scan.branch_files[0],index=False)
    df,partial,_=infer('partial',scan);frames.append(df)
    assert partial['coverage']['n_scored']==metrics['coverage']['n_scored']-97
    assert partial['coverage']['n_interpolated_labels']==1
    assert partial['coverage']['n_missing_labels']==96
    malformed=original.rename(columns={'p7':'p1'})
    malformed.to_csv(scan.branch_files[0],index=False)
    df,error,_=infer('bad_target',scan);frames.append(df)
    assert error['label_info']['status']=='label_error'
    assert error['power'] is None
    for frame in frames:
        pd.testing.assert_frame_equal(first[['timestamp','pred','pred_state','pred_prob']],
                                      frame[['timestamp','pred','pred_state','pred_prob']])
    assert 'f1' not in json.loads((out/'offline_metrics.json').read_text())
    state=json.loads((out/'offline_postprocessed_metrics.json').read_text())
    assert state==metrics['deployed_state']

    # Actual CLI fallback into trains/ must also tolerate removal of label files.
    import subprocess
    import sys
    import yaml
    scan.branch_files[0].rename(scan.branch_files[0].with_suffix('.bak'))
    cp=tmp_path/'eval_users.json'
    cp.write_text(json.dumps({key:{k:cfg[k] for k in ['target_col','on_thr_w','train','infer']}}),encoding='utf-8')
    bp=tmp_path/'eval_base.yaml';bp.write_text(yaml.safe_dump(base),encoding='utf-8')
    process=subprocess.run([sys.executable,'scripts/run_pooled.py','--stage','infer',
        '--time-filter-config',str(cp),'--base-config',str(bp),'--data-root',str(tmp_path/'data'),
        '--output-root',str(tmp_path/'bus_only_cli'),'--universal-dir',str(tmp_path/'bundle'),
        '--user-key',key],capture_output=True,text=True,encoding='utf-8',timeout=60)
    assert process.returncode==0,process.stdout+process.stderr
    path=next((tmp_path/'bus_only_cli').rglob('inference_result.csv'))
    cli=pd.read_csv(path)
    pd.testing.assert_frame_equal(first[['timestamp','pred','pred_state','pred_prob']],
                                  cli[['timestamp','pred','pred_state','pred_prob']])
    # Recompute actual deployed confusion counts directly from scored CSV rows.
    mask=first.evaluation_scored.astype(bool)
    recomputed=task._binary_state_metrics(first.loc[mask,'target'],first.loc[mask,'pred_state'],10)
    for k,v in recomputed.items():assert state[k]==pytest.approx(v)


def test_no_finite_labels_means_no_score_not_zero():
    report,mask=score([np.nan,np.nan],[0,0],[1,2],[0,1],10,100,{'status':'labels_loaded'})
    assert report['status']=='not_scored'
    assert report['deployed_state'] is None and report['power'] is None
    assert not mask.any() and report['coverage']['n_scored']==0


def test_composite_labels_require_all_original_components(inputs):
    from nilm.pooled_runtime.evaluation.inference import load_truth
    key,scan,cfg,base=inputs
    frame=pd.read_csv(scan.branch_files[0]).rename(columns={'p7':'p3'})
    frame['p4']=frame.p3
    frame.loc[frame.time=='2026-07-28 12:00:00','p4']=np.nan
    frame.to_csv(scan.branch_files[0],index=False)
    index=pd.date_range('2026-07-28 11:45',periods=3,freq='15min')
    truth,observed,info=load_truth(scan,cfg,base,'p3+p4',index)
    assert info['status']=='labels_loaded' and truth.notna().all()
    assert observed.tolist()==[True,False,True]
    report,mask=score(truth,observed,truth,[1,1,1],10,100,info,power_metric_names=['mape'])
    assert report['coverage']['n_scored']==2
    assert report['coverage']['n_interpolated_labels']==1
    assert report['power']['mape']==0
