"""Daily inference scores use the exact aggregate mask and already-final states."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from nilm.pooled_runtime.evaluation.inference import score, score_daily
from nilm.pipeline import pooled_task as task
from test_pooled_time_filter import inputs


def test_daily_matches_hand_computed_counts_and_power():
    index=pd.date_range('2026-01-01',periods=12,freq='6h')
    truth=np.array([0.,20.,0.,20., 0.,20.,0.,20., np.nan,np.nan,np.nan,np.nan])
    observed=np.array([1,1,1,1, 1,1,0,1, 0,0,0,0],bool)
    pred=np.zeros(12)
    state=np.array([0,1,0,1, 1,1,0,0, 0,0,0,0])
    frame,audit=score_daily('user',index,truth,observed,pred,state,10,100,{'status':'labels_loaded'})
    assert frame.date.tolist()==['2026-01-01','2026-01-02']
    a,b=frame.iloc[0],frame.iloc[1]
    assert a.f1==1 and a.mae==10 and a.relative_mae==.1
    assert b.tp==b.fp==b.fn==1 and b.tn==0
    assert b.f1==.5 and b.n_scored==3 and b.n_interpolated_labels==1
    assert b.scored_fraction==.75
    assert audit['n_days_predictable']==3 and audit['n_days_scored']==2
    assert audit['days'][2]['status']=='not_scored'
    assert audit['days'][2]['power'] is None
    total,_=score(truth,observed,pred,state,10,100,{'status':'labels_loaded'})
    for k in ['tp','fp','fn','tn']:
        assert frame[k].sum()==total['deployed_state'][k]
    assert frame.n_scored.sum()==total['coverage']['n_scored']
    assert np.average(frame.mae,weights=frame.n_scored)==pytest.approx(total['power']['mae'])


def test_no_labels_produce_header_only_and_partial_days_are_not_padded():
    index=pd.to_datetime(['2026-01-01 23:45','2026-01-02 00:00'])
    frame,audit=score_daily('user',index,[np.nan,np.nan],[0,0],[1.,2.],[0,1],10,100,{'status':'no_labels'})
    assert frame.empty and 'f1' in frame.columns
    assert audit['n_days_predictable']==2 and audit['n_days_scored']==0
    frame,_=score_daily('user',index,[0,20],[1,1],[0.,20.],[0,1],10,100,{'status':'labels_loaded'},['mape'])
    assert frame.n_predictable.tolist()==[1,1]
    assert frame.n_scored.tolist()==[1,1] and frame.scored_fraction.tolist()==[1.,1.]
    assert frame.mape.tolist()==[0.,0.]
    # A final state is scored as-is, not postprocessed again at midnight.
    assert frame.tp.sum()==1 and frame.tn.sum()==1
    with pytest.raises(ValueError,match='aligned'):
        score_daily('user',index,[0],[1],[0],[0],10,100,{})


def test_real_inference_daily_files_match_csv(inputs,tmp_path):
    key,scan,cfg,base=inputs
    pre=task._load_user_preprocessed(key,scan,cfg,base,stage='train')
    task._train_one_fold({key:pre},[key],[],base,tmp_path,'bundle')
    branch=pd.read_csv(scan.branch_files[0])
    branch.loc[branch.time.str.startswith('2026-07-30'),'p7']=np.nan
    branch.to_csv(scan.branch_files[0],index=False)
    result=task.run_pooled_infer(key,scan,cfg,base,tmp_path/'eval',universal_dir=tmp_path/'bundle',target_col='p7')
    assert result.status=='OK',result.message
    out=Path(result.output_dir)
    daily=pd.read_csv(out/'offline_daily_metrics.csv')
    audit=json.loads((out/'offline_daily_evaluation.json').read_text())
    predictions=pd.read_csv(out/'predictions/inference_result.csv',parse_dates=['timestamp'])
    assert '2026-07-30' not in daily.date.tolist()
    assert '2026-07-29' not in daily.date.tolist() # infer.exclude
    assert audit['n_days_predictable']==4 and audit['n_days_scored']==3
    for _,row in daily.iterrows():
        block=predictions[(predictions.timestamp.dt.strftime('%Y-%m-%d')==row.date)&(predictions.evaluation_scored==1)]
        expected=task._binary_state_metrics(block.target,block.pred_state,10)
        for k,v in expected.items():assert row[k]==pytest.approx(v)
        assert row.mae==pytest.approx(np.mean(abs(block.target-block.pred)))
    for k in ['tp','fp','fn','tn']:
        assert daily[k].sum()==result.metrics['deployed_state'][k]
