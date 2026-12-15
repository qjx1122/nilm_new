#!/usr/bin/env python3
"""Audit existing paired off/cap/huber/joint D0 ZIPs without model execution."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics as st
import tempfile
import zipfile
from analyze_v3_development_results import metrics, write_csv
from compare_v3_development import compare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('output_tmp/PC-Company/v3_development'))
    p.add_argument('--out',type=Path,default=Path('reports/PC_Company_P0'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    audit={};rows=[];aggregate=[];epochs=[];components=[];bands=[];ledgers={};comparisons={}
    with tempfile.TemporaryDirectory() as temp:
        extracted={}
        for run in ['p0_off','p0_cap','p0_huber','p0_joint']:
            files=list((a.root/run).glob('*.zip'))
            if len(files)!=1:raise ValueError('Expected one ZIP in '+run)
            dest=Path(temp)/run;dest.mkdir();extracted[run]=dest
            with zipfile.ZipFile(files[0]) as z:
                names=z.namelist();load=lambda n:json.loads(z.read(n))
                manifest=load('upload_manifest.json')
                assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
                for n in names:
                    if n.endswith(('input_manifest.json','environment.json','development_manifest.json',
                        'transformer_fit_identity.json','meta.json','development_predictions.csv')):
                        rel=Path(n)
                        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe path')
                        target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(n))
                pred_name=next(n for n in names if n.endswith('development_predictions.csv'))
                point=list(csv.DictReader(io.StringIO(z.read(pred_name).decode('utf-8-sig'))))
                grouped=defaultdict(list)
                for r in point:grouped[r['model'],r['split'],r['user_key']].append(r)
                computed={}
                for (model,split,user),part in grouped.items():
                    v=metrics(part);v['power_pass']=v['relative_mae']<=.1 and v['sae']<=.3 and v['r2']>=0
                    computed[model,split,user]=v
                    rows.append(dict(run=run,model=model,split=split,user_key=user,**v))
                    if split=='development':
                        parts=defaultdict(list)
                        for r in part:
                            label='off' if float(r['truth'])<float(r['on_threshold']) else 'on_lt_0.1cap' if float(r['truth'])/float(r['cap'])<.1 else 'on_ge_0.1cap'
                            parts[label].append(r)
                        for label,data in parts.items():bands.append(dict(run=run,model=model,user_key=user,band=label,**metrics(data)))
                source=list(csv.DictReader(io.StringIO(z.read('artifacts/folds/development_metrics_by_user.csv').decode('utf-8-sig'))))
                for r in source:
                    v=computed[r['model'],r['split'],r['user_key']]
                    for k in ['mae','rmse','relative_mae','sae','r2','reference_f1','signed_bias_w']:
                        assert math.isclose(v[k],float(r[k]),rel_tol=1e-8,abs_tol=1e-8),(run,k)
                    assert v['n_points']==int(r['n_points'])
                for r in load('artifacts/folds/development_summary.json'):
                    vs=[v for (m,s,u),v in computed.items() if m==r['model'] and s==r['split']]
                    for k in ['mae','rmse','relative_mae','sae','r2']:
                        assert math.isclose(st.mean(v[k] for v in vs),r[k],rel_tol=1e-8,abs_tol=1e-8)
                    aggregate.append(dict(run=run,model=r['model'],split=r['split'],users=len(vs),
                        points=sum(v['n_points'] for v in vs),passed=sum(v['power_pass'] for v in vs),
                        **{k:r[k] for k in ['mae','rmse','relative_mae','sae','r2']}))
                ln=[n for n in names if n.endswith('transformer_adapter_training.json')]
                if ln:
                    ledger=load(ln[0]);ledgers[run]=ledger;t=ledger['tasks']['power'];obj=ledger['objective'];co=obj['coefficients']
                    expected=math.ceil(obj['train_samples']/obj['batch_size'])
                    assert obj['optimizer_steps']==expected*len(t['history'])
                    for h in t['history']:
                        assert h['optimizer_steps']==expected
                        epochs.append(dict(run=run,epoch=h['epoch'],selected=h['epoch']==t['best_epoch'],
                            failed_users=h['validation_rank'][0],worst_ratio=h['validation_rank'][1],
                            relative_mae=h['validation_rank'][2],sae=h['validation_rank'][3],
                            online_train_loss=h['train_loss'],optimizer_steps=h['optimizer_steps']))
                    snapshots=[('epoch0',t['epoch0_train_objective'],t['epoch0_validation_objective'])]+[(str(h['epoch']),h['train_objective'],h['validation_objective']) for h in t['history']]+[('selected',t['selected_train_objective'],t['selected_validation_objective'])]
                    for epoch,tr,va in snapshots:
                        for split,v in [('train',tr),('validation',va)]:
                            for k in co:
                                if v['raw'][k] is not None:assert math.isclose(v['weighted'][k],co[k]*v['raw'][k],abs_tol=1e-10)
                            if v['total'] is not None:assert math.isclose(v['total'],sum(v['weighted'].values()),abs_tol=1e-10)
                        g=tr['gradient_norm_weighted'];cos=None
                        if g['energy']>0 and g['point']>0:
                            cos=(tr['gradient_norm_total']**2-g['point']**2-g['energy']**2)/(2*g['point']*g['energy'])
                            assert -1.000001<=cos<=1.000001
                        components.append(dict(run=run,epoch=epoch,train_point=tr['raw']['point'],
                            train_energy=tr['raw']['energy'],train_total=tr['total'],val_point=va['raw']['point'],
                            val_energy=va['raw']['energy'],val_total=va['total'],
                            point_gradient=g['point'],energy_gradient=g['energy'],total_gradient=tr['gradient_norm_total'],
                            gradient_cosine=cos,train_windows=tr['energy_windows'],validation_windows=va['energy_windows']))
                audit[run]=dict(archive=str(files[0]),manifest_files=len(manifest),manifest_bad=[],
                    prediction_rows=len(point),recomputed_metric_rows=len(source),
                    prediction_sha256=hashlib.sha256(z.read(pred_name)).hexdigest(),
                    summary=load('run_summary.json'),development_manifest=load('artifacts/folds/development_manifest.json'),
                    model_weight_files=sum(n.endswith('.pkl') for n in names),
                    timing=[json.loads(line) for n in names if n.endswith('timing.jsonl') for line in z.read(n).decode().splitlines()])
        for run in ['p0_cap','p0_huber','p0_joint']:
            comparisons[run]=compare(extracted['p0_off'],extracted[run])
            comparisons[run]['full_prediction_csv_identical']=audit['p0_off']['prediction_sha256']==audit[run]['prediction_sha256']
    for name,value in [('audit.json',audit),('paired_comparisons.json',comparisons),('ledgers.json',ledgers)]:
        (a.out/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    for name,data in [('per_user_metrics.csv',rows),('aggregate.csv',aggregate),('epochs.csv',epochs),('objectives_gradients.csv',components),('development_bands.csv',bands)]:write_csv(a.out/name,data)
    print(json.dumps(comparisons,indent=2))
    for r in aggregate:
        if r['model']=='transformer' and r['split'] in ['validation_model','development']:print(r)


if __name__=='__main__':main()
