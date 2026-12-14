#!/usr/bin/env python3
"""Read-only audit of paired D0 ZIPs. No training, model imports or pickle loads."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tempfile
import zipfile
from compare_v3_development import compare


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def metrics(rows):
    y=[float(r['truth']) for r in rows];p=[float(r['raw_power']) for r in rows]
    n=len(y);cap=float(rows[0]['cap']);e=[b-a for a,b in zip(y,p)]
    sy=sum(y);sp=sum(p);mean=sy/n;sst=sum((a-mean)**2 for a in y)
    tp=fp=fn=tn=0
    for r in rows:
        actual=float(r['truth'])>=float(r['on_threshold']);pred=int(r['pred_state'])==1
        tp+=actual and pred;fp+=not actual and pred;fn+=actual and not pred;tn+=not actual and not pred
    mae=sum(abs(v) for v in e)/n
    return dict(n_points=n,cap=cap,mae=mae,rmse=math.sqrt(sum(v*v for v in e)/n),
        relative_mae=mae/cap,sae=abs(sp-sy)/max(abs(sy),1e-9),
        r2=1-sum(v*v for v in e)/sst if sst else (1. if all(v==0 for v in e) else 0.),
        signed_bias_w=sum(e)/n,energy_ratio=sp/sy if sy else None,
        true_mean_w=sy/n,pred_mean_w=sp/n,
        valid_point_true_kwh=sy*.25/1000,valid_point_pred_kwh=sp*.25/1000,
        reference_tp=tp,reference_fp=fp,reference_fn=fn,reference_tn=tn,
        reference_f1=2*tp/max(2*tp+fp+fn,1),reference_recall=tp/max(tp+fn,1),reference_fpr=fp/max(fp+tn,1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('output_tmp/PC-Company/v3_development'))
    parser.add_argument('--out',type=Path,default=Path('reports/PC_Company_D0'))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    audit={};all_metrics=[];bands=[];daily=[];ledger={}
    with tempfile.TemporaryDirectory() as scratch:
        paths=[]
        for run in ['dev0_off','dev0_on']:
            candidates=list((args.root/run).glob('*.zip'))
            if len(candidates)!=1:raise ValueError('Expected exactly one paired ZIP per run')
            path=candidates[0];folder=Path(scratch)/run;folder.mkdir();paths.append(folder)
            with zipfile.ZipFile(path) as z:
                names=z.namelist();manifest=json.loads(z.read('upload_manifest.json'))
                assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
                for n in names:
                    # Only materialize the small evidence set needed by the comparator.
                    if n.endswith(('input_manifest.json','environment.json','development_manifest.json',
                        'transformer_fit_identity.json','meta.json','development_predictions.csv')):
                        relative=Path(n)
                        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe archive path')
                        target=folder/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(n))
                pred_name=next(n for n in names if n.endswith('development_predictions.csv'))
                rows=list(csv.DictReader(io.StringIO(z.read(pred_name).decode('utf-8-sig'))))
                groups=defaultdict(list)
                for r in rows:groups[r['model'],r['split'],r['user_key']].append(r)
                source=list(csv.DictReader(io.StringIO(z.read('artifacts/folds/development_metrics_by_user.csv').decode('utf-8-sig'))))
                recomputed={}
                for (model,split,user),part in groups.items():
                    value=metrics(part);value['power_pass']=value['relative_mae']<=.1 and value['sae']<=.3 and value['r2']>=0
                    recomputed[model,split,user]=value
                    all_metrics.append(dict(run=run,model=model,split=split,user_key=user,**value))
                    if split=='development':
                        bg=defaultdict(list);dg=defaultdict(list)
                        for r in part:
                            ratio=float(r['truth'])/float(r['cap'])
                            band='off' if float(r['truth'])<float(r['on_threshold']) else 'on_lt_0.1cap' if ratio<.1 else 'on_0.1_0.3cap' if ratio<.3 else 'on_ge_0.3cap'
                            bg[band].append(r);dg[r['timestamp'][:10]].append(r)
                        for band,br in bg.items():bands.append(dict(run=run,model=model,user_key=user,band=band,**metrics(br)))
                        for day,dr in sorted(dg.items()):daily.append(dict(run=run,model=model,user_key=user,date=day,**metrics(dr)))
                max_error=0.
                for r in source:
                    value=recomputed[r['model'],r['split'],r['user_key']]
                    for key in ['mae','rmse','relative_mae','sae','r2','signed_bias_w','reference_f1']:
                        error=abs(value[key]-float(r[key]));max_error=max(max_error,error)
                        assert math.isclose(value[key],float(r[key]),rel_tol=1e-8,abs_tol=1e-8),(run,key,error)
                    assert value['n_points']==int(r['n_points'])
                for r in json.loads(z.read('artifacts/folds/development_summary.json')):
                    values=[v for (m,s,u),v in recomputed.items() if m==r['model'] and s==r['split']]
                    for key in ['mae','rmse','relative_mae','sae','r2']:
                        assert math.isclose(statistics.mean(v[key] for v in values),r[key],rel_tol=1e-8,abs_tol=1e-8)
                log=z.read('training.log').decode('utf-8-sig')
                audit[run]=dict(archive=str(path),manifest_files=len(manifest),manifest_bad=[],
                    prediction_sha256=hashlib.sha256(z.read(pred_name)).hexdigest(),prediction_rows=len(rows),
                    metrics_recomputed=len(source),max_metric_error=max_error,
                    summary=json.loads(z.read('run_summary.json')),
                    cuda_3080_logged='NVIDIA GeForce RTX 3080' in log,
                    early_stop_lines=[line for line in log.splitlines() if '早停' in line],
                    timing=[json.loads(line) for n in names if n.endswith('timing.jsonl') for line in z.read(n).decode().splitlines()],
                    model_weights_count=sum(n.endswith('.pkl') for n in names))
                ledger_names=[n for n in names if n.endswith('transformer_adapter_training.json')]
                if ledger_names:ledger=json.loads(z.read(ledger_names[0]))
        paired=compare(*paths)
    for name,value in [('audit.json',audit),('paired_comparison.json',paired),('adapter_ledger.json',ledger)]:
        (args.out/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    write_csv(args.out/'per_user_metrics.csv',all_metrics);write_csv(args.out/'development_bands.csv',bands);write_csv(args.out/'development_daily.csv',daily)
    print(json.dumps(paired,indent=2));print('Identical prediction CSV:',audit['dev0_off']['prediction_sha256']==audit['dev0_on']['prediction_sha256'])
    for r in all_metrics:
        if r['run']=='dev0_on' and r['split']=='development':print(json.dumps(r,indent=2))


if __name__=='__main__':main()
