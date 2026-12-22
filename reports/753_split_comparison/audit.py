"""Read-only audit of uploaded CSVs; standard library only, never loads model pickle."""
import csv,json,math,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
MODELS=['history_profile','proportional','ridge','transformer']
RUNS=['20261127_171941','20261221_114649']
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def metrics(rows,model,thr):
    y=[float(r['target']) for r in rows]; p=[float(r['pred_'+model]) for r in rows]
    total=sum(y);err=[b-a for a,b in zip(y,p)]
    tp=sum(a>=thr and b>=thr for a,b in zip(y,p));fp=sum(a<thr and b>=thr for a,b in zip(y,p));fn=sum(a>=thr and b<thr for a,b in zip(y,p))
    return dict(n=len(y),truth_sum=total,pred_sum=sum(p),energy_ratio=sum(p)/total,sae=abs(sum(err))/total,
                mae=sum(map(abs,err))/len(y),normalized_absolute_error=sum(map(abs,err))/total,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,precision=tp/(tp+fp) if tp+fp else 0,
                recall=tp/(tp+fn) if tp+fn else 0,tp=tp,fp=fp,fn=fn)
data={run:read(ROOT/'output_tmp/753'/run/'predictions/train_predictions.csv') for run in RUNS}
common=set(r['timestamp'] for r in data[RUNS[0]] if r['split']=='test')&set(r['timestamp'] for r in data[RUNS[1]] if r['split']=='test')
result={'common_test_points':len(common),'common_test_dates':sorted({t[:10] for t in common}),'runs':{}}
for run,rows in data.items():
    folder=ROOT/'output_tmp/753'/run;meta=json.loads((folder/'meta.json').read_text());out={}
    for split in ['train','val','test']:
        part=[r for r in rows if r['split']==split]; y=[float(r['target']) for r in part]
        on=[v for v in y if v>=meta['on_thr_w']]
        out[split]=dict(n=len(part),days=len({r['timestamp'][:10] for r in part}),mean=sum(y)/len(y),on_ratio=len(on)/len(y),on_mean=sum(on)/len(on),models={m:metrics(part,m,meta['on_thr_w']) for m in MODELS})
    test=[r for r in rows if r['split']=='test']
    out['common_test']={str(t):{m:metrics([r for r in test if r['timestamp'] in common],m,t) for m in MODELS} for t in [10.,57.086]}
    out['test_fixed_labels']={str(t):{m:metrics(test,m,t) for m in MODELS} for t in [10.,57.086]}
    out['buckets']={}
    for label,lo,hi in [('below10',-math.inf,10),('10to57',10,57.086),('57to300',57.086,300),('above300',300,math.inf)]:
        part=[r for r in test if lo<=float(r['target'])<hi]
        out['buckets'][label]=dict(n=len(part),truth_sum=sum(float(r['target']) for r in part),models={m:metrics(part,m,meta['on_thr_w']) for m in MODELS} if part else {})
    out['daily_test']={}
    for day in sorted({r['timestamp'][:10] for r in test}):
        part=[r for r in test if r['timestamp'].startswith(day)]
        out['daily_test'][day]={m:metrics(part,m,meta['on_thr_w']) for m in MODELS}
    out['cleaned_sha256']={f:hashlib.sha256((folder/'cleaned'/f).read_bytes()).hexdigest() for f in ['branch_cleaned.csv','bus_cleaned.csv']}
    # Recompute raw aggregate metrics and check against source before interpretation.
    for r in read(folder/'metrics_by_split.csv'):
        got=out[r['split']]['models'][r['model']]
        for k in ['mae','sae','f1']:
            assert math.isclose(float(r[k]),got[k],rel_tol=1e-5,abs_tol=.011 if k=='mae' else 1e-5),(run,r['model'],k,float(r[k]),got[k])
    result['runs'][run]=out
(OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
with (OUT/'test_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['run','model',*result['runs'][RUNS[0]]['test']['models'][MODELS[0]].keys()]);writer.writeheader()
    for run in RUNS:
        for model,v in result['runs'][run]['test']['models'].items():writer.writerow(dict(run=run,model=model,**v))
print('All raw CSV metric assertions passed; common test',len(common))
for run,out in result['runs'].items():
    print('\n',run,'split stats',[(s,{k:v for k,v in out[s].items() if k!='models'}) for s in ['train','val','test']])
    print('buckets',[(b,v['n'],round(v['truth_sum'],2),{m:(round(q['mae'],2),q['tp'],q['fp'],q['fn'],round(q['pred_sum']-q['truth_sum'],1)) for m,q in v['models'].items() if m in ['ridge','transformer']}) for b,v in out['buckets'].items()])
    print('fixed57',[(m,round(v['f1'],4)) for m,v in out['test_fixed_labels']['57.086'].items()])
    print('common',out['common_test'])
    for d,v in out['daily_test'].items():print(d,[(m,round(v[m]['f1'],4),round(v[m]['sae'],4),round(v[m]['energy_ratio'],3)) for m in ['ridge','transformer']])
