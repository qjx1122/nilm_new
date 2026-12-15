#!/usr/bin/env python3
"""Read-only SHA/decision/role/outer-metric audit of selected-development ZIP."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nilm.v3_runtime.pipeline.training_group_selection import choose_candidate, selection_plan, verify_pair
from nilm.v3_runtime.models.power_objective import user_power_score
from analyze_v3_development_results import metrics, write_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,default=Path('reports/PC_Company_selected_D0'))
    a=p.parse_args()
    records=[]
    with zipfile.ZipFile(a.archive) as z:
        def load(n): return json.loads(z.read(n))
        manifest=load('upload_manifest.json')
        for n,digest in manifest.items():
            if hashlib.sha256(z.read(n)).hexdigest()!=digest: raise ValueError('SHA mismatch: '+n)
        dm=load('artifacts/folds/development_manifest.json')
        site=load('site_map.json')['site_groups']
        decisions={}
        for fold in dm['folds']:
            prefix='artifacts/folds/'+fold['tag']+'/'
            decision=load(prefix+'training_group_selection.json')
            plan=selection_plan(fold['train_users'],fold['development_users'],site,dm['training_selection_groups'])
            if decision['outer_users']!=fold['development_users']:raise ValueError('Outer role mismatch')
            if decision['roles']!=[dict(group=g,fit_users=tr,selection_users=te) for tr,te,g in plan]:
                raise ValueError('Selection role mismatch')
            # Independently recompute the internal held-group scores and pair evidence.
            recalculated = {'off': {}, 'residual': {}}
            for tr, te, group in plan:
                stem = 'artifacts/folds/'+fold['tag']+'_selection/hold_'+group+'/'
                with tempfile.TemporaryDirectory() as tmp:
                    for candidate in ['off','residual']:
                        dest=Path(tmp)/candidate
                        dest.mkdir()
                        for file in ['transformer_fit_identity.json','transformer_pretraining_snapshot.json','development_predictions.csv']:
                            (dest/file).write_bytes(z.read(stem+candidate+'/'+file))
                    verify_pair(Path(tmp)/'off',Path(tmp)/'residual')
                for candidate in ['off','residual']:
                    import pandas as pd
                    frame=pd.read_csv(io.BytesIO(z.read(stem+candidate+'/development_predictions.csv')))
                    if not set(frame.user_key) <= set(tr+te): raise ValueError('Unexpected inner user')
                    part=frame[(frame.model=='transformer') & (frame.split=='development')]
                    if set(part.user_key)!=set(te): raise ValueError('Held group coverage mismatch')
                    recalculated[candidate].update(user_power_score(part.truth/part.cap,part.raw_power/part.cap,part.user_key))
            for candidate, users in recalculated.items():
                if set(users)!=set(decision['per_user'][candidate]): raise ValueError('Selection metric coverage mismatch')
                for user, values in users.items():
                    for key, value in values.items():
                        if not math.isclose(value,decision['per_user'][candidate][user][key],rel_tol=1e-8,abs_tol=1e-8):
                            raise ValueError('Selection metric recomputation mismatch')
            # Decision ranks use the unchanged default constraints in the explicit profile.
            selected,ranks=choose_candidate(decision['per_user'],{})
            if decision['selected']!=selected or decision['ranks']!={k:list(v) for k,v in ranks.items()}:
                raise ValueError('Decision rank mismatch')
            held={u for _,te,_ in plan for u in te}
            for candidate in ['off','residual']:
                if set(decision['per_user'][candidate])!=held:raise ValueError('Selection user coverage mismatch')
            decisions[fold['tag']]=decision
            rows=list(csv.DictReader(io.StringIO(z.read(prefix+'development_predictions.csv').decode('utf-8-sig'))))
            for model in ['ridge','transformer']:
                for user in fold['development_users']:
                    part=[r for r in rows if r['model']==model and r['split']=='development' and r['user_key']==user]
                    v=metrics(part)
                    v['power_pass']=v['relative_mae']<=.1 and v['sae']<=.3 and v['r2']>=0
                    records.append(dict(fold=fold['tag'],model=model,user_key=user,selected=selected,**v))
        source=list(csv.DictReader(io.StringIO(z.read('artifacts/folds/development_metrics_by_user.csv').decode('utf-8-sig'))))
        for r in records:
            origin=next(s for s in source if s['fold']==r['fold'] and s['model']==r['model'] and s['split']=='development' and s['user_key']==r['user_key'])
            for k in ['mae','rmse','relative_mae','sae','r2']:
                if not math.isclose(r[k],float(origin[k]),rel_tol=1e-8,abs_tol=1e-8):raise ValueError('Outer metric mismatch')
        audit=dict(sha_entries=len(manifest),sha_passed=True,decisions=decisions,
            note='Role/rank ledger and outer metrics audit, not independent replay of inner models or deployment acceptance')
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    write_csv(a.out/'outer_metrics.csv',records)
    print(json.dumps(audit,indent=2,ensure_ascii=False))


if __name__=='__main__': main()
