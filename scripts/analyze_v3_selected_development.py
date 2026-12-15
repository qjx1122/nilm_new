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
from nilm.v3_runtime.pipeline.training_group_selection import choose_candidate, choose_checkpoint, choose_independent_checkpoint, checkpoint_candidates, selection_plan, verify_pair, verify_fixed_budget
from nilm.v3_runtime.models.power_objective import user_power_score
from analyze_v3_development_results import metrics, write_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,default=Path('reports/PC_Company_selected_D0'))
    a=p.parse_args()
    records=[]
    inner_records=[]
    epoch_records=[]
    fit_audits=[]
    validation_records=[]
    pair_records=[]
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
            if decision.get('independent_power_encoder', False) != dm.get('independent_power_encoder', False):
                raise ValueError('Independent power encoder declaration mismatch')
            if decision.get('residual_condition', 'full') != dm.get('residual_condition', 'full'):
                raise ValueError('Residual condition declaration mismatch')
            schedule=dm.get('selection_epochs')
            candidates=checkpoint_candidates(schedule) if schedule else ['off','residual']
            if decision['candidates']!=candidates or decision.get('selection_epochs')!=schedule:
                raise ValueError('Candidate declaration differs from manifest')
            # Independently recompute the internal held-group scores and pair evidence.
            recalculated = {candidate:{} for candidate in candidates}
            for tr, te, group in plan:
                stem = 'artifacts/folds/'+fold['tag']+'_selection/hold_'+group+'/'
                with tempfile.TemporaryDirectory() as tmp:
                    for candidate in candidates:
                        dest=Path(tmp)/candidate
                        dest.mkdir()
                        for file in ['transformer_fit_identity.json','transformer_pretraining_snapshot.json','development_predictions.csv']:
                            (dest/file).write_bytes(z.read(stem+candidate+'/'+file))
                    for candidate in candidates[1:]:
                        verify_pair(Path(tmp)/'off',Path(tmp)/candidate,decision['residual_limit'], strict_state=dm.get('independent_power_encoder', False))
                        import pandas as pd
                        base=pd.read_csv(Path(tmp)/'off/development_predictions.csv')
                        trial=pd.read_csv(Path(tmp)/candidate/'development_predictions.csv')
                        for split in ['all','development']:
                            mask=(base.model=='transformer')
                            if split!='all': mask=mask & (base.split==split)
                            b=base[mask]; t=trial[mask]
                            delta=(t.raw_power-b.raw_power)/b.cap
                            pair_records.append(dict(fold=fold['tag'],group=group,candidate=candidate,split=split,
                                n_points=len(b),identity_reference_passed=True,
                                max_abs_delta_cap=float(delta.abs().max()),mean_abs_delta_cap=float(delta.abs().mean()),
                                mean_signed_delta_cap=float(delta.mean()),
                                changed_points=int((delta.abs()>1e-9).sum()),
                                bound_near_fraction=float((delta.abs()>=decision['residual_limit']*.999).mean())))
                        if schedule:
                            ledger='transformer_adapter_training.json'
                            (Path(tmp)/candidate/ledger).write_bytes(z.read(stem+candidate+'/'+ledger))
                            verify_fixed_budget(Path(tmp)/candidate,int(candidate.split('_')[1]))
                for candidate in candidates:
                    import pandas as pd
                    frame=pd.read_csv(io.BytesIO(z.read(stem+candidate+'/development_predictions.csv')))
                    if not set(frame.user_key) <= set(tr+te): raise ValueError('Unexpected inner user')
                    part=frame[(frame.model=='transformer') & (frame.split=='development')]
                    if set(part.user_key)!=set(te): raise ValueError('Held group coverage mismatch')
                    recalculated[candidate].update(user_power_score(part.truth/part.cap,part.raw_power/part.cap,part.user_key))
                    point=list(csv.DictReader(io.StringIO(z.read(stem+candidate+'/development_predictions.csv').decode('utf-8-sig'))))
                    for user in te:
                        values=metrics([r for r in point if r['model']=='transformer' and r['split']=='development' and r['user_key']==user])
                        values['power_pass']=values['relative_mae']<=.1 and values['sae']<=.3 and values['r2']>=0
                        inner_records.append(dict(fold=fold['tag'],group=group,candidate=candidate,user_key=user,**values))
            for candidate, users in recalculated.items():
                if set(users)!=set(decision['per_user'][candidate]): raise ValueError('Selection metric coverage mismatch')
                for user, values in users.items():
                    for key, value in values.items():
                        if not math.isclose(value,decision['per_user'][candidate][user][key],rel_tol=1e-8,abs_tol=1e-8):
                            raise ValueError('Selection metric recomputation mismatch')
            # Decision ranks use the unchanged default constraints in the explicit profile.
            if dm.get('independent_power_encoder', False):
                if decision.get('power_selection_guard') != 'rescue_held_user_retain_off_passes_macro_errors_nonincreasing':
                    raise ValueError('Independent power selection guard missing')
                selected,ranks=choose_independent_checkpoint(decision['per_user'],decision.get('constraints',{}),schedule)
            else:
                selected,ranks=choose_checkpoint(decision['per_user'],decision.get('constraints',{}),schedule) if schedule else choose_candidate(decision['per_user'],{})
            if schedule and decision['selected_epoch']!=(0 if selected=='off' else int(selected.split('_')[1])):
                raise ValueError('Selected epoch differs from selected candidate')
            if decision['selected']!=selected or decision['ranks']!={k:list(v) for k,v in ranks.items()}:
                raise ValueError('Decision rank mismatch')
            held={u for _,te,_ in plan for u in te}
            for candidate in candidates:
                if set(decision['per_user'][candidate])!=held:raise ValueError('Selection user coverage mismatch')
            if dm.get('independent_power_encoder', False) and selected != 'off':
                outer_stem='artifacts/folds/'+fold['tag']+'_selection/outer_fit/'
                with tempfile.TemporaryDirectory() as tmp:
                    for name in ['off', selected]:
                        dest=Path(tmp)/name
                        dest.mkdir()
                        for file in ['transformer_fit_identity.json','transformer_pretraining_snapshot.json','development_predictions.csv']:
                            (dest/file).write_bytes(z.read(outer_stem+name+'/'+file))
                    verify_pair(Path(tmp)/'off',Path(tmp)/selected,decision['residual_limit'],strict_state=True)
            decisions[fold['tag']]=decision
            if z.read(prefix+'development_predictions.csv') != z.read('artifacts/folds/'+fold['tag']+'_selection/outer_fit/'+selected+'/development_predictions.csv'):
                raise ValueError('Final export differs from selected outer fit')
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
        for name in z.namelist():
            if not name.endswith('transformer_adapter_training.json'):
                continue
            ledger=load(name)
            task=ledger['tasks']['power']
            objective=ledger['objective']
            if objective.get('independent_power_encoder', False) != dm.get('independent_power_encoder', False):
                raise ValueError('Independent power encoder ledger mismatch')
            if dm.get('independent_power_encoder', False):
                guard=ledger.get('state_output_guard', {})
                if (objective.get('gradient_audit_parameter_scope') != 'power_tower_only'
                        or not guard.get('passed') or not guard.get('before') or guard.get('before') != guard.get('after')):
                    raise ValueError('Independent power encoder state protection evidence failed')
            if objective.get('residual_condition', 'full') != dm.get('residual_condition', 'full'):
                raise ValueError('Residual condition ledger mismatch')
            expected=math.ceil(objective['train_samples']/objective['batch_size'])
            if objective['optimizer_steps']!=expected*len(task['history']): raise ValueError('Optimizer step mismatch')
            if ledger['backbone_before']!=ledger['backbone_after']: raise ValueError('Frozen backbone changed')
            if not all(t['backbone_unchanged'] and t['other_task_unchanged'] for t in ledger['tasks'].values()):
                raise ValueError('Task isolation failed')
            if task['fallback_to_epoch0'] and task['task_before']!=task['task_hash']: raise ValueError('Rollback hash mismatch')
            fixed=objective.get('fixed_epoch')
            if fixed is not None:
                if fixed not in dm.get('selection_epochs',[]) or task['best_epoch']!=fixed or len(task['history'])!=fixed or task['fallback_to_epoch0']:
                    raise ValueError('Fixed epoch differs from declared budget')
                if task['best_rank']!=task['history'][-1]['validation_rank']:
                    raise ValueError('Fixed checkpoint rank mismatch')
            elif task['best_rank']!=min([task['epoch0_rank']]+[h['validation_rank'] for h in task['history']]):
                raise ValueError('Epoch selection rank mismatch')
            base_users=task['epoch0_validation']['per_user']
            views=[('epoch0',base_users),('selected',task['selected_validation_objective']['per_user'])]
            views += [(str(h['epoch']),h['validation']['per_user']) for h in task['history']]
            for epoch,users in views:
                for user,v in users.items():
                    base=base_users[user]
                    failed=lambda m: m['relative_mae']>.1 or m['sae']>.3 or m['r2']<0
                    validation_records.append(dict(ledger=name,epoch=epoch,user_key=user,
                        relative_mae=v['relative_mae'],sae=v['sae'],r2=v['r2'],
                        failed=failed(v),epoch0_failed=failed(base),
                        delta_relative_mae=v['relative_mae']-base['relative_mae'],
                        delta_sae=v['sae']-base['sae'],delta_r2=v['r2']-base['r2']))
            snapshots=[task['epoch0_train_objective'],task['epoch0_validation_objective'],task['selected_train_objective'],task['selected_validation_objective']]
            for h in task['history']:
                if h['optimizer_steps']!=expected: raise ValueError('Per-epoch step mismatch')
                snapshots.extend([h['train_objective'],h['validation_objective']])
                epoch_records.append(dict(ledger=name,epoch=h['epoch'],selected=h['epoch']==task['best_epoch'],
                    train_total=h['train_objective']['total'],validation_total=h['validation_objective']['total'],
                    failed_users=h['validation_rank'][0],worst_ratio=h['validation_rank'][1],
                    relative_mae=h['validation_rank'][2],sae=h['validation_rank'][3],optimizer_steps=h['optimizer_steps']))
            for value in snapshots:
                for k,co in objective['coefficients'].items():
                    if value['raw'][k] is not None and not math.isclose(value['weighted'][k],co*value['raw'][k],abs_tol=1e-10):
                        raise ValueError('Weighted objective mismatch')
                if not math.isclose(value['total'],sum(value['weighted'].values()),abs_tol=1e-10):raise ValueError('Total objective mismatch')
            fit_audits.append(dict(ledger=name,best_epoch=task['best_epoch'],epochs=len(task['history']),
                fallback=task['fallback_to_epoch0'],train_samples=objective['train_samples'],
                optimizer_steps=objective['optimizer_steps'],epoch0_rank=task['epoch0_rank'],best_rank=task['best_rank'],
                epoch0_train_total=task['epoch0_train_objective']['total'],last_train_total=task['history'][-1]['train_objective']['total'],
                epoch0_validation_total=task['epoch0_validation_objective']['total'],last_validation_total=task['history'][-1]['validation_objective']['total'],
                frozen_hashes_passed=True))
        audit=dict(sha_entries=len(manifest),sha_passed=True,decisions=decisions,fit_audits=fit_audits,
            summary=load('run_summary.json'),
            archive_weight_files=[n for n in z.namelist() if n.endswith(('.pt','.pkl'))],
            note='Role/rank ledger and outer metrics audit, not independent replay of inner models or deployment acceptance')
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    write_csv(a.out/'outer_metrics.csv',records)
    if pair_records: write_csv(a.out/'candidate_pairs.csv',pair_records)
    if inner_records: write_csv(a.out/'inner_metrics.csv',inner_records)
    if epoch_records: write_csv(a.out/'adapter_epochs.csv',epoch_records)
    if validation_records:
        write_csv(a.out/'validation_users.csv',validation_records)
        summary=[]
        for ledger in sorted({r['ledger'] for r in validation_records}):
            for user in sorted({r['user_key'] for r in validation_records if r['ledger']==ledger}):
                items=[r for r in validation_records if r['ledger']==ledger and r['user_key']==user]
                base=next(r for r in items if r['epoch']=='epoch0')
                epochs=[r for r in items if r['epoch'].isdigit()]
                summary.append(dict(ledger=ledger,user_key=user,epoch0_failed=base['failed'],
                    failed_epochs=sum(r['failed'] for r in epochs),evaluated_epochs=len(epochs),
                    max_sae=max(r['sae'] for r in epochs),min_r2=min(r['r2'] for r in epochs)))
        write_csv(a.out/'validation_failure_summary.csv',summary)
    print(json.dumps(audit,indent=2,ensure_ascii=False))


if __name__=='__main__': main()
