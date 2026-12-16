#!/usr/bin/env python3
"""Fixed full64 relative-energy/DRO foundation versus reused existing full64 B1 predictions.
Two declared arms; no winner selection, no fine tuning, no state model fitting.
"""
import argparse
import json
from pathlib import Path
import sys
import zipfile
import shutil
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_v3_power_minloop import protocol,check_ref,prepared
from audit_v3_power_representation import validate_alignment
from run_v3_power_screen import load_fold
from nilm.v3_runtime.pipeline.power_foundation import sha,dump,verify_files,load_reference
from power_minloop_core import metrics,promote
from v3_relative_energy import RelativeEnergyLoss,RelativeEnergyBoost

CONFIG=ROOT/'exp/full64_energy/experiment.json'


def fingerprints():
    names=['scripts/run_v3_full64_energy.py','scripts/v3_relative_energy.py',
           'scripts/audit_v3_power_representation.py','scripts/run_v3_power_screen.py',
           'exp/full64_energy/experiment.json']
    return {n:sha(ROOT/n) for n in names}


def load_config():
    c=json.loads(CONFIG.read_text())
    if c['schema']!='v3_full64_energy/1' or not c['freeze_state'] or c['primary']!='relative_energy_dro':
        raise ValueError('invalid fixed experiment')
    from nilm.v3_runtime.models.direct_power import PARAMS
    if c['control_parameters']!=PARAMS:
        raise ValueError('control must reproduce original full64 B1')
    expected=dict(state_f1_min=.85,power_sae_max=.3,macro_sae_reduction_min=.2,net_passes_min=2,
        retain_original_passes=True,group_nonworsening_fraction=.75,
        must_not_worsen_full64_control_macro_sae_or_passes=True)
    if c['validation']!=expected:
        raise ValueError('threshold changes require new protocol implementation')
    loss=c['loss'];par=c['parameters']
    if (any(not np.isfinite(v) or v<0 for v in loss.values() if isinstance(v,(int,float)))
        or any(loss[k]<=0 for k in ['train_mean_floor_cap','dro_step','dro_loss_clip','dro_logweight_clip'])
        or not 0<par['learning_rate']<=1
        or any(not isinstance(par[k],int) or par[k]<1 for k in ['iterations','max_depth','min_samples_leaf','max_backtracks'])):
        raise ValueError('invalid fixed optimization configuration')
    return c


def fold_inputs(root,p,g):
    frame,trace,folder=load_fold(root,p,g)
    _,arrays,_=load_reference(folder)
    meta=json.loads((folder/'meta.json').read_text())
    names=meta['feature_names']
    if len(names)!=64:
        raise ValueError('expected audited original 64 feature names')
    tr,te,_,_=validate_alignment(frame,arrays,trace,names,meta['scaler'])
    # Both arms get exactly the same ORIGINAL scaled matrices. The original
    # scaler is outer-train-fitted; no new inner roles or scaler fitting here.
    return tr,te,arrays,trace,folder,names


def prereqs(args):
    p=protocol(args);check_ref(p);prepared(args.root.resolve())
    representation=args.representation.resolve()
    verify_files(representation,json.loads((representation/'manifest.json').read_text()))
    r=json.loads((representation/'report.json').read_text())
    if (r['schema']!='v3_power_representation_audit/1' or not r['all_reduced_columns_reproduced']
        or r['full_feature_count']!=64 or not r['original_state_assets_unchanged'] or r['protocol_sha256']!=sha(args.root/'protocol.json')
        or r['prepared_manifest_sha256']!=sha(args.root/'prepared/manifest.json')):
        raise ValueError('representation audit does not match original input')
    return p



def read_control(archive,group,held):
    """Real foundation contract: predictions and labels live in separate CSVs."""
    try:
        old=pd.read_csv(archive.open('results/hold_'+group+'.csv'),dtype={'user_key':str})
        state=pd.read_csv(archive.open('results/hold_'+group+'.state.csv'),dtype={'user_key':str})
    except KeyError as exc:
        raise ValueError('missing B1 prediction/state archive entry') from exc
    keys=['user_key','timestamp']
    for frame,required in [(old,keys+['b1_power']),(state,keys+['truth','cap'])]:
        if not set(required)<=set(frame.columns):
            raise ValueError('invalid B1 prediction/state archive columns')
        if frame.duplicated(keys).any() or not frame[keys].reset_index(drop=True).equals(held[keys].reset_index(drop=True)):
            raise ValueError('old B1 prediction/state row keys mismatch')
    pred=old.b1_power.to_numpy(float)
    physical=state[['truth','cap']].to_numpy(float)
    if (not np.isfinite(pred).all() or (pred<0).any() or not np.isfinite(physical).all() or
        not np.allclose(physical,held[['truth','cap']].to_numpy(float),rtol=1e-9,atol=1e-8)):
        raise ValueError('full64 B1 control input mismatch; no primary fits')
    return pred


def execute(args):
    if args.dry_run and args.allow_fits:
        raise ValueError('dry-run cannot authorize training')
    root,out=args.root.resolve(),args.out.resolve()
    c=load_config();p=prereqs(args)
    if any(out.is_relative_to(x.resolve()) for x in [root,args.representation,Path(p['reference_root']),Path(p['data_root']),ROOT/'exp']):
        raise ValueError('output must be outside original assets and exp')
    binding=dict(root=str(root),representation=str(args.representation.resolve()),
        protocol_sha256=sha(root/'protocol.json'),prepared_manifest_sha256=sha(root/'prepared/manifest.json'),
        representation_manifest_sha256=sha(args.representation/'manifest.json'),source_sha256=fingerprints())
    if args.dry_run:
        if out.exists():raise ValueError('fresh output required')
        folds=[];names0=None
        for g in p['held_groups']:
            tr,te,a,trace,folder,names=fold_inputs(root,p,g)
            with zipfile.ZipFile(p['foundation']) as original:
                read_control(original,g,te) # same archive contract as real run, zero fits
            if names0 is not None and names!=names0:raise ValueError('feature order changed')
            names0=names
            loss=RelativeEnergyLoss(tr,c['loss']) # only builds indices/statistics, zero fits
            if not np.isfinite(loss.risks(np.zeros(len(tr)))).all():
                raise ValueError('nonfinite training objective')
            folds.append(dict(outer=g,train_users=sorted(set(tr.user_key)),held_users=sorted(set(te.user_key)),
                train_rows=len(tr),held_rows=len(te),train_mean_floor=loss.mu.tolist(),
                complete_train_days=loss.day_count.tolist(),feature_count=len(names)))
        out.mkdir(parents=True)
        dump(out/'plan.json',dict(schema='v3_full64_energy_plan/1',binding=binding,config=c,feature_names=names0,
            folds=folds,additional_fits=0,planned_model_fit_calls=len(folds),reused_control_folds=len(folds),
            planned_primary_tree_fit_cap=c['parameters']['iterations']*len(folds),
            primary_fixed_no_selection=True,state_fits=0,deployment_qualified=False))
        print('Dry-run passed, zero fits. Primary fixed; existing full64 B1 is reused, not refitted.')
        return
    if not args.allow_fits:raise ValueError('dry-run first; explicit --allow-fits required')
    plan=json.loads((out/'plan.json').read_text())
    if plan['binding']!=binding or plan['config']!=c:raise ValueError('frozen experiment changed')
    dest=out/'results'
    if dest.exists():raise ValueError('results exist; preserve evidence, no overwrite/resume')
    dest.mkdir()
    ledger=[];control={};base={};ridge={};primary={};state={};training={};controls={}
    # Reuse the already audited B1 control. No repeated B1 fitting or new claim
    # that restoring full64 constitutes a new improvement.
    with zipfile.ZipFile(p['foundation']) as original:
        for g in p['held_groups']:
            tr,te,a,trace,folder,names=fold_inputs(root,p,g)
            pred=read_control(original,g,te)
            controls[g]=pred
            control.update(metrics(te,pred));base.update(metrics(te,trace.baseline_power));ridge.update(metrics(te,trace.ridge_power))
            ledger.append(dict(outer=g,arm='control_full64_B1_reused',fit_calls=0,train_users=sorted(set(tr.user_key)),held_users=sorted(set(te.user_key))))
            dump(dest/'fit_ledger.json',ledger)
    for g in p['held_groups']:
        tr,te,a,trace,folder,names=fold_inputs(root,p,g)
        model=RelativeEnergyBoost(c).fit(a['X_train'],tr)
        pred=model.predict(a['X_held'])*te.cap.to_numpy()
        primary.update(metrics(te,pred))
        training[g]=metrics(tr,model.predict(a['X_train'])*tr.cap.to_numpy())
        dump(dest/(g+'.training_objective.json'),dict(summary=model.train_summary,iterations=model.history))
        result=te[['user_key','timestamp','truth','cap']].copy()
        result['primary_power']=pred;result['control_power']=controls[g]
        result.to_csv(dest/(g+'.power.csv'),index=False)
        for u,b in trace.groupby('user_key'):
            on=b.truth.to_numpy()>=b.on_threshold.to_numpy();pr=b.pred_state.to_numpy().astype(bool)
            tp=int((on&pr).sum());fp=int((~on&pr).sum());fn=int((on&~pr).sum())
            state[str(u)]=dict(f1=2*tp/max(2*tp+fp+fn,1))
        for n in ['foundation_trace.csv','meta.json','foundation_manifest.json']:
            target=dest/(g+'.'+n);shutil.copyfile(folder/n,target)
            if sha(target)!=sha(folder/n):raise ValueError('state asset copy mismatch')
        ledger.append(dict(outer=g,arm='primary_relative_energy_dro',fit_calls=1,train_users=sorted(set(tr.user_key)),held_users=sorted(set(te.user_key)),tree_stages=len(model.stages),tree_fit_calls=len(model.history)))
        dump(dest/'fit_ledger.json',ledger)
    gate=promote(primary,base,ridge,p['site_groups'])
    gate['path_b_checks']['group_fraction_nonworsening']=gate['nonworsening_groups']>=int(np.ceil(.75*len(p['held_groups'])))
    gate['path_b_checks'].pop('six_groups_nonworsening')
    mean=lambda d:float(np.mean([v['sae'] for v in d.values()]))
    passing=lambda d:sum(v['sae']<=.3 for v in d.values())
    gate['path_b_checks']['full64_control_nonworsening']=mean(primary)<=mean(control) and passing(primary)>=passing(control)
    gate['path_b_passed']=all(gate['path_b_checks'].values())
    report=dict(schema='v3_full64_energy_result/1',primary=primary,control=control,baseline=base,ridge=ridge,
        state=state,absolute_state_all_passed=all(v['f1']>=.85 for v in state.values()),train_metrics=training,date_validation_full_features_available=False,gate=gate,
        clear_foundation_improvement=gate['path_b_passed'],control_reused=True,
        state_trace_bytes_preserved=True,standalone_state_replay_verified=False,
        model_fit_calls=sum(r['fit_calls'] for r in ledger),state_fit_calls=0,primary_tree_stages=sum(r.get('tree_stages',0) for r in ledger),
        primary_tree_fit_calls=sum(r.get('tree_fit_calls',0) for r in ledger),
        deployment_qualified=False,next_step='Stop if improvement gate fails; no tuning, gain search or outer winner selection.')
    if sum(r['fit_calls'] for r in ledger)!=plan['planned_model_fit_calls']:raise ValueError('fit ledger budget mismatch')
    dump(dest/'report.json',report)
    prereqs(args)
    if fingerprints()!=binding['source_sha256']:raise ValueError('source changed during run')
    dump(dest/'manifest.json',{f.name:sha(f) for f in sorted(dest.iterdir()) if f.is_file()})
    with zipfile.ZipFile(out/'full64_energy_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in [out/'plan.json',*sorted(dest.iterdir())]:z.write(f,f.relative_to(out).as_posix())
    print('Full64 energy experiment completed. Inspect gate; no deployment or tuning authorization.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--representation',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--dry-run',action='store_true')
    cli.add_argument('--allow-fits',action='store_true')
    execute(cli.parse_args())
