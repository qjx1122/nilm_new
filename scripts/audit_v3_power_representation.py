#!/usr/bin/env python3
"""Zero-fit audit of full frozen baseline features versus the reduced power screen.
Inverse-transform original scaler only; no model/scaler fitting or feature selection.
"""
import argparse
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_v3_power_minloop import protocol,check_ref,prepared
from run_v3_power_screen import load_fold,C2_COLUMNS,features
from nilm.v3_runtime.pipeline.power_foundation import sha,dump,load_reference,verify_files


def inverse_features(x,state):
    x=np.asarray(x,float)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError('invalid feature matrix')
    cols=np.asarray(state['cols'])
    mean=np.asarray(state['mean'],float);std=np.asarray(state['std'],float)
    if (cols.ndim!=1 or cols.dtype.kind not in 'iu' or len(set(cols.tolist()))!=len(cols)
        or len(mean)!=len(cols) or len(std)!=len(cols) or (cols<0).any() or (cols>=x.shape[1]).any()
        or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any()):
        raise ValueError('invalid original scaler')
    result=x.copy();result[:,cols]=result[:,cols]*std+mean
    if not np.isfinite(result).all():
        raise ValueError('inverse scaling overflow')
    restored=result.copy();restored[:,cols]=(restored[:,cols]-mean)/std
    if not np.allclose(restored,x,rtol=1e-9,atol=1e-8):
        raise ValueError('scaler roundtrip mismatch')
    return result


def family(name):
    if name in ['slot','hour','minute','day_of_week','is_weekend','month','day_of_year','hour_sin','hour_cos','dow_sin','dow_cos'] or name.startswith(('hour_','dow_')):
        return 'calendar'
    if name.startswith(('roll_','p_lag_','d_')):
        return 'history_and_change'
    if name.startswith(('imb_','i_share_','p_share_')):
        return 'phase_structure'
    if name in ['pa','pb','pc','ptotal','pbus','ua','ub','uc','ia','ib','ic','pfa','pfb','pfc']:
        return 'electrical_channels'
    return 'other_context'


def train_correlation(x,y):
    # Descriptive TRAIN-only association, not a causal effect or selection score.
    xc=x-x.mean();yc=y-y.mean()
    den=float(np.linalg.norm(xc)*np.linalg.norm(yc))
    return float(np.dot(xc,yc)/den) if den>1e-12 else None


def column_stats(train,held,names,target):
    if len(names)!=train.shape[1] or len(set(names))!=len(names) or held.shape[1]!=len(names):
        raise ValueError('feature names/width mismatch')
    if len(target)!=len(train) or not np.isfinite(target).all():
        raise ValueError('invalid train target')
    result=[]
    for i,name in enumerate(names):
        a,b=train[:,i],held[:,i]
        lo,hi=float(a.min()),float(a.max())
        result.append(dict(feature=name,family=family(name),in_reduced=name in C2_COLUMNS,
            train_std=float(a.std()),train_min=lo,train_max=hi,
            train_constant=bool(a.std()<=1e-12),held_min=float(b.min()),held_max=float(b.max()),
            held_outside_train_range_fraction=float(((b<lo)|(b>hi)).mean()),
            train_only_pearson=train_correlation(a,target)))
    return result


def validate_alignment(frame,arrays,trace,names,state):
    if len(set(names))!=len(names) or not set(C2_COLUMNS)<=set(names):
        raise ValueError('missing/duplicate baseline feature names')
    train=frame[frame.split=='train'].reset_index(drop=True)
    held=frame[frame.split=='test'].reset_index(drop=True)
    if not np.array_equal(train.user_key.to_numpy(),arrays['users_train'].astype(str)):
        raise ValueError('original training user order mismatch')
    if not held[['user_key','timestamp']].equals(trace[['user_key','timestamp']].reset_index(drop=True)):
        raise ValueError('original held key order mismatch')
    if not np.allclose(train.truth/train.cap,np.asarray(arrays['y_train']).reshape(-1),rtol=1e-9,atol=1e-8):
        raise ValueError('original training labels/caps mismatch')
    full_train=inverse_features(arrays['X_train'],state)
    full_held=inverse_features(arrays['X_held'],state)
    if full_train.shape!=(len(train),len(names)) or full_held.shape!=(len(held),len(names)):
        raise ValueError('original matrix row/feature shape mismatch')
    ids=[names.index(n) for n in C2_COLUMNS]
    for original,reduced in [(full_train[:,ids],features(train)),(full_held[:,ids],features(held))]:
        if not np.allclose(original,reduced,rtol=1e-9,atol=1e-8):
            raise ValueError('reduced columns differ from original normalized representation')
    return train,held,full_train,full_held


def execute(args):
    root,out=args.root.resolve(),args.out.resolve()
    p=protocol(args);check_ref(p);prepared(root)
    forbidden=[root,Path(p['data_root']).resolve(),Path(p['reference_root']).resolve(),ROOT/'exp']
    if out.exists() or any(out.is_relative_to(f) for f in forbidden):
        raise ValueError('fresh output outside frozen inputs/exp required')
    # Bind to the already completed six-candidate screen; no model rerun.
    screen=args.screen.resolve()
    if out.is_relative_to(screen):
        raise ValueError('output must be outside completed screen')
    plan=json.loads((screen/'plan.json').read_text())
    if plan.get('schema')!='v3_power_screen/1':
        raise ValueError('not a completed fixed power screen')
    if plan['protocol_sha256']!=sha(root/'protocol.json') or plan['prepared_manifest_sha256']!=sha(root/'prepared/manifest.json'):
        raise ValueError('screen and minloop inputs differ')
    verify_files(ROOT,plan['source_config_sha256'])
    verify_files(screen/'results',json.loads((screen/'results/manifest.json').read_text()))
    old=json.loads((screen/'results/report.json').read_text())
    if old['clear_foundation_improvement']:
        raise ValueError('this audit is preregistered for the failed fixed screen, inspect provenance')
    rows=[];by_user=[];folds=[];names_first=None
    ref=Path(p['reference_root'])
    for group in p['held_groups']:
        frame,trace,folder=load_fold(root,p,group)
        _,arrays,_=load_reference(folder)
        meta=json.loads((folder/'meta.json').read_text())
        names=meta['feature_names']
        if names_first is not None and names!=names_first:
            raise ValueError('inconsistent feature names/order across folds')
        names_first=names
        tr,te,x,h=validate_alignment(frame,arrays,trace,names,meta['scaler'])
        for stat in column_stats(x,h,names,tr.truth.to_numpy()/tr.cap.to_numpy()):
            rows.append(dict(outer=group,**stat))
        # Per-user TRAIN variance/association to distinguish pooled domain effects.
        for u in sorted(set(tr.user_key)):
            mask=tr.user_key.to_numpy()==u
            for i,name in enumerate(names):
                by_user.append(dict(outer=group,user_key=u,feature=name,in_reduced=name in C2_COLUMNS,
                    rows=int(mask.sum()),train_std=float(x[mask,i].std()),
                    train_only_pearson=train_correlation(x[mask,i],(tr.truth/tr.cap).to_numpy()[mask])))
        state_checks={}
        for name in ['foundation_trace.csv','meta.json','foundation_manifest.json']:
            original=folder/name;copied=screen/'results'/(group+'.'+name)
            if sha(original)!=sha(copied):
                raise ValueError('state/reference bytes differ from completed screen')
            state_checks[name]=sha(original)
        folds.append(dict(outer=group,train_rows=len(tr),held_rows=len(te),full_features=len(names),
            reduced_features=len(C2_COLUMNS),omitted_features=[n for n in names if n not in C2_COLUMNS],
            reduced_matches_original=True,state_reference_sha256=state_checks))
    check_ref(p);prepared(root)
    verify_files(ROOT,plan['source_config_sha256'])
    verify_files(screen/'results',json.loads((screen/'results/manifest.json').read_text()))
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out/'feature_inventory.csv',index=False)
    pd.DataFrame(by_user).to_csv(out/'train_user_features.csv',index=False)
    dump(out/'folds.json',folds)
    dump(out/'report.json',dict(schema='v3_power_representation_audit/1',additional_fits=0,folds=len(folds),
        all_reduced_columns_reproduced=True,full_feature_count=len(names_first),reduced_feature_count=len(C2_COLUMNS),
        omitted_features=[n for n in names_first if n not in C2_COLUMNS],
        protocol_sha256=sha(root/'protocol.json'),prepared_manifest_sha256=sha(root/'prepared/manifest.json'),
        screen_plan_sha256=sha(screen/'plan.json'),screen_result_manifest_sha256=sha(screen/'results/manifest.json'),
        audit_source_sha256=sha(Path(__file__)),original_state_assets_unchanged=True,
        interpretation='Variance/correlation and held range checks are descriptive, not proof of missing causal information or a feature-selection authorization.',
        next_step='Review evidence before a separately locked full-vs-reduced single-factor experiment. No automatic tuning or training.',
        deployment_qualified=False))
    dump(out/'manifest.json',{f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()})
    with zipfile.ZipFile(out/'representation_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.name!='representation_evidence.zip':z.write(f,f.name)
    print('Representation audit completed; zero fits. Review report, no candidate promoted.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--screen',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    execute(cli.parse_args())
