#!/usr/bin/env python3
"""Six fixed foundations, nested group selection. Dry-run never imports estimators."""
import argparse
import json
from pathlib import Path
import sys
import shutil
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_v3_power_minloop import protocol,check_ref,prepared
from nilm.v3_runtime.pipeline.power_foundation import sha,dump,load_reference,verify_files
from power_minloop_core import metrics,promote,C2_COLUMNS


def assets():
    paths=[ROOT/'scripts/run_v3_power_screen.py',ROOT/'scripts/v3_power_screen_models.py',
           *sorted((ROOT/'exp').glob('*/config.json'))]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def configs():
    cs=[json.loads(p.read_text()) for p in sorted((ROOT/'exp').glob('candidate_*/config.json'))]
    if len(cs)!=6 or len({c['id'] for c in cs})!=6 or any(not c['freeze_state'] for c in cs):
        raise ValueError('six unique frozen-state candidates required')
    baseline=json.loads((ROOT/'exp/baseline/config.json').read_text())
    if not baseline['freeze_state']:
        raise ValueError('baseline state must be frozen')
    expected=dict(state_f1_min=.85,power_sae_max=.3,macro_sae_reduction_min=.2,net_passes_min=2,retain_baseline_passes=True,min_nonworsening_group_fraction=.75)
    if any(c['validation']!=expected for c in cs):
        raise ValueError('threshold changes require a separately implemented protocol, not silent config override')
    return cs


def features(f):
    # prepared CSV C2 columns come from data['X']: power features are ALREADY
    # cap-normalized by the original pipeline (distinct from physical f.bus).
    # Never divide by cap again; preserve original role-resolved normalization.
    # No user ID, truth or original state output enters these features.
    x=f[C2_COLUMNS].to_numpy(float).copy()
    if not np.isfinite(x).all():
        raise ValueError('nonfinite features')
    return x


def role_checks(f,p,g):
    if f.empty or f.duplicated(['user_key','timestamp']).any():
        raise ValueError('empty/duplicate prepared rows')
    if set(f.user_key)!=set(p['site_groups']):
        raise ValueError('missing or extra users')
    if not set(f.split)<=set(['train','val','test']):
        raise ValueError('unknown split')
    for u,b in f.groupby('user_key'):
        expected={'test'} if p['site_groups'][u]==g else {'train','val'}
        if set(b.split)!=expected:
            raise ValueError('role mismatch')
    values=f[['truth','bus','cap','on_threshold']].to_numpy(float)
    if not np.isfinite(values).all() or (f.cap<=0).any() or (f.truth<0).any():
        raise ValueError('nonfinite/negative target or invalid cap')
    features(f)
    for u,b in f.groupby('user_key'):
        if not pd.DatetimeIndex(pd.to_datetime(b.timestamp)).is_unique:
            raise ValueError('duplicate time')


def load_fold(root,p,g):
    f=pd.read_csv(root/'prepared'/('hold_'+g+'.csv'),dtype={'user_key':str})
    role_checks(f,p,g)
    folder=Path(p['reference_root'])/'references'/('hold_'+g)
    _,_,trace=load_reference(folder)
    trace.user_key=trace.user_key.astype(str)
    held=f[f.split=='test']
    if not held[['user_key','timestamp']].reset_index(drop=True).equals(trace[['user_key','timestamp']].reset_index(drop=True)):
        raise ValueError('reference scored keys changed')
    if not np.allclose(held.truth,trace.truth,rtol=1e-9,atol=1e-8):
        raise ValueError('reference labels changed')
    return f,trace,folder


def distributions(f,p,g):
    result=[]
    # These distributions are diagnostic only, never used to select candidates.
    for (split,u),b in f.groupby(['split','user_key']):
        y=b.truth.to_numpy()/b.cap.to_numpy()
        result.append(dict(outer=g,split=split,user=u,rows=len(b),mean_target_cap=float(y.mean()),
            target_cap_quantiles=np.quantile(y,[0,.1,.5,.9,1]).tolist(),
            true_on_fraction=float((b.truth>=b.on_threshold).mean()),
            mean_target_exceeds_bus_points=int((b.truth>b.bus+b.cap*1e-6).sum())))
    return result


def execute(args):
    if args.dry_run and args.allow_fits:
        raise ValueError('dry-run cannot authorize fits')
    root=args.root.resolve();out=args.out.resolve()
    p=protocol(args);check_ref(p);prepared(root);cs=configs()
    forbidden=[root,Path(p['reference_root']).resolve(),Path(p['data_root']).resolve(),ROOT/'exp']
    if any(out.is_relative_to(x) for x in forbidden):
        raise ValueError('output must be outside inputs and exp')
    if args.dry_run:
        if out.exists():
            raise ValueError('fresh output required')
        dist=[];roles=[];state_baseline={}
        for g in p['held_groups']:
            f,trace,_=load_fold(root,p,g)
            dist.extend(distributions(f,p,g))
            for u,b in trace.groupby('user_key'):
                y=b.truth.to_numpy()>=b.on_threshold.to_numpy();pr=b.pred_state.to_numpy().astype(bool)
                tp=int((y&pr).sum());fp=int((~y&pr).sum());fn=int((y&~pr).sum())
                state_baseline[str(u)]=dict(f1=2*tp/max(2*tp+fp+fn,1),passed=bool(2*tp/max(2*tp+fp+fn,1)>=.85))
            train=f[f.split=='train']
            for inner in sorted(set(train.user_key.map(p['site_groups']))):
                fit=train[train.user_key.map(p['site_groups'])!=inner]
                val=train[train.user_key.map(p['site_groups'])==inner]
                if set(fit.user_key)&set(val.user_key) or len(set(fit.user_key.map(p['site_groups'])))<2:
                    raise ValueError('invalid inner groups')
                if not ((fit.truth>=fit.on_threshold).any() and (fit.truth<fit.on_threshold).any()):
                    raise ValueError('hurdle missing training classes')
                # All users must contribute at least one complete day to C05.
                for u,b in fit.groupby('user_key'):
                    valid=False
                    for _,day in b.groupby(pd.to_datetime(b.timestamp).dt.date):
                        ts=pd.DatetimeIndex(pd.to_datetime(day.timestamp)).sort_values()
                        valid |= len(ts)==96 and ts[0].hour==0 and ts[0].minute==0 and bool((np.diff(ts.asi8)==900*10**9).all())
                    if not valid:
                        raise ValueError('energy objective lacks complete training day: '+u)
                train_x=features(fit);validation_x=features(val)
                if any(float(b.truth.sum())<=1e-9 for _,b in fit.groupby('user_key')):
                    raise ValueError('zero-energy training user; SAE objective undefined for screen')
                roles.append(dict(feature_outside_training_range_fraction=((validation_x<train_x.min(axis=0)) | (validation_x>train_x.max(axis=0))).mean(axis=0).tolist(),outer=g,inner=inner,train_users=sorted(set(fit.user_key)),validation_users=sorted(set(val.user_key))))
        out.mkdir(parents=True)
        dump(out/'plan.json',dict(schema='v3_power_screen/1',root=str(root),protocol_sha256=sha(root/'protocol.json'),
            prepared_manifest_sha256=sha(root/'prepared/manifest.json'),source_config_sha256=assets(),
            candidates=cs,features=C2_COLUMNS,additional_fits=0,state_baseline=state_baseline,
            absolute_state_all_passed=all(x['passed'] for x in state_baseline.values()),
            planned_estimator_fits=sum(len({p['site_groups'][u] for u in p['site_groups'] if p['site_groups'][u]!=g})+1 for g in p['held_groups'])*7,
            state_policy='immutable original formal state trace; no state inputs or fits; not standalone replay',
            measurement_policy='instantaneous bus, no mean-bus containment gate; known three discrepancies accepted; no row deletion',
            selection='per outer: equal-user inner group OOF macro SAE; tie candidate id; no hyperparameter tuning',
            deployment_qualified=False))
        dump(out/'distributions.json',dist);dump(out/'roles.json',roles)
        print('Dry-run passed. Zero fits. Review plan/distributions before explicit run.')
        return
    if not args.allow_fits:
        raise ValueError('use --dry-run first, then explicit --allow-fits')
    plan=json.loads((out/'plan.json').read_text())
    if (plan['source_config_sha256']!=assets() or plan['protocol_sha256']!=sha(root/'protocol.json') or
        plan['prepared_manifest_sha256']!=sha(root/'prepared/manifest.json') or plan['root']!=str(root)):
        raise ValueError('frozen screen plan changed')
    dest=out/'results'
    if dest.exists():
        raise ValueError('results exist; no overwrite or selective retry')
    dest.mkdir()
    from v3_power_screen_models import PowerModel
    ledger=[];choices={};all_metrics={c['id']:{} for c in cs};selected={};baseline={};ridge={};state={}
    for g in p['held_groups']:
        f,trace,folder=load_fold(root,p,g)
        train=f[f.split=='train'].reset_index(drop=True)
        held=f[f.split=='test'].reset_index(drop=True)
        inner_scores={}
        for c in cs:
            ms={}
            for inner in sorted(set(train.user_key.map(p['site_groups']))):
                fit=train[train.user_key.map(p['site_groups'])!=inner].reset_index(drop=True)
                val=train[train.user_key.map(p['site_groups'])==inner].reset_index(drop=True)
                model=PowerModel(c).fit(features(fit),fit)
                prediction=model.predict(features(val))*val.cap.to_numpy()
                ms.update(metrics(val,prediction))
                ledger.append(dict(outer=g,inner=inner,candidate=c['id'],estimator_fits=2 if c['model']=='hurdle' else 1,
                    train_users=sorted(set(fit.user_key)),validation_users=sorted(set(val.user_key))))
            inner_scores[c['id']]=float(np.mean([v['sae'] for v in ms.values()]))
            dump(dest/(g+'.'+c['id']+'.inner.json'),ms)
        winner=min(inner_scores,key=lambda k:(inner_scores[k],k))
        choices[g]=dict(selected=winner,inner_macro_sae=inner_scores)
        dump(dest/'selection.json',choices) # Locked before any outer predictions.
        result=held[['user_key','timestamp','truth','cap']].copy()
        for c in cs:
            model=PowerModel(c).fit(features(train),train)
            pred=model.predict(features(held))*held.cap.to_numpy()
            all_metrics[c['id']].update(metrics(held,pred))
            result[c['id']]=pred
            ledger.append(dict(outer=g,inner=None,candidate=c['id'],estimator_fits=2 if c['model']=='hurdle' else 1,
                train_users=sorted(set(train.user_key)),validation_users=sorted(set(held.user_key))))
        result['selected_power']=result[winner]
        selected.update(metrics(held,result.selected_power))
        baseline.update(metrics(held,trace.baseline_power));ridge.update(metrics(held,trace.ridge_power))
        for u,b in trace.groupby('user_key'):
            y=b.truth.to_numpy()>=b.on_threshold.to_numpy();pred=b.pred_state.to_numpy().astype(bool)
            tp=int((y&pred).sum());fp=int((~y&pred).sum());fn=int((y&~pred).sum())
            state[str(u)]=dict(f1=2*tp/max(2*tp+fp+fn,1),passed=bool(2*tp/max(2*tp+fp+fn,1)>=.85))
        result.to_csv(dest/(g+'.power.csv'),index=False)
        for name in ['foundation_trace.csv','meta.json','foundation_manifest.json']:
            dst=dest/(g+'.'+name);shutil.copyfile(folder/name,dst)
            if sha(dst)!=sha(folder/name):
                raise ValueError('state asset copy changed')
    gate=promote(selected,baseline,ridge,p['site_groups'])
    gate['path_b_checks']['six_groups_nonworsening']=gate['nonworsening_groups']>=int(np.ceil(.75*len(p['held_groups'])))
    gate['path_b_checks']['three_quarters_groups_nonworsening']=gate['path_b_checks'].pop('six_groups_nonworsening')
    gate['path_b_passed']=all(gate['path_b_checks'].values())
    # Direction screen B requires the original preregistered 20%/coverage tests;
    # even all-user absolute success does not imply a large baseline improvement.
    report=dict(schema='v3_power_screen_result/1',selected=selected,baseline=baseline,ridge=ridge,
        candidates_diagnostic_only=all_metrics,state=state,gate=gate,
        clear_foundation_improvement=gate['path_b_passed'],state_trace_bytes_preserved=True,
        standalone_state_replay_verified=False,deployment_qualified=False,
        estimator_fits=sum(r['estimator_fits'] for r in ledger),
        next_step='No fine tuning unless clear_foundation_improvement; outer scores never select global candidate.')
    if report['estimator_fits']!=plan['planned_estimator_fits']:
        raise ValueError('fit budget mismatch')
    dump(dest/'report.json',report);dump(dest/'fit_ledger.json',ledger)
    check_ref(p);prepared(root)
    if assets()!=plan['source_config_sha256']:
        raise ValueError('source changed while running')
    dump(dest/'manifest.json',{x.name:sha(x) for x in dest.iterdir() if x.is_file()})
    with zipfile.ZipFile(out/'screen_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for x in [out/'plan.json',out/'roles.json',out/'distributions.json',*sorted(dest.iterdir())]:
            z.write(x,x.relative_to(out).as_posix())
    print('Screen completed; inspect report. No deployment or tuning authorization.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True,help='existing pm01 with frozen prepared data')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--dry-run',action='store_true')
    cli.add_argument('--allow-fits',action='store_true')
    execute(cli.parse_args())
