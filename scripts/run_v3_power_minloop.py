#!/usr/bin/env python3
"""Fixed B1 diagnostic reproduction + C1/C2 nested screen. No state fits/loads.
Stages: plan (zero fits), prepare (zero fits), diagnose (8 B1 fits), run
(64 C1 + 64 C2 fits), audit (zero fits). Never a deployment bundle.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import yaml
from nilm.v3_runtime.pipeline.power_foundation import dump,sha,verify_files,load_reference
from power_minloop_core import C1_PARAMS,C2_COLUMNS,EnergyShare,Background,physical_counts,metrics,promote
from analyze_v3_foundation_evidence import analyze

SCHEMA = 'v3_power_minloop/1'
TOL = dict(rtol=1e-9,atol=1e-8)


def env():
    return dict(python=sys.version,dependencies={n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','torch','pyyaml']})


def sources():
    paths = [*sorted((ROOT/'nilm/v3_runtime').rglob('*.py')),
        *[ROOT/'scripts'/n for n in ['run_v3_power_minloop.py','power_minloop_core.py','analyze_v3_foundation_evidence.py']]]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def write_manifest(folder):
    files = {p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    dump(folder/'manifest.json',files)


def protocol(args):
    root = args.root.resolve()
    p = json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    if p['schema'] != SCHEMA or sha(root/'protocol.json') != (root/'protocol.sha256').read_text().strip():
        raise ValueError('protocol changed')
    if p['source_sha256'] != sources() or p['environment'] != env():
        raise ValueError('source/environment changed; no bypass; use new protocol after investigation')
    if sha(Path(p['foundation'])) != p['foundation_sha256']:
        raise ValueError('foundation evidence changed')
    return p


def check_ref(p):
    ref = Path(p['reference_root'])
    verify_files(ref,p['reference_files'])
    verify_files(Path(p['data_root']),p['raw_inputs'])
    for group in p['held_groups']:
        load_reference(ref/'references'/('hold_'+group))


def plan(args):
    if not (args.reference_root and args.foundation and args.data_root):
        raise ValueError('plan requires reference-root/foundation/data-root; candidate fits additionally require contained-target confirmation')
    root,ref = args.root.resolve(),args.reference_root.resolve()
    if root.exists() or root.is_relative_to(ref) or root.is_relative_to(args.data_root.resolve()):
        raise ValueError('choose a fresh independent root outside frozen reference')
    old = json.loads((ref/'protocol.json').read_text(encoding='utf-8'))
    if sha(ref/'protocol.json') != (ref/'protocol.sha256').read_text().strip():
        raise ValueError('original protocol SHA mismatch')
    if len(old['held_groups']) != 8 or set(old['held_groups']) != set(old['site_groups'].values()):
        raise ValueError('requires original complete 8-group preregistered screen')
    if old['environment'] != env():
        raise ValueError('original B1 environment differs; restore original environment before planning')
    for name,digest in old['source_sha256'].items():
        raw=(ROOT/name).read_bytes()
        import hashlib
        variants=[raw,raw.replace(b'\r\n',b'\n'),raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')]
        if digest not in [hashlib.sha256(v).hexdigest() for v in variants]:
            raise ValueError('original frozen algorithm source differs: '+name)
    with zipfile.ZipFile(args.foundation) as z:
        if z.read('protocol.json') != (ref/'protocol.json').read_bytes():
            raise ValueError('evidence/reference protocol mismatch')
        original_manifests = {g:json.loads(z.read('results/hold_'+g+'.json'))['reference_manifest'] for g in old['held_groups']}
    verify_files(ref,old['recipe_files'])
    verify_files(args.data_root,old['raw_inputs'])
    ref_files = {n:sha(ref/n) for n in ['protocol.json','protocol.sha256',*old['recipe_files']]}
    for group in old['held_groups']:
        folder = ref/'references'/('hold_'+group)
        m,_,_ = load_reference(folder)
        if m != original_manifests[group]:
            raise ValueError('formal reference manifest differs from evidence')
        if (set(m['train_users']) != {u for u,g in old['site_groups'].items() if g != group}
                or set(m['held_users']) != {u for u,g in old['site_groups'].items() if g == group}):
            raise ValueError('formal group roles differ')
        for name in ['foundation_manifest.json',*m['files']]:
            relative = (folder/name).relative_to(ref).as_posix()
            ref_files[relative] = sha(folder/name)
    from nilm.v3_runtime.common.isolation import claim_output
    claim_output(root)
    analyze(args.foundation,root/'original_evidence_audit')
    p = dict(schema=SCHEMA,reference_root=str(ref),foundation=str(args.foundation.resolve()),
        foundation_sha256=sha(args.foundation),data_root=str(args.data_root.resolve()),
        reference_files=ref_files,raw_inputs=old['raw_inputs'],site_groups=old['site_groups'],held_groups=old['held_groups'],
        environment=env(),source_sha256=sources(),c1_parameters=C1_PARAMS,c2_alpha=1.,
        contained_target_confirmed=bool(args.confirm_contained_target),
        physical_attestation='C1/C2 require operator confirmation that ALL targets are nonnegative subloads of their bus',
        fit_budget=dict(diagnostic_b1=8,c1=64,c2=64,state=0),candidate_selection='inner group OOF macro SAE; ties C1',
        policy=dict(f1_min_inclusive=.85,sae_max_inclusive=.30),reproduction_tolerance=TOL,
        scope='development screen, no independent deployment replay, no new blind test')
    dump(root/'protocol.json',p)
    (root/'protocol.sha256').write_text(sha(root/'protocol.json')+'\n',encoding='utf-8')
    print(json.dumps(p['fit_budget'],indent=2))


def prepare(args,p):
    root,ref = args.root.resolve(),Path(p['reference_root'])
    if (root/'prepared').exists():
        raise ValueError('prepared exists; never overwrite')
    check_ref(p)
    from nilm.v3_runtime.common.logging import setup_logging
    from nilm.v3_runtime.data_io.discovery import scan_root
    from nilm.v3_runtime.pipeline.user_config import load_time_filter_config,resolve_user_config
    from nilm.v3_runtime.pooled_task import _load_user_preprocessed,_concat_pooled
    from nilm.v3_runtime.pipeline.bus_fallback import resolve_fold_caps
    from nilm.v3_runtime.preprocess.scaling import TrainFitScaler
    setup_logging()
    cfg = yaml.safe_load((ref/'runtime_base.yaml').read_text(encoding='utf-8'))
    tcfg = load_time_filter_config(ref/'time_filters.json')
    scans = {s.user_key:s for s in scan_root(Path(p['data_root'])/'trains','train') if s.ok}
    if not set(p['site_groups']) <= set(scans):
        raise ValueError('missing training users')
    pre = {}
    for user in sorted(p['site_groups']):
        uc = resolve_user_config(user,tcfg)
        pre[user] = _load_user_preprocessed(user,scans[user],uc,cfg,
            target_col_override=uc.get('target_col') or cfg['pooled']['target_col'],stage='train')
    dest = root/'prepared'
    dest.mkdir()
    applicability = {}
    for group in p['held_groups']:
        folder = ref/'references'/('hold_'+group)
        m,a,trace = load_reference(folder)
        meta = json.loads((folder/'meta.json').read_text(encoding='utf-8'))
        if meta.get('signal_training_excluded_users'):
            raise ValueError('excluded signal users require separate preregistration')
        order = m['train_users']+m['held_users']
        pool,_ = resolve_fold_caps({u:pre[u] for u in order},m['train_users'])
        if any(pool[u]['feature_names'] != meta['feature_names'] for u in order):
            raise ValueError('original feature names changed')
        data = _concat_pooled(pool,meta['split_days_by_user'])
        x = TrainFitScaler.from_state(meta['scaler']).transform(data['X'])
        tr,te = data['split'] == 'train',data['split'] == 'test'
        for actual,expected in [(x[tr],a['X_train']),(x[te],a['X_held']),
                                 (data['y_norm'][tr,0],a['y_train'])]:
            if actual.shape != expected.shape or not np.allclose(actual,expected,**TOL):
                raise ValueError('original preprocessing reconstruction mismatch: '+group)
        if not np.array_equal(data['user'][tr],a['users_train']):
            raise ValueError('original train row order mismatch')
        keys = pd.DataFrame(dict(user_key=data['user'][te],timestamp=[t.isoformat() for t in data['index'][te]]))
        if not keys.equals(trace[['user_key','timestamp']]):
            raise ValueError('original held row keys changed')
        if not np.allclose(data['y_phys'][te,0],trace.truth,**TOL):
            raise ValueError('original held labels changed')
        frame = pd.DataFrame(dict(user_key=data['user'],timestamp=[t.isoformat() for t in data['index']],
            split=data['split'],truth=data['y_phys'][:,0],bus=data['pbus'],
            cap=[pool[u]['cap'] for u in data['user']],
            on_threshold=[pool[u]['on_thr_w'] for u in data['user']]))
        raw = pd.DataFrame(data['X'],columns=meta['feature_names'])
        frame['pf'] = raw[['pfa','pfb','pfc']].mean(axis=1)
        for name in C2_COLUMNS:
            frame[name] = raw[name].to_numpy()
        for user in set(frame.user_key):
            if not np.allclose(frame.loc[frame.user_key == user,'cap'],meta['caps'][user],**TOL):
                raise ValueError('cap changed')
        frame.to_csv(dest/('hold_'+group+'.csv'),index=False)
        np.savez_compressed(dest/('hold_'+group+'.npz'),X=x,y=data['y_norm'][:,0])
        applicability[group] = {s:physical_counts(frame[frame.split == s]) for s in ['train','val','test']}
    dump(dest/'physical_applicability.json',applicability)
    write_manifest(dest)
    check_ref(p)
    print('Prepared original train/val/held rows; zero fits. Review physical_applicability.json.')


def prepared(root):
    folder = root/'prepared'
    verify_files(folder,json.loads((folder/'manifest.json').read_text(encoding='utf-8')))
    return folder


def diagnose(args,p):
    if not args.allow_diagnostic_refits:
        raise ValueError('explicit --allow-diagnostic-refits required: 8 fixed B1 fits')
    root,ref = args.root.resolve(),Path(p['reference_root'])
    check_ref(p)
    source = prepared(root)
    dest = root/'diagnostic'
    if dest.exists():
        raise ValueError('diagnostic exists; do not rerun to choose seed')
    dest.mkdir()
    from nilm.v3_runtime.models.direct_power import DirectPower
    import joblib
    reports = {}
    # Require ALL reproduction gates to pass before C1/C2 can start.
    for group in p['held_groups']:
        f = pd.read_csv(source/('hold_'+group+'.csv'))
        with np.load(source/('hold_'+group+'.npz'),allow_pickle=False) as a:
            x,y = a['X'],a['y']
        train,held = f.split == 'train',f.split == 'test'
        model = DirectPower().fit(x[train],y[train],f.loc[train,'user_key'].to_numpy())
        hp = model.predict(x[held])*f.loc[held,'cap'].to_numpy()
        with zipfile.ZipFile(p['foundation']) as z:
            old = pd.read_csv(z.open('results/hold_'+group+'.csv'))
        if not np.allclose(hp,old.b1_power,**TOL):
            dump(dest/'reproduction_failed.json',dict(group=group,max_abs_error=float(np.max(abs(hp-old.b1_power)))))
            raise ValueError('B1 reproduction failed; stop, no candidate fits')
        predictions = []
        reports[group] = {}
        for split in ['train','val','test']:
            mask = f.split == split
            pred = model.predict(x[mask])*f.loc[mask,'cap'].to_numpy()
            reports[group][split] = metrics(f[mask],pred)
            scored=f[mask].copy()
            for user,block in scored.groupby('user_key',sort=False):
                user_mask=scored.user_key.to_numpy()==user
                user_pred=pred[user_mask]
                on=block.truth.to_numpy()>=block.on_threshold.to_numpy()
                for band,band_mask in [('true_on',on),('true_off',~on)]:
                    if band_mask.any():
                        reports[group][split][user][band]=metrics(block.iloc[np.flatnonzero(band_mask)],user_pred[band_mask])[user]
            rows = f.loc[mask,['user_key','timestamp','split','truth','cap']].copy()
            rows['pred_power'] = pred
            predictions.append(rows)
        pd.concat(predictions).to_csv(dest/('hold_'+group+'.csv'),index=False)
        joblib.dump(model,dest/('hold_'+group+'.joblib'))
    dump(dest/'report.json',dict(all_b1_held_reproduced=True,additional_fits=8,per_fold=reports,
        caution='same-user val differs from unseen group; no causal underfit/overfit verdict is automatic'))
    write_manifest(dest)
    check_ref(p)
    print('B1 reproduced on all folds; training/date validation evidence saved. No candidate promoted.')


def run(args,p):
    if not args.allow_candidate_fits:
        raise ValueError('explicit --allow-candidate-fits required: up to 128 power fits')
    if not p.get('contained_target_confirmed',False):
        raise ValueError('C1/C2 not authorized: contained-target confirmation absent from frozen plan; diagnostic-only run')
    root,ref = args.root.resolve(),Path(p['reference_root'])
    check_ref(p)
    source = prepared(root)
    verify_files(root/'diagnostic',json.loads((root/'diagnostic/manifest.json').read_text()))
    if not json.loads((root/'diagnostic/report.json').read_text())['all_b1_held_reproduced']:
        raise ValueError('B1 reproduction gate not met')
    dest = root/'results'
    if dest.exists():
        raise ValueError('results exist; audit only; never overwrite')
    # Fixed, declared physical prerequisite, no label-dependent candidate routing.
    physical = json.loads((source/'physical_applicability.json').read_text())
    for g,parts in physical.items():
        for split,counts in parts.items():
            if any(counts[k] for k in ['target_exceeds_bus','negative_target','negative_bus']):
                raise ValueError('physical prerequisite failed on '+g+'/'+split+'; stop both candidates, no user deletion')
    # C1 sample coverage must succeed for every inner role BEFORE candidate fitting.
    from power_minloop_core import complete_days
    for group in p['held_groups']:
        f = pd.read_csv(source/('hold_'+group+'.csv'))
        train = f[f.split == 'train']
        groups = sorted({p['site_groups'][u] for u in train.user_key})
        for inner in groups:
            complete_days(train[train.user_key.map(p['site_groups']) != inner])
    dest.mkdir()
    import joblib
    ledger,choices = [],{}
    for group in p['held_groups']:
        f = pd.read_csv(source/('hold_'+group+'.csv'))
        train = f[f.split == 'train']
        held = f[f.split == 'test']
        group_ids = train.user_key.map(p['site_groups'])
        scores = {}
        for name,kind in [('C1',EnergyShare),('C2',Background)]:
            inner_scores = {}
            for inner in sorted(set(group_ids)):
                fit,validation = train[group_ids != inner],train[group_ids == inner]
                model = kind().fit(fit)
                pred = model.predict(validation.drop(columns='truth'))
                inner_scores.update(metrics(validation,pred))
                ledger.append(dict(outer=group,candidate=name,inner=inner,train_users=sorted(set(fit.user_key)),held_users=sorted(set(validation.user_key))))
            scores[name] = float(np.mean([v['sae'] for v in inner_scores.values()]))
            dump(dest/('hold_'+group+'.'+name+'.inner.json'),inner_scores)
        winner = min(scores,key=lambda name:(scores[name],name))
        choices[group] = dict(selected=winner,inner_macro_sae=scores)
        # Winner is locked before ANY outer candidate predictions/metrics.
        dump(dest/'selection.json',choices)
        result = held[['user_key','timestamp']].copy()
        for name,kind in [('C1',EnergyShare),('C2',Background)]:
            model = kind().fit(train)
            result[name] = model.predict(held.drop(columns='truth'))
            joblib.dump(model,dest/('hold_'+group+'.'+name+'.joblib'))
            ledger.append(dict(outer=group,candidate=name,inner=None,train_users=sorted(set(train.user_key)),held_users=sorted(set(held.user_key))))
        result['selected_power'] = result[winner]
        result.to_csv(dest/('hold_'+group+'.csv'),index=False)
        # Preserve exact original state trace and metadata bytes as portable evidence.
        folder = ref/'references'/('hold_'+group)
        for src,suffix in [('foundation_trace.csv','.state.csv'),('meta.json','.reference.json'),('foundation_manifest.json','.reference_manifest.json')]:
            (dest/('hold_'+group+suffix)).write_bytes((folder/src).read_bytes())
    dump(dest/'fit_ledger.json',ledger)
    write_manifest(dest)
    check_ref(p)
    audit(args,p)


def audit(args,p):
    root = args.root.resolve()
    dest = root/'results'
    check_ref(p)
    verify_files(dest,json.loads((dest/'manifest.json').read_text()))
    from nilm.v3_runtime.pipeline.power_foundation import validate_trace
    ledger=json.loads((dest/'fit_ledger.json').read_text())
    if len(ledger) != 128:
        raise ValueError('fit budget/ledger mismatch')
    for group in p['held_groups']:
        outer_train={u for u,g in p['site_groups'].items() if g != group}
        outer_test=set(p['site_groups'])-outer_train
        for candidate in ['C1','C2']:
            records=[r for r in ledger if r['outer']==group and r['candidate']==candidate]
            expected_inner={p['site_groups'][u] for u in outer_train} | {None}
            if len(records)!=8 or {r['inner'] for r in records}!=expected_inner:
                raise ValueError('nested group ledger incomplete')
            for record in records:
                inner=record['inner']
                fit=outer_train if inner is None else {u for u in outer_train if p['site_groups'][u]!=inner}
                test=outer_test if inner is None else outer_train-fit
                if set(record['train_users'])!=fit or set(record['held_users'])!=test:
                    raise ValueError('inner/outer role leakage')
    frames=[]
    choices=json.loads((dest/'selection.json').read_text())
    for group in p['held_groups']:
        stem = dest/('hold_'+group)
        m = json.loads(Path(str(stem)+'.reference_manifest.json').read_text())
        original_folder=Path(p['reference_root'])/'references'/('hold_'+group)
        if m != json.loads((original_folder/'foundation_manifest.json').read_text(encoding='utf-8')):
            raise ValueError('copied reference manifest differs from frozen original')
        state_path=Path(str(stem)+'.state.csv')
        if sha(state_path) != m['files']['foundation_trace.csv'] or sha(Path(str(stem)+'.reference.json')) != m['files']['meta.json']:
            raise ValueError('original state trace or policy changed')
        trace = pd.read_csv(state_path)
        validate_trace(json.loads(Path(str(stem)+'.reference.json').read_text()),trace)
        pred = pd.read_csv(Path(str(stem)+'.csv'))
        if not pred[['user_key','timestamp']].equals(trace[['user_key','timestamp']]):
            raise ValueError('candidate coverage changed')
        selection=choices[group]
        for name in ['C1','C2']:
            inner=json.loads((dest/('hold_'+group+'.'+name+'.inner.json')).read_text())
            if set(inner)!={u for u,g in p['site_groups'].items() if g!=group}:
                raise ValueError('inner scoring coverage mismatch')
            if not np.isclose(selection['inner_macro_sae'][name],np.mean([v['sae'] for v in inner.values()]),rtol=1e-12,atol=1e-12):
                raise ValueError('inner selection score mismatch')
        if selection['selected'] != min(selection['inner_macro_sae'],key=lambda n:(selection['inner_macro_sae'][n],n)):
            raise ValueError('inner selection changed')
        if not np.array_equal(pred.selected_power,pred[selection['selected']]):
            raise ValueError('selected prediction mismatch')
        for col in ['C1','C2','selected_power']:
            trace[col]=pred[col].to_numpy()
        frames.append(trace)
    full=pd.concat(frames,ignore_index=True)
    if full.duplicated(['user_key','timestamp']).any() or set(full.user_key)!=set(p['site_groups']):
        raise ValueError('scoring user coverage mismatch')
    results={name:metrics(full,full[col]) for name,col in [('baseline','baseline_power'),('ridge','ridge_power'),('C1','C1'),('C2','C2'),('selected','selected_power')]}
    gates={name:promote(results[name],results['baseline'],results['ridge'],p['site_groups']) for name in ['C1','C2','selected']}
    state_metrics={}
    for user,part in full.groupby('user_key'):
        truth=part.truth.to_numpy()>=part.on_threshold.to_numpy()
        state=part.pred_state.to_numpy().astype(bool)
        tp,fp,fn=(int(v.sum()) for v in [truth&state,~truth&state,truth&~state])
        f1=2*tp/max(2*tp+fp+fn,1)
        state_metrics[user]=dict(f1=f1,passed=f1>=.85,tp=tp,fp=fp,fn=fn)
    selected_gate=gates['selected']
    report=dict(schema=SCHEMA,per_user=results,gates=gates,state_by_user=state_metrics,
        selected_power_foundation_passed=selected_gate['path_a_all_users_sae_passed'] or selected_gate['path_b_passed'],
        state_trace_unchanged=True,
        state_scope='original formal-fold trace; standalone deployment NOT replayed',
        deployment_qualified=False,power_release_status='research_only',
        note='C1/C2 individual outer scores descriptive only; selected uses inner SAE. Existing users are not a new blind test.')
    dump(root/'report.json',report)
    flat=[]
    for model,users in results.items():
        flat.extend(dict(model=model,user_key=user,**values) for user,values in users.items())
    pd.DataFrame(flat).to_csv(root/'metrics.csv',index=False)
    # Models, feature matrices, raw CSV and per-point training data stay local.
    names=['protocol.json','protocol.sha256','report.json','metrics.csv','diagnostic/report.json','prepared/physical_applicability.json']
    names += [x.relative_to(root).as_posix() for x in sorted(dest.iterdir()) if x.is_file() and x.suffix != '.joblib']
    dump(root/'upload_manifest.json',{n:sha(root/n) for n in names})
    with zipfile.ZipFile(root/'minloop_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in names+['upload_manifest.json']:
            z.write(root/name,name)
    print(json.dumps(dict(gates=gates,state_trace_unchanged=True,deployment_qualified=False),indent=2))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage',choices=['plan','prepare','diagnose','run','audit'],required=True)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--reference-root',type=Path)
    cli.add_argument('--foundation',type=Path)
    cli.add_argument('--data-root',type=Path)
    cli.add_argument('--confirm-contained-target',action='store_true')
    cli.add_argument('--allow-diagnostic-refits',action='store_true')
    cli.add_argument('--allow-candidate-fits',action='store_true')
    args=cli.parse_args()
    if args.stage == 'plan':
        plan(args)
    else:
        p=protocol(args)
        {'prepare':prepare,'diagnose':diagnose,'run':run,'audit':audit}[args.stage](args,p)


if __name__ == '__main__':
    main()
