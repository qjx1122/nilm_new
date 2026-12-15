#!/usr/bin/env python3
"""Explicit G0/G1 foundation benchmark. Never replaces a deployment bundle.
plan freezes inputs/recipe; prepare explicitly rebuilds original group-OOF references;
run fits only fixed B1 (+ fixed Ridge control); audit verifies and writes reports.
"""
import argparse
from copy import deepcopy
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
from nilm.v3_runtime.pipeline.power_foundation import (SCHEMA,GATES,dump,sha,files_digest,
    verify_files,load_reference,foundation_gate,validate_trace)
from nilm.v3_runtime.models.direct_power import PARAMS,DirectPower


def environment():
    return dict(python=sys.version, dependencies={n:importlib.metadata.version(n)
        for n in ['numpy','pandas','scikit-learn','torch','pyyaml']})


def sources():
    paths = [*sorted((ROOT/'nilm/v3_runtime').rglob('*.py')),Path(__file__).resolve()]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def read_protocol(root):
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    if protocol['schema'] != SCHEMA or protocol['gates'] != GATES or protocol['parameters'] != PARAMS:
        raise ValueError('protocol/schema/default parameters changed; use new root')
    if sha(root/'protocol.json') != (root/'protocol.sha256').read_text().strip():
        raise ValueError('protocol hash mismatch')
    verify_files(root,protocol['recipe_files'])
    return protocol


def verify_execution(root,p):
    if p['environment'] != environment() or p['source_sha256'] != sources():
        raise ValueError('environment/source changed after plan; make a new plan/root')
    data=Path(p['data_root'])
    verify_files(data,p['raw_inputs'])


def expected_roles(p,group):
    mapping=p['site_groups']
    return sorted(u for u in mapping if mapping[u]!=group), sorted(u for u in mapping if mapping[u]==group)


def check_roles(p,group,manifest):
    tr,te=expected_roles(p,group)
    if (sorted(manifest['train_users']) != tr or sorted(manifest['held_users']) != te
            or manifest['site_groups'] != p['site_groups']):
        raise ValueError('reference roles differ from preregistered protocol')


def plan(args):
    if not args.reference_run or not args.data_root or not args.confirm_sites or not args.held_groups:
        raise ValueError('plan requires explicit reference-run/data-root/held-groups/confirm-sites')
    ref=args.reference_run.resolve()
    recipe=['runtime_base.yaml','time_filters.json','site_map.json']
    if not all((ref/n).is_file() for n in recipe):
        raise ValueError('reference-run must contain original formal runtime_base.yaml/time_filters.json/site_map.json; research ZIP is not a reference')
    base=yaml.safe_load((ref/recipe[0]).read_text(encoding='utf-8'))
    pooled=base.get('pooled',{})
    if pooled.get('power_development') or not pooled.get('group_oof',{}).get('enabled'):
        raise ValueError('original formal group-OOF recipe required; cannot substitute development/raw reference')
    if any(s.get('params',{}).get('power_independent_encoder') for s in base['models']):
        raise ValueError('independent power research recipe is not original state reference')
    if 'ridge' not in [s['name'] for s in base['models']]:
        raise ValueError('original recipe must contain fixed Ridge reference')
    site=json.loads((ref/'site_map.json').read_text(encoding='utf-8'))
    original=site['site_groups']
    available=set(original.values())
    if (len(args.exclude_groups)!=len(set(args.exclude_groups)) or not set(args.exclude_groups)<=available
            or len(args.held_groups)!=len(set(args.held_groups))):
        raise ValueError('duplicate/unknown excluded or held groups')
    mapping={u:g for u,g in original.items() if g not in args.exclude_groups}
    if len(args.held_groups)!=8 or not set(args.held_groups)<=set(mapping.values()) or len(set(mapping.values()))!=8:
        raise ValueError('foundation screen requires 8 predeclared held groups and exactly 8 active groups')
    from nilm.v3_runtime.common.isolation import verify_data
    verify_data(args.data_root)
    raw={}
    for user in mapping:
        paths=sorted(p for p in (args.data_root/'trains'/user).iterdir() if p.suffix.lower()=='.csv')
        if not paths:
            raise ValueError('missing raw user: '+user)
        for path in paths:
            raw[path.relative_to(args.data_root).as_posix()]=sha(path)
    # No directory creation until all input/role checks have passed.
    root=args.root.resolve()
    if root.exists():
        raise ValueError('plan root already exists; use a new short root')
    from nilm.v3_runtime.common.isolation import claim_output
    claim_output(root)
    for name in recipe:
        (root/name).write_bytes((ref/name).read_bytes())
    groups=len(set(mapping.values()))
    protocol=dict(schema=SCHEMA,reference_recipe=str(ref),recipe_files=files_digest(root,recipe),
        data_root=str(args.data_root.resolve()),raw_inputs=raw,site_groups=mapping,
        original_site_groups=original,excluded_users=sorted(set(original)-set(mapping)),
        held_groups=args.held_groups,parameters=PARAMS,gates=GATES,
        environment=environment(),source_sha256=sources(),
        fit_plan=dict(reference_fold_sets=8,reference_nested_fit_sets=8*groups,
                      new_b1_fits=8,new_ridge_control_fits=8,
                      note='reference nested fits train ALL original configured models; no hidden OOF reuse'),
        power_release_status='research_only',b2_enabled=False,
        original_asset_binding='recipe frozen; per-fold model assets bound after explicit G0 rebuild; historical deployed bundle NOT replaced')
    dump(root/'protocol.json',protocol)
    (root/'protocol.sha256').write_text(sha(root/'protocol.json')+'\n')
    dump(root/'meta.json',dict(power_release_status='research_only',schema=SCHEMA))
    print(json.dumps(dict(root=str(root),fit_plan=protocol['fit_plan'],excluded_users=protocol['excluded_users']),indent=2))


def prepare(args,p):
    if not args.allow_reference_refits:
        raise ValueError('prepare trains ORIGINAL state/reference models; explicit --allow-reference-refits required after reviewing fit plan')
    root=args.root.resolve()
    verify_execution(root,p)
    from nilm.v3_runtime.common.logging import setup_logging
    from nilm.v3_runtime.common.provenance import provenance
    from nilm.v3_runtime.data_io.discovery import scan_root
    from nilm.v3_runtime.pipeline.user_config import load_time_filter_config,resolve_user_config
    from nilm.v3_runtime.pooled_task import _load_user_preprocessed,_train_one_fold
    setup_logging()
    cfg=yaml.safe_load((root/'runtime_base.yaml').read_text(encoding='utf-8'))
    cfg=deepcopy(cfg)
    cfg['pooled'].update(site_groups=p['site_groups'],site_groups_confirmed=True,
        power_foundation_export=True,inner_lightweight=False,fold_cache_root=str(root/'references'))
    # Preserve original inner-lightweight setting used by the original nested algorithm.
    tcfg=load_time_filter_config(root/'time_filters.json')
    scanned={s.user_key:s for s in scan_root(Path(p['data_root'])/'trains','train') if s.ok}
    if not set(p['site_groups'])<=set(scanned):
        raise ValueError('missing/invalid users; refusing partial screen')
    pre={}
    for user in sorted(p['site_groups']):
        uc=resolve_user_config(user,tcfg)
        if cfg['pooled'].get('target_semantic') and uc.get('target_semantic')!=cfg['pooled']['target_semantic']:
            raise ValueError('target semantic mismatch: '+user)
        pre[user]=_load_user_preprocessed(user,scanned[user],uc,cfg,
            target_col_override=uc.get('target_col') or cfg['pooled']['target_col'],stage='train')
    version=provenance('V3','0.1.0','foundation_reference',[s['name'] for s in cfg['models']])
    for group in p['held_groups']:
        tr,te=expected_roles(p,group)
        _train_one_fold({u:pre[u] for u in tr+te},tr,te,cfg,root/'references','hold_'+group,version)
        m,_,_=load_reference(root/'references'/('hold_'+group))
        check_roles(p,group,m)
    print('G0 references prepared; NOT foundation acceptance. Next run fits only B1/Ridge.')


def run(args,p):
    root=args.root.resolve()
    verify_execution(root,p)
    destination=root/'results'
    if destination.exists():
        raise ValueError('results already exist; audit them, never overwrite/retry to pick a seed')
    # Preflight EVERY reference before the first new model fit.
    for group in p['held_groups']:
        m,_,_=load_reference(root/'references'/('hold_'+group))
        check_roles(p,group,m)
    destination.mkdir()
    from sklearn.linear_model import Ridge
    for group in p['held_groups']:
        folder=root/'references'/('hold_'+group)
        manifest,arrays,trace=load_reference(folder)
        before=files_digest(folder,manifest['files'])
        state_before=sha(folder/'foundation_trace.csv')
        model=DirectPower().fit(arrays['X_train'],arrays['y_train'],arrays['users_train'])
        b1=model.predict(arrays['X_held'])*trace.cap.to_numpy()
        # Fixed original Ridge output is the gate control; an extra independent
        # unweighted alpha=1 Ridge fit is diagnostic, never replaces original Ridge.
        ridge=Ridge(alpha=1.).fit(arrays['X_train'],arrays['y_train'])
        ridge_check=np.maximum(0.,ridge.predict(arrays['X_held']))*trace.cap.to_numpy()
        verify_files(folder,before)
        if sha(folder/'foundation_trace.csv')!=state_before:
            raise ValueError('original state trace mutated')
        result=trace.copy(deep=True)
        result['b1_power']=b1
        result['ridge_control_power']=ridge_check
        if not result[trace.columns].equals(trace):
            raise ValueError('power sidecar changed original state/rows')
        result[['user_key','timestamp','b1_power','ridge_control_power']].to_csv(destination/('hold_'+group+'.csv'),index=False)
        (destination/('hold_'+group+'.state.csv')).write_bytes((folder/'foundation_trace.csv').read_bytes())
        (destination/('hold_'+group+'.reference.json')).write_bytes((folder/'meta.json').read_bytes())
        dump(destination/('hold_'+group+'.json'),dict(schema=SCHEMA,group=group,
            reference_manifest=manifest,reference_manifest_sha256=sha(folder/'foundation_manifest.json'),
            state_trace_sha256=state_before,state_assets_unchanged=True,
            state_protection='read-only original full-fold trace passthrough; no standalone deployment replay',
            b1_parameters=model.parameters,weight_totals=model.weight_totals,
            train_rows=len(arrays['X_train']),held_rows=len(trace)))
    dump(destination/'manifest.json',files_digest(destination,[n.name for n in sorted(destination.iterdir())]))
    audit(args,p)


def audit(args,p):
    root=args.root.resolve()
    dest=root/'results'
    verify_files(dest,json.loads((dest/'manifest.json').read_text(encoding='utf-8')))
    frames=[]
    for group in p['held_groups']:
        receipt=json.loads((dest/('hold_'+group+'.json')).read_text(encoding='utf-8'))
        m=receipt['reference_manifest']
        check_roles(p,group,m)
        predicted=pd.read_csv(dest/('hold_'+group+'.csv'))
        copied=dest/('hold_'+group+'.state.csv')
        if sha(copied)!=receipt['state_trace_sha256'] or sha(copied)!=m['files']['foundation_trace.csv']:
            raise ValueError('portable state trace SHA changed')
        frame=pd.read_csv(copied)
        meta_path=dest/('hold_'+group+'.reference.json')
        if sha(meta_path)!=m['files']['meta.json']:
            raise ValueError('reference policy metadata SHA changed')
        validate_trace(json.loads(meta_path.read_text(encoding='utf-8')),frame)
        if (set(frame.user_key)!=set(m['held_users']) or not receipt['state_assets_unchanged']
                or not predicted[['user_key','timestamp']].equals(frame[['user_key','timestamp']])):
            raise ValueError('held/state row evidence mismatch')
        for col in ['b1_power','ridge_control_power']:
            frame[col]=predicted[col].to_numpy()
        original=root/'references'/('hold_'+group)/'foundation_trace.csv'
        if original.exists():
            verify_files(original.parent,m['files'])
            if sha(original)!=sha(copied):
                raise ValueError('local state trace changed')
        frames.append(frame)
    report=foundation_gate(pd.concat(frames,ignore_index=True),p['site_groups'])
    combined=pd.concat(frames,ignore_index=True)
    state_by_user={}
    for user,block in combined.groupby('user_key'):
        true=block.truth.to_numpy()>=block.on_threshold.to_numpy()
        pred=block.pred_state.to_numpy().astype(bool)
        tp,fp,fn,tn=(int(mask.sum()) for mask in [true&pred,~true&pred,true&~pred,~true&~pred])
        state_by_user[user]=dict(tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/max(2*tp+fp+fn,1),
            recall=tp/max(tp+fn,1),fpr=fp/max(fp+tn,1))
    report.update(state_by_user=state_by_user,
        state_scope='unchanged original formal-fold policy trace; standalone deployment not replayed',
        execution_completed=True,state_trace_unchanged=True,
        standalone_deployment_state_replayed=False,
        note='Foundation acceptance is development evidence, not deployment. No B2 or tuning.')
    dump(root/'foundation_report.json',report)
    flat=[]
    for model,users in report['per_user'].items():
        flat.extend(dict(model=model,user_key=u,**v) for u,v in users.items())
    pd.DataFrame(flat).to_csv(root/'foundation_metrics.csv',index=False)
    print(json.dumps({k:v for k,v in report.items() if k!='per_user'},indent=2))
    # Portable package excludes feature arrays/raw data/model pickle/weights.
    names=['protocol.json','protocol.sha256','foundation_report.json','foundation_metrics.csv',*p['recipe_files']]
    names += [f'results/{n.name}' for n in sorted(dest.iterdir())]
    dump(root/'upload_manifest.json',files_digest(root,names))
    with zipfile.ZipFile(root/'foundation_evidence.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in names+['upload_manifest.json']:
            archive.write(root/name,name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['plan','prepare','run','audit'],required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--reference-run',type=Path)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--held-groups',nargs='+',default=[])
    parser.add_argument('--exclude-groups',nargs='+',default=[])
    parser.add_argument('--confirm-sites',action='store_true')
    parser.add_argument('--allow-reference-refits',action='store_true')
    args=parser.parse_args()
    if args.stage=='plan':
        plan(args)
    else:
        p=read_protocol(args.root.resolve())
        {'prepare':prepare,'run':run,'audit':audit}[args.stage](args,p)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
