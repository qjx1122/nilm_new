#!/usr/bin/env python3
"""V3 confirmed-site outer LOO + real inner group refits. No outer-test policy tuning."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from nilm.v3_runtime.pipeline.group_oof import group_folds, separate_acceptance


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def package(run, include_oof=False):
    allowed = {'meta.json','version.json','_DONE','frozen_policy.json','separate_acceptance.json',
               'loo_state_acceptance.json','baseline_separate_acceptance.json','run_summary.json','environment.json','site_map.json',
               'runtime_base.yaml','time_filters.json','training.log','timing.jsonl','transformer_adapter_training.json',
               'training_group_selection.json','state_reference_predictions.csv','transformer_fit_identity.json','transformer_pretraining_snapshot.json',
               'development_summary.json','development_manifest.json','development_metrics_by_user.csv','development_scope.json','input_manifest.json'}
    files = sorted(p for p in run.rglob('*') if p.is_file() and
                   (p.name in allowed or (include_oof and p.name in {'oof_predictions.csv', 'development_predictions.csv'}) or p.name.startswith(('louo_','metrics_')) and p.suffix in {'.csv','.json'}))
    hashes = {p.relative_to(run).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = run/'upload_manifest.json'
    manifest.write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    dest = run.parent/(run.name+'.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in files+[manifest]:archive.write(p,p.relative_to(run))
    return dest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['check','loo','final'],default='check')
    parser.add_argument('--inner-split-strategy', choices=['auto','time','stratified_by_state','stratified_by_level'],
                        help='Override only in-fold training-user day strategy; held groups remain all test')
    parser.add_argument('--site-map',type=Path,default=ROOT/'configs/v3_11_site_groups.json')
    parser.add_argument('--confirm-sites',action='store_true',help='Explicit operator attestation AFTER physical-site/bus verification')
    parser.add_argument('--data-root',type=Path,default=ROOT/'data_v3')
    parser.add_argument('--output-root',type=Path,default=ROOT/'outputs_v3/group_oof')
    parser.add_argument('--power-profile', choices=['legacy','epoch0','safe','robust','energy','cap_mse','norm_huber','joint_energy','conditional_residual','independent_encoder'], default='legacy',
                        help='Explicit V3-only power ablation; see V3_DUAL_ADAPTER_GUIDE')
    parser.add_argument('--include-oof', action='store_true', help='Include potentially large pointwise OOF caches in ZIP')
    parser.add_argument('--plan-only', action='store_true', help='Validate inputs and display fit plan without training/output creation')
    parser.add_argument('--development', choices=['d0','d1','d2'], help='Research only: 1 / selected / all single-level group fits')
    parser.add_argument('--dev-groups', nargs='+', default=[], help='Explicit site GROUP IDs for d0/d1, chosen before results')
    parser.add_argument('--reserved-groups', nargs='+', default=[], help='Exclude these site groups completely from development loading/training')
    parser.add_argument('--pretraining-snapshot-root', type=Path, help='Private local shared pretraining cache; research only')
    parser.add_argument('--pretraining-snapshot-mode', choices=['write','read'], help='off writes once; candidates must read, never retrain on miss')
    parser.add_argument('--training-selection-groups', nargs='+', default=[], help='Predeclared groups ONLY from every outer training pool; selects off vs bounded residual')
    parser.add_argument('--residual-condition', choices=['full','latent_only'], default=None,
                        help='Research-only condition ablation; latent_only masks raw/base shortcuts, fixed budgets required')
    parser.add_argument('--selection-epochs', nargs='+', type=int, default=[], help='Predeclared fixed residual budgets, selected ONLY on internal training-pool held groups')
    parser.add_argument('--no-adapters',action='store_true',help='V3-private architecture ablation, same OOF protocol')
    parser.add_argument('--baseline',action='store_true',help='Same outer site groups, legacy in-user policy selection, no inner refits')
    parser.add_argument('--ridge-smoke',action='store_true',help='Infrastructure experiment ONLY, excludes Transformer')
    parser.add_argument('--resume',type=Path,help='Resume an existing run; use the same stage/options/data root')
    parser.add_argument('--full-inner',action='store_true',help='Retain legacy inner diagnostics for equivalence checks')
    parser.add_argument('--package',type=Path,help='Package an existing or interrupted run (no raw OOF cache/weights)')
    args=parser.parse_args()
    if args.package:
        print(package(args.package.resolve(), args.include_oof));return 0
    if args.residual_condition is not None:
        if (args.power_profile != 'conditional_residual' or not args.training_selection_groups
                or not args.selection_epochs or not args.development or args.stage != 'loo'
                or args.resume or args.no_adapters or args.baseline or args.ridge_smoke):
            parser.error('residual condition requires new fixed-budget conditional_residual selection development LOO')
    if args.selection_epochs:
        from nilm.v3_runtime.pipeline.training_group_selection import checkpoint_candidates
        try:
            checkpoint_candidates(args.selection_epochs)
        except ValueError as exc:
            parser.error(str(exc))
        if not args.training_selection_groups:
            parser.error('selection epochs require --training-selection-groups')
    if args.power_profile == 'independent_encoder' and (not args.selection_epochs or not args.training_selection_groups):
        parser.error('independent_encoder requires training-pool selection and fixed epochs')
    if args.training_selection_groups:
        if args.power_profile not in {'conditional_residual','independent_encoder'} or not args.development or args.stage != 'loo' or args.resume or args.no_adapters or args.pretraining_snapshot_mode or args.pretraining_snapshot_root:
            parser.error('training group selection requires new bounded-power development LOO; no resume/no-adapters/external snapshot flags')
    if args.power_profile in {'conditional_residual','independent_encoder'} and args.stage != 'check' and not args.training_selection_groups:
        parser.error('conditional_residual requires --training-selection-groups in research mode')
    if bool(args.pretraining_snapshot_root) != bool(args.pretraining_snapshot_mode):
        parser.error('snapshot root and mode must be supplied together')
    if args.pretraining_snapshot_mode:
        if not args.development or args.stage != 'loo' or args.resume:
            parser.error('snapshots require a new development LOO run')
        if (args.pretraining_snapshot_mode == 'write') != args.no_adapters:
            parser.error('snapshot write requires --no-adapters; read requires adapters')
    if (args.dev_groups or args.reserved_groups) and not args.development:
        parser.error('dev/reserved groups require --development')
    if args.development and (args.stage != 'loo' or args.power_profile == 'legacy' or args.baseline or args.ridge_smoke or args.full_inner):
        parser.error('development requires --stage loo and a non-legacy power profile; no baseline/ridge-smoke/full-inner')
    if args.power_profile != 'legacy' and args.baseline:
        parser.error('power profiles require nested group OOF, not --baseline')
    profile_file = 'base_v3_group_oof.yaml' if args.power_profile == 'legacy' else f'base_v3_power_{args.power_profile}.yaml'
    base=yaml.safe_load((ROOT/'configs'/profile_file).read_text(encoding='utf-8'))
    if args.selection_epochs:
        p = next(s['params'] for s in base['models'] if s['name']=='transformer')
        if max(args.selection_epochs) > int(p.get('adapter_epochs', 30)):
            parser.error('selection epochs exceed adapter_epochs')
    if args.residual_condition is not None:
        next(s['params'] for s in base['models'] if s['name']=='transformer')['power_residual_condition'] = args.residual_condition
    from nilm.v3_runtime.common.isolation import verify_data, claim_output
    verify_data(args.data_root)
    if args.stage != "check" and not args.plan_only:claim_output(args.output_root)
    site=load(args.site_map)
    confirmed=site.get('confirmed') is True or args.confirm_sites
    errors=[]
    if not confirmed:errors.append('Site mapping is NOT physically verified. Check 712/828, then explicitly confirm it.')
    try:
        folds=group_folds(site['users'],site['site_groups'],confirmed)
        if len(folds)<3:errors.append('Need >=3 groups for nested leave-group-out')
    except ValueError as exc:
        errors.append(str(exc));folds=[]
    tf_path=ROOT/'configs/time_filters_v3_group11.json'
    tf=load(tf_path)
    if {u for u in tf if not u.startswith('_')}!=set(site['users']):errors.append('Time-filter users differ from site map')
    for user in site['users']:
        uc={**tf.get('_default',{}),**tf.get(user,{})}
        if uc.get('target_semantic')!='CAC_P':errors.append(f'{user}: wrong target semantic')
        if not isinstance(uc.get('on_thr_w'),(int,float)):errors.append(f'{user}: known numeric on_thr_w required')
        folder=args.data_root/'trains'/user
        if not folder.is_dir() or not any(folder.glob('*.csv')):errors.append(f'{user}: missing raw CSVs in {folder}')
    for error in errors:print('ERROR:',error)
    if errors:return 1
    if args.development:
        from nilm.v3_runtime.pipeline.power_development import development_folds
        groups = set(site['site_groups'].values())
        if len(args.reserved_groups) != len(set(args.reserved_groups)) or set(args.reserved_groups)-groups:
            parser.error('duplicate or unknown reserved groups')
        active = [u for u in site['users'] if site['site_groups'][u] not in args.reserved_groups]
        site = {**site, 'users': active, 'site_groups': {u: site['site_groups'][u] for u in active}}
        try:
            dev_folds = development_folds(active, site['site_groups'], confirmed, args.development, args.dev_groups)
        except ValueError as exc:
            parser.error(str(exc))
        if args.training_selection_groups:
            from nilm.v3_runtime.pipeline.training_group_selection import selection_plan
            try:
                for tr, te, tag in dev_folds:
                    selection_plan(tr, te, site['site_groups'], args.training_selection_groups)
            except ValueError as exc:
                parser.error(str(exc))
            print('Training-pool selection fit sets (maximum):', len(dev_folds)*(len(args.training_selection_groups)*(1+len(args.selection_epochs or [0]))+2))
            print('Candidate choice uses internal held groups only; outer labels are diagnostic, NOT selection.')
        print('Independent power Encoder:', next(s['params'] for s in base['models'] if s['name']=='transformer').get('power_independent_encoder', False))
        print('Residual condition:', next(s['params'] for s in base['models'] if s['name']=='transformer').get('power_residual_condition', 'full'))
        print('RESEARCH ONLY; no deployment qualification. Expected fit sets:', len(dev_folds))
    print('confirmed active groups:',len(set(site['site_groups'].values())),'users:',len(site['users']))
    print('Expected LOO fit sets:',len(dev_folds) if args.development else len(folds) if args.baseline else sum(len(set(site['site_groups'][u] for u in tr))+1 for tr,te,g in folds))
    print('Each fit set trains all configured models; predictions/candidate thresholds are cached, not retrained.')
    if args.stage=='check' or args.plan_only:return 0
    run=args.resume.resolve() if args.resume else args.output_root.resolve()/(time.strftime('%Y%m%d_%H%M%S')+'_'+args.stage+('_ridge_smoke' if args.ridge_smoke else '')+('_baseline' if args.baseline else '')+'_'+args.power_profile+('_no_adapters' if args.no_adapters else '')+('_dev_'+args.development if args.development else ''))
    if args.resume and not (run/"runtime_base.yaml").is_file():
        parser.error("resume directory has no runtime_base.yaml")
    run.mkdir(parents=True,exist_ok=bool(args.resume))
    if args.no_adapters:
        for spec in base['models']:
            if spec['name']=='transformer':spec['params']['adapters_enabled']=False
    if args.pretraining_snapshot_mode:
        for spec in base['models']:
            if spec['name'] == 'transformer':
                spec['params'].update(pretraining_snapshot_mode=args.pretraining_snapshot_mode,
                    pretraining_snapshot_root=str(args.pretraining_snapshot_root.resolve()))
    if args.inner_split_strategy:
        base['pooled']['inner_split_strategy_override'] = args.inner_split_strategy
    base['pooled'].update(site_groups=site['site_groups'],site_groups_confirmed=True)
    base['pooled']['fold_cache_root']=str(run/'artifacts'/'folds')
    base['pooled']['execution_stage']=args.stage
    base['pooled']['execution_data_root']=str(args.data_root.resolve())
    base['pooled']['group_oof']['inner_lightweight']=not args.full_inner
    if args.baseline:base['pooled']['group_oof']['enabled']=False
    if args.development:
        base['pooled']['group_oof']['enabled'] = False
        base['pooled']['power_development'] = dict(mode=args.development, held_groups=args.dev_groups, reserved_groups=args.reserved_groups)
        if args.training_selection_groups:
            base['pooled']['power_development']['training_selection_groups'] = args.training_selection_groups
            if args.selection_epochs:
                base['pooled']['power_development']['selection_epochs'] = args.selection_epochs
    if args.ridge_smoke:base['models']=[m for m in base['models'] if m['name']=='ridge']
    if args.resume:
        previous=yaml.safe_load((run/'runtime_base.yaml').read_text(encoding='utf-8'))
        if previous != base:
            parser.error('resume configuration differs; use a new run')
    (run/'runtime_base.yaml').write_text(yaml.safe_dump(base,sort_keys=False,allow_unicode=True),encoding='utf-8')
    if args.resume and (run/'time_filters.json').read_bytes()!=tf_path.read_bytes():
        parser.error('time filters changed; use a new run')
    (run/'time_filters.json').write_bytes(tf_path.read_bytes())
    site={**site,'confirmed':True,'confirmation_source':'operator_cli_attestation' if args.confirm_sites else 'site_map_file'}
    (run/'site_map.json').write_text(json.dumps(site,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.development:
        inputs = {}
        for user in site['users']:
            for file in sorted((args.data_root/'trains'/user).glob('*.csv')):
                h = hashlib.sha256()
                with file.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024*1024), b''):
                        h.update(chunk)
                inputs[file.relative_to(args.data_root).as_posix()] = h.hexdigest()
        record = dict(users=site['users'], development=base['pooled']['power_development'], files=inputs)
        if args.resume and load(run/'input_manifest.json') != record:
            parser.error('development inputs changed; use a new run')
        (run/'input_manifest.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    sources=[ROOT/'nilm/common/power_level_split.py', ROOT/'nilm/analysis/power_levels.py', ROOT/'nilm/v3_runtime/pooled_task.py',ROOT/'scripts/run_v3_group_oof.py',ROOT/'scripts/run_v3_pooled.py',*sorted((ROOT/'nilm/v3_runtime').rglob('*.py'))]
    env={'python':sys.version,'platform':platform.platform(),
         'source_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},'dependencies':{}}
    for name in ['numpy','pandas','scikit-learn','torch','pyyaml']:
        try:env['dependencies'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:env['dependencies'][name]=None
    if args.resume and load(run/'environment.json').get('source_sha256') != env['source_sha256']:
        parser.error('source changed; use a fresh run instead of resuming')
    (run/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    command=[sys.executable,'-X','utf8',str(ROOT/'scripts/run_v3_pooled.py'),'--stage','train',
             '--base-config',str(run/'runtime_base.yaml'),'--time-filter-config',str(run/'time_filters.json'),
             '--data-root',str(args.data_root.resolve()),'--output-root',str(run/'artifacts'),'--users',*site['users']]
    if args.stage=='loo':command.append('--loo')
    started=time.monotonic()
    print('Training log:',run/'training.log',flush=True)
    with (run/'training.log').open('a' if args.resume else 'w',encoding='utf-8') as log:
        result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    summary={'command':command,'seconds':time.monotonic()-started,'process_exit_code':result.returncode,
             'stage':args.stage,'ridge_smoke':args.ridge_smoke,'baseline':args.baseline,'power_profile':args.power_profile,'passed':False}
    if args.development:
        summary.update(evaluation_scope='development', power_release_status='research_only',
                       development=args.development, execution_completed=result.returncode==0)
    if result.returncode==0 and args.stage=='loo' and not args.development:
        files=list((run/'artifacts').rglob('separate_acceptance.json'))
        if len(files)==1:
            report=load(files[0]);summary['acceptance']=report
            summary['passed']=report['state']['passed'] and report['power']['passed']
        elif args.baseline:
            try:
                import pandas as pd
                roots=list((run/'artifacts').rglob('louo_deployed_state_summary.csv'))
                if len(roots)!=1:raise ValueError('missing/ambiguous baseline group summary')
                state_rows=[];power_rows=[]
                for fold in roots[0].parent.glob('loo_site_*'):
                    meta=load(fold/'meta.json');model=meta['selected_model_by_validation']
                    states=pd.read_csv(fold/'metrics_deployed_state_by_user.csv')
                    powers=pd.read_csv(fold/'metrics_power_fusion_by_user.csv')
                    for user in meta['test_users']:
                        state=states[(states.user_key==user)&(states.model==model)&(states['split']=='test')]
                        power=powers[(powers.user_key==user)&(powers.model==model)&(powers['split']=='test')&(powers.variant=='state_probability_soft_fusion')]
                        if len(state)!=1 or len(power)!=1:raise ValueError('incomplete baseline fold')
                        state_rows.append(state.iloc[0].to_dict())
                        power=power.iloc[0].to_dict()
                        power.update(relative_mae=float(power['mae'])/float(meta['caps'][user]),variant='baseline_fused_power')
                        power_rows.append(power)
                report=separate_acceptance(state_rows,power_rows,site['users'],base['pooled']['group_oof'])
                (run/'baseline_separate_acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
                summary['acceptance']=report
                summary['passed']=report['state']['passed'] and report['power']['passed']
            except Exception as exc:summary['error']=str(exc)
        else:summary['error']='missing or ambiguous separate acceptance report'
    (run/'run_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Upload report archive:',package(run, args.include_oof))
    if args.development:
        print('Research execution only: NOT acceptance; no deployable model weights.')
        return result.returncode
    if args.stage=='final':
        print('Final candidate trained; NOT independent generalization acceptance.')
        return result.returncode
    return 0 if summary['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
