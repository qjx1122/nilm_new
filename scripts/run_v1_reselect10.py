#!/usr/bin/env python3
"""Frozen ten-user V1 development experiment. Defaults to preflight, never trains silently."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'configs/v1_reselect10.json'
CONFIG = ROOT / 'configs/time_filters_v1_reselect10.json'
BASE = ROOT / 'configs/base_universal.yaml'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def precheck(data_root, users):
    if len(users) != 10 or len(set(users)) != 10:
        raise ValueError('requires exactly ten distinct users')
    if len({u.split('_')[1] for u in users}) != 10:
        raise ValueError('duplicate candidate site IDs')
    cfg = load(CONFIG)
    errors = []
    for user in users:
        uc = {**cfg.get('_default', {}), **cfg.get(user, {})}
        threshold = uc.get('on_thr_w')
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
            errors.append(f'{user}: requires a known numeric positive on_thr_w')
        if uc.get('target_semantic') != 'CAC_P':
            errors.append(f'{user}: expected confirmed CAC_P target semantic')
        folder = data_root / 'trains' / user
        if not folder.is_dir() or not any(folder.glob('*.csv')):
            errors.append(f'{user}: missing raw CSV directory {folder}')
    return errors


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def audit(output, users, threshold):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('threshold must be finite in [0,1]')
    rows = read_rows(output / 'louo_deployed_state_summary.csv')
    if {r['user_key'] for r in rows} != set(users):
        raise ValueError('summary user coverage differs from frozen manifest')
    selected = []
    for user in users:
        fold = output / ('loo_hold_' + user)
        if not (fold / '_DONE').exists():
            raise ValueError(f'{user}: incomplete fold')
        meta = load(fold / 'meta.json')
        if meta['test_users'] != [user] or set(meta['train_users']) != set(users) - {user}:
            raise ValueError(f'{user}: incorrect holdout membership')
        chosen = [r for r in rows if r['user_key'] == user and r['split'] == 'test'
                  and r['model'] == meta['selected_model_by_validation']]
        if len(chosen) != 1:
            raise ValueError(f'{user}: expected one selected deployed test row')
        r = chosen[0]
        values = {k: float(r[k]) for k in ['f1', 'tp', 'fp', 'fn', 'tn']}
        if not all(math.isfinite(v) for v in values.values()) or any(values[k] < 0 or not values[k].is_integer() for k in ['tp','fp','fn','tn']):
            raise ValueError(f'{user}: invalid metrics')
        denominator = 2*values['tp'] + values['fp'] + values['fn']
        f1 = 2*values['tp']/denominator if denominator else 0.0
        if abs(f1-values['f1']) > 1e-8:
            raise ValueError(f'{user}: inconsistent F1/confusion matrix')
        local = [v for v in read_rows(fold/'metrics_deployed_state_by_user.csv')
                 if v['user_key'] == user and v['split'] == 'test' and v['model'] == r['model']]
        if len(local) != 1 or any(abs(float(local[0][k])-values[k]) > 1e-8 for k in values):
            raise ValueError(f'{user}: root/fold metrics differ')
        selected.append({**r, 'passed_strict': f1 > threshold})
    counts = {k: sum(float(r[k]) for r in selected) for k in ['tp', 'fp', 'fn', 'tn']}
    denominator = 2*counts['tp'] + counts['fp'] + counts['fn']
    return {'threshold_exclusive': threshold, 'passed': all(r['passed_strict'] for r in selected),
            'passed_users': sum(r['passed_strict'] for r in selected), 'expected_users': len(users),
            'macro_f1': sum(float(r['f1']) for r in selected)/len(selected),
            'micro_f1': 2*counts['tp']/denominator if denominator else 0.0,
            'confusion': counts, 'users': selected,
            'scope': 'historically_selected_development_cohort_not_independent_acceptance'}


def package(run):
    allow = {'meta.json', 'version.json', '_DONE', 'loo_state_acceptance.json',
             'reselect10_acceptance.json', 'run_summary.json', 'environment.json',
             'groups.json', 'time_filters.json', 'base_config.yaml', 'training.log'}
    files = sorted(p for p in run.rglob('*') if p.is_file() and
                   (p.name in allow or p.name.startswith(('louo_', 'metrics_')) and p.suffix in {'.csv', '.json'}))
    hashes = {p.relative_to(run).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = run/'upload_manifest.json'
    manifest.write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    destination = run.parent / (run.name + '.zip')
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
        for file in files + [manifest]:
            archive.write(file, file.relative_to(run))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['check','loo','final'], default='check')
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--output-root', type=Path, default=ROOT/'outputs/reselect10')
    parser.add_argument('--threshold', type=float, default=.9,
                        help='report-only strict acceptance threshold; does not tune model')
    parser.add_argument('--package', type=Path, help='package an existing run, including interrupted results')
    args = parser.parse_args()
    if args.package:
        print(package(args.package.resolve()))
        return 0
    users = load(MANIFEST)['users']
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        parser.error('threshold must be finite in [0,1]')
    errors = precheck(args.data_root.resolve(), users)
    for error in errors:
        print('ERROR:', error)
    if errors:
        return 1
    print('10 raw-data directories/configurations available; training loader performs full CSV validation.')
    print('Historical-result-selected development pool. Not independent generalization proof.')
    if args.stage == 'check':
        return 0
    run = args.output_root.resolve() / (time.strftime('%Y%m%d_%H%M%S') + '_' + args.stage)
    run.mkdir(parents=True, exist_ok=False)
    for source, name in [(MANIFEST,'groups.json'), (CONFIG,'time_filters.json'), (BASE,'base_config.yaml')]:
        (run/name).write_bytes(source.read_bytes())
    environment = {'python': sys.version, 'platform': platform.platform(),
                   'source_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in [ROOT/'scripts/run_pooled.py', ROOT/'scripts/run_v1_reselect10.py',
                                               ROOT/'nilm/pipeline/pooled_task.py', *sorted((ROOT/'nilm/pooled_runtime').rglob('*.py'))]}}
    environment['dependencies'] = {}
    for name in ['numpy','pandas','pyyaml','scikit-learn','torch']:
        try:
            environment['dependencies'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            environment['dependencies'][name] = None
    (run/'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    command = [sys.executable, '-X', 'utf8', str(ROOT/'scripts/run_pooled.py'), '--stage', 'train',
               '--time-filter-config', str(run/'time_filters.json'), '--base-config', str(run/'base_config.yaml'),
               '--data-root', str(args.data_root.resolve()), '--output-root', str(run/'artifacts'), '--users', *users]
    if args.stage == 'loo':
        command.append('--loo')
    print('Training started; log:', run/'training.log', flush=True)
    start = time.monotonic()
    with (run/'training.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    summary = {'stage': args.stage, 'seconds': time.monotonic()-start, 'process_exit_code': result.returncode,
               'command': command, 'users': users, 'passed': False,
               'note': 'ac77978 training still uses original internal 0.8 objective; wrapper threshold is reporting only'}
    if result.returncode == 0 and args.stage == 'loo':
        try:
            outputs = list((run/'artifacts').rglob('louo_deployed_state_summary.csv'))
            if len(outputs) != 1:
                raise ValueError('missing or ambiguous LOO output')
            report = audit(outputs[0].parent, users, args.threshold)
            (run/'reselect10_acceptance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            summary['passed'] = report['passed']
            summary['acceptance'] = report
        except Exception as exc:
            summary['audit_error'] = str(exc)
    if result.returncode == 0 and args.stage == 'final':
        try:
            metas = list((run/'artifacts').rglob('meta.json'))
            if len(metas) != 1 or set(load(metas[0])['train_users']) != set(users):
                raise ValueError('final model did not retain exactly the frozen ten-user pool')
            summary['model_bundle'] = str(metas[0].parent)
        except Exception as exc:
            summary['audit_error'] = str(exc)
    (run/'run_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Report archive:', package(run))
    if args.stage == 'final':
        print('Candidate bundle trained, not a generalization acceptance result.')
        return result.returncode or (1 if 'audit_error' in summary else 0)
    return 0 if summary['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
