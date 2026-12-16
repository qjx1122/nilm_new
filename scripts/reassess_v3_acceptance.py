#!/usr/bin/env python3
"""Apply current absolute acceptance to frozen results without reselection/refits.
Legacy reports and foundation direction gates are never overwritten.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile


def passed(value, task, policy):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return False
    if not math.isfinite(value):
        return False
    return (policy['state']['minimum_inclusive'] <= value <= 1 if task == 'state'
            else 0 <= value <= policy['power']['maximum_inclusive'])


def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


def evaluate(records, expected, task, policy):
    expected = set(expected)
    indexed = {}
    for row in records:
        indexed.setdefault(row['user_key'], []).append(row)
    metric = policy[task]['metric']
    per_user = {u: dict(passed=len(indexed.get(u, [])) == 1 and passed(indexed[u][0].get(metric), task, policy),
                        metrics=indexed[u][0] if len(indexed.get(u, [])) == 1 else None)
                for u in sorted(expected)}
    for item in per_user.values():
        if item['metrics'] is not None:
            item['metrics'] = dict(item['metrics'])
            if 'passed' in item['metrics']:
                item['metrics']['historical_passed'] = item['metrics'].pop('passed')
    return dict(passed=bool(expected) and set(indexed) == expected and all(v['passed'] for v in per_user.values()),
                passed_users=sum(v['passed'] for v in per_user.values()), expected_users=len(expected),
                coverage_complete=set(indexed) == expected and all(len(v) == 1 for v in indexed.values()), users=per_user)


def analyze(foundation, loo_paths, out, policy_path):
    if out.exists():
        raise ValueError('choose a fresh output directory; historical reports must not be overwritten')
    policy = json.loads(policy_path.read_text(encoding='utf-8'))
    if policy['schema'] != 'v3_acceptance/2' or policy['state']['metric'] != 'f1' or policy['power']['metric'] != 'sae':
        raise ValueError('unsupported acceptance policy')
    report = dict(policy=policy, policy_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),
                  inputs={}, runs={}, scope='retrospective_reporting_only', deployment_qualified=False)
    with zipfile.ZipFile(foundation) as z:
        # Bind portable evidence before using stored metrics.
        for manifest in ['upload_manifest.json','results/manifest.json']:
            prefix = 'results/' if manifest.startswith('results/') else ''
            for name, digest in json.loads(z.read(manifest)).items():
                if hashlib.sha256(z.read(prefix + name)).hexdigest() != digest:
                    raise ValueError('foundation SHA mismatch')
        old = json.loads(z.read('foundation_report.json'))
        protocol = json.loads(z.read('protocol.json'))
        expected = set(protocol['site_groups'])
        run = dict(state={}, power={}, historical_foundation_passed=old['foundation_passed'])
        state = [dict(user_key=u, **m) for u, m in old['state_by_user'].items()]
        run['state']['selected_original_state'] = evaluate(state, expected, 'state', policy)
        for name, metrics in old['per_user'].items():
            run['power'][name] = evaluate([dict(user_key=u, **m) for u, m in metrics.items()], expected, 'power', policy)
        run['state_unavailable'] = ['B1 is power-only; standalone Ridge state trace absent from this package']
        report['runs']['foundation_8groups'] = run
    for path in loo_paths:
        with zipfile.ZipFile(path) as z:
            state_names = [n for n in z.namelist() if n.endswith('/louo_deployed_state_summary.csv')]
            if len(state_names) != 1:
                raise ValueError('expected exactly one formal LOO state table: ' + str(path))
            state = [r for r in rows(z.read(state_names[0])) if r['split'] == 'test']
            # Freeze declared universe, never silently exclude failing users.
            prefix = state_names[0].rsplit('/',1)[0] + '/'
            sm = json.loads(z.read('site_map.json')) if 'site_map.json' in z.namelist() else None
            expected = set(sm['site_groups']) if sm else set(r['user_key'] for r in state)
            power = []
            for n in z.namelist():
                suffix = n[len(prefix):] if n.startswith(prefix) else ''
                if (suffix.count('/') == 1 and suffix.endswith('/metrics_calibrated_power_by_user.csv')):
                    power.extend(r for r in rows(z.read(n)) if r['split'] == 'test')
            run = dict(state={}, power={}, scope='historical_run_not_paired_with_foundation',
                       coverage_basis='site_map' if sm else 'recorded_state_users_only')
            for task, values in [('state',state), ('power',power)]:
                for model in sorted(set(r['model'] for r in values)):
                    run[task][model] = evaluate([r for r in values if r['model'] == model], expected, task, policy)
            report['runs'][path.parent.name + '/' + path.name] = run
    for path in [foundation, *loo_paths]:
        report['inputs'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    out.mkdir(parents=True)
    (out/'acceptance.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    flat = []
    for run, results in report['runs'].items():
        for task in ['state','power']:
            for model, result in results[task].items():
                flat.append(dict(run=run, task=task, model=model, passed_users=result['passed_users'],
                                 expected_users=result['expected_users'], all_passed=result['passed'], coverage_complete=result['coverage_complete']))
    with (out/'summary.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    for row in flat:
        print(row)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--foundation', type=Path, required=True)
    cli.add_argument('--loo', type=Path, nargs='*', default=[])
    cli.add_argument('--policy', type=Path, default=Path(__file__).resolve().parents[1]/'configs/v3_acceptance.json')
    cli.add_argument('--out', type=Path, required=True)
    args=cli.parse_args()
    analyze(args.foundation,args.loo,args.out,args.policy)
