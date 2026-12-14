#!/usr/bin/env python3
"""Read-only ZIP metric/provenance audit; no training, inference or pickle loading."""
import argparse
import csv
import hashlib
import io
import json
import statistics
import zipfile
from pathlib import Path


def analyze(root):
    runs = {}
    for path in sorted(root.rglob('*.zip')):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            def read_json(name):
                return json.loads(archive.read(name))
            summary = read_json('run_summary.json')
            manifest = read_json('upload_manifest.json')
            bad = [n for n, digest in manifest.items() if n not in names or
                   hashlib.sha256(archive.read(n)).hexdigest() != digest]
            metas = {n: read_json(n) for n in names if n.endswith('/meta.json')}
            outer = {n: m for n, m in metas.items() if '/inner_oof/' not in n}
            lineage_errors = []
            for name, meta in outer.items():
                train, test = set(meta['train_users']), set(meta['test_users'])
                if train & test:
                    lineage_errors.append(name + ': train/test overlap')
                for refit in (meta.get('group_oof_policy') or {}).get('refits', []):
                    itrain, itest = set(refit['train_users']), set(refit['test_users'])
                    if itrain & itest or (itrain | itest) - train or (itrain | itest) & test:
                        lineage_errors.append(name + ': inner refit overlap/outside outer training')
            ledger = [read_json(n) for n in names if n.endswith('transformer_adapter_training.json')
                      and '/models/' not in n]
            state = power = None
            acceptance = next((n for n in names if n.endswith('/separate_acceptance.json')), None)
            if acceptance:
                acc = read_json(acceptance)
                state = {r['user_key']: r['metrics'] for r in acc['state']['users']}
                power = {r['user_key']: r['metrics'] for r in acc['power']['users']}
                for r in state.values():
                    r['fpr_recomputed'] = r['fp'] / (r['fp'] + r['tn']) if r['fp'] + r['tn'] else None
            final = []
            if summary['stage'] == 'final':
                for meta in outer.values():
                    group = meta['group_oof_policy']
                    final.append(dict(
                        train_users=meta['train_users'], test_users=meta['test_users'],
                        state_model=meta['selected_model_by_validation'],
                        power_model=meta['selected_power_model_by_validation'],
                        state_policy=group['state_by_model'][group['selected_state_model']]['policy'],
                        state_constraints={k: v['constraints_satisfied'] for k, v in group['state_by_model'].items()},
                        oof_power_mean_relative_mae={k: statistics.mean(v['relative_mae'] for v in p['identity_per_user'].values())
                                                     for k, p in group['power_by_model'].items()},
                        provenance=meta['provenance']))
            runs[path.relative_to(root).as_posix()] = dict(
                seconds=summary['seconds'], process_exit_code=summary['process_exit_code'],
                passed=summary['passed'], manifest_files=len(manifest), manifest_bad=bad,
                outer_models=len(outer), inner_meta_count=len(metas)-len(outer), lineage_errors=lineage_errors,
                environment={k: v for k, v in read_json('environment.json').items() if k != 'source_sha256'},
                pkl_count=sum(n.endswith('.pkl') for n in names),
                oof_prediction_csv_count=sum(n.endswith('oof_predictions.csv') for n in names),
                adapter_fit_count=len(ledger),
                adapter_freeze_ok=all(m['backbone_before'] == m['backbone_after'] and
                    all(t['backbone_unchanged'] and t['other_task_unchanged'] for t in m['tasks'].values()) for m in ledger),
                state=state, power=power, final=final)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('output_tmp/PC-Home'))
    parser.add_argument('--out', type=Path, default=Path('reports/PC_Home_V1_V3'))
    args = parser.parse_args()
    runs = analyze(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'audit.json').write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding='utf-8')
    chosen = {k: next(v for n, v in runs.items() if pattern in n) for k, pattern in
              [('V1', '20261208_124741'), ('V3A', '20261212_071656'), ('V3B', '20261212_001927')]}
    rows = []
    for user in sorted(chosen['V1']['state']):
        row = dict(user_key=user)
        for key, run in chosen.items():
            s, p = run['state'][user], run['power'][user]
            for metric in ['f1', 'recall', 'fpr_recomputed', 'fp', 'fn', 'state_path', 'decision_thr_w']:
                row[key + '_' + metric] = s[metric]
            for metric in ['relative_mae', 'sae', 'r2', 'model']:
                row[key + '_power_' + metric] = p[metric]
            row[key + '_state_pass'] = s['f1'] > .9 and s['recall'] >= .85 and s['fpr_recomputed'] <= .1
            row[key + '_power_pass'] = p['relative_mae'] <= .1 and p['sae'] <= .3 and p['r2'] >= 0
        row['delta_f1_B_minus_A'] = row['V3B_f1'] - row['V3A_f1']
        row['delta_relative_mae_B_minus_A'] = row['V3B_power_relative_mae'] - row['V3A_power_relative_mae']
        rows.append(row)
    with (args.out / 'per_user_comparison.csv').open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key, run in chosen.items():
        print(key, 'state_pass', sum(r[key+'_state_pass'] for r in rows), 'power_pass', sum(r[key+'_power_pass'] for r in rows),
              'macro_f1', statistics.mean(r[key+'_f1'] for r in rows),
              'macro_relative_mae', statistics.mean(r[key+'_power_relative_mae'] for r in rows))
    if any(r['manifest_bad'] or r['lineage_errors'] for r in runs.values()):
        raise SystemExit('Artifact integrity or declared lineage failed; inspect audit.json')


if __name__ == '__main__':
    main()
