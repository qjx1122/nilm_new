#!/usr/bin/env python3
"""Audit uploaded zero-fit diagnostic tables with stdlib only; no model execution."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def table(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


def close(a, b):
    if not math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError('numeric evidence mismatch: ' + repr((a, b)))


def read_zip(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('duplicate ZIP entry')
        return {name:archive.read(name) for name in names}


def analyze(transfer, foundation, out):
    data, original = read_zip(transfer), read_zip(foundation)
    manifest = json.loads(data['diagnostic_manifest.json'])
    if set(data) != set(manifest) | {'diagnostic_manifest.json'}:
        raise ValueError('diagnostic file coverage mismatch')
    for name, value in manifest.items():
        if sha(data[name]) != value:
            raise ValueError('diagnostic SHA mismatch: ' + name)
    for name in ['upload_manifest.json', 'results/manifest.json']:
        prefix = 'results/' if name.startswith('results/') else ''
        for item, value in json.loads(original[name]).items():
            if sha(original[prefix + item]) != value:
                raise ValueError('foundation SHA mismatch')
    summary = json.loads(data['diagnostic_summary.json'])
    if (summary['evidence_sha256'] != sha(foundation.read_bytes())
            or summary['additional_fits'] != 0 or summary['b2_enabled']
            or summary['deployment_qualified'] or summary['private_coverage_status'] != 'complete'):
        raise ValueError('diagnostic scope/binding mismatch')
    protocol = json.loads(original['protocol.json'])
    states = table(data['state_transfer.csv'])
    features = table(data['feature_coverage.csv'])
    amplitudes = table(data['amplitude_coverage.csv'])
    mapping = protocol['site_groups']
    for rows, keys in [(features, ['user_key','feature']), (amplitudes, ['user_key','train_user','band'])]:
        identities = [tuple(r[k] for k in keys) for r in rows]
        if len(identities) != len(set(identities)) or any(mapping.get(r['user_key']) != r['group'] for r in rows):
            raise ValueError('duplicate diagnostic rows or group mismatch')
    if len(states) != len(mapping) or {r['user_key'] for r in states} != set(mapping):
        raise ValueError('state row coverage mismatch')
    audit = dict(transfer_sha256=sha(transfer.read_bytes()), manifest_sha_checks=len(manifest),
                 foundation_sha256=sha(foundation.read_bytes()), private_binding_checks=0,
                 state_rows=len(states), amplitude_rows=len(amplitudes), feature_rows=len(features),
                 raw_training_arrays_recomputed=False, model_inference_run=False)
    feature_summary, amplitude_summary = [], []
    for row in states:
        user, group = row['user_key'], row['group']
        if mapping[user] != group:
            raise ValueError('group mismatch')
        stem = 'results/hold_' + group
        meta = json.loads(original[stem + '.reference.json'])
        receipt = json.loads(original[stem + '.json'])
        expected_hash = receipt['reference_manifest']['files']['foundation_inputs.npz']
        if summary['private_input_sha256'][group] != expected_hash:
            raise ValueError('private input binding mismatch')
        audit['private_binding_checks'] += 1
        chosen = meta['group_oof_policy']['state_by_model'][row['model']]
        if json.loads(row['policy']) != chosen['policy'] or (row['inner_constraints_satisfied'] == 'True') != chosen['constraints_satisfied']:
            raise ValueError('state policy mismatch')
        vals = list(chosen['per_user'].values())
        close(row['inner_macro_f1'], statistics.mean(v['f1'] for v in vals))
        close(row['inner_min_f1'], min(v['f1'] for v in vals))
        held = json.loads(original['foundation_report.json'])['state_by_user'][user]
        for key in ['f1', 'recall', 'fpr']:
            close(row['held_' + key], held[key])
        fs = [r for r in features if r['user_key'] == user]
        if len(fs) != len(meta['feature_names']) or {r['feature'] for r in fs} != set(meta['feature_names']):
            raise ValueError('feature coverage mismatch')
        values = [float(r['held_fraction_outside_train_q05_q95']) for r in fs]
        if any(not 0 <= v <= 1 for v in values):
            raise ValueError('invalid feature fraction')
        top = sorted(fs, key=lambda r:float(r['held_fraction_outside_train_q05_q95']), reverse=True)[:5]
        feature_summary.append(dict(user_key=user, mean_marginal_outside=statistics.mean(values),
            features_above_half=sum(v > .5 for v in values),
            top_features='; '.join(r['feature'] + '=' + r['held_fraction_outside_train_q05_q95'] for r in top)))
        trace = [r for r in table(original[stem + '.state.csv']) if r['user_key'] == user]
        for band in ['all', 'true_on']:
            rows = [r for r in amplitudes if r['user_key'] == user and r['band'] == band]
            if len(rows) != len(meta['train_users']) or {r['train_user'] for r in rows} != set(meta['train_users']):
                raise ValueError('amplitude role coverage mismatch')
            ys = [float(r['truth']) / float(r['cap']) for r in trace
                  if band == 'all' or float(r['truth']) >= float(r['on_threshold'])]
            for r in rows:
                if r['status'] != 'ok' or not ys:
                    raise ValueError('unexpected empty amplitude band')
                lo, hi = float(r['train_q05']), float(r['train_q95'])
                close(r['held_median'], statistics.median(ys))
                close(r['held_below_q05'], sum(y < lo for y in ys) / len(ys))
                close(r['held_above_q95'], sum(y > hi for y in ys) / len(ys))
            if band == 'true_on':
                median = statistics.median(ys)
                containing = [r['train_user'] for r in rows if float(r['train_q05']) <= median <= float(r['train_q95'])]
                amplitude_summary.append(dict(user_key=user, held_on_median=median,
                    training_users_containing_median=len(containing), training_users=len(rows),
                    containing_users=';'.join(containing)))
    audit.update(audit_passed=True, unique_private_bindings=len(summary['private_input_sha256']),
                 inner_guard_satisfied_groups=len({r['group'] for r in states if r['inner_constraints_satisfied'] == 'True'}))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    for name, rows in [('feature_summary.csv', feature_summary), ('amplitude_summary.csv', amplitude_summary)]:
        with (out / name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transfer', type=Path, required=True)
    parser.add_argument('--foundation', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.transfer, args.foundation, args.out)
