#!/usr/bin/env python3
"""Audit existing G0/G1 evidence without training, model loading or inference."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nilm.v3_runtime.pipeline.power_foundation import foundation_gate, validate_trace


def digest(value):
    return hashlib.sha256(value).hexdigest()


def analyze(source, output):
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or any(PurePosixPath(n).is_absolute() or '..' in PurePosixPath(n).parts for n in names):
            raise ValueError('unsafe/duplicate archive entries')
        data = {n: archive.read(n) for n in names}
    get = lambda n: json.loads(data[n])
    checked = 0
    for name in ['upload_manifest.json', 'results/manifest.json']:
        prefix = 'results/' if name.startswith('results/') else ''
        for item, value in get(name).items():
            if digest(data[prefix + item]) != value:
                raise ValueError('SHA mismatch: ' + prefix + item)
            checked += 1
    p, original = get('protocol.json'), get('foundation_report.json')
    if digest(data['protocol.json']) != data['protocol.sha256'].decode().strip():
        raise ValueError('protocol SHA mismatch')
    for name, value in p['recipe_files'].items():
        if digest(data[name]) != value:
            raise ValueError('recipe SHA mismatch')
    frames = []
    fold_rows = []
    for group in p['held_groups']:
        stem = 'results/hold_' + group
        receipt = get(stem + '.json')
        manifest = receipt['reference_manifest']
        meta = get(stem + '.reference.json')
        tr = sorted(u for u, g in p['site_groups'].items() if g != group)
        te = sorted(u for u, g in p['site_groups'].items() if g == group)
        if (sorted(manifest['train_users']) != tr or sorted(manifest['held_users']) != te
                or meta['train_users'] != manifest['train_users'] or meta['test_users'] != manifest['held_users']
                or manifest['site_groups'] != p['site_groups']):
            raise ValueError('role mismatch: ' + group)
        if (digest(data[stem + '.state.csv']) != receipt['state_trace_sha256']
                or digest(data[stem + '.state.csv']) != manifest['files']['foundation_trace.csv']
                or digest(data[stem + '.reference.json']) != manifest['files']['meta.json']):
            raise ValueError('reference SHA mismatch')
        if not receipt['state_assets_unchanged'] or any(receipt['b1_parameters'][k] != v for k, v in p['parameters'].items()):
            raise ValueError('B1 defaults/state assertion mismatch')
        weights = receipt['weight_totals']
        if set(weights) != set(tr) or not np.allclose(list(weights.values()), next(iter(weights.values()))):
            raise ValueError('unequal training user mass')
        state = pd.read_csv(io.BytesIO(data[stem + '.state.csv']))
        pred = pd.read_csv(io.BytesIO(data[stem + '.csv']))
        if not state[['user_key', 'timestamp']].equals(pred[['user_key', 'timestamp']]) or set(state.user_key) != set(te):
            raise ValueError('held coverage mismatch')
        validate_trace(meta, state)  # arithmetic policy trace audit, not model inference
        for col in ['b1_power', 'ridge_control_power']:
            state[col] = pred[col].to_numpy()
        frames.append(state)
        fold_rows.append(dict(group=group, state_model=manifest['state_model'], power_model=manifest['power_model'],
                              held_users=','.join(te), rows=len(state)))
    all_rows = pd.concat(frames, ignore_index=True)
    if set(all_rows.user_key) != set(p['site_groups']):
        raise ValueError('incomplete screen')
    report = foundation_gate(all_rows, p['site_groups'])
    if report['checks'] != original['checks'] or report['foundation_passed'] != original['foundation_passed']:
        raise ValueError('gate recomputation mismatch')
    metrics = []
    summary = {}
    for name, users in report['per_user'].items():
        for user, values in users.items():
            stored = original['per_user'][name][user]
            for key in ['relative_mae', 'sae', 'r2', 'signed_bias']:
                if not np.isclose(values[key], stored[key], rtol=1e-10, atol=1e-12):
                    raise ValueError('metric recomputation mismatch')
            metrics.append(dict(model=name, user_key=user, **values))
        summary[name] = dict(macro_rmae=float(np.mean([v['relative_mae'] for v in users.values()])),
                             macro_sae=float(np.mean([v['sae'] for v in users.values()])),
                             worst_r2=min(v['r2'] for v in users.values()),
                             passed_users=sorted(u for u, v in users.items() if v['passed']))
    for user, part in all_rows.groupby('user_key'):
        truth = part.truth.to_numpy() >= part.on_threshold.to_numpy()
        pred = part.pred_state.to_numpy().astype(bool)
        counts = {k: int(mask.sum()) for k, mask in dict(tp=truth & pred, fp=~truth & pred, fn=truth & ~pred, tn=~truth & ~pred).items()}
        for key, value in counts.items():
            if original['state_by_user'][user][key] != value:
                raise ValueError('state count mismatch')
    source_matches = dict(exact=0, newline_only=0, different=[])
    for name, value in p['source_sha256'].items():
        raw = (ROOT / name).read_bytes()
        if digest(raw) == value:
            source_matches['exact'] += 1
        elif digest(raw.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')) == value:
            source_matches['newline_only'] += 1
        else:
            source_matches['different'].append(name)
    summary.update(foundation_passed=report['foundation_passed'], checks=report['checks'],
                   nonworsening_groups=report['nonworsening_groups'], rows=len(all_rows),
                   groups=len(p['held_groups']), users=all_rows.user_key.nunique(),
                   sha_checks=checked, source_matches=source_matches, evidence_sha256=digest(Path(source).read_bytes()),
                   portable_trace_audit_passed=True, standalone_deployment_replayed=False,
                   private_model_assets_independently_verified=False)
    bands = []
    for user, part in all_rows.groupby('user_key'):
        on = part.truth >= part.on_threshold
        total = float(part.truth.sum())
        for model, col in [('baseline','baseline_power'),('b1','b1_power')]:
            error = part[col] - part.truth
            bands.append(dict(user_key=user, model=model,
                predicted_to_true_energy=float(part[col].sum()/total),
                off_prediction_over_true_energy=float(part.loc[~on,col].sum()/total),
                off_signed_error_over_true_energy=float(error[~on].sum()/total),
                on_signed_error_over_true_energy=float(error[on].sum()/total)))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bands).to_csv(output / 'power_decomposition.csv', index=False)
    (output / 'audit.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    pd.DataFrame(metrics).to_csv(output / 'per_user_metrics.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(output / 'folds.csv', index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--zip', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    analyze(args.zip, args.out)
