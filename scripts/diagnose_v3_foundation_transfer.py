#!/usr/bin/env python3
"""Read-only postmortem: no model loading, refits, threshold search or inference.
Held labels describe failures only; outputs are NOT selection/deployment policies.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from analyze_v3_foundation_evidence import analyze


def coverage(train_x, held_x):
    train_x, held_x = np.asarray(train_x), np.asarray(held_x)
    if (train_x.ndim != 2 or held_x.ndim != 2 or not len(train_x) or not len(held_x)
            or train_x.shape[1] != held_x.shape[1]
            or not np.isfinite(train_x).all() or not np.isfinite(held_x).all()):
        raise ValueError('invalid feature coverage matrices')
    lo, hi = np.quantile(train_x, [.05, .95], axis=0)
    outside = (held_x < lo) | (held_x > hi)
    return outside.mean(axis=0)


def amplitude(train_y, held_y):
    train_y, held_y = np.asarray(train_y), np.asarray(held_y)
    if not len(train_y) or not len(held_y) or not np.isfinite(train_y).all() or not np.isfinite(held_y).all():
        raise ValueError('invalid amplitude coverage')
    lo, hi = np.quantile(train_y, [.05, .95])
    return dict(train_q05=float(lo), train_q95=float(hi), held_median=float(np.median(held_y)),
                held_below_q05=float(np.mean(held_y < lo)), held_above_q95=float(np.mean(held_y > hi)))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnose(evidence, out, reference_root=None):
    if out.exists():
        raise ValueError('output exists; choose a fresh diagnostic directory')
    if reference_root and out.resolve().is_relative_to(reference_root.resolve()):
        raise ValueError('diagnostic output must be outside frozen reference root')
    if reference_root and not reference_root.is_dir():
        raise ValueError('reference root missing; omit option for explicit portable-only mode')
    # Validate complete portable evidence BEFORE reading private local arrays.
    analyze(evidence, out / 'evidence_audit')
    state_rows, amplitude_rows, feature_rows = [], [], []
    input_hashes = {}
    with zipfile.ZipFile(evidence) as z:
        protocol = json.loads(z.read('protocol.json'))
        report = json.loads(z.read('foundation_report.json'))
        for group in protocol['held_groups']:
            stem = 'results/hold_' + group
            meta = json.loads(z.read(stem + '.reference.json'))
            receipt = json.loads(z.read(stem + '.json'))
            trace = pd.read_csv(io.BytesIO(z.read(stem + '.state.csv')))
            frozen = meta['group_oof_policy']
            chosen = frozen['state_by_model'][frozen['selected_state_model']]
            inner = chosen['per_user']
            if set(inner) != set(meta['train_users']):
                raise ValueError('inner state evidence role mismatch')
            for user in meta['test_users']:
                outer = report['state_by_user'][user]
                state_rows.append(dict(group=group, user_key=user, model=frozen['selected_state_model'],
                    policy=json.dumps(chosen['policy'], sort_keys=True),
                    inner_constraints_satisfied=chosen['constraints_satisfied'],
                    inner_users=len(inner), inner_macro_f1=float(np.mean([v['f1'] for v in inner.values()])),
                    inner_min_f1=min(v['f1'] for v in inner.values()),
                    inner_users_f1_gt_090=sum(v['f1'] > .9 for v in inner.values()),
                    held_f1=outer['f1'], held_recall=outer['recall'], held_fpr=outer['fpr'],
                    comparison='different users; selected inner scores are not unbiased performance'))
            if reference_root is None:
                continue
            path = reference_root / 'references' / ('hold_' + group) / 'foundation_inputs.npz'
            expected = receipt['reference_manifest']['files']['foundation_inputs.npz']
            if sha(path) != expected:
                raise ValueError('private feature SHA mismatch: ' + str(path))
            input_hashes[group] = expected
            with np.load(path, allow_pickle=False) as arrays:
                x, hx = arrays['X_train'], arrays['X_held']
                y, users = arrays['y_train'], arrays['users_train']
            if (set(users) != set(meta['train_users']) or len(y) != len(x) or len(users) != len(x)
                    or len(hx) != len(trace) or trace.duplicated(['user_key','timestamp']).any()):
                raise ValueError('private feature row/role mismatch')
            if y.ndim != 1 or not np.isfinite(y).all():
                raise ValueError('invalid training target')
            names = meta['feature_names']
            if x.shape[1] != len(names):
                raise ValueError('feature name coverage mismatch')
            for user, part in trace.groupby('user_key', sort=False):
                mask = trace.user_key.to_numpy() == user
                fractions = coverage(x, hx[mask])
                for name, fraction in zip(names, fractions):
                    feature_rows.append(dict(group=group, user_key=user, feature=name,
                        held_fraction_outside_train_q05_q95=float(fraction)))
                held_on = part.truth >= part.on_threshold
                for train_user in sorted(set(users)):
                    # Cap-normalized target; train on threshold comes from ORIGINAL metadata.
                    ty = y[users == train_user]
                    threshold = meta['on_thr_map'][train_user] / meta['caps'][train_user]
                    train_on = ty >= threshold
                    for band, train_values, held_values in [
                        ('all', ty, (part.truth / part.cap).to_numpy()),
                        ('true_on', ty[train_on], (part.loc[held_on,'truth'] / part.loc[held_on,'cap']).to_numpy())]:
                        if not len(train_values) or not len(held_values):
                            amplitude_rows.append(dict(group=group,user_key=user,train_user=train_user,band=band,status='empty_band'))
                        else:
                            amplitude_rows.append(dict(group=group,user_key=user,train_user=train_user,band=band,status='ok',
                                **amplitude(train_values, held_values)))
    pd.DataFrame(state_rows).to_csv(out / 'state_transfer.csv', index=False)
    if reference_root is not None:
        pd.DataFrame(amplitude_rows).to_csv(out / 'amplitude_coverage.csv', index=False)
        pd.DataFrame(feature_rows).to_csv(out / 'feature_coverage.csv', index=False)
    summary = dict(schema='v3_foundation_transfer/1', scope='posthoc_diagnostic_only',
        evidence_sha256=sha(evidence), private_input_sha256=input_hashes,
        private_coverage_status='complete' if reference_root is not None else 'unavailable_portable_zip_has_no_training_arrays',
        training_prediction_status='unavailable_B1_model_and_training_predictions_not_persisted',
        additional_fits=0, b2_enabled=False, deployment_qualified=False,
        caution='Marginal coverage does not establish joint support or causality; no tuning/model choice from held labels.')
    (out / 'diagnostic_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    files = {p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    (out / 'diagnostic_manifest.json').write_text(json.dumps(files, indent=2) + '\n', encoding='utf-8')
    with zipfile.ZipFile(out / 'transfer_diagnostic.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in [*files, 'diagnostic_manifest.json']:
            archive.write(out / name, name)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--zip', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--reference-root', type=Path, help='existing pf01 root, NOT its references subdirectory')
    args = cli.parse_args()
    diagnose(args.zip, args.out, args.reference_root)
