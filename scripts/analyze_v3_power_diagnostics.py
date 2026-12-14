#!/usr/bin/env python3
"""Audit existing V3 power-band CSVs and adapter ledgers; never execute a model.
Outputs are retrospective diagnostics, NOT policies selected for deployment.
"""
import argparse
import csv
import io
import json
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def csv_rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'))))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, out, *, a_pattern="*071656*.zip", b_pattern="*001927*.zip", final_pattern="*141847*.zip"):
    out.mkdir(parents=True, exist_ok=True)
    summaries, bands, ledger_summary = [], [], {}
    for key, pattern in [('A', a_pattern), ('B', b_pattern)]:
        with zipfile.ZipFile(next(root.rglob(pattern))) as archive:
            names = archive.namelist()
            for name in names:
                if not name.endswith('/metrics_by_power_band.csv') or '/inner_oof/' in name:
                    continue
                prefix = name.rsplit('/', 1)[0]
                meta = json.loads(archive.read(prefix + '/meta.json'))
                metrics = {(r['user_key'], r['model']): r for r in csv_rows(archive, prefix + '/metrics_by_user.csv') if r['split'] == 'test'}
                grouped = defaultdict(list)
                for row in csv_rows(archive, name):
                    if row['split'] != 'test':
                        continue
                    bands.append(dict(run=key, **row))
                    grouped[row['user_key'], row['model']].append(row)
                for (user, model), rows in grouped.items():
                    n = sum(int(r['n_points']) for r in rows)
                    true = sum(int(r['n_points']) * float(r['true_mean_w']) for r in rows)
                    pred = sum(int(r['n_points']) * float(r['pred_mean_w']) for r in rows)
                    ae = sum(int(r['n_points']) * float(r['mae_w']) for r in rows)
                    off_ae = sum(int(r['n_points']) * float(r['mae_w']) for r in rows if r['target_power_band'] == 'off')
                    on = [r for r in rows if r['target_power_band'] != 'off']
                    on_n = sum(int(r['n_points']) for r in on)
                    on_true = sum(int(r['n_points']) * float(r['true_mean_w']) for r in on)
                    on_pred = sum(int(r['n_points']) * float(r['pred_mean_w']) for r in on)
                    metric = metrics[user, model]
                    cap = float(rows[0]['cap_w'])
                    rm = ae / n / cap
                    sae = abs(pred - true) / max(abs(true), 1e-9)
                    assert abs(ae / n - float(metric['mae'])) < 1e-6
                    assert abs(sae - float(metric['sae'])) < 1e-6
                    summaries.append(dict(run=key, user_key=user, model=model,
                        selected_power=meta['selected_power_model_by_validation'] == model,
                        n=n, cap=cap, true_mean=true/n, pred_mean=pred/n,
                        target_share_of_cap=true/n/cap, signed_bias=(pred-true)/n,
                        energy_ratio=pred/true if true else None,
                        mae=ae/n, relative_mae=rm, sae=sae, r2=float(metric['r2']),
                        power_pass=rm <= .1 and sae <= .3 and float(metric['r2']) >= 0,
                        off_abs_error_fraction=off_ae/ae if ae else 0.,
                        on_true_mean=on_true/on_n if on_n else None,
                        on_pred_mean=on_pred/on_n if on_n else None))
    for path in root.rglob('*.zip'):
        if path.parent.name not in ['v3b', 'v3f']:
            continue
        with zipfile.ZipFile(path) as archive:
            for scope in ['outer', 'inner']:
                records = []
                for name in archive.namelist():
                    if not name.endswith('transformer_adapter_training.json') or '/models/' in name:
                        continue
                    if ('/inner_oof/' in name) != (scope == 'inner'):
                        continue
                    m = json.loads(archive.read(name))['tasks']['power']
                    h = m['history']
                    records.append(dict(path=name, best_epoch=m['best_epoch'], epochs=len(h),
                        first_val=h[0]['validation_loss'],
                        best_val=min(v['validation_loss'] for v in h if v['validation_loss'] is not None),
                        first_train=h[0]['train_loss'], last_train=h[-1]['train_loss']))
                if records:
                    ledger_summary[path.parent.name+'_'+scope] = dict(count=len(records),
                        best_epoch_counts=dict(Counter(r['best_epoch'] for r in records)),
                        records=records)
    paired = []
    with zipfile.ZipFile(next(root.rglob(b_pattern))) as outer_zip, \
            zipfile.ZipFile(next(root.rglob(final_pattern))) as final_zip:
        for name in outer_zip.namelist():
            if not name.endswith('transformer_adapter_training.json') or '/inner_oof/' in name or '/models/' in name:
                continue
            group = name.split('/')[2].removeprefix('loo_site_')
            final_name = 'artifacts/folds/inner_oof/inner_hold_' + group + '/transformer_adapter_training.json'
            a, b = json.loads(outer_zip.read(name)), json.loads(final_zip.read(final_name))
            paired.append(dict(held_group=group,
                backbone_equal=a['backbone_before'] == b['backbone_before'],
                power_before_equal=a['tasks']['power']['task_before'] == b['tasks']['power']['task_before'],
                power_after_equal=a['tasks']['power']['task_hash'] == b['tasks']['power']['task_hash']))
    (out/'paired_training_identity.json').write_text(json.dumps(paired, indent=2), encoding='utf-8')
    write_csv(out/'per_model_power.csv', summaries)
    write_csv(out/'power_bands.csv', bands)
    (out/'adapter_power_early_stopping.json').write_text(json.dumps(ledger_summary, indent=2), encoding='utf-8')
    for key in ['A', 'B']:
        print(key)
        for model in ['ridge', 'transformer']:
            rows = [r for r in summaries if r['run'] == key and r['model'] == model]
            print(model, 'pass', sum(r['power_pass'] for r in rows), 'macro_rMAE', statistics.mean(r['relative_mae'] for r in rows))
        users = sorted(set(r['user_key'] for r in summaries if r['run'] == key))
        unavailable = [u for u in users if not any(r['power_pass'] for r in summaries if r['run'] == key and r['user_key'] == u)]
        print('Neither candidate passes (diagnostic only):', unavailable)
    for key, value in ledger_summary.items():
        print(key, value['count'], value['best_epoch_counts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('output_tmp/PC-Home'))
    parser.add_argument('--out', type=Path, default=Path('reports/PC_Home_V3_power'))
    args = parser.parse_args()
    analyze(args.root, args.out)
