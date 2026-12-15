#!/usr/bin/env python3
"""Read-only, fold-aware audit of an existing D1 ZIP; no model execution."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile
from analyze_v3_development_results import metrics, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('output_tmp/PC-Company/v3_development/dev1_on'))
    parser.add_argument('--out', type=Path, default=Path('reports/PC_Company_D1'))
    args = parser.parse_args()
    archives = list(args.root.glob('*.zip'))
    if len(archives) != 1:
        raise ValueError('Expected exactly one D1 ZIP')
    rows, bands, daily, epochs, fold_checks = [], [], [], [], []
    ledgers = {}
    with zipfile.ZipFile(archives[0]) as z:
        def load(name):
            return json.loads(z.read(name))
        manifest = load('upload_manifest.json')
        for name, digest in manifest.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError('SHA256 mismatch: ' + name)
        dm = load('artifacts/folds/development_manifest.json')
        computed = {}
        for fold in dm['folds']:
            tag = fold['tag']
            prefix = 'artifacts/folds/' + tag + '/'
            train = set(fold['train_users'])
            dev = set(fold['development_users'])
            if train & dev or {u.split('_', 1)[1] for u in train} & {u.split('_', 1)[1] for u in dev}:
                raise ValueError('Train/development group overlap')
            point = list(csv.DictReader(io.StringIO(z.read(prefix + 'development_predictions.csv').decode('utf-8-sig'))))
            groups = defaultdict(list)
            for r in point:
                if r['user_key'] not in (dev if r['split'] == 'development' else train):
                    raise ValueError('Unexpected user role')
                groups[r['model'], r['split'], r['user_key']].append(r)
            for (model, split, user), part in groups.items():
                value = metrics(part)
                value['power_pass'] = value['relative_mae'] <= .1 and value['sae'] <= .3 and value['r2'] >= 0
                computed[tag, model, split, user] = value
                rows.append(dict(fold=tag, model=model, split=split, user_key=user, **value))
                if split == 'development':
                    bg, dg = defaultdict(list), defaultdict(list)
                    for r in part:
                        ratio = float(r['truth']) / float(r['cap'])
                        band = 'off' if float(r['truth']) < float(r['on_threshold']) else 'on_lt_0.1cap' if ratio < .1 else 'on_0.1_0.3cap' if ratio < .3 else 'on_ge_0.3cap'
                        bg[band].append(r)
                        dg[r['timestamp'][:10]].append(r)
                    for band, data in bg.items():
                        bands.append(dict(fold=tag, model=model, user_key=user, band=band, **metrics(data)))
                    for day, data in sorted(dg.items()):
                        daily.append(dict(fold=tag, model=model, user_key=user, date=day, **metrics(data)))
            if prefix + 'transformer_adapter_training.json' not in z.namelist():
                fold_checks.append(dict(fold=tag, train_users=len(train), development_users=sorted(dev),
                    prediction_rows=len(point), adapter_ledger_available=False,
                    fit_identity=load(prefix + 'transformer_fit_identity.json')))
                continue
            ledger = load(prefix + 'transformer_adapter_training.json')
            ledgers[tag] = ledger
            power = ledger['tasks']['power']
            if ledger['backbone_before'] != ledger['backbone_after']:
                raise ValueError('Backbone changed')
            for task in ledger['tasks'].values():
                if not task['backbone_unchanged'] or not task['other_task_unchanged']:
                    raise ValueError('Task isolation flag failed')
            if power['fallback_to_epoch0'] and power['task_before'] != power['task_hash']:
                raise ValueError('Fallback hash mismatch')
            if list(power['best_rank']) != min([power['epoch0_rank']] + [h['validation_rank'] for h in power['history']]):
                raise ValueError('Best rank mismatch')
            for epoch, rank in [(0, power['epoch0_rank'])] + [(h['epoch'], h['validation_rank']) for h in power['history']]:
                epochs.append(dict(fold=tag, epoch=epoch, selected=epoch == power['best_epoch'], failed_users=rank[0], worst_ratio=rank[1], relative_mae=rank[2], sae=rank[3]))
            fold_checks.append(dict(fold=tag, train_users=len(train), train_groups=len({u.split('_', 1)[1] for u in train}), development_users=sorted(dev), prediction_rows=len(point), best_epoch=power['best_epoch'], epochs=len(power['history']), fallback=power['fallback_to_epoch0'], isolation_passed=True, fit_identity=load(prefix + 'transformer_fit_identity.json')))
        source = list(csv.DictReader(io.StringIO(z.read('artifacts/folds/development_metrics_by_user.csv').decode('utf-8-sig'))))
        print('Metric columns:', list(source[0]))
        for r in source:
            tag = r.get('fold') or r.get('fold_tag')
            v = computed[tag, r['model'], r['split'], r['user_key']]
            for key in ['mae', 'rmse', 'relative_mae', 'sae', 'r2', 'signed_bias_w', 'reference_f1']:
                if not math.isclose(v[key], float(r[key]), rel_tol=1e-8, abs_tol=1e-8):
                    raise ValueError('Metric mismatch: ' + key)
            if v['n_points'] != int(r['n_points']):
                raise ValueError('Point count mismatch')
        aggregate = []
        for r in load('artifacts/folds/development_summary.json'):
            values = [v for (tag, model, split, user), v in computed.items() if model == r['model'] and split == r['split']]
            for key in ['mae', 'rmse', 'relative_mae', 'sae', 'r2']:
                if not math.isclose(statistics.mean(v[key] for v in values), r[key], rel_tol=1e-8, abs_tol=1e-8):
                    raise ValueError('Macro mismatch: ' + key)
            aggregate.append(dict(**r, passed_user_folds=sum(v['power_pass'] for v in values)))
        audit = dict(archive=str(archives[0]), manifest_files=len(manifest), sha256_passed=True, metric_rows_recomputed=len(source), summary=load('run_summary.json'), development_manifest=dm, folds=fold_checks, model_weight_files=sum(n.endswith('.pkl') for n in z.namelist()), timing=[json.loads(line) for n in z.namelist() if n.endswith('timing.jsonl') for line in z.read(n).decode().splitlines()], paired_off_available=False)
    historical = {}
    with zipfile.ZipFile(archives[0]) as current:
        for tag, old_run in [('dev_hold_4200008003791', 'dev0_on'), ('dev_hold_4200904707304', 'p0_off')]:
            old_files = list((args.root.parent / old_run).glob('*.zip'))
            if len(old_files) != 1:
                historical[tag] = dict(reference_archive=old_run, available=False)
                continue
            with zipfile.ZipFile(old_files[0]) as old:
                name = next(n for n in old.namelist() if n.endswith('development_predictions.csv'))
                data = current.read('artifacts/folds/' + tag + '/development_predictions.csv')
                historical[tag] = dict(reference_archive=old_run, available=True,
                    full_prediction_csv_identical=data == old.read(name),
                    d1_sha256=hashlib.sha256(data).hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in [('audit.json', audit), ('adapter_ledgers.json', ledgers), ('historical_prediction_comparison.json', historical)]:
        (args.out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, value in [('per_user_metrics.csv', rows), ('aggregate.csv', aggregate), ('epochs.csv', epochs), ('development_bands.csv', bands), ('development_daily.csv', daily)]:
        if value:
            write_csv(args.out / name, value)
    for r in rows:
        if r['split'] == 'development':
            print(json.dumps(r, ensure_ascii=False))
    print('Audit passed:', len(manifest), 'SHA entries;', len(source), 'metric rows')


if __name__ == '__main__':
    main()
