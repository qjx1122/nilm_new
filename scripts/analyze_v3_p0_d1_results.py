#!/usr/bin/env python3
"""Fold-aware read-only audit of four P0 D1 ZIPs, retaining failed pairs."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from compare_v3_development import compare, identity_differences
from analyze_v3_development_results import write_csv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('output_tmp/PC-Company/v3_development/p0_d1'))
    p.add_argument('--out', type=Path, default=Path('reports/PC_Company_P0_D1'))
    a = p.parse_args()
    pairs, references, objectives, epochs = {}, [], [], []
    receipts = {}
    with tempfile.TemporaryDirectory() as temp:
        extracted = {}
        for name in ['off', 'cap', 'huber', 'joint']:
            subprocess.run([sys.executable, str(Path(__file__).with_name('analyze_v3_d1_results.py')),
                '--root', str(a.root / name), '--out', str(a.out / name)], check=True, stdout=subprocess.DEVNULL)
            dest = Path(temp) / name
            extracted[name] = dest
            archives = list((a.root / name).glob('*.zip'))
            with zipfile.ZipFile(archives[0]) as z:
                receipts[name] = {Path(n).parent.name: json.loads(z.read(n)) for n in z.namelist()
                                  if n.endswith('transformer_pretraining_snapshot.json')}
                for n in z.namelist():
                    rel = Path(n)
                    if rel.is_absolute() or '..' in rel.parts:
                        raise ValueError('Unsafe archive path')
                    if n.endswith(('input_manifest.json', 'environment.json', 'development_manifest.json',
                                   'transformer_fit_identity.json', 'meta.json', 'development_predictions.csv')):
                        target = dest / rel
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(z.read(n))
            ledger_path = a.out / name / 'adapter_ledgers.json'
            for tag, ledger in json.loads(ledger_path.read_text()).items():
                power = ledger['tasks']['power']
                epochs.append(dict(run=name, fold=tag, best_epoch=power['best_epoch'],
                    epochs=len(power['history']), fallback=power['fallback_to_epoch0'],
                    epoch0_rank=power['epoch0_rank'], best_rank=power['best_rank']))
                if 'objective' in ledger:
                    obj = ledger['objective']
                    expected = math.ceil(obj['train_samples'] / obj['batch_size'])
                    if obj['optimizer_steps'] != expected * len(power['history']):
                        raise ValueError('Total optimizer step mismatch')
                    for h in power['history']:
                        if h['optimizer_steps'] != expected:
                            raise ValueError('Epoch optimizer step mismatch')
                    snapshots_all = [(power['epoch0_train_objective'], power['epoch0_validation_objective']),
                                     (power['selected_train_objective'], power['selected_validation_objective'])]
                    snapshots_all += [(h['train_objective'], h['validation_objective']) for h in power['history']]
                    for train_obj, val_obj in snapshots_all:
                        for v in [train_obj, val_obj]:
                            for k, coeff in obj['coefficients'].items():
                                if v['raw'][k] is not None and not math.isclose(v['weighted'][k], coeff*v['raw'][k], abs_tol=1e-10):
                                    raise ValueError('Weighted objective mismatch')
                            if not math.isclose(v['total'], sum(v['weighted'].values()), abs_tol=1e-10):
                                raise ValueError('Objective total mismatch')
                    snapshots = [('epoch0', power['epoch0_train_objective'], power['epoch0_validation_objective']),
                                 ('selected', power['selected_train_objective'], power['selected_validation_objective'])]
                    for label, tr, va in snapshots:
                        g = tr['gradient_norm_weighted']
                        cos = ((tr['gradient_norm_total']**2-g['point']**2-g['energy']**2)/(2*g['point']*g['energy'])) if g['point'] and g['energy'] else None
                        objectives.append(dict(run=name, fold=tag, snapshot=label, coefficients=obj['coefficients'],
                            train_raw=tr['raw'], validation_raw=va['raw'], train_total=tr['total'], validation_total=va['total'],
                            gradients=g, total_gradient=tr['gradient_norm_total'], gradient_cosine=cos,
                            optimizer_steps=obj['optimizer_steps']))
        snapshot_audit = dict(available=any(receipts.values()), receipts=receipts)
        if snapshot_audit['available']:
            expected = {p.name for p in (extracted['off'] / 'artifacts/folds').glob('dev_hold_*')}
            for name, folds in receipts.items():
                if set(folds) != expected:
                    raise ValueError('Missing shared snapshot receipt: ' + name)
                for tag, receipt in folds.items():
                    if receipt['mode'] != ('write' if name == 'off' else 'read'):
                        raise ValueError('Snapshot mode mismatch')
                    if receipt['pretraining_skipped'] is not (name != 'off'):
                        raise ValueError('Snapshot skip flag mismatch')
                    for field in ['key', 'state_hash']:
                        if receipt[field] != receipts['off'][tag][field]:
                            raise ValueError('Snapshot receipt identity mismatch')
            snapshot_audit['receipts_passed'] = True
        for name in ['cap', 'huber', 'joint']:
            try:
                pairs[name] = compare(extracted['off'], extracted[name])
            except ValueError as exc:
                pairs[name] = dict(reference_comparison_passed=False, error=str(exc))
            for left in sorted((extracted['off'] / 'artifacts/folds').glob('dev_hold_*')):
                right = extracted[name] / 'artifacts/folds' / left.name
                diff = identity_differences(json.loads((left/'transformer_fit_identity.json').read_text()),
                                            json.loads((right/'transformer_fit_identity.json').read_text()))
                with (left/'development_predictions.csv').open(encoding='utf-8-sig') as f:
                    x = list(csv.DictReader(f))
                with (right/'development_predictions.csv').open(encoding='utf-8-sig') as f:
                    y = list(csv.DictReader(f))
                if len(x) != len(y):
                    raise ValueError('Coverage differs')
                for model in ['ridge', 'transformer']:
                    paired = [(u,v) for u,v in zip(x,y) if u['model']==model]
                    for u,v in paired:
                        if any(u[k]!=v[k] for k in ['model','split','user_key','timestamp','truth']):
                            raise ValueError('Row context differs')
                    values = [abs(float(u['reference_power'])-float(v['reference_power'])) for u,v in paired]
                    prob = [abs(float(u['probability'])-float(v['probability'])) for u,v in paired if u['probability'] and v['probability']]
                    references.append(dict(run=name, fold=left.name, model=model, rows=len(paired),
                        identity_differences=diff if model=='transformer' else [],
                        reference_max_abs_w=max(values), reference_mean_abs_w=sum(values)/len(values),
                        probability_max_abs=max(prob) if prob else None,
                        state_changes=sum(u['pred_state']!=v['pred_state'] for u,v in paired)))
    for file, value in [('paired_comparisons.json',pairs), ('reference_differences.json',references),
                        ('selected_epochs.json',epochs), ('objectives_gradients.json',objectives),
                        ('snapshot_receipts.json',snapshot_audit)]:
        (a.out/file).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    combined = []
    for name in ['off','cap','huber','joint']:
        with (a.out/name/'per_user_metrics.csv').open(encoding='utf-8-sig') as f:
            combined.extend(dict(run=name, **r) for r in csv.DictReader(f))
    write_csv(a.out/'per_user_metrics.csv', combined)
    print(json.dumps(pairs, indent=2))
    for r in combined:
        if r['split']=='development' and r['model']=='transformer':
            print(r['run'],r['user_key'],*[r[k] for k in ['relative_mae','sae','r2','energy_ratio']])


if __name__=='__main__':
    main()
