#!/usr/bin/env python3
"""Read-only paired V3 research identity/reference check, NOT power acceptance."""
import argparse
import csv
from itertools import zip_longest
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))



def equal_reference_value(key, left, right, model):
    # pandas exports Ridge's intentionally absent probability as an empty field.
    def parse(value):
        if key == 'probability' and model == 'ridge' and value.strip().lower() in {'', 'nan'}:
            return None
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('Nonfinite reference evidence: '+key)
        return number
    x, y = parse(left), parse(right)
    if x is None or y is None:
        return x is None and y is None
    return math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-7)


def identity_differences(left, right, prefix=''):
    """Report all differing identity fields without relaxing exact pairing."""
    if isinstance(left, dict) and isinstance(right, dict):
        differences = []
        for key in sorted(left.keys() | right.keys()):
            field = f'{prefix}.{key}' if prefix else key
            if key not in left or key not in right:
                differences.append(dict(field=field, off=left.get(key), on=right.get(key),
                                        missing='off' if key not in left else 'on'))
            else:
                differences.extend(identity_differences(left[key], right[key], field))
        return differences
    return [] if left == right else [dict(field=prefix, off=left, on=right)]


def compare(off, on):
    if load(off/'input_manifest.json') != load(on/'input_manifest.json'):
        raise ValueError('Active data hashes or development roles differ')
    ea, eb = load(off/'environment.json'), load(on/'environment.json')
    for key in ['python','dependencies','source_sha256']:
        if ea[key] != eb[key]:
            raise ValueError('Environment/source mismatch: '+key)
    a, b = off/'artifacts/folds', on/'artifacts/folds'
    ma, mb = load(a/'development_manifest.json'), load(b/'development_manifest.json')
    for key in ['schema','evaluation_scope','power_release_status','mode','calibration','automatic_model_selection','folds']:
        if ma[key] != mb[key]:
            raise ValueError('Development manifest mismatch: '+key)
    checked = 0
    for fold in ma['folds']:
        left, right = a/fold['tag'], b/fold['tag']
        for name in ['transformer_fit_identity.json']:
            differences = identity_differences(load(left/name), load(right/name))
            if differences:
                raise ValueError('Pretraining identity mismatch: '+fold['tag'] +
                                 '\nDiffering identity fields (exact pairing still required):\n' +
                                 json.dumps(differences, indent=2, ensure_ascii=False))
        ml, mr = load(left/'meta.json'), load(right/'meta.json')
        for key in ['feature_names','caps','split_days_by_user','validation_day_partitions','train_users','test_users']:
            if ml[key] != mr[key]:
                raise ValueError('Fold context mismatch: '+key)
        with (left/'development_predictions.csv').open(encoding='utf-8-sig', newline='') as la, \
                (right/'development_predictions.csv').open(encoding='utf-8-sig', newline='') as rb:
            ca, cb = csv.DictReader(la), csv.DictReader(rb)
            if ca.fieldnames != cb.fieldnames:
                raise ValueError('Prediction schema mismatch')
            required = {'model','split','user_key','timestamp','truth','raw_power',
                        'reference_power','probability','pred_state'}
            if not required <= set(ca.fieldnames or []):
                raise ValueError('Missing required research prediction columns')
            for row_number, (x,y) in enumerate(zip_longest(ca,cb),1):
                if x is None or y is None:
                    raise ValueError('Prediction coverage mismatch')
                for key in ca.fieldnames:
                    if key == 'raw_power':
                        continue  # The optimized power is deliberately allowed to change.
                    if key in {'reference_power','probability'}:
                        same = equal_reference_value(key,x[key],y[key],x['model'])
                    else:
                        same = x[key] == y[key]
                    if not same:
                        raise ValueError(f'Reference/context mismatch: {fold["tag"]} row {row_number} {key}')
                checked += 1
    if checked == 0:
        raise ValueError('No pointwise evidence')
    return dict(reference_comparison_passed=True, folds=len(ma['folds']), rows=checked,
                note='Pretraining and reference consistency only; NOT power improvement or deployment acceptance')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('off',type=Path);p.add_argument('on',type=Path)
    a=p.parse_args()
    try:
        print(json.dumps(compare(a.off,a.on),indent=2))
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, str(exc)+'\n')


if __name__=='__main__':
    main()
