#!/usr/bin/env python3
"""Compare frozen reference OOF outputs and state policies. No label-driven selection."""
import argparse
import csv
import json
import math
from pathlib import Path


def compare(reference, candidate, tolerance=1e-6):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid tolerance')
    def outer(root):
        found = list(root.rglob('separate_acceptance.json'))
        if len(found) != 1:
            raise ValueError('need exactly one completed outer LOO report per run')
        folder = found[0].parent
        return {p.name: p for p in folder.glob('loo_site_*') if (p/'meta.json').is_file()}
    left, right = outer(reference), outer(candidate)
    if not left or set(left) != set(right):
        raise ValueError('outer group coverage differs')
    checked = 0
    for name in sorted(left):
        a, b = left[name], right[name]
        ma, mb = [json.loads((p/'meta.json').read_text(encoding='utf-8')) for p in [a, b]]
        for field in ['train_users', 'test_users', 'split_days_by_user', 'caps', 'feature_names']:
            if ma[field] != mb[field]:
                raise ValueError(f'{name}: fold/data context differs: {field}')
        ga, gb = ma['group_oof_policy'], mb['group_oof_policy']
        if ga['selected_state_model'] != gb['selected_state_model']:
            raise ValueError(name+': selected state model changed')
        for model in ga['state_by_model']:
            if ga['state_by_model'][model]['policy'] != gb['state_by_model'][model]['policy']:
                raise ValueError(name+': frozen state policy changed')
        def rows(folder):
            files = sorted((folder/'inner_oof').glob('inner_hold_*/oof_predictions.csv'))
            if not files:
                raise ValueError('missing pointwise inner OOF caches')
            result = {}
            for p in files:
                with p.open(encoding='utf-8-sig', newline='') as stream:
                    for row in csv.DictReader(stream):
                        key = (row['model'], row['user_key'], row['timestamp'])
                        if key in result:
                            raise ValueError('duplicate OOF row')
                        result[key] = row
            return result
        aa, bb = rows(a), rows(b)
        if set(aa) != set(bb):
            raise ValueError(name+': inner OOF coverage differs')
        for key in aa:
            for field in ['truth', 'cap', 'on_threshold', 'state_raw_power', 'probability']:
                x, y = float(aa[key][field]), float(bb[key][field])
                if not ((math.isnan(x) and math.isnan(y)) or
                        (math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=tolerance, abs_tol=tolerance))):
                    raise ValueError(f'{name}: state reference changed: {field} {key}')
            checked += 1
        def outer_points(folder):
            with (folder/'state_reference_predictions.csv').open(encoding='utf-8-sig') as stream:
                records = list(csv.DictReader(stream))
            result = {(r['model'], r['user_key'], r['timestamp']): r for r in records}
            if len(result) != len(records):
                raise ValueError('duplicate outer reference row')
            return result
        oa, ob = outer_points(a), outer_points(b)
        if not oa or set(oa) != set(ob):
            raise ValueError(name+': outer reference coverage differs')
        for key in oa:
            if oa[key]['pred_state'] != ob[key]['pred_state'] or not math.isclose(
                    float(oa[key]['reference_power']), float(ob[key]['reference_power']),
                    rel_tol=tolerance, abs_tol=tolerance):
                raise ValueError(name+': outer pointwise state changed')
        for filename in ['metrics_deployed_state_by_user.csv']:
            with (a/filename).open(encoding='utf-8-sig') as stream:
                sa = list(csv.DictReader(stream))
            with (b/filename).open(encoding='utf-8-sig') as stream:
                sb = list(csv.DictReader(stream))
            def decisions(rows):
                return {(r['model'], r['user_key'], r['split']): tuple(r[k] for k in ['state_path', 'tp', 'fp', 'fn', 'tn']) for r in rows}
            if decisions(sa) != decisions(sb):
                raise ValueError(name+': deployed state confusion matrix changed')
    return dict(outer_groups=len(left), pointwise_inner_rows=checked,
                state_reference_and_policy_match=True, outer_pointwise_state_match=True,
                caution='Matching reference states is not evidence of power accuracy improvement.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
