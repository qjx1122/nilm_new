"""Strict, reporting-only LOO acceptance. Never feeds test scores into training."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate_state_acceptance(rows, expected_users, threshold=0.8):
    expected = set(expected_users)
    if not expected or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("expected users and a finite threshold in [0,1] are required")
    problems = []
    records = []
    if not {'user_key', 'f1', 'split'} <= set(rows.columns):
        return {'passed': False, 'problems': ['missing user_key/f1/split columns'], 'users': []}
    if set(rows.user_key) != expected:
        problems.append('user coverage differs from expected users')
    for user in sorted(expected):
        group = rows[rows.user_key == user]
        if len(group) != 1:
            problems.append(f'{user}: expected exactly one selected-model test row')
            continue
        row = group.iloc[0]
        try:
            score = float(row.f1)
        except (ValueError, TypeError):
            score = float('nan')
        passed = row['split'] == 'test' and np.isfinite(score) and threshold < score <= 1
        records.append({'user_key': user, 'f1': score if np.isfinite(score) else None,
                        'passed': bool(passed), 'state_path': row.get('state_path', None)})
        if not passed:
            problems.append(f'{user}: requires test F1 > {threshold}')
    return {'passed': not problems, 'threshold_exclusive': threshold,
            'problems': problems, 'users': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--users', nargs='+', required=True, help='All expected holdout user keys')
    args = parser.parse_args()
    root = args.output_dir
    rows = pd.read_csv(root / 'louo_deployed_state_summary.csv')
    selected = []
    for user in args.users:
        meta = json.loads((root / f'loo_hold_{user}' / 'meta.json').read_text())
        model = meta['selected_model_by_validation']
        selected.append(rows[(rows.user_key == user) & (rows.model == model)])
    report = evaluate_state_acceptance(pd.concat(selected, ignore_index=True), args.users)
    unexpected = set(rows.user_key) - set(args.users)
    if unexpected:
        report['passed'] = False
        report['problems'].append(f'unexpected users in summary: {sorted(unexpected)}')
    (root / 'loo_state_acceptance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
