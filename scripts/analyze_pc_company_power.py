#!/usr/bin/env python3
"""Read existing PC-Company ZIPs only; never import models or load pickle files."""
import csv
import json
import statistics as st
import zipfile
from pathlib import Path
from analyze_pc_home_comparison import analyze as audit
from analyze_v3_power_diagnostics import analyze as diagnostics, write_csv


def main():
    root = Path('output_tmp/PC-Company')
    out = Path('reports/PC_Company_V3_power'); out.mkdir(parents=True, exist_ok=True)
    runs = audit(root)
    assert all(not r['manifest_bad'] and not r['lineage_errors'] for r in runs.values())
    (out/'audit.json').write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding='utf-8')
    diagnostics(root, out, a_pattern='*120900*.zip', b_pattern='*192504*.zip', final_pattern='*143909*.zip')
    chosen = {k: next(v for n, v in runs.items() if pattern in n) for k, pattern in
              [('V1', '101317'), ('A', '120900'), ('B', '192504')]}
    rows = []
    for user in sorted(chosen['V1']['power']):
        row = dict(user_key=user)
        for key, run in chosen.items():
            p = run['power'][user]
            for metric in ['model', 'mae', 'rmse', 'relative_mae', 'sae', 'r2', 'gain', 'offset_cap']:
                row[key+'_'+metric] = p[metric]
            row[key+'_pass'] = p['relative_mae'] <= .1 and p['sae'] <= .3 and p['r2'] >= 0
        rows.append(row)
    write_csv(out/'selected_power_by_user.csv', rows)
    aggregate = {}
    for key, run in chosen.items():
        p = list(run['power'].values())
        aggregate[key] = dict(passed=sum(r[key+'_pass'] for r in rows),
            macro={m: st.mean(r[m] for r in p) for m in ['mae','rmse','relative_mae','sae','r2']},
            failures={m: sum(r[m] > lim for r in p) for m, lim in [('relative_mae',.1),('sae',.3)]},
            negative_r2=sum(r['r2'] < 0 for r in p))
    final = {}
    for path in root.rglob('*final.zip'):
        with zipfile.ZipFile(path) as z:
            n=next(n for n in z.namelist() if n.endswith('/meta.json') and '/inner_oof/' not in n)
            m=json.loads(z.read(n));g=m['group_oof_policy']
            final[str(path.relative_to(root))] = dict(train_users=m['train_users'],test_users=m['test_users'],
                selected_power=g['selected_power_model'], selected_state=g['selected_state_model'],
                models=g['power_by_model'], provenance=m['provenance'])
    (out/'summary.json').write_text(json.dumps(dict(aggregate=aggregate,final=final),indent=2),encoding='utf-8')
    print(json.dumps(aggregate, indent=2))


if __name__ == '__main__':
    main()
