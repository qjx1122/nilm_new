#!/usr/bin/env python3
"""Read-only C1/C2 physical-prerequisite postmortem; stdlib, zero fits.
Outside the frozen minloop source set; never edits original protocols or data.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

FLAGS = ['target_exceeds_bus','negative_target','negative_bus']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def summarize(rows):
    if not rows:
        raise ValueError('empty user block')
    counts={k:0 for k in FLAGS}
    excess=[]
    examples=[]
    target_total=0.
    for row in rows:
        y,b,cap=[float(row[k]) for k in ['truth','bus','cap']]
        if not all(math.isfinite(v) for v in [y,b,cap]) or cap<=0:
            raise ValueError('invalid prepared physical values')
        eps=cap*1e-6
        flags=dict(target_exceeds_bus=y>b+eps,negative_target=y < -eps,negative_bus=b < -eps)
        for key,value in flags.items():
            counts[key]+=int(value)
        target_total+=abs(y)
        if flags['target_exceeds_bus']:
            excess.append((y-b)/cap)
        if any(flags.values()):
            examples.append(dict(timestamp=row['timestamp'],truth=y,bus=b,cap=cap,
                tolerance=eps,excess_over_cap=max(0.,y-b)/cap,
                flags=';'.join(k for k,v in flags.items() if v)))
    return dict(rows=len(rows),**counts,
        violation_fraction=sum(1 for r in examples)/len(rows),
        target_excess_fraction=counts['target_exceeds_bus']/len(rows),
        median_excess_over_cap=statistics.median(excess) if excess else 0.,
        max_excess_over_cap=max(excess,default=0.),
        positive_excess_over_abs_target_sum=sum(max(0.,float(r['truth'])-float(r['bus'])) for r in rows)/max(target_total,1e-9)), examples


def diagnose(root,out):
    root,out=root.resolve(),out.resolve()
    if out.exists() or out.is_relative_to(root):
        raise ValueError('choose a fresh output directory outside the frozen experiment')
    protocol_path=root/'protocol.json'
    if sha(protocol_path)!=(root/'protocol.sha256').read_text().strip():
        raise ValueError('protocol SHA mismatch')
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    if protocol['schema']!='v3_power_minloop/1':
        raise ValueError('not a minloop experiment')
    folder=root/'prepared'
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for name,digest in manifest.items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha(path)!=digest:
            raise ValueError('prepared SHA mismatch: '+name)
    recorded=json.loads((folder/'physical_applicability.json').read_text(encoding='utf-8'))
    summaries,examples=[],[]
    for group in protocol['held_groups']:
        with (folder/('hold_'+group+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        keys=[(r['user_key'],r['timestamp']) for r in rows]
        if len(keys)!=len(set(keys)):
            raise ValueError('duplicate prepared keys')
        roles={}
        for row in rows:
            user,split=row['user_key'],row['split']
            is_held=protocol['site_groups'][user]==group
            if split not in ['train','val','test'] or (split=='test')!=is_held:
                raise ValueError('prepared role mismatch')
            roles.setdefault((split,user),[]).append(row)
        totals={s:{'rows':0,**{k:0 for k in FLAGS}} for s in ['train','val','test']}
        for (split,user),block in sorted(roles.items()):
            summary,detail=summarize(block)
            summaries.append(dict(outer_held_group=group,split=split,user_key=user,**summary))
            for key in totals[split]:
                totals[split][key]+=summary[key]
            for row in sorted(detail,key=lambda r:r['excess_over_cap'],reverse=True)[:10]:
                examples.append(dict(outer_held_group=group,split=split,user_key=user,**row))
        if totals!=recorded[group]:
            raise ValueError('recomputed physical counts differ: '+group)
    failing=[r for r in summaries if any(r[k] for k in FLAGS)]
    report=dict(schema='v3_minloop_physics_audit/1',protocol_sha256=sha(protocol_path),
        prepared_manifest_sha256=sha(folder/'manifest.json'),additional_fits=0,
        count_recomputation_matches=True,violating_fold_user_splits=len(failing),
        affected_users=sorted({r['user_key'] for r in failing}),
        independent_rows_caution='Same users/dates repeat across outer folds; do not sum as unique observations.',
        decision='C1/C2 remain blocked; no clipping, tolerance change, user deletion or automatic fallback.',
        cause_status='Unresolved. Counts do not prove multiplier faults or physical non-containment.')
    out.mkdir(parents=True)
    for name,records,fields in [('by_user.csv',summaries,list(summaries[0])),
        ('examples.csv',examples,['outer_held_group','split','user_key','timestamp','truth','bus','cap','tolerance','excess_over_cap','flags'])]:
        with (out/name).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(records)
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    diagnose(args.root,args.out)
