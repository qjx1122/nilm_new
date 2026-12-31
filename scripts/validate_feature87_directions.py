"""Validate feature 87 on a chronological holdout using local user CSV files."""
import argparse
import json
from pathlib import Path

import pandas as pd

from nilm.analysis.feature87 import _match, _references
from nilm.analysis.feature87_detector import detect, fit_profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--split', default='2026-04-01')
    parser.add_argument('--end', default='2026-05-04')
    parser.add_argument('--threshold', type=float, default=50.)
    parser.add_argument('--target-column', default='p1')
    args = parser.parse_args()
    bus = next(args.directory.glob('*-Ch1-*.csv'))
    branch = next(p for p in args.directory.glob('*.csv') if p != bus)
    b = pd.read_csv(bus, usecols=['event_time', 'load_iden_data87'])
    s = pd.Series(pd.to_numeric(b.load_iden_data87, errors='coerce').to_numpy(),
                  index=pd.to_datetime(b.event_time)).sort_index()
    s = s[~s.index.duplicated()].replace([-2147483648, 2147483647], float('nan')).dropna()
    s = s[s.abs() <= 1000]
    columns = args.target_column.split('+')
    f = pd.read_csv(branch, usecols=['time', *columns])
    values = f[columns].apply(pd.to_numeric, errors='coerce').sum(axis=1, min_count=len(columns))
    target = pd.Series(values.to_numpy(),
                       index=pd.to_datetime(f.time)).sort_index()
    target = target[~target.index.duplicated()]
    split, end = pd.Timestamp(args.split), pd.Timestamp(args.end)
    refs = _references(target, args.threshold)
    train_refs = [t for t in refs if t < split]
    test_refs = [t for t in refs if split <= t < end]
    # Include historical context for causal baselines, then score only holdout times.
    profile = fit_profile(s[s.index < split], train_refs)
    events, detail = detect(s[s.index < end], profile)
    events = [t for t in events if split <= t < end]
    down = [t for t in events if detail.set_index('event_time').loc[t, 'direction'] == 'down']
    mad_only, _ = detect(s[s.index < end], profile, magnitude_trigger=False)
    mad_only = [t for t in mad_only if split <= t < end]
    print('Training direction counts:', profile['direction_counts'])
    print('Training magnitude gate:', profile['magnitude_gate'])
    for name, candidates in [('gated-two-sided', events), ('gated-down-only', down),
                             ('mad-only-with-gate', mad_only)]:
        matches = _match(candidates, test_refs, 15)
        tp, fp, fn = len(matches), len(candidates)-len(matches), len(test_refs)-len(matches)
        print(json.dumps(dict(model=name, tp=tp, fp=fp, fn=fn,
              precision=tp/len(candidates) if candidates else None,
              recall=tp/len(test_refs) if test_refs else None,
              f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)))
    for t in pd.to_datetime(['2026-04-30 12:56:19', '2026-05-02 11:56:54']):
        if t in s.index:
            print('Observed:', t, 'value:', s.loc[t], 'accepted nearby:',
                  [str(e) for e in events if abs((e-t).total_seconds()) <= 15*60])


if __name__ == '__main__':
    main()
