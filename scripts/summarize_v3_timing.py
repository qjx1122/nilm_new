#!/usr/bin/env python3
"""Summarize existing timing JSONL in a run directory or ZIP; no model imports.
Stage timers nest; never add all stages to estimate wall time. Logs can contain
multiple attempts/resumes. An active fit has no model_fit record until it ends.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import zipfile


def summarize(path):
    groups = defaultdict(list)
    malformed = []
    summary = None
    if path.is_file():
        with zipfile.ZipFile(path) as z:
            texts = [(n, z.read(n).decode('utf-8-sig')) for n in z.namelist() if n.endswith('timing.jsonl')]
            if 'run_summary.json' in z.namelist():
                summary = json.loads(z.read('run_summary.json'))
    else:
        texts = [(p.relative_to(path).as_posix(), p.read_text(encoding='utf-8-sig'))
                 for p in sorted(path.rglob('timing.jsonl'))]
        if (path/'run_summary.json').exists():
            summary = json.loads((path/'run_summary.json').read_text(encoding='utf-8'))
    for name, text in texts:
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                seconds = float(r['seconds'])
                stage = r['stage']
            except (ValueError, KeyError, TypeError):
                malformed.append(dict(file=name, line=line_number))
                continue
            scope = 'inner' if 'inner_oof' in Path(name).parts else 'outer'
            groups[scope, stage, r.get('model', '')].append(seconds)
    return dict(source=str(path), timing_files=len(texts),
        subprocess_seconds=summary.get('seconds') if summary else None,
        note='Nested/cumulative timers; sums are not additive. Repeated attempts are retained; active fits are not yet timed. Subprocess seconds exclude final packaging.',
        malformed_lines=malformed,
        stages=[dict(scope=k[0], stage=k[1], model=k[2], count=len(v),
                     sum_seconds=sum(v), median_seconds=statistics.median(v), max_seconds=max(v))
                for k, v in sorted(groups.items())])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if not a.run.exists():
        p.error('Run directory or ZIP does not exist')
    result = json.dumps(summarize(a.run), ensure_ascii=False, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(result, encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
