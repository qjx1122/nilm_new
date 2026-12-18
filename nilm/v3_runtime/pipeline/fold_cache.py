"""Content-addressed fold checkpoints. JSON only; never deserialize model pickles."""
import hashlib
import json
import numpy as np
import pandas as pd
import importlib.metadata
import sys
from pathlib import Path


def fingerprint(pre, train, test, cfg):
    root = Path(__file__).resolve().parents[1]
    sources = sorted(root.rglob('*.py'))
    repo = root.parents[1]
    sources += [repo/'nilm/common/power_level_split.py', repo/'nilm/analysis/power_levels.py']
    h = hashlib.sha256()
    h.update(sys.version.encode())
    for dependency in ["numpy", "pandas", "scikit-learn", "torch"]:
        try:
            h.update((dependency+importlib.metadata.version(dependency)).encode())
        except importlib.metadata.PackageNotFoundError:
            h.update((dependency+":missing").encode())
    for p in sources:
        h.update(p.read_bytes().replace(b'\r\n', b'\n'))
    # Includes arrays, frames, timestamps, thresholds and preprocessing metadata.
    def update(v):
        h.update(type(v).__name__.encode())
        if isinstance(v, dict):
            for k in sorted(v, key=str):
                update(k)
                update(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(str(len(v)).encode())
            for item in v:
                update(item)
        elif isinstance(v, (pd.DataFrame, pd.Series, pd.Index)):
            h.update(pd.util.hash_pandas_object(v, index=True).values.tobytes())
            if isinstance(v, pd.DataFrame):
                update(list(v.columns))
                update([str(d) for d in v.dtypes])
            else:
                update(str(v.dtype))
        elif isinstance(v, np.ndarray):
            update(str(v.dtype))
            update(v.shape)
            if v.dtype.hasobject:
                update(v.tolist())
            else:
                h.update(v.tobytes())
        else:
            h.update(repr(v).encode())
        h.update(b"\x00")
    update(({u: pre[u] for u in sorted(set(train+test))}, train, test, cfg))
    return h.hexdigest()


def restore(folder, key):
    manifest = folder/'checkpoint.json'
    if not manifest.exists():
        return None
    try:
        record = json.loads(manifest.read_text(encoding='utf-8'))
        if record['key'] != key:
            return None
        for name, digest in record['files'].items():
            p = folder/name
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                return None
        return record['result']
    except (OSError, ValueError, KeyError):
        return None


def save(folder, key, result):
    files = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(folder.rglob('*')) if p.is_file()
             and p.name not in {'checkpoint.json', 'checkpoint.tmp', 'timing.jsonl'}
             and 'inner_oof' not in p.relative_to(folder).parts}
    record = dict(key=key, files=files, result={k:v for k,v in result.items() if k!='scaler'})
    tmp = folder/'checkpoint.tmp'
    tmp.write_text(json.dumps(record, default=lambda v: v.item() if hasattr(v, 'item') else str(v)), encoding='utf-8')
    tmp.replace(folder/'checkpoint.json')


def timing(folder, stage, seconds, **extra):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'timing.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(stage=stage, seconds=seconds, **extra))+'\n')
