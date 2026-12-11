#!/usr/bin/env python3
"""Create a physical V3 data snapshot; never edits the source or uses symlinks."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('data_v3'))
    args=p.parse_args();source=args.source.resolve();out=args.out.resolve()
    if not source.is_dir():p.error('source data directory missing')
    if out.exists():p.error('snapshot output must not exist')
    if source==out or source in out.parents or out in source.parents:p.error('source/output must be disjoint')
    paths=[f for kind in ['trains','infers'] for f in (source/kind).rglob('*') if f.is_file()]
    if not paths:p.error('no raw train/infer files')
    hashes={}
    for f in sorted(paths):
        relative=f.relative_to(source);dest=out/relative
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
        before=hashlib.sha256(f.read_bytes()).hexdigest();after=hashlib.sha256(dest.read_bytes()).hexdigest()
        if before!=after:raise ValueError('source changed during snapshot: '+str(f))
        hashes[relative.as_posix()]=after
    (out/'v3_data_manifest.json').write_text(json.dumps(dict(schema='v3_data_snapshot/1',source=str(source),files=hashes),indent=2),encoding='utf-8')
    print('Independent V3 snapshot:',out,'files:',len(hashes))


if __name__=='__main__':main()
