"""V3 private data and output ownership checks. No legacy runtime imports."""
import hashlib
import json
from pathlib import Path


def verify_data(root):
    root=Path(root)
    if root.is_symlink() or any(p.is_symlink() for p in root.parents):
        raise ValueError('V3 data root must not use symlink ancestors')
    manifest=json.loads((root/'v3_data_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema')!='v3_data_snapshot/1':raise ValueError('V3 requires its own data snapshot')
    expected=manifest['files']
    if not expected:raise ValueError('empty V3 data snapshot')
    actual={p.relative_to(root).as_posix() for kind in ['trains','infers'] for p in (root/kind).rglob('*') if p.is_file()}
    if actual!=set(expected):raise ValueError('V3 data snapshot file coverage changed')
    for name,digest in expected.items():
        p=root/name
        if p.is_symlink() or any(a.is_symlink() for a in p.parents) or root.resolve() not in p.resolve().parents:
            raise ValueError('V3 data must be an independent physical copy')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError('V3 data snapshot hash mismatch: '+name)
    return manifest


def claim_output(root):
    root=Path(root).resolve()
    repo=Path(__file__).resolve().parents[3]
    for forbidden in [repo/'outputs',repo/'data']:
        if root==forbidden or forbidden in root.parents:
            raise ValueError('V3 may not write under V1 default data/output roots')
    marker=root/'.v3_owner.json'
    if root.exists() and not marker.exists() and any(root.iterdir()):
        raise ValueError('nonempty output root has no V3 ownership marker; choose a fresh root')
    root.mkdir(parents=True,exist_ok=True)
    if marker.exists():
        if json.loads(marker.read_text()).get('version')!='V3':raise ValueError('foreign output owner')
    else:marker.write_text(json.dumps({'version':'V3'}),encoding='utf-8')
