"""Explicit opt-in date expansion for users absent from a pinned model's train pool."""
from copy import deepcopy
import json
from pathlib import Path


def training_users(model_dir):
    meta = json.loads((Path(model_dir)/'meta.json').read_text(encoding='utf-8'))
    users = meta.get('train_users')
    if not isinstance(users, list) or not users or any(not isinstance(u, str) or not u for u in users):
        raise ValueError('Expansion requires a nonempty train_users list in the fixed model meta.json')
    return set(users)


def select_windows(user, cfg, trained):
    cfg = deepcopy(cfg)
    member = user in trained
    selection = {'is_training_user': member, 'mode': 'infer_only' if member else 'train_infer_union',
                 'membership_source': 'fixed_model_meta.train_users'}
    if not member:
        windows = [{'section': name, **deepcopy(cfg[name])} for name in ['train', 'infer']
                   if isinstance(cfg.get(name), dict)]
        if not windows:
            raise ValueError('No train/infer time windows configured for non-training user')
        cfg['_inference_time_windows'] = windows
        selection['windows'] = windows
    cfg['_inference_selection'] = selection
    return cfg


def merge_scans(primary, secondary):
    """infers first; include trains files without changing any training scan."""
    candidates = [s for s in [primary, secondary] if s is not None]
    if not candidates:
        return None
    for scan in candidates:
        if not scan.ok:
            raise ValueError(f'Cannot include all sources: {scan.message}')
    out = deepcopy(candidates[0])
    for field in ['bus_files', 'branch_files']:
        paths = []
        seen = set()
        for scan in candidates:
            for path in getattr(scan, field):
                key = str(Path(path).resolve())
                if key not in seen:
                    paths.append(path)
                    seen.add(key)
        setattr(out, field, paths)
    return out
