"""V3 research-only frozen pretraining exchange; tensor-only, fail-closed."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .snapshot_paths import io_path


PREFIXES = ('proj.', 'pos', 'enc.', 'head.', 'state_head.')


def array_hash(value):
    if value is None:
        return None
    a = np.ascontiguousarray(value)
    return hashlib.sha256((str(a.shape) + str(a.dtype)).encode() + a.tobytes()).hexdigest()


def shared_state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()
            if k.startswith(PREFIXES)}


def state_hash(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(array_hash(v.cpu().numpy()).encode())
    return h.hexdigest()


def snapshot_key(params, arrays, feature_names, device, net):
    import torch
    # These knobs are used only AFTER the shared pretraining stage.
    effective = {k: v for k, v in params.items()
                 if not k.startswith(('adapter_', 'power_', 'pretraining_snapshot_'))
                 and k not in {'adapters_enabled', 'freeze_state_decision'}}
    root = Path(__file__).resolve().parents[1]
    source = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob('*.py'))}
    evidence = dict(schema='v3_pretraining_snapshot/1', params=effective,
                    arrays={k: array_hash(v) for k, v in arrays.items()},
                    features=list(feature_names) if feature_names is not None else None,
                    device=str(device), torch=str(torch.__version__), numpy=str(np.__version__),
                    source=source, initialization=state_hash(shared_state(net)))
    key = hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return key


def restore(path, key, net):
    import torch
    # Never load whole Python models or untrusted pickle classes.
    with io_path(path).open('rb') as stream:
        data = torch.load(stream, map_location='cpu', weights_only=True)
    if data['key'] != key or data['schema'] != 'v3_pretraining_snapshot/1':
        raise ValueError('Pretraining snapshot identity mismatch')
    weights = data['state']
    expected = shared_state(net)
    if weights.keys() != expected.keys() or data['state_hash'] != state_hash(weights):
        raise ValueError('Pretraining snapshot state integrity mismatch')
    for k, v in weights.items():
        if v.shape != expected[k].shape or v.dtype != expected[k].dtype or not torch.isfinite(v).all():
            raise ValueError('Invalid pretraining snapshot tensor: ' + k)
    net.load_state_dict(weights, strict=False)  # only validated shared keys, no adapter/reference state
    return data['state_hash']


def publish(path, key, net):
    import torch
    path = io_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = shared_state(net)
    digest = state_hash(weights)
    # Exclusive creation: never silently replace a producer's frozen baseline.
    try:
        with path.open('xb') as f:
            torch.save(dict(schema='v3_pretraining_snapshot/1', key=key,
                            state=weights, state_hash=digest), f)
    except FileExistsError:
        raise ValueError('Snapshot already exists; use a new batch cache') from None
    except BaseException:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass  # preserve the original I/O/serialization exception
        raise
    return digest
