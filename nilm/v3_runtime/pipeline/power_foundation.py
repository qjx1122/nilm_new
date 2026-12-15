"""G0/G1 artifacts, immutable state traces, and preregistered foundation gates.
No state model loading, selection or parameter updates occur in the B1 runner.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ..models.power_objective import user_power_score

SCHEMA = 'v3_power_foundation/1'
GATES = dict(relative_error_reduction=.20, rescued_users=2,
             nonworsening_groups=6, group_count=8)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def files_digest(root, names):
    return {n:sha(Path(root)/n) for n in names}


def verify_files(root, manifest):
    for name, digest in manifest.items():
        path = (Path(root)/name).resolve()
        if not path.is_relative_to(Path(root).resolve()) or sha(path) != digest:
            raise ValueError('asset/input SHA mismatch: '+name)


def validate_trace(meta, trace):
    from .pooled_policy import postprocess_contiguous
    frozen=meta.get('group_oof_policy')
    if not frozen or meta.get('inner_lightweight') or meta.get('power_release_status')=='research_only':
        raise ValueError('full formal reference policy required')
    sm,pm=meta['selected_model_by_validation'],meta['selected_power_model_by_validation']
    if sm!=frozen['selected_state_model'] or pm!=frozen['selected_power_model']:
        raise ValueError('formal selected model mismatch')
    for model,raw,output in [(pm,'raw_power','baseline_power'),('ridge','ridge_raw_power','ridge_power')]:
        policy=frozen['power_by_model'][model]
        expected=np.maximum(0.,trace[raw].to_numpy()*float(policy['gain'])+trace.cap.to_numpy()*float(policy.get('offset_cap',0)))
        if not np.allclose(expected,trace[output],rtol=1e-10,atol=1e-9):
            raise ValueError('formal deployed power calibration mismatch')
    policy=frozen['state_by_model'][sm]['policy']
    for _,part in trace.groupby('user_key',sort=False):
        paths=set(part.state_path)
        if paths=={'time_prior_bus_unavailable'}:
            prior=meta['bus_fallback_policy']['time_prior']
            values,threshold,min_on,fill=part.pred_prob,float(prior['threshold']),1,0
        else:
            if paths!={policy['path']}:
                raise ValueError('formal deployment state path mismatch')
            min_on,fill=policy['post_min_on'],policy['post_fill_short_off']
            if policy['path']=='state_head':
                values,threshold=part.pred_prob,float(policy['threshold'])
            else:
                threshold=float(policy['threshold'])
                if policy.get('threshold_mode','on_thr_ratio')=='on_thr_ratio':
                    threshold*=float(part.on_threshold.iloc[0])
                values=part.state_power
        pred=postprocess_contiguous(np.asarray(values,float),pd.DatetimeIndex(pd.to_datetime(part.timestamp)),threshold,min_on,fill)
        if not np.array_equal(pred,part.pred_state.to_numpy()):
            raise ValueError('formal deployed state policy trace mismatch')


def export_inputs(folder, data, Xs, m_train, m_test, state_rows, power_rows, selected_state, selected_power, mapping):
    """Explicit opt-in on FULL formal folds, after original model/policy selection.
    Original selected deployment-state trace is copied, never recomputed from B1.
    """
    folder = Path(folder)
    meta = json.loads((folder/'meta.json').read_text(encoding='utf-8'))
    if meta.get('inner_lightweight') or not meta.get('group_oof_policy'):
        raise ValueError('foundation requires full formal group-OOF reference, not research/reference diagnostics')
    if set(meta['train_users']) & set(meta['test_users']):
        raise ValueError('reference train/held overlap')
    if {mapping[u] for u in meta['train_users']} & {mapping[u] for u in meta['test_users']}:
        raise ValueError('reference physical groups overlap')
    trace = pd.DataFrame(state_rows)
    trace = trace[trace.model == selected_state].drop(columns='model').reset_index(drop=True)
    power = pd.DataFrame(power_rows)
    keys=['user_key','timestamp']
    expected=pd.MultiIndex.from_arrays([data['user'][m_test],
        [t.isoformat() for t in data['index'][m_test]]],names=keys)
    def aligned(part):
        if part.duplicated(keys).any() or len(part)!=len(expected):
            raise ValueError('duplicate/missing held row coverage')
        indexed=part.set_index(keys)
        if set(indexed.index)!=set(expected):
            raise ValueError('held row coverage mismatch')
        return indexed.reindex(expected).reset_index()
    trace=aligned(trace)
    powers = {}
    for model, part in power.groupby('model', sort=False):
        part=aligned(part)
        if not part[['user_key','timestamp']].reset_index(drop=True).equals(trace[['user_key','timestamp']]):
            raise ValueError('baseline/state row mismatch')
        powers[model] = part
    if selected_power not in powers or 'ridge' not in powers:
        raise ValueError('formal selected power and fixed Ridge reference required')
    held_users = data['user'][m_test]
    held_times = [t.isoformat() for t in data['index'][m_test]]
    if trace.user_key.tolist() != held_users.tolist() or trace.timestamp.tolist() != held_times:
        raise ValueError('feature/state held row coverage mismatch')
    chosen = powers[selected_power]
    trace['baseline_power'] = chosen.deployed_power.to_numpy()
    trace['raw_power'] = chosen.raw_power.to_numpy()
    trace['ridge_power'] = powers['ridge'].deployed_power.to_numpy()
    trace['ridge_raw_power'] = powers['ridge'].raw_power.to_numpy()
    trace['truth'] = chosen.truth.to_numpy()
    trace['cap'] = chosen.cap.to_numpy()
    trace['on_threshold'] = chosen.on_threshold.to_numpy()
    if not np.isfinite(trace.select_dtypes(include='number')).all().all():
        raise ValueError('nonfinite formal baseline trace')
    validate_trace(meta,trace)
    np.savez_compressed(folder/'foundation_inputs.npz', X_train=Xs[m_train],
        y_train=data['y_norm'][m_train,0], users_train=data['user'][m_train].astype(str), X_held=Xs[m_test])
    trace.to_csv(folder/'foundation_trace.csv', index=False)
    names = ['meta.json','foundation_inputs.npz','foundation_trace.csv']
    names += [p.relative_to(folder).as_posix() for p in sorted((folder/'models').glob('*')) if p.is_file()]
    if not any(n.endswith('.pkl') for n in names):
        raise ValueError('reference model assets missing')
    dump(folder/'foundation_manifest.json', dict(schema=SCHEMA, files=files_digest(folder,names),
        train_users=meta['train_users'], held_users=meta['test_users'], site_groups=mapping,
        state_model=selected_state, power_model=selected_power,
        state_scope='original_full_fold_deployed_policy_outputs; not reference_threshold_diagnostics',
        standalone_inference_replay=False))


def load_reference(folder):
    folder = Path(folder)
    manifest = json.loads((folder/'foundation_manifest.json').read_text(encoding='utf-8'))
    if manifest['schema'] != SCHEMA:
        raise ValueError('invalid foundation schema')
    verify_files(folder,manifest['files'])
    mapping = manifest['site_groups']
    tr, te = manifest['train_users'], manifest['held_users']
    if not tr or not te or set(tr)&set(te) or {mapping[u] for u in tr}&{mapping[u] for u in te}:
        raise ValueError('invalid foundation roles')
    trace = pd.read_csv(folder/'foundation_trace.csv')
    meta=json.loads((folder/'meta.json').read_text(encoding='utf-8'))
    validate_trace(meta,trace)
    required=['truth','cap','baseline_power','raw_power','ridge_power','pred_state','pred_prob','state_power','on_threshold']
    if (not np.isfinite(trace[required]).all().all() or (trace.cap<=0).any()
            or not trace.pred_state.isin([0,1]).all()):
        raise ValueError('invalid original state/power trace')
    if trace.duplicated(['user_key','timestamp']).any() or set(trace.user_key) != set(te):
        raise ValueError('duplicate/missing reference held users')
    with np.load(folder/'foundation_inputs.npz',allow_pickle=False) as z:
        arrays = {k:z[k] for k in ['X_train','y_train','users_train','X_held']}
    if (arrays['X_train'].ndim!=2 or arrays['X_held'].ndim!=2
            or arrays['X_train'].shape[1]!=arrays['X_held'].shape[1]
            or not np.isfinite(arrays['X_train']).all() or not np.isfinite(arrays['X_held']).all()
            or not np.isfinite(arrays['y_train']).all()):
        raise ValueError('invalid feature matrices')
    if (set(arrays['users_train']) != set(tr) or len(arrays['X_held']) != len(trace)
            or len(arrays['X_train']) != len(arrays['users_train'])
            or len(arrays['y_train']) != len(arrays['users_train'])):
        raise ValueError('foundation feature/role coverage mismatch')
    return manifest, arrays, trace


def scores(frame, column):
    values = user_power_score(frame.truth/frame.cap, frame[column]/frame.cap, frame.user_key)
    for user, v in values.items():
        v['passed'] = v['relative_mae'] <= .1 and v['sae'] <= .3 and v['r2'] >= 0
    return values


def foundation_gate(frame, mapping):
    if frame.duplicated(['user_key','timestamp']).any():
        raise ValueError('held users must be evaluated exactly once')
    if not np.isfinite(frame[['truth','cap','baseline_power','ridge_power','b1_power']]).all().all() or (frame.cap <= 0).any():
        raise ValueError('invalid common scoring rows')
    reports = {name:scores(frame,col) for name,col in [('baseline','baseline_power'),('ridge','ridge_power'),('b1','b1_power')]}
    base, ridge, candidate = (reports[n] for n in ['baseline','ridge','b1'])
    mean = lambda values,key: float(np.mean([v[key] for v in values.values()]))
    passed = lambda values: {u for u,v in values.items() if v['passed']}
    groups = sorted({mapping[u] for u in candidate})
    wins = 0
    for group in groups:
        users = [u for u in candidate if mapping[u] == group]
        wins += all(np.mean([candidate[u][k] for u in users]) <= np.mean([base[u][k] for u in users]) for k in ['relative_mae','sae'])
    checks = dict(eight_groups=len(groups)==GATES['group_count'],
        rmae_reduced_20pct=mean(candidate,'relative_mae') <= .8*mean(base,'relative_mae'),
        sae_reduced_20pct=mean(candidate,'sae') <= .8*mean(base,'sae'),
        rescue_two_users=len(passed(candidate)-passed(base)) >= GATES['rescued_users'],
        retain_baseline_passes=passed(base) <= passed(candidate),
        six_groups_nonworsening=wins >= GATES['nonworsening_groups'],
        worst_r2_nonworsening=min(v['r2'] for v in candidate.values()) >= min(v['r2'] for v in base.values()),
        no_worse_ridge_rmae=mean(candidate,'relative_mae') <= mean(ridge,'relative_mae'),
        no_worse_ridge_sae=mean(candidate,'sae') <= mean(ridge,'sae'),
        no_fewer_ridge_passes=len(passed(candidate)) >= len(passed(ridge)))
    return dict(schema=SCHEMA, checks=checks, foundation_passed=all(checks.values()),
        per_user=reports, nonworsening_groups=int(wins), thresholds=GATES,
        power_release_status='research_only', deployment_qualified=False)
