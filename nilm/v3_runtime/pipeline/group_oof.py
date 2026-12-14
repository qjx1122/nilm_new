"""Actual leave-group-out refits, precision-constrained state selection and power calibration.
Only the outer TRAIN pool may be passed to build_oof. No per-device exceptions.
"""
from copy import deepcopy
import hashlib
import json
import time
from .fold_cache import timing
from pathlib import Path

import numpy as np
import pandas as pd

from nilm.v3_runtime.pipeline.pooled_policy import postprocess_contiguous


def group_folds(users, mapping, confirmed=False):
    users = sorted(users)
    if confirmed is not True:
        raise ValueError('site mapping requires explicit operator confirmation; IDs alone do not confirm a physical site')
    if len(set(users)) != len(users) or set(users) != set(mapping):
        raise ValueError('site mapping must cover exactly the training experiment users')
    if any(not isinstance(g, str) or not g or not g.replace('_', '').isalnum() for g in mapping.values()):
        raise ValueError('site IDs must be nonempty safe alphanumeric identifiers')
    groups = sorted(set(mapping.values()))
    if len(groups) < 2:
        raise ValueError('at least two independent groups are required')
    return [(sorted(u for u in users if mapping[u] != group),
             sorted(u for u in users if mapping[u] == group), group) for group in groups]


def apply_power_calibration(prediction, caps, policy):
    gain, offset = float(policy.get('gain', 1)), float(policy.get('offset_cap', 0))
    if not np.isfinite([gain, offset]).all() or gain <= 0:
        raise ValueError('invalid power calibration')
    return np.maximum(0., np.asarray(prediction, float).reshape(-1)*gain +
                      np.asarray(caps, float)*offset)


def _metrics(y, state):
    y, state = np.asarray(y, bool), np.asarray(state, bool)
    tp, fp = int(np.sum(y & state)), int(np.sum(~y & state))
    fn, tn = int(np.sum(y & ~state)), int(np.sum(~y & ~state))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                recall=tp/(tp+fn) if tp+fn else None,
                fpr=fp/(fp+tn) if fp+tn else None)


def state_rank(per_user, cfg):
    """Guard recall and false-positive rate before F1; single-class users retained."""
    vals = list(per_user.values())
    if not vals:
        raise ValueError('empty OOF validation')
    target = float(cfg.get('state_f1_target', .9))
    max_fpr, min_recall = float(cfg.get('max_fpr', .1)), float(cfg.get('min_recall', .85))
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in [target, max_fpr, min_recall]):
        raise ValueError('state targets must be finite in [0,1]')
    violations = sum((v['recall'] is not None and v['recall'] < min_recall) or
                     (v['fpr'] is not None and v['fpr'] > max_fpr) for v in vals)
    # F1 is not a meaningful success criterion for a genuinely all-off block.
    two_or_on = [v['f1'] for v in vals if v['tp']+v['fn'] > 0]
    if not two_or_on:
        two_or_on = [1. - v['fpr'] for v in vals]
    return (-violations, -sum(v <= target for v in two_or_on), min(two_or_on),
            float(np.mean(two_or_on)), -float(np.mean([v['fpr'] or 0 for v in vals])))


def _state_scores(frame, policy, mapping):
    per_user = {}
    for user, block in frame.groupby('user_key', sort=True):
        if policy['path'] == 'state_head':
            values = block['probability'].to_numpy(float)
            threshold = policy['threshold']
        else:
            values = block['raw_power'].to_numpy(float)
            threshold = (policy['threshold'] * float(block['on_threshold'].iloc[0])
                         if policy.get('threshold_mode', 'on_thr_ratio') == 'on_thr_ratio' else policy['threshold'])
        pred = postprocess_contiguous(values, pd.DatetimeIndex(block['timestamp']), threshold,
                                      policy['post_min_on'], policy['post_fill_short_off'])
        per_user[user] = _metrics(block['truth'].to_numpy(float) >= block['on_threshold'].to_numpy(float), pred)
    # Each physical group contributes once; keep the weakest device as its guard.
    grouped = {}
    for group in sorted(set(mapping.values())):
        values = [v for u, v in per_user.items() if mapping[u] == group]
        if not values:
            continue
        grouped[group] = dict(tp=sum(v['tp'] for v in values), fn=sum(v['fn'] for v in values),
                              f1=min(v['f1'] for v in values if v['tp']+v['fn'] > 0)
                              if any(v['tp']+v['fn'] > 0 for v in values) else 0.,
                              recall=min((v['recall'] for v in values if v['recall'] is not None), default=None),
                              fpr=max((v['fpr'] for v in values if v['fpr'] is not None), default=None))
    return per_user, grouped


def select_state(frame, mapping, cfg):
    candidates = []
    paths = [('power', 'on_thr_ratio', cfg.get('power_threshold_ratios', [.5, 1., 1.5, 2., 3., 5.])),
             ('power', 'absolute', cfg.get('absolute_power_thresholds', [10., 30., 60., 100., 150.]))]
    probability = frame['probability'].to_numpy(float)
    if np.isfinite(probability).all():
        paths.append(('state_head', 'probability', cfg.get('probability_thresholds', [.1, .25, .4, .5, .6, .75, .9])))
    for path, mode, thresholds in paths:
        for threshold in thresholds:
            if not np.isfinite(threshold) or threshold <= 0 or (path == 'state_head' and threshold >= 1):
                raise ValueError('invalid state threshold grid')
            for min_on in cfg.get('min_on_grid', [1, 2]):
                for fill in cfg.get('fill_off_grid', [0, 1]):
                    if not isinstance(min_on, int) or min_on < 1 or not isinstance(fill, int) or fill < 0:
                        raise ValueError('invalid temporal policy grid')
                    policy = dict(path=path, threshold_mode=mode, threshold=float(threshold), post_min_on=min_on, post_fill_short_off=fill)
                    per_user, grouped = _state_scores(frame, policy, mapping)
                    rank = state_rank(grouped, cfg)
                    candidates.append((rank, -fill, -min_on, -abs(float(threshold)-(.5 if path == 'state_head' else 1)),
                                       policy, per_user))
    if not candidates:
        raise ValueError('no state candidates')
    best = max(candidates, key=lambda item: item[:4])
    return dict(policy=best[4], rank=list(best[0]), per_user=best[5], n_candidates=len(candidates),
                source='inner_unknown_group_refits_only', constraints_satisfied=best[0][0] == 0)


def power_diagnostics(frame, policy):
    pred = apply_power_calibration(frame['raw_power'], frame['cap'], policy)
    result = {}
    for user in sorted(frame.user_key.unique()):
        ix = (frame.user_key == user).to_numpy()
        y, p = frame.loc[ix, 'truth'].to_numpy(float), pred[ix]
        cap = frame.loc[ix, 'cap'].to_numpy(float)
        on = y >= frame.loc[ix, 'on_threshold'].to_numpy(float)
        result[user] = dict(relative_mae=float(np.mean(np.abs(p-y)/cap)),
                            relative_bias=float(abs(np.mean((p-y)/cap))),
                            sae=float(abs(np.sum(p-y))/max(abs(np.sum(y)), 1e-9)))
        for name, mask in [('off', ~on), ('on', on)]:
            if mask.any():
                result[user][name+'_mae'] = float(np.mean(np.abs(p[mask]-y[mask])/cap[mask]))
    return result


def power_selection_metrics(frame, policy):
    result = power_diagnostics(frame, policy)
    pred = apply_power_calibration(frame['raw_power'], frame['cap'], policy)
    for user, values in result.items():
        ix = (frame.user_key == user).to_numpy()
        y, p = frame.loc[ix, 'truth'].to_numpy(float), pred[ix]
        sse, sst = float(np.sum((p-y)**2)), float(np.sum((y-y.mean())**2))
        values['r2'] = (1-sse/sst if sst > 0 else (1. if sse == 0 else 0.)) if len(y) >= 2 else -1.
    return result


def select_power(frame, cfg):
    """Global bounded affine calibration, guarded on EVERY inner unknown user."""
    identity = dict(gain=1., offset_cap=0.)
    baseline = power_diagnostics(frame, identity)
    tolerance = float(cfg.get('power_guard_tolerance', .1))
    slack = float(cfg.get('power_guard_slack', .001))
    if not np.isfinite([tolerance, slack]).all() or tolerance < 0 or slack < 0:
        raise ValueError('invalid power safety guards')
    constrained = cfg.get('power_selection', 'legacy') == 'constraints'
    from nilm.v3_runtime.models.power_objective import constraint_rank
    best_rank = constraint_rank(power_selection_metrics(frame, identity), cfg)[0] if constrained else None
    best, best_error = identity, float(np.mean([v['relative_mae'] for v in baseline.values()]))
    diagnostics = baseline
    for gain in cfg.get('power_gains', [.25, .5, .75, 1., 1.25, 1.5, 2., 3.]):
        for offset in cfg.get('power_offsets_cap', [-.02, 0., .02]):
            policy = dict(gain=float(gain), offset_cap=float(offset))
            trial = power_diagnostics(frame, policy)
            safe = all(trial[u][key] <= value*(1+tolerance)+slack
                       for u, values in baseline.items() for key, value in values.items())
            error = float(np.mean([v['relative_mae'] for v in trial.values()]))
            rank = constraint_rank(power_selection_metrics(frame, policy), cfg)[0] if constrained and safe else None
            improves = rank < best_rank if constrained and safe else error < best_error - 1e-12
            if safe and improves:
                best, best_error, diagnostics = policy, error, trial
                if constrained:
                    best_rank = rank
    extra = {}
    if constrained:
        diagnostics = power_selection_metrics(frame, best)
        rank, passed = constraint_rank(diagnostics, cfg)
        extra = dict(rank=list(rank), constraints_satisfied=passed,
                     release_status='eligible_inner_only' if passed else 'not_qualified',
                     selection_objective='user_constraints_then_worst_then_macro')
    return {**extra, **best, 'source': 'inner_unknown_group_refits_only', 'per_user': diagnostics,
            'identity_per_user': baseline, 'guard_tolerance': tolerance, 'guard_slack': slack}


def fit_policies(frame, mapping, cfg):
    required = {'model', 'user_key', 'timestamp', 'truth', 'raw_power', 'cap', 'on_threshold', 'probability'}
    if not required <= set(frame.columns) or frame.empty:
        raise ValueError('missing/empty OOF predictions')
    if set(frame.user_key) != set(mapping):
        raise ValueError('OOF predictions must cover exactly outer training users')
    probability = frame['probability'].to_numpy(float)
    if np.isinf(probability).any() or ((probability[np.isfinite(probability)] < 0) | (probability[np.isfinite(probability)] > 1)).any():
        raise ValueError('invalid OOF probabilities')
    for _, block in frame.groupby('model'):
        finite = np.isfinite(block['probability'].to_numpy(float))
        if finite.any() and not finite.all():
            raise ValueError('partially missing OOF probabilities')
    if 'state_raw_power' in frame and not np.isfinite(frame['state_raw_power'].to_numpy(float)).all():
        raise ValueError('invalid reference-state power cache')
    values = frame[['truth','raw_power','cap','on_threshold']].to_numpy(float)
    if not np.isfinite(values).all() or (frame.cap <= 0).any() or (frame.on_threshold <= 0).any():
        raise ValueError('invalid OOF physical values')
    if pd.to_datetime(frame.timestamp).isna().any() or frame.duplicated(['model','user_key','timestamp']).any():
        raise ValueError('invalid/duplicate OOF timestamps')
    states, powers = {}, {}
    for model, block in frame.groupby('model', sort=True):
        if set(block.user_key) != set(mapping):
            raise ValueError('each model must cover every OOF user')
        states[model] = select_state(
            block.assign(raw_power=block['state_raw_power']) if 'state_raw_power' in block else block, mapping, cfg)
        powers[model] = select_power(block, cfg)
    # State and power have INDEPENDENT model choices. State ranking explicitly guards FP/FN.
    state_model = max(states, key=lambda name: (states[name]['rank'], name))
    if cfg.get('power_selection', 'legacy') == 'constraints':
        power_model = min(powers, key=lambda name: (tuple(powers[name]['rank']), name))
    else:
        power_model = min(powers, key=lambda name: (np.mean([v['relative_mae'] for v in powers[name]['per_user'].values()]), name))
    return dict(state_by_model=states, power_by_model=powers, selected_state_model=state_model,
                selected_power_model=power_model, training_users=sorted(mapping),
                power_release_status=powers[power_model].get('release_status', 'legacy_unqualified'),
                source='actual_inner_group_refits',
                caution='OOF used for internal policy tuning; only untouched outer group is an evaluation')


def build_oof(pre, train_users, base_cfg, out, trainer, version):
    cfg = base_cfg['pooled']['group_oof']
    mapping = {u: base_cfg['pooled']['site_groups'][u] for u in train_users}
    folds = group_folds(train_users, mapping, base_cfg['pooled'].get('site_groups_confirmed', False))
    if len(folds) < 2:
        raise ValueError('need at least two outer-training groups')
    inner_cfg = deepcopy(base_cfg)
    inner_cfg['pooled']['power_constraints'] = {k: v for k, v in cfg.items() if k.startswith('accept_')}
    inner_cfg['pooled']['group_oof'] = {'enabled': False}
    inner_cfg['pooled']['export_oof_predictions'] = True
    inner_cfg['pooled']['inner_lightweight'] = cfg.get('inner_lightweight', True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cached, ledger = [], []
    # pre contains ONLY outer training users. Outer test labels/features cannot enter any refit.
    train_pre = {u: pre[u] for u in train_users}
    for inner_train, inner_test, group in folds:
        tag = 'inner_hold_' + group
        trainer(train_pre, inner_train, inner_test, inner_cfg, out, tag, version)
        file = out/tag/'oof_predictions.csv'
        part = pd.read_csv(file)
        if set(part.user_key) != set(inner_test) or set(inner_train) & set(inner_test):
            raise ValueError('inner OOF coverage/leakage violation')
        cached.append(part)
        ledger.append(dict(held_group=group, train_users=inner_train, test_users=inner_test,
                           prediction_sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    frame = pd.concat(cached, ignore_index=True)
    frame.to_csv(out/'oof_predictions.csv', index=False)
    started = time.perf_counter()
    frozen = fit_policies(frame, mapping, cfg)
    timing(out, "policy_search", time.perf_counter()-started)
    frozen['refits'] = ledger
    (out/'frozen_policy.json').write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding='utf-8')
    return frozen


def separate_acceptance(state_rows, power_rows, expected, cfg):
    """Reporting only. Never used in calibration/selection."""
    expected = set(expected)
    state_results, power_results = [], []
    state_coverage = {r['user_key'] for r in state_rows if r['split'] == 'test'} == expected
    power_coverage = {r['user_key'] for r in power_rows if r['split'] == 'test'} == expected
    for user in sorted(expected):
        ss = [r for r in state_rows if r['user_key'] == user and r['split'] == 'test']
        pp = [r for r in power_rows if r['user_key'] == user and r['split'] == 'test']
        state_ok = len(ss) == 1 and np.isfinite(float(ss[0]['f1'])) and float(cfg.get('state_f1_target', .9)) < float(ss[0]['f1']) <= 1
        fpr, recall = None, None
        if state_ok:
            state_ok = all(k in ss[0] and np.isfinite(float(ss[0][k])) and float(ss[0][k]) >= 0 for k in ['tp','fp','fn','tn'])
            if state_ok:
                tp, fp, fn, tn = [float(ss[0][k]) for k in ['tp','fp','fn','tn']]
                recall = tp/(tp+fn) if tp+fn else None
                fpr = fp/(fp+tn) if fp+tn else None
                state_ok = ((recall is None or recall >= float(cfg.get('min_recall', .85))) and
                            (fpr is None or fpr <= float(cfg.get('max_fpr', .1))))
        state_results.append(dict(user_key=user, passed=bool(state_ok), fpr=fpr, recall=recall,
                                  metrics=ss[0] if len(ss) == 1 else None))
        power_ok = len(pp) == 1 and all(np.isfinite(float(pp[0][k])) for k in ['relative_mae','sae','r2'])
        if power_ok:
            power_ok = (float(pp[0]['relative_mae']) <= float(cfg.get('accept_max_relative_mae', .1)) and
                        float(pp[0]['sae']) <= float(cfg.get('accept_max_sae', .3)) and
                        float(pp[0]['r2']) >= float(cfg.get('accept_min_r2', 0.)))
        power_results.append(dict(user_key=user, passed=bool(power_ok), metrics=pp[0] if len(pp) == 1 else None))
    return dict(state=dict(passed=bool(expected) and state_coverage and all(r['passed'] for r in state_results), users=state_results),
                power=dict(passed=bool(expected) and power_coverage and all(r['passed'] for r in power_results), users=power_results),
                thresholds=dict(state_f1_exclusive=cfg.get('state_f1_target', .9),
                                max_fpr=cfg.get('max_fpr', .1), min_recall=cfg.get('min_recall', .85),
                                relative_mae_max=cfg.get('accept_max_relative_mae', .1),
                                sae_max=cfg.get('accept_max_sae', .3), r2_min=cfg.get('accept_min_r2', 0.)))
