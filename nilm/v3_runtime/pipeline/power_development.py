"""Explicit, non-nested V3 power research. Never creates deployable weights."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .group_oof import group_folds
from ..models.power_objective import user_power_score


def development_folds(users, mapping, confirmed, mode, held_groups):
    folds = group_folds(users, mapping, confirmed)
    available = {g for _, _, g in folds}
    held = list(held_groups or [])
    if mode not in {'d0', 'd1', 'd2'} or len(available) < 3:
        raise ValueError('power development requires d0/d1/d2 and >=3 active groups')
    if len(held) != len(set(held)) or set(held)-available:
        raise ValueError('duplicate or unknown development groups')
    if mode == 'd0' and len(held) != 1:
        raise ValueError('d0 requires exactly one explicitly chosen development group')
    if mode == 'd1' and not 2 <= len(held) < len(available):
        raise ValueError('d1 requires >=2 and fewer than all active groups')
    if mode == 'd2' and held:
        raise ValueError('d2 evaluates all active groups; omit --dev-groups')
    return [(tr, te, 'dev_hold_'+g) for tr, te, g in folds if mode == 'd2' or g in held]


def export_predictions(model, params, X, data, pre, masks):
    """Separate train/validation/development; no calibration, fusion or routing."""
    rows = []
    for split, mask in masks.items():
        if not mask.any():
            continue
        users = data['user'][mask]
        index = data['index'][mask]
        caps = np.asarray([pre[u]['cap'] for u in users])
        power = np.maximum(0., model.predict(X[mask], index=index).reshape(-1))
        reference = (model.predict_state_power(X[mask], index=index).reshape(-1)
                     if params.get('freeze_state_decision') else power)
        reference = np.maximum(0., reference)
        probability = (model.predict_state_probability(X[mask], index=index).reshape(-1)
                       if params.get('state_head_enabled') else np.full(len(users), np.nan))
        truth = data['y_phys'][mask, 0]
        for i, user in enumerate(users):
            threshold = float(pre[user]['on_thr_w'])
            rows.append(dict(model=model.name, split=split, user_key=user,
                timestamp=index[i].isoformat(), truth=float(truth[i]),
                raw_power=float(power[i]*caps[i]), reference_power=float(reference[i]*caps[i]),
                probability=float(probability[i]), cap=float(caps[i]), on_threshold=threshold,
                pred_state=int(reference[i]*caps[i] >= threshold),
                state_policy='fixed_reference_power_on_threshold_no_postprocess'))
    return rows


def run_development(pre, users, cfg, out, trainer, version):
    pooled = cfg['pooled']; dev = pooled['power_development']
    if set(users) != set(pooled['site_groups']) or set(pre) != set(users):
        raise ValueError('development users must exactly match the active split manifest')
    folds = development_folds(users, pooled['site_groups'], pooled.get('site_groups_confirmed'),
                              dev['mode'], dev.get('held_groups'))
    if pooled.get('group_oof', {}).get('enabled'):
        raise ValueError('development must explicitly disable nested OOF')
    if not any(s['name'] == 'transformer' for s in cfg['models']):
        raise ValueError('power development requires Transformer; Ridge is only a parallel reference')
    names = [s['name'] for s in cfg['models']]
    if len(names) != len(set(names)) or set(names)-{'ridge','transformer'}:
        raise ValueError('development supports unique Ridge/Transformer candidates only')
    for s in cfg['models']:
        if s['name'] == 'transformer' and (not s['params'].get('user_balanced') or
                                          not s['params'].get('state_head_enabled')):
            raise ValueError('power development requires user_balanced=true and state_head_enabled=true for real state-target supervision')
        if s['name'] == 'transformer' and (not s['params'].get('freeze_state_decision') or
                                          s['params'].get('state_gate_enabled')):
            raise ValueError('power development requires frozen reference and no state gate')
    if dev.get('selection_epochs') and not dev.get('training_selection_groups'):
        raise ValueError('fixed epoch selection requires explicit training-pool held groups')
    if dev.get('training_selection_groups'):
        from .training_group_selection import selection_plan
        for tr, te, tag in folds:
            selection_plan(tr, te, pooled['site_groups'], dev['training_selection_groups'])
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema='v3_power_development/1', evaluation_scope='development',
        power_release_status='research_only', mode=dev['mode'],
        calibration=dict(gain=1., offset_cap=0., fusion=0.), automatic_model_selection=False,
        folds=[dict(train_users=tr, development_users=te, tag=tag) for tr, te, tag in folds],
        note='Validation controls early stopping. Development labels are not blind-test evidence.',
        provenance=version)
    if dev.get('training_selection_groups'):
        manifest.update(automatic_model_selection=True,
            selection_scope='training_pool_groups_only',
            training_selection_groups=dev['training_selection_groups'],
            fit_sets_upper_bound=len(folds)*(len(dev['training_selection_groups'])*(1+len(dev.get('selection_epochs') or [0]))+2),
            pretraining_fit_sets=len(folds)*(len(dev['training_selection_groups'])+1))
    manifest['independent_power_encoder'] = bool(next(s['params'] for s in cfg['models'] if s['name']=='transformer').get('power_independent_encoder', False))
    manifest['residual_condition'] = next(s['params'] for s in cfg['models'] if s['name']=='transformer').get('power_residual_condition', 'full')
    if dev.get('selection_epochs'):
        manifest['selection_epochs'] = dev['selection_epochs']
    (out/'development_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    # Guard root as well as per-fold artifacts; deliberately no model pickle export.
    (out/'meta.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    inner = deepcopy(cfg)
    inner['pooled']['inner_lightweight'] = True
    rows = []
    for tr, te, tag in folds:
        if dev.get('training_selection_groups'):
            from .training_group_selection import run_selected_fold
            run_selected_fold(pre, tr, te, inner, out, tag, trainer, version)
        else:
            trainer({u: pre[u] for u in tr+te}, tr, te, inner, out, tag, version)
        frame = pd.read_csv(out/tag/'development_predictions.csv')
        for (model, split), part in frame.groupby(['model', 'split']):
            values = user_power_score(part.truth/part.cap, part.raw_power/part.cap, part.user_key)
            for user, metrics in values.items():
                sub = part[part.user_key == user]
                err = sub.raw_power-sub.truth
                # Fixed reference threshold diagnostic, NOT historical deployment F1.
                if 'pred_state' in sub:
                    actual = sub.truth >= sub.on_threshold
                    predicted = sub.pred_state.astype(bool)
                    tp = int((actual & predicted).sum()); fp = int((~actual & predicted).sum())
                    fn = int((actual & ~predicted).sum()); tn = int((~actual & ~predicted).sum())
                    state = dict(reference_tp=tp, reference_fp=fp, reference_fn=fn, reference_tn=tn,
                        reference_f1=2*tp/max(2*tp+fp+fn, 1))
                else:
                    state = {}
                rows.append(dict(fold=tag, model=model, split=split, user_key=user,
                    n_points=len(sub), mae=float(np.abs(err).mean()),
                    rmse=float(np.sqrt(np.mean(err**2))), signed_bias_w=float(err.mean()), **state, **metrics,
                    energy_ratio=float(sub.raw_power.sum()/sub.truth.sum()) if sub.truth.sum() else None))
    pd.DataFrame(rows).to_csv(out/'development_metrics_by_user.csv', index=False)
    table = pd.DataFrame(rows)
    macro = []
    for (model, split), part in table.groupby(['model', 'split']):
        macro.append(dict(model=model, split=split, user_fold_rows=len(part),
            n_users=int(part.user_key.nunique()),
            **{m: float(part[m].mean()) for m in ['relative_mae','sae','r2','mae','rmse']},
            note='Equal user-fold mean; train/validation users repeat across development folds'))
    (out/'development_summary.json').write_text(json.dumps(macro, indent=2), encoding='utf-8')
    # No test-label-dependent candidate selection or release qualification.
    return dict(execution_completed=True, evaluation_scope='development',
                power_release_status='research_only', fit_sets=len(folds))
