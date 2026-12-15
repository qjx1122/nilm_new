"""Research-only training-pool group selection; outer labels never select candidates."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from ..models.power_objective import constraint_rank, user_power_score


def selection_plan(train_users, outer_users, mapping, groups):
    groups = list(groups)
    available = {mapping[u] for u in train_users}
    if not groups or len(groups) != len(set(groups)) or not set(groups) <= available:
        raise ValueError('selection groups must be unique and entirely in the outer training pool')
    if set(train_users) & set(outer_users) or available & {mapping[u] for u in outer_users}:
        raise ValueError('outer groups overlap training pool')
    if len(available) - 1 < 2:
        raise ValueError('need >=2 training groups after internal holdout')
    return [([u for u in train_users if mapping[u] != g],
             [u for u in train_users if mapping[u] == g], g) for g in groups]


def choose_candidate(scores, constraints):
    ranks = {name: constraint_rank(value, constraints)[0] for name, value in scores.items()}
    # Strict gain required; ties always retain the unadapted baseline.
    return ('residual' if ranks['residual'] < ranks['off'] else 'off'), ranks



def checkpoint_candidates(epochs):
    if not epochs or any(type(e) is not int or e < 1 for e in epochs) or list(epochs) != sorted(set(epochs)):
        raise ValueError('selection epochs must be positive, unique and increasing')
    return ['off'] + ['epoch_'+str(e) for e in epochs]


def choose_checkpoint(scores, constraints, epochs):
    names = checkpoint_candidates(epochs)
    if set(scores) != set(names):
        raise ValueError('checkpoint candidate coverage mismatch')
    ranks = {name: constraint_rank(scores[name], constraints)[0] for name in names}
    # Stable order gives off priority, then the smallest epoch, on exact rank ties.
    return min(names, key=lambda name: ranks[name]), ranks


def choose_independent_checkpoint(scores, constraints, epochs):
    # A new Encoder must rescue at least one held user, retain all OFF passes,
    # and not worsen either macro error. Never trade known passing users away.
    _, ranks = choose_checkpoint(scores, constraints, epochs)
    users = set(scores['off'])
    if any(set(values) != users for values in scores.values()):
        raise ValueError('independent checkpoint user coverage mismatch')
    passing = lambda values: {u for u, v in values.items() if constraint_rank({u:v}, constraints)[1]}
    baseline_pass = passing(scores['off'])
    eligible = ['off']
    for name in checkpoint_candidates(epochs)[1:]:
        if (baseline_pass <= passing(scores[name]) and ranks[name][0] < ranks['off'][0]
                and ranks[name][2] <= ranks['off'][2] and ranks[name][3] <= ranks['off'][3]):
            eligible.append(name)
    return min(eligible, key=lambda name: ranks[name]), ranks


def verify_fixed_budget(run, epoch):
    ledger = json.loads((run/'transformer_adapter_training.json').read_text())
    task = ledger['tasks']['power']
    if (ledger['objective'].get('fixed_epoch') != epoch or task['best_epoch'] != epoch
            or len(task['history']) != epoch or task['fallback_to_epoch0']):
        raise ValueError('fixed checkpoint budget/identity mismatch')


def verify_pair(off, residual, limit=.1, strict_state=False):
    for file in ['transformer_fit_identity.json']:
        if json.loads((off/file).read_text()) != json.loads((residual/file).read_text()):
            raise ValueError('selection candidate pretraining identity mismatch')
    a = json.loads((off/'transformer_pretraining_snapshot.json').read_text())
    b = json.loads((residual/'transformer_pretraining_snapshot.json').read_text())
    if a['pretraining_skipped'] is not False or b['pretraining_skipped'] is not True:
        raise ValueError('selection snapshot skip flags mismatch')
    if a['mode'] != 'write' or b['mode'] != 'read' or any(a[k] != b[k] for k in ['key','state_hash']):
        raise ValueError('selection snapshot mismatch')
    x = pd.read_csv(off/'development_predictions.csv')
    y = pd.read_csv(residual/'development_predictions.csv')
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        raise ValueError('selection prediction coverage mismatch')
    for frame in [x,y]:
        for k in ['truth','raw_power','reference_power','cap']:
            if not np.isfinite(frame[k]).all():
                raise ValueError('nonfinite selection evidence')
        if (frame.cap <= 0).any() or not np.isfinite(frame.loc[frame.model == 'transformer','probability']).all():
            raise ValueError('invalid selection cap/probability')
    if not np.isfinite(limit) or limit <= 0 or np.any(np.abs(y.raw_power-x.raw_power)/x.cap > limit+1e-6):
        raise ValueError('selection residual exceeds cap-domain trust bound')
    for k in x.columns:
        if k == 'raw_power':
            continue
        if k in {'reference_power', 'probability'}:
            if strict_state and not np.array_equal(x[k].to_numpy(), y[k].to_numpy(), equal_nan=True):
                raise ValueError('independent power encoder changed state/reference outputs: '+k)
            if not np.allclose(x[k], y[k], rtol=1e-7, atol=1e-7, equal_nan=True):
                raise ValueError('selection reference mismatch: '+k)
        elif not x[k].equals(y[k]):
            raise ValueError('selection context mismatch: '+k)


def run_selected_fold(pre, train_users, outer_users, cfg, out, tag, trainer, version):
    """Inner held groups select a path or predeclared fixed budget; never outer labels."""
    out = Path(out)
    pooled = cfg['pooled']
    settings = next(s['params'] for s in cfg['models'] if s['name'] == 'transformer')
    if not settings.get('power_conditional_residual') or not settings.get('power_objective_audit') or settings.get('power_energy_weight', 0.) != 0.:
        raise ValueError('selection requires audited bounded residual with energy disabled')
    groups = pooled['power_development']['training_selection_groups']
    plan = selection_plan(train_users, outer_users, pooled['site_groups'], groups)
    schedule = pooled['power_development'].get('selection_epochs')
    if settings.get('power_independent_encoder') and not schedule:
        raise ValueError('independent power encoder requires predeclared fixed budgets')
    names = checkpoint_candidates(schedule) if schedule else ['off', 'residual']
    if schedule and max(schedule) > int(settings.get('adapter_epochs', 30)):
        raise ValueError('selection epoch exceeds adapter_epochs')
    folder = out/(tag+'_selection')
    if folder.exists():
        raise ValueError('selection folder exists; start a new run')
    folder.mkdir(parents=True)
    cache = folder/'frozen_pretraining'
    scores = {name: {} for name in names}
    roles = []

    def fit(tr, te, name, root, fit_tag):
        local = deepcopy(cfg)
        local['pooled']['fold_cache_root'] = str(root)
        for spec in local['models']:
            if spec['name'] == 'transformer':
                spec['params'].pop('power_fixed_epoch', None)
                if schedule and name != 'off':
                    spec['params']['power_fixed_epoch'] = int(name.split('_')[1])
                spec['params'].update(adapters_enabled=name != 'off',
                    pretraining_snapshot_root=str(cache.resolve()),
                    pretraining_snapshot_mode='write' if name == 'off' else 'read')
        # Inner refits receive NO outer user's preprocessed features or labels.
        trainer({u: pre[u] for u in tr+te}, tr, te, local, root, fit_tag, version)
        if schedule and name != 'off':
            verify_fixed_budget(root/fit_tag, int(name.split('_')[1]))
        return root/fit_tag

    for tr, held, group in plan:
        root = folder/('hold_'+group)
        baseline = fit(tr, held, 'off', root, 'off')
        for name in names[1:]:
            residual = fit(tr, held, name, root, name)
            verify_pair(baseline, residual, settings.get('power_residual_limit', .1), strict_state=bool(settings.get('power_independent_encoder')))
        roles.append(dict(group=group, fit_users=tr, selection_users=held))
        for name in names:
            run = root/name
            frame = pd.read_csv(run/'development_predictions.csv')
            part = frame[(frame.model == 'transformer') & (frame.split == 'development')]
            if set(part.user_key) != set(held):
                raise ValueError('selection evidence does not match held group')
            scores[name].update(user_power_score(part.truth/part.cap, part.raw_power/part.cap, part.user_key))
    constraints = pooled.get('power_constraints', pooled.get('group_oof', {}))
    if settings.get('power_independent_encoder'):
        chosen, ranks = choose_independent_checkpoint(scores, constraints, schedule)
    else:
        chosen, ranks = choose_checkpoint(scores, constraints, schedule) if schedule else choose_candidate(scores, constraints)
    # Freeze the choice BEFORE evaluating the outer development group.
    decision = dict(schema='v3_training_group_selection/2' if schedule else 'v3_training_group_selection/1', selected=chosen,
        candidates=names, roles=roles, per_user=scores,
        ranks={k:list(v) for k,v in ranks.items()},
        residual_limit=settings.get('power_residual_limit', .1),
        selection_labels='outer_training_pool_held_groups_only',
        epoch_selection='training_pool_groups_fixed_budget' if schedule else 'fit_users_validation_model_dates', outer_users=outer_users,
        note='research_only; outer development labels are not consulted for selection')
    if settings.get('power_independent_encoder'):
        decision['power_selection_guard'] = 'rescue_held_user_retain_off_passes_macro_errors_nonincreasing'
    decision['independent_power_encoder'] = bool(settings.get('power_independent_encoder', False))
    decision['residual_condition'] = settings.get('power_residual_condition', 'full')
    if schedule:
        decision.update(constraints={k:float(constraints.get(k,v)) for k,v in [('accept_max_relative_mae',.1),('accept_max_sae',.3),('accept_min_r2',0.)]}, selection_epochs=schedule, selected_epoch=0 if chosen=='off' else int(chosen.split('_')[1]),
            fit_date_validation='diagnostic_only_for_fixed_candidates; no epoch rollback',
            fallback='off retained unless internal group rank strictly improves')
    (folder/'training_group_selection.json').write_text(json.dumps(decision, indent=2), encoding='utf-8')
    final_root = folder/'outer_fit'
    baseline = fit(train_users, outer_users, 'off', final_root, 'off')
    selected = baseline
    if chosen != 'off':
        selected = fit(train_users, outer_users, chosen, final_root, chosen)
        verify_pair(baseline, selected, settings.get('power_residual_limit', .1), strict_state=bool(settings.get('power_independent_encoder')))
    shutil.copytree(selected, out/tag)
    (out/tag/'training_group_selection.json').write_text(json.dumps(decision, indent=2), encoding='utf-8')
