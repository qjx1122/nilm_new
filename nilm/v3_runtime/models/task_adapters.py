"""V3 task fine-tuning with epoch-zero rollback and immutable shared backbone."""
from __future__ import annotations
import hashlib
import numpy as np
from .power_objective import (constraint_rank, continuous_windows,
                              power_point_loss, user_power_score)


def parameter_hash(net, names):
    h = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        if any(name.startswith(prefix) for prefix in names):
            h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def finetune_tasks(net, params, Xw, targets, weights, state_y, state_w,
                   Xw_val=None, power_val=None, state_val=None,
                   power_context=None, power_val_context=None, y_mean=None, y_std=None):
    if params.get('power_objective_audit', False):
        from .audited_power import finetune_audited_power
        return finetune_audited_power(net, params, Xw, targets, weights, state_y, state_w,
            Xw_val=Xw_val, power_val=power_val, state_val=state_val,
            power_context=power_context, power_val_context=power_val_context, y_mean=y_mean, y_std=y_std)
    import torch
    import torch.nn.functional as F
    if state_y is None or net.state_head is None:
        raise ValueError('V3 adapters require real state targets and enabled state head')
    epochs = int(params.get('adapter_epochs', 30)); patience = int(params.get('adapter_patience', 6))
    lr = float(params.get('adapter_lr', .0003)); bs = int(params.get('batch_size', 128))
    energy_weight = float(params.get('power_energy_weight', 0.))
    floor = float(params.get('power_energy_floor', .01))
    if epochs < 1 or patience < 1 or bs < 1 or not np.isfinite([lr, energy_weight, floor]).all() or lr <= 0 or energy_weight < 0 or floor <= 0:
        raise ValueError('invalid adapter optimization settings')
    device = next(net.parameters()).device
    mean = torch.as_tensor([0.] if y_mean is None else y_mean, device=device, dtype=torch.float32)
    std = torch.as_tensor([1.] if y_std is None else y_std, device=device, dtype=torch.float32)
    backbone = ('proj.', 'pos', 'enc.', 'reference_')
    original = parameter_hash(net, backbone)
    net.adapters_active = True
    for p in net.parameters():
        p.requires_grad_(False)
    ledger = {'architecture': 'frozen_backbone_dual_adapter/2', 'backbone_before': original, 'tasks': {}}
    windows = np.empty((0, 16), dtype=int)
    if energy_weight:
        if power_context is None:
            raise ValueError('energy loss requires aligned training context')
        windows = continuous_windows(power_context, int(params.get('power_energy_window', 16)))
        if not len(windows):
            raise ValueError('no complete continuous energy windows; use non-energy ablation')
    ledger['energy_window_count'] = len(windows)

    def outputs(data):
        parts = []
        net.eval()
        with torch.no_grad():
            for start in range(0, len(data), bs):
                x = torch.from_numpy(np.ascontiguousarray(data[start:start+bs])).to(device)
                p, s = net(x)
                parts.append((p.detach(), s.detach()))
        return torch.cat([p for p, _ in parts]), torch.cat([s for _, s in parts])

    initial_power = outputs(Xw)[0] if float(params.get('power_anchor_weight', 0.)) else None
    for task, prefixes, other in [('state', ('state_adapter.', 'state_head.'), ('power_adapter.', 'head.')),
                                   ('power', ('power_adapter.', 'head.'), ('state_adapter.', 'state_head.'))]:
        for name, p in net.named_parameters():
            p.requires_grad_(name.startswith(prefixes))
        unchanged = parameter_hash(net, other); task_before = parameter_hash(net, prefixes)
        checkpoint = {k: v.detach().clone() for k, v in net.state_dict().items() if k.startswith(prefixes)}
        expected = state_val if task == 'state' else power_val
        has_validation = Xw_val is not None and len(Xw_val) > 0 and expected is not None
        frozen_state = task == 'state' and bool(params.get('freeze_state_decision', False))

        def validate():
            power, logit = outputs(Xw_val)
            if task == 'power' and params.get('power_validation', 'mse') == 'user_constraints':
                if power_val_context is None:
                    raise ValueError('macro power validation requires validation users')
                metrics = user_power_score((power_val*std+mean).cpu().numpy(),
                    (power*std+mean).cpu().numpy(), power_val_context['users'])
                rank, passed = constraint_rank(metrics, power_val_context.get('constraints'))
                return rank, dict(per_user=metrics, constraints_satisfied=passed)
            loss = F.binary_cross_entropy_with_logits(logit, expected) if task == 'state' else F.mse_loss(power, expected)
            value = float(loss)
            if not np.isfinite(value):
                raise ValueError('nonfinite adapter validation')
            return (value,), {'loss': value}

        best, initial = validate() if has_validation else (None, None)
        initial_rank = best
        history = []; bad = 0; best_epoch = 0
        reason = 'state_decision_frozen' if frozen_state else 'no_validation' if not has_validation else None
        if reason is None:
            optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
            rng = np.random.default_rng(int(params['random_state']) + (1 if task == 'state' else 2))
            for epoch in range(epochs):
                net.eval(); order = rng.permutation(len(Xw)); total = 0.
                for start in range(0, len(order), bs):
                    ix = order[start:start+bs]
                    x = torch.from_numpy(np.ascontiguousarray(Xw[ix])).to(device)
                    optimizer.zero_grad(set_to_none=True)
                    power, logit = net(x)
                    if task == 'state':
                        loss = (F.binary_cross_entropy_with_logits(logit, state_y[ix], reduction='none')*state_w[ix]).mean()
                    else:
                        y = torch.from_numpy(np.ascontiguousarray(targets[ix])).to(device)
                        w = torch.from_numpy(np.ascontiguousarray(weights[ix])).to(device)
                        ref = initial_power[ix] if initial_power is not None else None
                        loss = power_point_loss(power, y, w, params, mean, std, ref)
                    if not torch.isfinite(loss):
                        raise ValueError('nonfinite '+task+' adapter loss')
                    loss.backward(); optimizer.step(); total += float(loss.detach())*len(ix)
                energy_loss = None
                if task == 'power' and energy_weight:
                    # Complete windows are sampled separately, never constructed from shuffled rows.
                    win_order = rng.permutation(len(windows)); energy_total = 0.
                    window_bs = max(1, bs // windows.shape[1])
                    all_users = np.asarray(power_context['users'])
                    window_users = all_users[windows[:, 0]]
                    counts = {u: np.sum(window_users == u) for u in set(window_users)}
                    for start in range(0, len(win_order), window_bs):
                        wi = win_order[start:start+window_bs]; ix = windows[wi]
                        x = torch.from_numpy(np.ascontiguousarray(Xw[ix.reshape(-1)])).to(device)
                        optimizer.zero_grad(set_to_none=True)
                        power, _ = net(x)
                        p = (power*std+mean).clamp_min(0).reshape(len(ix), -1)
                        y = torch.as_tensor(targets[ix.reshape(-1)], device=device)*std+mean
                        y = y.reshape(len(ix), -1)
                        residual = (p.sum(1)-y.sum(1))/y.sum(1).abs().clamp_min(floor*ix.shape[1])
                        w = torch.tensor([len(windows)/len(counts)/counts[u] for u in window_users[wi]], device=device)
                        el = (F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction='none')*w).mean()
                        (energy_weight*el).backward(); optimizer.step()
                        energy_total += float(el.detach())*len(ix)
                    energy_loss = energy_total/len(windows)
                rank, detail = validate()
                if rank < best:
                    best = rank; bad = 0; best_epoch = epoch+1
                    checkpoint = {k: v.detach().clone() for k, v in net.state_dict().items() if k.startswith(prefixes)}
                else:
                    bad += 1
                history.append(dict(epoch=epoch+1, train_loss=total/len(Xw),
                                    validation_rank=list(rank), validation=detail,
                                    validation_loss=detail.get('loss'), energy_loss=energy_loss))
                if bad >= patience:
                    break
        net.load_state_dict(checkpoint, strict=False)
        if parameter_hash(net, backbone) != original or parameter_hash(net, other) != unchanged:
            raise RuntimeError('V3 fine-tuning changed frozen/other task parameters')
        ledger['tasks'][task] = dict(best_epoch=best_epoch, epoch0_validation=initial,
            epoch0_rank=list(initial_rank) if initial_rank is not None else None,
            best_rank=list(best) if best is not None else None,
            fallback_to_epoch0=best_epoch == 0, reason=reason or ('no_validation_gain' if best_epoch == 0 else 'validation_improved'),
            history=history, task_before=task_before, backbone_unchanged=True,
            other_task_unchanged=True, task_hash=parameter_hash(net, prefixes))
    for p in net.parameters():
        p.requires_grad_(False)
    net.eval(); ledger['backbone_after'] = parameter_hash(net, backbone)
    return ledger
