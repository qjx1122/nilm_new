"""Opt-in P0 power adaptation: full-objective audit and one joint Adam step.
Legacy adapters are deliberately not routed here unless power_objective_audit=true.
"""
import logging
import time
import numpy as np
from .power_objective import continuous_windows, constraint_rank, user_power_score


def point_terms(pred, target, weight, params, mean, std, reference):
    import torch.nn.functional as F
    u, y = pred*std+mean, target*std+mean
    kind = params['power_loss']
    if kind == 'cap_mse':
        point = (u-y).square()
    elif kind == 'normalized_huber':
        delta = float(params.get('power_huber_delta', .05))
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError('normalized Huber delta must be finite and positive')
        point = F.huber_loss(u, y, reduction='none', delta=delta)/delta
    else:
        raise ValueError('audited power loss requires cap_mse or normalized_huber')
    anchor = ((u-(reference*std+mean)).square()*weight[:, None]).mean()
    return dict(point=(point*weight[:, None]).mean(), anchor=anchor)


def energy_term(pred, target, weights, mean, std, floor):
    """Inputs [windows, points, outputs]; same user/day/continuous windows only."""
    import torch.nn.functional as F
    p = (pred*std+mean).clamp_min(0).sum(dim=(1, 2))
    y = (target*std+mean).sum(dim=(1, 2))
    residual = (p-y)/y.abs().clamp_min(floor*pred.shape[1])
    return (F.smooth_l1_loss(residual, residual.new_zeros(residual.shape), reduction='none')*weights).mean()


def window_plan(context, length, required=False):
    if context is None:
        if required:
            raise ValueError('joint energy requires aligned context')
        return np.empty((0, length), dtype=int), np.empty(0, dtype=np.float32)
    windows = continuous_windows(context, length)
    if required and not len(windows):
        raise ValueError('no complete continuous energy windows')
    if not len(windows):
        return windows, np.empty(0, dtype=np.float32)
    users = np.asarray(context['users'])[windows[:, 0]]
    unique, counts = np.unique(users, return_counts=True)
    count = dict(zip(unique, counts))
    weights = np.asarray([len(windows)/len(unique)/count[u] for u in users], np.float32)
    return windows, weights


def finetune_audited_power(net, params, Xw, targets, weights, state_y, state_w,
                          Xw_val=None, power_val=None, state_val=None,
                          power_context=None, power_val_context=None, y_mean=None, y_std=None):
    import torch
    log = logging.getLogger('nilm_v3.models.audited_power')
    from .task_adapters import parameter_hash
    if not params.get('freeze_state_decision') or state_y is None or net.state_head is None:
        raise ValueError('audited power requires frozen state and real state supervision')
    if params.get('power_validation') != 'user_constraints':
        raise ValueError('audited power requires unchanged user-constraint validation')
    if params.get('power_loss') not in {'cap_mse', 'normalized_huber'}:
        raise ValueError('unknown audited power objective')
    epochs = int(params.get('adapter_epochs', 30)); patience = int(params.get('adapter_patience', 6))
    bs = int(params.get('batch_size', 128)); length = int(params.get('power_energy_window', 16))
    lr = float(params.get('adapter_lr', .0003)); anchor_w = float(params.get('power_anchor_weight', 0.))
    energy_w = float(params.get('power_energy_weight', 0.)); floor = float(params.get('power_energy_floor', .01))
    if min(epochs, patience, bs) < 1 or length < 2 or not np.isfinite([lr, anchor_w, energy_w, floor]).all() or lr <= 0 or floor <= 0 or min(anchor_w, energy_w) < 0:
        raise ValueError('invalid audited optimization settings')
    fixed_epoch = params.get('power_fixed_epoch')
    if fixed_epoch is not None:
        if type(fixed_epoch) is not int or not 1 <= fixed_epoch <= epochs or not params.get('power_conditional_residual'):
            raise ValueError('fixed epoch requires bounded residual and an integer within adapter_epochs')
        epochs = fixed_epoch
        log.info('Predeclared residual budget=%d; fit-date validation is diagnostic, internal held groups select the budget', fixed_epoch)
    device = next(net.parameters()).device
    mean = torch.as_tensor([0.] if y_mean is None else y_mean, dtype=torch.float32, device=device)
    std = torch.as_tensor([1.] if y_std is None else y_std, dtype=torch.float32, device=device)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError('invalid cap-to-z transform')
    y = np.asarray(targets, np.float32); weights = np.asarray(weights, np.float32)
    if len(Xw) == 0 or y.ndim != 2 or y.shape[1] != 1 or len(y) != len(Xw) or weights.shape != (len(Xw),) or not np.isfinite(y).all() or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('invalid audited training coverage/weights')
    has_val = Xw_val is not None and len(Xw_val) > 0 and power_val is not None
    if power_context is not None and len(power_context['users']) != len(Xw):
        raise ValueError('training context must match training rows')
    if has_val and (power_val_context is None or len(power_val_context['users']) != len(Xw_val)):
        raise ValueError('validation context must match model-validation rows')
    val_y = (power_val.detach().cpu().numpy() if hasattr(power_val, 'detach') else np.asarray(power_val)) if has_val else None
    if has_val and (val_y.ndim != 2 or val_y.shape[1] != 1 or len(val_y) != len(Xw_val) or not np.isfinite(val_y).all()):
        raise ValueError('invalid audited validation targets')
    if fixed_epoch is not None and not has_val:
        raise ValueError('fixed epoch still requires fit-user validation diagnostics')
    train_windows, train_window_weights = window_plan(power_context, length, required=energy_w > 0) if energy_w else (np.empty((0,length),int),np.empty(0,np.float32))
    val_windows, val_window_weights = window_plan(power_val_context, length) if energy_w and has_val else (np.empty((0,length),int),np.empty(0,np.float32))
    backbone = ('proj.', 'pos', 'enc.', 'reference_'); other = ('state_adapter.', 'state_head.')
    residual_only = bool(params.get('power_conditional_residual', False))
    independent = bool(params.get('power_independent_encoder', False))
    if independent and (not residual_only or not hasattr(net, 'power_tower') or not getattr(net, 'independent_power', False)):
        raise ValueError('independent power encoder network/config mismatch')
    if independent and not torch.equal(net.power_residual_scale.detach(), std):
        raise ValueError('independent power encoder cap-to-z scale mismatch')
    if not independent and getattr(net, 'independent_power', False):
        raise ValueError('independent power encoder network/config mismatch')
    if residual_only and not independent and not hasattr(net, 'power_residual'):
        raise ValueError('conditional residual network is missing')
    if residual_only and getattr(net, 'residual_condition', 'full') != params.get('power_residual_condition', 'full'):
        raise ValueError('residual condition network/config mismatch')
    if residual_only:
        backbone = backbone + ('head.', 'power_adapter.', 'power_residual_scale')
    prefixes = ('power_tower.',) if independent else ('power_residual.',) if residual_only else ('power_adapter.', 'head.')
    before = parameter_hash(net, backbone); state_before = parameter_hash(net, other)
    power_before = parameter_hash(net, prefixes)
    net.adapters_active = True
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(prefixes))
    trainable = [p for p in net.parameters() if p.requires_grad]
    snapshot = {k: v.detach().clone() for k,v in net.state_dict().items() if k.startswith(prefixes)}
    net.eval()

    def tensor(value):
        return torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32, device=device)

    def capture(data):
        parts = []
        with torch.no_grad():
            for start in range(0,len(data),bs):
                parts.append(net(tensor(data[start:start+bs]))[0].detach().cpu())
        return torch.cat(parts)

    def reference_digest():
        # Full train + fit-date validation outputs, not a few hand-picked probe points.
        import hashlib
        digest = hashlib.sha256()
        with torch.no_grad():
            for data in (Xw, Xw_val if has_val else None):
                if data is None:
                    continue
                for start in range(0, len(data), bs):
                    result = net.forward_reference(tensor(data[start:start+bs]))
                    for value in result if isinstance(result, tuple) else (result,):
                        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    reference_before = reference_digest() if independent else None
    # Detached pre-adaptation predictions for a fixed anchor, including validation.
    train_ref = capture(Xw)
    val_ref = capture(Xw_val) if has_val else None
    coefficients = dict(point=1., anchor=anchor_w, energy=energy_w)

    def evaluate(data, target, point_weights, reference, windows, window_weights, gradients):
        """Full dataset objective; exact gradient of each weighted dataset mean.
        Accumulate detached parameter gradients, not mean minibatch gradient norms.
        No optimizer update; never populate parameter .grad during audit.
        """
        audit_started=time.perf_counter()
        sums = dict(point=0.,anchor=0.,energy=0.)
        accum = {key:[torch.zeros_like(p,dtype=torch.float64,device='cpu') for p in trainable] for key in sums} if gradients else None
        predictions = []

        def add(key, loss, fraction):
            if not torch.isfinite(loss):
                raise ValueError('nonfinite audited '+key)
            sums[key] += float(loss.detach())*fraction
            if gradients:
                gs = torch.autograd.grad(loss,trainable,retain_graph=True,allow_unused=True)
                for dest,g in zip(accum[key],gs):
                    if g is not None:
                        if not torch.isfinite(g).all():
                            raise ValueError('nonfinite audited component gradient')
                        dest.add_(g.detach().to(device='cpu',dtype=torch.float64),alpha=fraction)

        with torch.set_grad_enabled(gradients):
            for start in range(0,len(data),bs):
                stop=min(start+bs,len(data)); pred,_=net(tensor(data[start:stop]))
                predictions.append(pred.detach().cpu())
                terms=point_terms(pred,tensor(target[start:stop]),tensor(point_weights[start:stop]),
                                  params,mean,std,reference[start:stop].to(device))
                for key,loss in terms.items():add(key,loss,(stop-start)/len(data))
            window_bs=max(1,bs//length)
            for start in range(0,len(windows),window_bs):
                ix=windows[start:start+window_bs]
                pred,_=net(tensor(data[ix.reshape(-1)]))
                loss=energy_term(pred.reshape(len(ix),length,-1),tensor(target[ix]),
                                 tensor(window_weights[start:start+len(ix)]),mean,std,floor)
                add('energy',loss,len(ix)/len(windows))
        available = energy_w == 0 or len(windows) > 0
        weighted={k:coefficients[k]*v for k,v in sums.items()}
        if not available:
            sums['energy']=None;weighted['energy']=None
        result=dict(raw=sums,weighted=weighted,total=sum(weighted.values()) if available else None,
                    energy_windows=len(windows),energy_available=available)
        if gradients:
            norm=lambda vs: float(torch.sqrt(sum(v.square().sum() for v in vs)))
            result['gradient_norm_raw']={k:norm(v) for k,v in accum.items()}
            result['gradient_norm_weighted']={k:coefficients[k]*norm(v) for k,v in accum.items()}
            result['gradient_norm_total']=norm([sum(coefficients[k]*accum[k][i] for k in accum) for i in range(len(trainable))])
        result['audit_seconds']=time.perf_counter()-audit_started
        return result,torch.cat(predictions)

    val_weights = None
    if has_val:
        users=np.asarray(power_val_context['users']); unique,counts=np.unique(users,return_counts=True)
        count=dict(zip(unique,counts));val_weights=np.asarray([len(users)/len(unique)/count[u] for u in users],np.float32)

    def diagnostics(target, prediction, context):
        if context is None:
            return None
        truth = (tensor(target)*std+mean).cpu().numpy().reshape(-1)
        prediction = (prediction.to(device)*std+mean).cpu().numpy().reshape(-1)
        per_user = user_power_score(truth,prediction,context['users'])
        users = np.asarray(context['users'])
        for user, item in per_user.items():
            item['negative_output_fraction'] = float(np.mean(prediction[users == user] < 0))
            # Descriptive target-cap bands only; never used as inference routing.
            bands = {}
            for label, low, high in [('lt_0.1cap',-np.inf,.1),('0.1_0.3cap',.1,.3),('ge_0.3cap',.3,np.inf)]:
                mask = (users == user) & (truth >= low) & (truth < high)
                if mask.any():
                    err = np.maximum(0.,prediction[mask])-truth[mask]
                    bands[label] = dict(n_points=int(mask.sum()),mae_cap=float(np.abs(err).mean()),
                        signed_bias_cap=float(err.mean()))
            item['target_cap_bands'] = bands
        return per_user

    def train_audit():
        record,pred=evaluate(Xw,y,weights,train_ref,train_windows,train_window_weights,True)
        record['per_user']=diagnostics(y,pred,power_context)
        return record

    def validation():
        if not has_val:return None,None,None
        objective,pred=evaluate(Xw_val,val_y,val_weights,val_ref,val_windows,val_window_weights,False)
        metrics=user_power_score((tensor(val_y)*std+mean).cpu().numpy(),
            (pred.to(device)*std+mean).cpu().numpy(),power_val_context['users'])
        objective['per_user']=diagnostics(val_y,pred,power_val_context)
        rank,passed=constraint_rank(metrics,power_val_context.get('constraints'))
        return rank,dict(per_user=metrics,constraints_satisfied=passed),objective

    epoch0_train = train_audit()
    best,initial,epoch0_val = validation();initial_rank=best
    log.info('P0 epoch0 train objective=%s validation rank=%s',epoch0_train['total'],best)
    best_epoch=0;history=[];steps=0;reason='no_validation' if not has_val else None
    if has_val:
        optimizer=torch.optim.Adam(trainable,lr=lr)
        rng=np.random.default_rng(int(params.get('random_state',42))+2)
        energy_rng=np.random.default_rng(int(params.get('random_state',42))+102)
        bad=0
        for epoch in range(epochs):
            step_started=time.perf_counter()
            order=rng.permutation(len(Xw));online={k:0. for k in coefficients};seen=0;epoch_steps=0
            for start in range(0,len(order),bs):
                ix=order[start:start+bs]
                optimizer.zero_grad(set_to_none=True)
                pred,_=net(tensor(Xw[ix]))
                terms=point_terms(pred,tensor(y[ix]),tensor(weights[ix]),params,mean,std,train_ref[ix].to(device))
                terms['energy']=pred.sum()*0.
                if energy_w:
                    # Independent uniform sampling with replacement; expected user-equal window loss.
                    wi=energy_rng.integers(0,len(train_windows),size=max(1,bs//length))
                    win=train_windows[wi];wp,_=net(tensor(Xw[win.reshape(-1)]))
                    terms['energy']=energy_term(wp.reshape(len(win),length,-1),tensor(y[win]),
                                               tensor(train_window_weights[wi]),mean,std,floor)
                loss=sum(coefficients[k]*v for k,v in terms.items())
                if not torch.isfinite(loss):raise ValueError('nonfinite joint power objective')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in trainable):
                    raise ValueError('nonfinite joint power gradient')
                optimizer.step();steps+=1;epoch_steps+=1;seen+=len(ix)
                for k,v in terms.items():online[k]+=float(v.detach())*len(ix)
            step_seconds=time.perf_counter()-step_started
            audit=train_audit();rank,detail,val_objective=validation()
            if fixed_epoch is not None or rank < best:
                best=rank;best_epoch=epoch+1;bad=0
                snapshot={k:v.detach().clone() for k,v in net.state_dict().items() if k.startswith(prefixes)}
            else:bad+=1
            history.append(dict(epoch=epoch+1,train_loss=sum(coefficients[k]*online[k]/seen for k in online),
                online_raw={k:v/seen for k,v in online.items()},train_objective=audit,
                validation_objective=val_objective,validation_rank=list(rank),validation=detail,
                validation_loss=None,energy_loss=audit['raw']['energy'] if energy_w else None,
                optimizer_steps=epoch_steps,optimization_seconds=step_seconds))
            log.info('P0 epoch %d full train objective=%.8g validation rank=%s best_epoch=%d',
                     epoch+1,audit['total'],rank,best_epoch)
            if fixed_epoch is None and bad>=patience:break
    net.load_state_dict(snapshot,strict=False)
    final_train=train_audit();final_rank,final_detail,final_val=validation()
    if parameter_hash(net,backbone)!=before or parameter_hash(net,other)!=state_before:
        raise RuntimeError('audited optimization changed frozen/reference/state parameters')
    reference_after = reference_digest() if independent else None
    if independent and reference_before != reference_after:
        raise RuntimeError('power optimization changed frozen reference outputs')
    for p in net.parameters():
        p.requires_grad_(False)
        p.grad=None
    net.eval()
    return dict(architecture='isolated_power_encoder/1' if independent else 'frozen_backbone_dual_adapter/audited-1',
        state_output_guard=dict(scope='full_train_and_fit_validation', before=reference_before, after=reference_after, passed=True) if independent else None,
        objective_schema='v3_power_objective/1',
        backbone_before=before,backbone_after=parameter_hash(net,backbone),energy_window_count=len(train_windows),
        objective=dict(point=params['power_loss'],batch_size=bs,learning_rate=lr,train_samples=len(Xw),
            window_weighting='equal_total_mass_per_user',huber_delta=params.get('power_huber_delta',.05),
            normalized_huber='Huber_delta(cap_error)/delta',coefficients=coefficients,
            energy_schedule='same_step_uniform_window_sampling' if energy_w else 'disabled',
            energy_floor=floor,window_length=length,optimizer_steps=steps,
            audit='full dataset, user weights; raw/weighted gradients accumulated before L2 norm',
            validation_objective_weights='equal_user',gradient_audit_parameter_scope='power_tower_only' if independent else 'power_residual_only' if residual_only else 'head + power_adapter',
            independent_power_encoder=independent,
            fixed_epoch=fixed_epoch,
            epoch_selection='predeclared_fixed_budget' if fixed_epoch is not None else 'fit_dates_constraint_rank',
            residual_condition=params.get('power_residual_condition', 'full') if residual_only else None,
            conditional_residual=residual_only, residual_limit=params.get('power_residual_limit') if residual_only else None),
        tasks=dict(state=dict(best_epoch=0,epoch0_validation=None,epoch0_rank=None,best_rank=None,history=[],reason='state_decision_frozen',
            fallback_to_epoch0=True,task_before=state_before,task_hash=state_before,
            backbone_unchanged=True,other_task_unchanged=True),
            power=dict(best_epoch=best_epoch,epoch0_rank=list(initial_rank) if initial_rank is not None else None,
                epoch0_validation=initial,epoch0_train_objective=epoch0_train,epoch0_validation_objective=epoch0_val,
                best_rank=list(best) if best is not None else None,fallback_to_epoch0=best_epoch==0,
                reason='predeclared_fixed_budget' if fixed_epoch is not None else reason or ('no_validation_gain' if best_epoch==0 else 'validation_improved'),history=history,
                selected_train_objective=final_train,selected_validation_objective=final_val,
                selected_rank=list(final_rank) if final_rank is not None else None,
                task_before=power_before,task_hash=parameter_hash(net,prefixes),
                backbone_unchanged=True,other_task_unchanged=True)))
