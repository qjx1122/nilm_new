"""V3-only task fine-tuning. Frozen encoder stays eval, tasks never share an optimizer."""
from __future__ import annotations
import hashlib
import numpy as np


def parameter_hash(net, names):
    h=hashlib.sha256()
    for name,value in sorted(net.state_dict().items()):
        if any(name.startswith(prefix) for prefix in names):
            h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def finetune_tasks(net, params, Xw, targets, weights, state_y, state_w,
                   Xw_val=None, power_val=None, state_val=None):
    import torch
    import torch.nn.functional as F
    if state_y is None or net.state_head is None:
        raise ValueError('V3 adapters require real state targets and enabled state head')
    epochs=int(params.get('adapter_epochs',30));patience=int(params.get('adapter_patience',6))
    lr=float(params.get('adapter_lr',.0003));bs=int(params.get('batch_size',128))
    if epochs<1 or patience<1 or bs<1 or not np.isfinite(lr) or lr<=0:
        raise ValueError('invalid adapter optimization settings')
    device=next(net.parameters()).device
    backbone=('proj.','pos','enc.')
    original=parameter_hash(net,backbone)
    net.adapters_active=True
    for p in net.parameters():p.requires_grad_(False)
    ledger={'architecture':'frozen_backbone_dual_adapter/1','backbone_before':original,'tasks':{}}
    for task,prefixes,other in [('state',('state_adapter.','state_head.'),('power_adapter.','head.')),
                                 ('power',('power_adapter.','head.'),('state_adapter.','state_head.'))]:
        for name,p in net.named_parameters():p.requires_grad_(name.startswith(prefixes))
        unchanged=parameter_hash(net,other)
        task_before=parameter_hash(net,prefixes)
        optimizer=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=lr)
        rng=np.random.default_rng(int(params['random_state'])+(1 if task=='state' else 2))
        best=float('inf');checkpoint=None;bad=0;best_epoch=None
        history=[]
        for epoch in range(epochs):
            # Encoder dropout must remain disabled even while task params train.
            net.eval();order=rng.permutation(len(Xw));total=0.
            for start in range(0,len(order),bs):
                ix=order[start:start+bs]
                x=torch.from_numpy(np.ascontiguousarray(Xw[ix])).to(device)
                optimizer.zero_grad(set_to_none=True)
                power,logit=net(x)
                if task=='state':
                    loss=(F.binary_cross_entropy_with_logits(logit,state_y[ix],reduction='none')*state_w[ix]).mean()
                else:
                    y=torch.from_numpy(np.ascontiguousarray(targets[ix])).to(device)
                    w=torch.from_numpy(np.ascontiguousarray(weights[ix])).to(device)
                    loss=((power-y).square()*w[:,None]).mean()
                if not torch.isfinite(loss):raise ValueError('nonfinite '+task+' adapter loss')
                loss.backward();optimizer.step();total+=float(loss.detach())*len(ix)
            validation=None
            expected=state_val if task=='state' else power_val
            if Xw_val is not None and expected is not None:
                value=0.;count=0
                with torch.no_grad():
                    for start in range(0,len(Xw_val),bs):
                        x=torch.from_numpy(np.ascontiguousarray(Xw_val[start:start+bs])).to(device)
                        power,logit=net(x);target=expected[start:start+len(x)]
                        loss=F.binary_cross_entropy_with_logits(logit,target) if task=='state' else F.mse_loss(power,target)
                        value+=float(loss)*len(x);count+=len(x)
                validation=value/count
                if not np.isfinite(validation):raise ValueError('nonfinite adapter validation')
                if validation<best-1e-9:
                    best=validation;bad=0;best_epoch=epoch+1
                    checkpoint={k:v.detach().clone() for k,v in net.state_dict().items() if k.startswith(prefixes)}
                else:bad+=1
            history.append(dict(epoch=epoch+1,train_loss=total/len(Xw),validation_loss=validation))
            if validation is not None and bad>=patience:break
        if checkpoint is not None:net.load_state_dict(checkpoint,strict=False)
        after=parameter_hash(net,backbone);other_after=parameter_hash(net,other)
        if after!=original or other_after!=unchanged:
            raise RuntimeError('V3 task fine-tuning changed frozen/other task parameters')
        ledger['tasks'][task]=dict(best_epoch=best_epoch,history=history,task_before=task_before,
            backbone_unchanged=True,other_task_unchanged=True,task_hash=parameter_hash(net,prefixes))
    for p in net.parameters():p.requires_grad_(False)
    net.eval();ledger['backbone_after']=parameter_hash(net,backbone)
    return ledger
