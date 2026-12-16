"""Power-only joint relative-point/energy tree boosting. No state dependencies.
Train-user labels enter only the loss, never inference inputs/calibration.
"""
import numpy as np
import pandas as pd


class RelativeEnergyLoss:
    def __init__(self,frame,config):
        self.c=config
        if frame.empty or frame.duplicated(['user_key','timestamp']).any() or not np.isfinite(frame.cap.to_numpy(float)).all() or (frame.cap<=0).any():
            raise ValueError('invalid training rows/caps')
        self.users,self.group,self.count=np.unique(frame.user_key.to_numpy(),return_inverse=True,return_counts=True)
        self.y=frame.truth.to_numpy(float)/frame.cap.to_numpy(float)
        if not np.isfinite(self.y).all() or (self.y<0).any():
            raise ValueError('invalid normalized training targets')
        self.mu=np.maximum(np.bincount(self.group,weights=self.y)/self.count,config['train_mean_floor_cap'])
        self.days=[]
        for (user,_),idx in frame.groupby(['user_key',pd.to_datetime(frame.timestamp).dt.date]).indices.items():
            ts=pd.DatetimeIndex(pd.to_datetime(frame.iloc[idx].timestamp)).sort_values()
            if len(ts)==96 and ts[0].hour==0 and ts[0].minute==0 and (np.diff(ts.asi8)==900*10**9).all():
                self.days.append((int(np.flatnonzero(self.users==user)[0]),np.asarray(idx)))
        self.day_count=np.bincount([g for g,_ in self.days],minlength=len(self.users))
        if (self.day_count==0).any():
            raise ValueError('each train user needs a complete day; do not drop users')

    def risks(self,pred):
        err=np.asarray(pred)-self.y
        means=np.bincount(self.group,weights=err)/self.count
        risk=np.bincount(self.group,weights=err**2)/self.count
        risk+=self.c['user_energy_weight']*means**2
        day=np.zeros(len(self.users))
        for g,idx in self.days:
            day[g]+=err[idx].mean()**2/self.day_count[g]
        return (risk+self.c['complete_day_energy_weight']*day)/self.mu**2

    def gradient(self,pred,q):
        """Derivative of half weighted risk, and positive point curvature proxy."""
        err=np.asarray(pred)-self.y
        means=np.bincount(self.group,weights=err)/self.count
        weight=q[self.group]/self.count[self.group]/self.mu[self.group]**2
        grad=weight*(err+self.c['user_energy_weight']*means[self.group])
        for g,idx in self.days:
            grad[idx]+=self.c['complete_day_energy_weight']*q[g]*err[idx].mean()/(self.day_count[g]*len(idx)*self.mu[g]**2)
        return grad,weight


class RelativeEnergyBoost:
    def __init__(self,config):
        self.config=config

    def fit(self,x,frame):
        from sklearn.tree import DecisionTreeRegressor
        x=np.asarray(x,float)
        if len(x)!=len(frame) or x.ndim!=2 or not np.isfinite(x).all():
            raise ValueError('invalid full feature matrix')
        self.width=x.shape[1]
        loss=RelativeEnergyLoss(frame,self.config['loss'])
        par=self.config['parameters'];q=np.ones(len(loss.users))/len(loss.users)
        weights=q[loss.group]/loss.count[loss.group]/loss.mu[loss.group]**2
        self.initial=float(np.average(loss.y,weights=weights))
        pred=np.full(len(x),self.initial);self.stages=[];self.history=[]
        logq=np.zeros(len(q))
        for step in range(par['iterations']):
            grad,w=loss.gradient(pred,q)
            tree=DecisionTreeRegressor(max_depth=par['max_depth'],min_samples_leaf=par['min_samples_leaf'],random_state=par['random_state']+step)
            tree.fit(x,-grad/w,sample_weight=w/w.mean())
            direction=tree.predict(x)
            before=float(q@loss.risks(pred));rate=par['learning_rate'];accepted=False
            # Fixed training-only line search, not validation-based tuning.
            for _ in range(par['max_backtracks']):
                trial=np.maximum(0,pred+rate*direction)
                after=float(q@loss.risks(trial))
                if np.isfinite(after) and after<=before+1e-12:
                    accepted=True;break
                rate*=.5
            if not accepted:
                self.history.append(dict(iteration=step,accepted=False,weighted_risk_before=before))
                break
            pred=trial;self.stages.append((rate,tree))
            risk=loss.risks(pred)
            self.history.append(dict(iteration=step,accepted=True,rate=float(rate),weighted_risk_before=before,
                weighted_risk_after=after,max_user_risk=float(risk.max()),group_weights=q.tolist()))
            logq+=loss.c['dro_step']*np.clip(risk,0,loss.c['dro_loss_clip'])
            logq=np.clip(logq-logq.max(),-loss.c['dro_logweight_clip'],0)
            q=np.exp(logq);q/=q.sum()
        self.train_summary=dict(users=loss.users.tolist(),train_mean_floored=loss.mu.tolist(),
            complete_days_per_user=loss.day_count.tolist(),final_relative_risks=loss.risks(pred).tolist(),
            final_group_weights=q.tolist(),accepted_stages=len(self.stages))
        return self

    def predict(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=self.width or not np.isfinite(x).all():
            raise ValueError('invalid inference features')
        pred=np.full(len(x),self.initial)
        for rate,tree in self.stages:
            pred=np.maximum(0,pred+rate*tree.predict(x))
        return pred
