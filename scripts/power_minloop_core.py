"""Fixed C1/C2 benchmark math. Private power branches; no state imports/updates."""
import numpy as np
import pandas as pd

C1_PARAMS = dict(loss='squared_error', learning_rate=.1, max_iter=100,
                 max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.,
                 early_stopping=False, random_state=42)
C2_COLUMNS = ['pbus','ua','ub','uc','pfa','pfb','pfc','p_lag_1',
              'roll_mean_p_1h','roll_mean_p_6h','roll_mean_p_24h']


def weights(users):
    users = np.asarray(users)
    _, inverse, counts = np.unique(users, return_inverse=True, return_counts=True)
    if not len(counts):
        raise ValueError('empty training users')
    return len(users) / len(counts) / counts[inverse]


def validate(frame, labels=True):
    cols = ['bus','cap','pf'] + (['truth'] if labels else [])
    if frame.empty or frame.duplicated(['user_key','timestamp']).any():
        raise ValueError('empty/duplicate power rows')
    if not np.isfinite(frame[cols].to_numpy(float)).all() or (frame.cap <= 0).any():
        raise ValueError('nonfinite power input or invalid cap')
    if pd.to_datetime(frame.timestamp).isna().any():
        raise ValueError('invalid power timestamp')


def physical_counts(frame):
    eps = frame.cap.to_numpy() * 1e-6
    return dict(rows=len(frame), target_exceeds_bus=int((frame.truth > frame.bus + eps).sum()),
                negative_target=int((frame.truth < -eps).sum()), negative_bus=int((frame.bus < -eps).sum()))


def ensure_physical(frame):
    counts = physical_counts(frame)
    if any(counts[k] for k in ['target_exceeds_bus','negative_target','negative_bus']):
        raise ValueError('physical prerequisite violated; no target clipping/relabeling')


def block_features(block):
    bus = np.maximum(0., block.bus.to_numpy()) / block.cap.to_numpy()
    pf = block.pf.to_numpy()
    stamp = pd.Timestamp(block.timestamp.iloc[-1])
    phase = 2*np.pi*(stamp.hour*60+stamp.minute)/1440
    return np.r_[np.quantile(bus,[.1,.5,.9]), bus.mean(),bus.std(),pf.mean(),pf.std(),
                 float(stamp.dayofweek < 5),np.sin(phase),np.cos(phase)]


def complete_days(frame):
    records, targets, users = [], [], []
    for user, block in frame.groupby('user_key',sort=True):
        for _, day in block.groupby(pd.to_datetime(block.timestamp).dt.date):
            day = day.sort_values('timestamp')
            idx = pd.DatetimeIndex(day.timestamp)
            if (len(day) != 96 or idx[0].hour != 0 or idx[0].minute != 0
                    or not (np.diff(idx.asi8) == pd.Timedelta(minutes=15).value).all()):
                continue
            total = np.maximum(0.,day.bus.to_numpy()).sum()
            if total <= 1e-9:
                continue
            records.append(block_features(day))
            targets.append(float(day.truth.sum()/total))
            users.append(user)
    if not records or set(users) != set(frame.user_key):
        raise ValueError('C1 requires at least one complete positive-bus training day per user')
    return np.asarray(records),np.asarray(targets),np.asarray(users)


class EnergyShare:
    def fit(self, frame):
        from sklearn.ensemble import HistGradientBoostingRegressor
        validate(frame)
        ensure_physical(frame)
        x,y,u = complete_days(frame)
        self.model = HistGradientBoostingRegressor(**C1_PARAMS).fit(x,np.clip(y,0,1),sample_weight=weights(u))
        self.training_blocks = len(y)
        return self

    def predict(self, frame):
        validate(frame,labels=False)
        output = pd.Series(index=frame.index,dtype=float)
        # A prefix is reset on each gap. Never inspect labels or future rows.
        for _, block in frame.groupby('user_key',sort=False):
            block = block.sort_values('timestamp')
            stamps = pd.DatetimeIndex(block.timestamp)
            start = 0
            feature_rows = []
            for i in range(len(block)):
                if i and stamps[i]-stamps[i-1] != pd.Timedelta(minutes=15):
                    start = i
                feature_rows.append(block_features(block.iloc[max(start,i-95):i+1]))
            share = np.clip(self.model.predict(np.asarray(feature_rows)),0,1)
            output.loc[block.index] = share*np.maximum(0.,block.bus.to_numpy())
        return output.loc[frame.index].to_numpy()


class Background:
    def fit(self, frame):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        validate(frame)
        ensure_physical(frame)
        x = frame[C2_COLUMNS].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite C2 features')
        self.scaler = StandardScaler().fit(x)
        y = np.maximum(0.,frame.bus.to_numpy()-frame.truth.to_numpy())/frame.cap.to_numpy()
        self.model = Ridge(alpha=1.).fit(self.scaler.transform(x),y,sample_weight=weights(frame.user_key))
        return self

    def predict(self, frame):
        validate(frame,labels=False)
        x = frame[C2_COLUMNS].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite C2 features')
        bg = self.model.predict(self.scaler.transform(x))*frame.cap.to_numpy()
        return np.clip(frame.bus.to_numpy()-np.maximum(0.,bg),0,np.maximum(0.,frame.bus.to_numpy()))


def metrics(frame, prediction):
    prediction = np.asarray(prediction,float)
    if len(frame) != len(prediction) or not np.isfinite(prediction).all():
        raise ValueError('invalid prediction coverage')
    result = {}
    for user in sorted(set(frame.user_key)):
        mask = frame.user_key.to_numpy() == user
        y,p,cap = frame.truth.to_numpy()[mask],prediction[mask],frame.cap.to_numpy()[mask]
        err = p-y
        sst = np.square(y-y.mean()).sum()
        sse = np.square(err).sum()
        result[user] = dict(sae=float(abs(err.sum())/max(abs(y.sum()),1e-9)),
            relative_mae=float(np.mean(abs(err)/cap)), signed_bias=float(err.mean()),
            r2=float(1-sse/sst) if sst else float(1 if sse == 0 else 0),
            passed=bool(abs(err.sum())/max(abs(y.sum()),1e-9) <= .30))
    return result


def promote(candidate, baseline, ridge, mapping):
    if set(candidate) != set(baseline) or set(candidate) != set(ridge):
        raise ValueError('candidate scoring coverage mismatch')
    mean = lambda d: float(np.mean([v['sae'] for v in d.values()]))
    passing = lambda d: {u for u,v in d.items() if v['sae'] <= .30}
    groups = set(mapping[u] for u in candidate)
    wins = sum(bool(np.mean([candidate[u]['sae'] for u in candidate if mapping[u] == g]) <=
                    np.mean([baseline[u]['sae'] for u in baseline if mapping[u] == g])) for g in groups)
    checks = dict(macro_sae_reduced_20pct=mean(candidate) <= .8*mean(baseline),
        net_two_passes=len(passing(candidate))-len(passing(baseline)) >= 2,
        retain_original_passes=passing(baseline) <= passing(candidate),
        six_groups_nonworsening=wins >= 6, worst_sae_nonworsening=max(v['sae'] for v in candidate.values()) <= max(v['sae'] for v in baseline.values()),
        ridge_macro_nonworsening=mean(candidate) <= mean(ridge), ridge_passes_nonworsening=len(passing(candidate)) >= len(passing(ridge)))
    # numpy reductions/comparisons can yield numpy.bool_, which strict JSON
    # deliberately rejects. Keep this public report boundary Python-native.
    checks = {name: bool(value) for name, value in checks.items()}
    return dict(path_a_all_users_sae_passed=all(v['sae'] <= .30 for v in candidate.values()),
        path_b_checks=checks, path_b_passed=all(checks.values()), nonworsening_groups=int(wins))
