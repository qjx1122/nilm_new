"""Private power-only estimators. No state model imports or updates."""
import numpy as np


def user_weights(users):
    _,inv,count=np.unique(users,return_inverse=True,return_counts=True)
    return len(users)/len(count)/count[inv]


class PowerModel:
    def __init__(self, config):
        self.config=config

    def fit(self, x, frame):
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
        from sklearn.kernel_approximation import Nystroem
        self.scaler=StandardScaler().fit(x)
        x=self.scaler.transform(x)
        y=frame.truth.to_numpy()/frame.cap.to_numpy()
        w=user_weights(frame.user_key.to_numpy())
        kind=self.config['model'];p=self.config['parameters']
        self.kernel=None
        if kind=='rbf':
            self.kernel=Nystroem(**p['kernel']).fit(x)
            x=self.kernel.transform(x)
            self.model=Ridge(**p['regressor'])
        elif kind in ('ridge','energy_linear'):
            self.model=Ridge(**p)
        elif kind=='hgb':
            self.model=HistGradientBoostingRegressor(**p)
        elif kind=='extra_trees':
            self.model=ExtraTreesRegressor(**p)
        elif kind=='hurdle':
            from sklearn.ensemble import HistGradientBoostingClassifier
            on=frame.truth.to_numpy()>=frame.on_threshold.to_numpy()
            if len(np.unique(on))!=2:
                raise ValueError('hurdle requires both training classes')
            self.classifier=HistGradientBoostingClassifier(**p).fit(x,on,sample_weight=w)
            self.model=HistGradientBoostingRegressor(**p).fit(x[on],y[on],sample_weight=w[on])
            return self
        else:
            raise ValueError('unknown model')
        if kind=='energy_linear':
            # Equal-user point MSE + equal-user complete-day mean error.
            # Train-only day constraints, no held energy calibration.
            import pandas as pd
            xx=[];yy=[]
            for _,indices in frame.groupby(['user_key',pd.to_datetime(frame.timestamp).dt.date]).indices.items():
                stamps=pd.DatetimeIndex(pd.to_datetime(frame.iloc[indices].timestamp)).sort_values()
                if len(stamps)==96 and stamps[0].hour==0 and stamps[0].minute==0 and np.all(np.diff(stamps.asi8)==900*10**9):
                    xx.append(x[indices].mean(axis=0));yy.append(y[indices].mean())
            if not xx:
                raise ValueError('no complete training days')
            # Block weights also equalized by user via retained block user IDs.
            owners=[]
            for (u,_),indices in frame.groupby(['user_key',pd.to_datetime(frame.timestamp).dt.date]).indices.items():
                stamps=pd.DatetimeIndex(pd.to_datetime(frame.iloc[indices].timestamp)).sort_values()
                if len(stamps)==96 and stamps[0].hour==0 and stamps[0].minute==0 and np.all(np.diff(stamps.asi8)==900*10**9):
                    owners.append(u)
            bw=user_weights(np.array(owners))*len(y)/len(yy)
            x=np.vstack([x,np.array(xx)]);y=np.r_[y,yy];w=np.r_[w,bw]
        self.model.fit(x,y,sample_weight=w)
        return self

    def predict(self,x):
        x=self.scaler.transform(x)
        if self.kernel is not None:
            x=self.kernel.transform(x)
        result=self.model.predict(x)
        if self.config['model']=='hurdle':
            result=np.maximum(result,0)*self.classifier.predict_proba(x)[:,1]
        return np.maximum(0,result)
