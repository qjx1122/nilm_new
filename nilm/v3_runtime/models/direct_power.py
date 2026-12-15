"""V3 power-only untuned foundation. Never registered as a state model."""
import numpy as np

PARAMS = dict(loss='squared_error', learning_rate=.1, max_iter=100,
              max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.,
              early_stopping=False, random_state=42)


class DirectPower:
    def fit(self, X, y, users):
        from sklearn.ensemble import HistGradientBoostingRegressor
        X, y, users = np.asarray(X, float), np.asarray(y, float).reshape(-1), np.asarray(users)
        if X.ndim != 2 or not len(X) or len(X) != len(y) or len(users) != len(y):
            raise ValueError('invalid power training coverage')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('nonfinite power training data')
        _, inverse, counts = np.unique(users, return_inverse=True, return_counts=True)
        weights = len(users)/len(counts)/counts[inverse]
        self.model = HistGradientBoostingRegressor(**PARAMS)
        self.model.fit(X, y, sample_weight=weights)
        self.weight_totals = {str(u):float(weights[users == u].sum()) for u in np.unique(users)}
        self.parameters = self.model.get_params()
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError('invalid power prediction inputs')
        result = self.model.predict(X)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite power predictions')
        return np.maximum(0., result)
