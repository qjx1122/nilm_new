"""Independent linear, tree, causal TCN and lightweight Transformer models."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier


def weights(users):
    users = np.asarray(users); out = np.zeros(len(users))
    for user in np.unique(users):
        mask = users == user; out[mask] = 1. / mask.sum()
    return out * len(out) / out.sum()


def standardize_fit(x, users):
    w = weights(users)
    mean = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x-mean)**2, axis=0, weights=w)); std[std < 1e-8] = 1.
    return mean, std


def _state_available(s):
    v = np.isfinite(s)
    return v.sum() >= 32 and len(np.unique(s[v])) == 2


class Tabular:
    def __init__(self, kind, seed=0):
        self.kind = kind; self.seed = seed; self.state_available = False
    def fit(self, x, y, state, users):
        w = weights(users)
        if self.kind == "linear":
            self.power = Ridge(alpha=4.)
        elif self.kind == "tree":
            self.power = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, l2_regularization=1., random_state=self.seed)
        else:
            raise ValueError("unknown tabular model")
        self.power.fit(x, y, sample_weight=w)
        self.state_available = _state_available(state)
        if self.state_available:
            m = np.isfinite(state); w2 = weights(np.asarray(users)[m])
            self.state = (LogisticRegression(max_iter=400, random_state=self.seed) if self.kind == "linear" else
                          HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1., random_state=self.seed))
            self.state.fit(x[m], state[m].astype(int), sample_weight=w2)
        return self
    def predict(self, x, segment=None):
        power = np.maximum(self.power.predict(x), 0.)
        prob = self.state.predict_proba(x)[:, 1] if self.state_available else np.full(len(x), np.nan)
        return power, prob


def _sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -35, 35)))


def _windows(x, segment, indices, length, *, return_mask=False):
    ix = np.asarray(indices)[:, None] - np.arange(length-1, -1, -1)[None, :]
    available = ix >= 0
    safe = np.maximum(ix, 0)
    available &= segment[safe] == segment[np.asarray(indices)[:, None]]
    window = x[safe] * available[:, :, None]
    return (window, available) if return_mask else window


def _head_loss(power, prob, raw, state_logit, y, truth, idx, state_available):
    """Shared multitask loss and derivatives w.r.t. the two output logits."""
    diff = power-y
    loss = float(np.mean(np.where(np.abs(diff) <= 1, .5*diff**2, np.abs(diff)-.5)))
    n = len(y)
    dp = np.clip(diff, -1., 1.) / n
    if n == 96 and np.all(np.diff(idx) == 1):
        bias = float(np.mean(diff))
        loss += .15 * (.5*bias*bias if abs(bias) <= 1 else abs(bias)-.5)
        dp += .15 * np.clip(bias, -1., 1.) / n
    dp *= _sigmoid(raw)
    ds = np.zeros(n); known = np.isfinite(truth)
    if state_available and known.any():
        loss += .4 * float(np.mean(np.logaddexp(0., state_logit[known]) - truth[known]*state_logit[known]))
        ds[known] = .4*(prob[known]-truth[known])/known.sum()
        adjacent = known[:-1] & known[1:] & (np.diff(idx) == 1)
        if adjacent.any():
            delta = (prob[1:]-prob[:-1]) - (truth[1:]-truth[:-1])
            loss += .1 * float(np.mean(delta[adjacent]**2))
            g = np.zeros(n-1); g[adjacent] = .2*delta[adjacent]/adjacent.sum()
            gp = np.zeros(n); gp[1:] += g; gp[:-1] -= g
            ds += gp*prob*(1-prob)
    return loss, dp, ds


class CausalTCN:
    """Small NumPy causal TCN, with dilated residual convolutions and two heads.

    Power is a direct nonnegative regression, not gated by state probability.
    Uses manual backpropagation and Adam, no torch or legacy implementation.
    """
    def __init__(self, n_features, *, seed=0, epochs=8, width=8, length=64, lr=.004):
        self.seed, self.epochs, self.width, self.length, self.lr = seed, epochs, width, length, lr
        self.dilations = (1, 2, 4, 8, 16, 32)
        rng = np.random.default_rng(seed)
        self.params = {"wi": rng.normal(0, .06, (n_features, width)), "bi": np.zeros(width),
                       "wp": rng.normal(0, .05, width), "bp": np.array(0.),
                       "ws": rng.normal(0, .05, width), "bs": np.array(0.)}
        for i, d in enumerate(self.dilations):
            self.params[f"w0_{i}"] = rng.normal(0, .04, (width, width))
            self.params[f"w1_{i}"] = rng.normal(0, .04, (width, width))
            self.params[f"b_{i}"] = np.zeros(width)
        self.state_available = False

    def _forward(self, x):
        p = self.params
        h = np.tanh(x @ p["wi"] + p["bi"])
        saved = [(x, h)]
        for i, d in enumerate(self.dilations):
            lag = np.zeros_like(h); lag[:, d:, :] = h[:, :-d, :]
            old = h
            h = np.tanh(h + old @ p[f"w0_{i}"] + lag @ p[f"w1_{i}"] + p[f"b_{i}"])
            saved.append((old, lag, h))
        z = h[:, -1, :]
        raw = z @ p["wp"] + p["bp"]
        return np.logaddexp(0., raw), _sigmoid(z @ p["ws"] + p["bs"]), raw, saved

    def _loss_grad(self, x, y, truth, idx):
        power, prob, raw, cache = self._forward(x)
        z = cache[-1][-1][:, -1, :]
        loss, dp, ds = _head_loss(power, prob, raw, z @ self.params["ws"] + self.params["bs"],
                                  y, truth, idx, self.state_available)
        p = self.params; h = cache[-1][-1]; z = h[:, -1, :]
        grad = {"wp": z.T @ dp, "bp": np.array(dp.sum()), "ws": z.T @ ds, "bs": np.array(ds.sum())}
        dh = np.zeros_like(h); dh[:, -1, :] = dp[:, None]*p["wp"] + ds[:, None]*p["ws"]
        for i in range(len(self.dilations)-1, -1, -1):
            old, lag, h = cache[i+1]; d = self.dilations[i]
            da = dh*(1-h*h)
            grad[f"w0_{i}"] = np.einsum('btd,bte->de', old, da)
            grad[f"w1_{i}"] = np.einsum('btd,bte->de', lag, da)
            grad[f"b_{i}"] = da.sum(axis=(0,1))
            dh = da + da @ p[f"w0_{i}"].T
            shifted = da @ p[f"w1_{i}"].T
            dh[:, :-d, :] += shifted[:, d:, :]
        original, h0 = cache[0]; da = dh*(1-h0*h0)
        grad["wi"] = np.einsum('btf,btd->fd', original, da)
        grad["bi"] = da.sum(axis=(0,1))
        return loss, grad

    def _prepare(self, x, segment, indices):
        return _windows(x, segment, indices, self.length)

    def fit(self, records):
        # Each record is one user; equal number of sampled day batches per user.
        groups = []
        states = []
        ys = []
        for rec in records:
            indices = np.flatnonzero(rec["train_mask"])
            states.extend(rec["state"][indices]); ys.extend(rec["y"][indices])
            day_groups = [indices[rec["days"][indices] == day] for day in np.unique(rec["days"][indices])]
            day_groups = [g for g in day_groups if len(g)]
            if day_groups:
                groups.append((rec, day_groups))
        if not groups or len(ys) < 32:
            raise ValueError("sequence model requires at least 32 valid training points")
        self.state_available = _state_available(np.asarray(states))
        # Softplus inverse; avoid tiny initial gradients near zero.
        initial = max(float(np.median(ys)), .1)
        self.params["bp"] = np.array(np.log(np.expm1(min(initial, 20.))))
        rng = np.random.default_rng(self.seed)
        mom = {k: np.zeros_like(v) for k, v in self.params.items()}; vel = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0; max_days = max(len(g) for _, g in groups)
        for _ in range(self.epochs):
            schedule = [(r, gs[i]) for r, gs in groups for i in rng.choice(len(gs), max_days, replace=len(gs)<max_days)]
            rng.shuffle(schedule)
            for rec, idx in schedule:
                x = self._prepare(rec["x"], rec["segment"], idx)
                y, truth = rec["y"][idx], rec["state"][idx]
                _, grad = self._loss_grad(x, y, truth, idx)
                p = self.params
                step += 1
                norm = np.sqrt(sum(float(np.sum(g*g)) for g in grad.values()))
                factor = min(1., 5./max(norm, 1e-9))
                for k in p:
                    g = grad[k]*factor
                    mom[k] = .9*mom[k]+.1*g; vel[k] = .999*vel[k]+.001*g*g
                    p[k] -= self.lr*(mom[k]/(1-.9**step))/(np.sqrt(vel[k]/(1-.999**step))+1e-8)
        return self

    def predict(self, x, segment):
        powers, probs = [], []
        for a in range(0, len(x), 128):
            idx = np.arange(a, min(a+128, len(x)))
            p, s, _, _ = self._forward(self._prepare(x, segment, idx))
            powers.append(p); probs.append(s)
        return np.concatenate(powers), np.concatenate(probs) if self.state_available else np.full(len(x), np.nan)


def _layernorm(x):
    centered = x-x.mean(axis=-1, keepdims=True)
    inverse = 1/np.sqrt(np.mean(centered*centered, axis=-1, keepdims=True)+1e-5)
    return centered*inverse, inverse


def _layernorm_back(grad, normalized, inverse):
    return inverse*(grad-grad.mean(axis=-1, keepdims=True)-normalized*(grad*normalized).mean(axis=-1, keepdims=True))


class LightweightTransformer(CausalTCN):
    """One-block causal two-head self-attention with two task heads.

    Only the final query of each past-only window is computed: this is exactly
    the last row of a causal self-attention block, without quadratic L*L work.
    Padded history is masked before softmax. NumPy implementation with manual
    gradients and the same user-balanced training and losses as the TCN.
    """
    def __init__(self, n_features, *, seed=0, epochs=8, width=16, length=64, lr=.002, heads=2):
        if width % heads or width < 2 or heads < 1:
            raise ValueError("Transformer width must be divisible by number of heads")
        self.seed, self.epochs, self.width, self.length, self.lr = seed, epochs, width, length, lr
        self.heads = heads
        rng = np.random.default_rng(seed)
        self.params = {"wi": rng.normal(0, .06, (n_features, width)), "bi": np.zeros(width),
                       "wq": rng.normal(0, .08, (width, width)), "wk": rng.normal(0, .08, (width, width)),
                       "wv": rng.normal(0, .08, (width, width)), "wo": rng.normal(0, .08, (width, width)),
                       "wf1": rng.normal(0, .08, (width, width*2)), "bf1": np.zeros(width*2),
                       "wf2": rng.normal(0, .08, (width*2, width)), "bf2": np.zeros(width),
                       "wp": rng.normal(0, .05, width), "bp": np.array(0.),
                       "ws": rng.normal(0, .05, width), "bs": np.array(0.)}
        pos = np.arange(length)[:, None]
        frequencies = np.exp(-np.log(10000.)*np.arange(0, width, 2)/width)
        self.position = np.zeros((length, width))
        self.position[:, 0::2] = np.sin(pos*frequencies)
        self.position[:, 1::2] = np.cos(pos*frequencies[:self.position[:, 1::2].shape[1]])
        self.state_available = False

    def _prepare(self, x, segment, indices):
        return _windows(x, segment, indices, self.length, return_mask=True)

    def _forward(self, inputs):
        x, mask = inputs
        if not mask[:, -1].all():
            raise ValueError("final Transformer position must be valid")
        p = self.params; batch, length, _ = x.shape; heads = self.heads; dim = self.width//heads
        embedded = x @ p["wi"] + p["bi"] + self.position[-length:]
        norm, inv = _layernorm(embedded)
        q = (norm[:, -1, :] @ p["wq"]).reshape(batch, heads, dim)
        k = (norm @ p["wk"]).reshape(batch, length, heads, dim)
        v = (norm @ p["wv"]).reshape(batch, length, heads, dim)
        scores = np.einsum('bhd,bthd->bht', q, k)/np.sqrt(dim)
        scores = np.where(mask[:, None, :], scores, -np.inf)
        exp = np.exp(scores-scores.max(axis=-1, keepdims=True))
        attention = exp / exp.sum(axis=-1, keepdims=True)
        context = np.einsum('bht,bthd->bhd', attention, v).reshape(batch, self.width)
        residual = embedded[:, -1, :] + context @ p["wo"]
        norm2, inv2 = _layernorm(residual)
        ff = np.tanh(norm2 @ p["wf1"] + p["bf1"])
        z = residual + ff @ p["wf2"] + p["bf2"]
        raw = z @ p["wp"] + p["bp"]
        logits = z @ p["ws"] + p["bs"]
        cache = (x, norm, inv, q, k, v, attention, context, norm2, inv2, ff, z, logits)
        return np.logaddexp(0., raw), _sigmoid(logits), raw, cache

    def _loss_grad(self, inputs, y, truth, idx):
        power, prob, raw, cache = self._forward(inputs)
        x, norm, inv, q, k, v, attention, context, norm2, inv2, ff, z, logits = cache
        loss, dp, ds = _head_loss(power, prob, raw, logits, y, truth, idx, self.state_available)
        p = self.params; batch, length, _ = x.shape; dim = self.width//self.heads
        grad = {"wp": z.T @ dp, "bp": np.array(dp.sum()), "ws": z.T @ ds, "bs": np.array(ds.sum())}
        dz = dp[:, None]*p["wp"] + ds[:, None]*p["ws"]
        grad["wf2"] = ff.T @ dz; grad["bf2"] = dz.sum(axis=0)
        dff = (dz @ p["wf2"].T)*(1-ff*ff)
        grad["wf1"] = norm2.T @ dff; grad["bf1"] = dff.sum(axis=0)
        dr = dz + _layernorm_back(dff @ p["wf1"].T, norm2, inv2)
        grad["wo"] = context.T @ dr
        dc = (dr @ p["wo"].T).reshape(batch, self.heads, dim)
        da = np.einsum('bhd,bthd->bht', dc, v)
        dv = np.einsum('bht,bhd->bthd', attention, dc)
        dscores = attention*(da - (da*attention).sum(axis=-1, keepdims=True))
        dq = np.einsum('bht,bthd->bhd', dscores, k)/np.sqrt(dim)
        dk = np.einsum('bht,bhd->bthd', dscores, q)/np.sqrt(dim)
        dq = dq.reshape(batch, self.width); dk = dk.reshape(batch, length, self.width); dv = dv.reshape(batch, length, self.width)
        grad["wq"] = norm[:, -1, :].T @ dq
        grad["wk"] = np.einsum('btf,btd->fd', norm, dk)
        grad["wv"] = np.einsum('btf,btd->fd', norm, dv)
        dn = dk @ p["wk"].T + dv @ p["wv"].T
        dn[:, -1, :] += dq @ p["wq"].T
        de = _layernorm_back(dn, norm, inv)
        de[:, -1, :] += dr
        grad["wi"] = np.einsum('btf,btd->fd', x, de)
        grad["bi"] = de.sum(axis=(0, 1))
        return loss, grad
