"""Past-only cross-user features; no target data are used here."""
from __future__ import annotations
import numpy as np
import pandas as pd

SENSORS = ("pa", "pb", "pc", "ia", "ib", "ic", "ua", "ub", "uc", "pfa", "pfb", "pfc")
NAMES = (["bus_norm", "bus_global", "delta_norm", "mean4", "mean16", "mean96", "std16", "lag4", "lag16"] +
         [x + "_value" for x in SENSORS] + [x + "_present" for x in SENSORS] +
         ["time_sin", "time_cos", "weekday_sin", "weekday_cos"])


def build(frame, global_scale):
    if not np.isfinite(global_scale) or global_scale <= 0:
        raise ValueError("global scale must be finite and positive")
    p = frame.bus_kw.astype(float)
    valid = np.isfinite(p)
    contiguous = valid & valid.shift(fill_value=False) & (frame.index.to_series().diff() == pd.Timedelta(minutes=15)).to_numpy()
    segment = (~contiguous).cumsum()
    # 96-point rolling scale uses past bus only, reset after each gap.
    scale = p.abs().where(valid).groupby(segment).transform(lambda s: s.rolling(96, min_periods=16).quantile(.95).shift(1))
    scale = scale.where(np.isfinite(scale) & (scale > 1e-6), global_scale).to_numpy(dtype=float)
    def roll(op, n):
        return p.groupby(segment).transform(lambda s: getattr(s.rolling(n, min_periods=1), op)())
    def lag(n):
        return p.groupby(segment).shift(n)
    cols = [p / scale, p / global_scale, p.groupby(segment).diff().fillna(0) / scale,
            roll("mean", 4) / scale, roll("mean", 16) / scale, roll("mean", 96) / scale,
            roll("std", 16).fillna(0) / scale, lag(4) / scale, lag(16) / scale]
    vals, masks = [], []
    for key in SENSORS:
        s = frame[key].astype(float) if key in frame else pd.Series(np.nan, index=frame.index)
        vals.append(s / scale if key in ("pa", "pb", "pc") else s)
        masks.append(np.isfinite(s).astype(float))
    cols.extend(vals); cols.extend(masks)
    hour = frame.index.hour.to_numpy() + frame.index.minute.to_numpy() / 60
    dow = frame.index.day_of_week.to_numpy()
    cols.extend([np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24), np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7)])
    x = np.column_stack([np.asarray(x, dtype=float) for x in cols])
    return np.nan_to_num(x, nan=0., posinf=0., neginf=0.), scale, np.asarray(valid, bool), segment.to_numpy()
