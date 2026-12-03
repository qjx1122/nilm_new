"""Independent, causal data preparation for the original CSV contracts."""
from __future__ import annotations
import csv
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from .config import BUS_FIELDS, target_cols

BUS = re.compile(r"^e241_(?P<device>[^_]+)_(?P<user>[^-]+)-Ch(?P<ch>\d+)-\d{6}-\d{6}(?:-1|-infer)?\.csv$")
BRANCH = re.compile(r"^(?P<user>[^-]+)-\d{6}-\d{6}(?:-1|-infer)?\.csv$")
SENTINELS = (-2147483648, 2147483647)


def _read(path, time_col, branch=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), None)
    if not header or time_col not in header:
        raise ValueError(f"{path}: missing {time_col} header")
    if len(set(header)) != len(header):
        raise ValueError(f"{path}: duplicate CSV headers")
    if branch:
        p = [c.lower() for c in header if re.fullmatch(r"p[0-9]+", c, re.I)]
        if len(set(p)) != len(p):
            raise ValueError(f"{path}: ambiguous branch columns")
    df = pd.read_csv(path)
    if branch:
        df = df.rename(columns={c: c.lower() for c in df.columns if re.fullmatch(r"p[0-9]+", str(c), re.I)})
    ts = pd.to_datetime(df.pop(time_col), errors="coerce", format="mixed")
    if isinstance(ts.dtype, pd.DatetimeTZDtype) or not pd.api.types.is_datetime64_any_dtype(ts.dtype):
        raise ValueError(f"{path}: timestamps must be consistently timezone-naive")
    bad = int(ts.isna().sum())
    if bad:
        warnings.warn(f"{path}: {bad} invalid timestamps ignored", stacklevel=2)
    df.index = ts
    df = df.loc[~df.index.isna()].sort_index(kind="stable")
    if df.index.duplicated().any():
        warnings.warn(f"{path}: duplicate timestamps, keeping first", stacklevel=2)
    return df.loc[~df.index.duplicated(keep="first")]


def discover(user_dir, *, include_branch):
    user_dir = Path(user_dir)
    if not user_dir.is_dir():
        raise ValueError(f"missing user directory: {user_dir}")
    device, user = user_dir.name.split("_", 1)
    buses, branch = {}, []
    for path in sorted(user_dir.glob("*.csv")):
        bm, br = BUS.fullmatch(path.name), BRANCH.fullmatch(path.name)
        if bm:
            if bm["device"] != device or bm["user"] != user:
                raise ValueError(f"bus identity mismatch: {path}")
            buses.setdefault(int(bm["ch"]), []).append(path)
        elif br:
            if br["user"] != user:
                raise ValueError(f"branch identity mismatch: {path}")
            if include_branch:
                branch.append(path)
        else:
            raise ValueError(f"unrecognized CSV filename: {path.name}")
    if not buses:
        raise ValueError(f"{user_dir}: no bus CSV")
    return buses, branch


def _merge(paths, time_col, branch=False):
    parts = [_read(p, time_col, branch) for p in paths]
    df = pd.concat(parts).sort_index(kind="stable")
    if df.index.duplicated().any():
        warnings.warn(f"{paths[0].parent}: overlapping timestamps; first filename wins", stacklevel=2)
    return df.loc[~df.index.duplicated(keep="first")]


def _window(df, spec):
    if not spec:
        return df
    if not isinstance(spec, dict):
        raise ValueError("time range must be a mapping")
    dates = df.index.normalize()
    def mask(ranges):
        result = np.zeros(len(df), dtype=bool)
        for pair in ranges or []:
            if len(pair) != 2:
                raise ValueError("time range needs two dates")
            a, b = pd.Timestamp(pair[0]).normalize(), pd.Timestamp(pair[1]).normalize()
            if a > b:
                raise ValueError("time range start after end")
            result |= (dates >= a) & (dates <= b)
        return result
    include = spec.get("include") or []
    return df[(mask(include) if include else np.ones(len(df), dtype=bool)) & ~mask(spec.get("exclude"))]


def load_bus(user_dir, cfg, *, mode, min_slots=3):
    if mode not in ("train", "infer") or min_slots not in (1, 2, 3):
        raise ValueError("invalid mode or min_slots")
    buses, _ = discover(user_dir, include_branch=False)
    channels = {ch: _merge(paths, "event_time") for ch, paths in buses.items()}
    fields, missing = {}, []
    for key in BUS_FIELDS:
        spec = cfg["bus_field_map"].get(key)
        if spec is None:
            continue
        ch, col = int(spec["ch"]), spec["column"]
        if ch not in channels or col not in channels[ch]:
            missing.append(f"{key}:Ch{ch}/{col}"); continue
        val = pd.to_numeric(channels[ch][col], errors="coerce").replace([*SENTINELS, np.inf, -np.inf], np.nan)
        val = val * float(spec.get("multiplier", 1))
        if key in ("pa", "pb", "pc", "ptotal"):
            val = val * cfg["pt_ratio"] * cfg["ct_ratio"] / 1000
        elif key.startswith("i"):
            val = val * cfg["ct_ratio"]
        elif key.startswith("u"):
            val = val * cfg["pt_ratio"]
        fields[key] = val
    power = ["ptotal"] if "ptotal" in fields else ["pa", "pb", "pc"]
    if not all(k in fields for k in power):
        raise ValueError(f"{user_dir}: need ptotal or all three phase power fields; missing={missing}")
    if missing:
        warnings.warn(f"{user_dir}: mapped optional fields missing: {', '.join(missing)}", stacklevel=2)
    raw = _window(pd.DataFrame(fields).sort_index(), cfg.get(mode))
    if raw.empty:
        raise ValueError(f"{user_dir}: no bus data in configured {mode} window")
    # Power phases must be contemporaneous. Do not fill gaps or shift timestamps.
    power_rows = raw[power].notna().all(axis=1)
    slot_good = power_rows.resample("5min").max().fillna(False)
    counts = slot_good.resample("15min").sum()
    ag = raw.resample("15min").mean()
    ag[power] = raw[power].where(power_rows).resample("15min").mean()
    good = counts >= min_slots
    ag.loc[~good, :] = np.nan
    ag["bus_kw"] = ag[power].sum(axis=1, min_count=len(power))
    ag["valid_slots"] = counts.astype(int)
    # P/(U*I) is valid in these primary units (kW*1000 / V/A).
    for phase in ("a", "b", "c"):
        p, u, i, pf = (phase.join([a, ""]) for a in ("p", "u", "i", "pf"))
        if all(k in ag for k in (p, u, i)):
            den = ag[u] * ag[i]
            recomputed = (ag[p] * 1000 / den.where(den > 0)).clip(-1, 1)
            ag[pf] = recomputed.combine_first(ag[pf]) if pf in ag else recomputed
    if not ag.bus_kw.notna().any():
        raise ValueError(f"{user_dir}: no valid 15-minute bus intervals; inspect timestamps, power and min_slots")
    offgrid = ((raw.index.minute % 5 != 0) | (raw.index.second != 0) | (raw.index.microsecond != 0)).sum()
    ag.index.name = "interval_start"
    ag.attrs["quality"] = {"power_fields": power, "missing_mapped_fields": missing, "min_slots": min_slots,
                           "raw_timestamps": len(raw), "off_grid_timestamps": int(offgrid),
                           "valid_bus_intervals": int(ag.bus_kw.notna().sum()), "source_start": str(raw.index.min()),
                           "source_end": str(raw.index.max()), "aggregation": "15min_arithmetic_mean_actual_timestamps"}
    return ag


def load_target(user_dir, cfg, index):
    """Supervision/evaluation only. Never called by bus-only prediction."""
    _, paths = discover(user_dir, include_branch=True)
    if not paths:
        raise ValueError(f"{user_dir}: missing branch CSV")
    df = _merge(paths, "time", branch=True)
    cols = target_cols(cfg.get("target_col"))
    missing = [c for c in cols if c not in df]
    if missing:
        raise ValueError(f"{user_dir}: missing target columns {missing}")
    v = df[cols].apply(pd.to_numeric, errors="coerce").replace([*SENTINELS, np.inf, -np.inf], np.nan)
    # A missing component must not turn a group into a smaller group.
    target = v.sum(axis=1, min_count=len(cols)) * cfg["branch_scale"]
    return target.reindex(index).rename("actual_kw")


def load_state(path, index):
    """Independent state labels, aligned without modifying predictions."""
    result = pd.Series(np.nan, index=index, name="actual_state")
    if path is None:
        return result
    df = pd.read_csv(path)
    if not {"interval_start", "state"}.issubset(df.columns):
        raise ValueError(f"{path}: expected interval_start,state")
    ts = pd.to_datetime(df.interval_start, errors="raise", format="mixed")
    if ts.duplicated().any():
        raise ValueError(f"{path}: duplicate state timestamps")
    state = pd.to_numeric(df.state, errors="raise")
    if not state.dropna().isin([0, 1]).all():
        raise ValueError(f"{path}: state must be 0, 1 or empty")
    return pd.Series(state.to_numpy(), index=ts).reindex(index).rename("actual_state")
