"""Independent CSV reader and fixed 15-minute interval alignment."""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd

from .config import target_columns

BUS = re.compile(r"^e241_(?P<device>[^_]+)_(?P<user>[^-]+)-Ch(?P<ch>\d+)-\d{6}-\d{6}(?:-1|-infer)?\.csv$")
BRANCH = re.compile(r"^(?P<user>[^-]+)-\d{6}-\d{6}(?:-1|-infer)?\.csv$")
SENTINELS = [-2147483648, 2147483647]


def _read(path: Path, timestamp: str) -> pd.DataFrame:
    df = pd.read_csv(path).replace(SENTINELS, np.nan)
    if timestamp not in df:
        raise ValueError(f"{path}: missing {timestamp}")
    ts = pd.to_datetime(df.pop(timestamp), errors="coerce")
    df.index = ts
    df = df.loc[~df.index.isna()].sort_index()
    return df[~df.index.duplicated(keep="first")]


def _window(df: pd.DataFrame, spec) -> pd.DataFrame:
    if not spec:
        return df
    if not isinstance(spec, dict):
        raise ValueError("time window must be a mapping")
    days = df.index.normalize()
    def in_ranges(ranges):
        m = np.zeros(len(df), dtype=bool)
        for pair in ranges or []:
            if len(pair) != 2:
                raise ValueError("time interval must have start and end")
            a, b = map(pd.Timestamp, pair)
            if a > b:
                raise ValueError("time interval start after end")
            m |= (days >= a.normalize()) & (days <= b.normalize())
        return m
    includes = spec.get("include") or []
    keep = in_ranges(includes) if includes else np.ones(len(df), dtype=bool)
    return df[keep & ~in_ranges(spec.get("exclude"))]


def load_user(user_dir: Path, cfg: dict, *, training: bool, min_bus_samples: int = 3) -> pd.DataFrame:
    """A returned row represents [timestamp, timestamp+15min); power is in kW.

    Inference never opens branch files. Full bins require three aligned 5-minute
    bus readings by default; missing bins stay NaN and do not accrue energy.
    """
    user_dir = Path(user_dir)
    device, user = user_dir.name.split("_", 1)
    buses, branches = {}, []
    for path in sorted(user_dir.glob("*.csv")):
        bm = BUS.fullmatch(path.name)
        if bm:
            if bm["device"] != device or bm["user"] != user:
                raise ValueError(f"bus identity mismatch: {path}")
            buses.setdefault(int(bm["ch"]), []).append(path)
            continue
        br = BRANCH.fullmatch(path.name)
        if br:
            if br["user"] != user:
                raise ValueError(f"branch identity mismatch: {path}")
            if training:
                branches.append(path)
            continue
        raise ValueError(f"unrecognized CSV filename: {path.name}")
    if not buses:
        raise ValueError(f"{user_dir}: missing bus data")
    if not 1 <= int(min_bus_samples) <= 3:
        raise ValueError("min_bus_samples must be 1..3")
    channels = {}
    for ch, paths in buses.items():
        data = pd.concat([_read(p, "event_time") for p in paths]).sort_index()
        channels[ch] = data.loc[~data.index.duplicated(keep="first")]
    fmap = cfg["bus_field_map"]
    selected = {}
    for field in ("pa", "pb", "pc", "ptotal", "ia", "ib", "ic", "ua", "ub", "uc", "pfa", "pfb", "pfc"):
        spec = fmap.get(field)
        if spec is None:
            continue
        ch, col = int(spec["ch"]), spec["column"]
        if ch not in channels or col not in channels[ch]:
            raise ValueError(f"{user_dir}: missing mapped field {field} channel {ch} column {col}")
        v = pd.to_numeric(channels[ch][col], errors="coerce") * float(spec.get("multiplier", 1.0))
        if field.startswith("p") and not field.startswith("pf"):
            v *= cfg["pt_ratio"] * cfg["ct_ratio"] / 1000.0
        elif field.startswith("i"):
            v *= cfg["ct_ratio"]
        elif field.startswith("u"):
            v *= cfg["pt_ratio"]
        selected[field] = v.replace([np.inf, -np.inf], np.nan)
    if "ptotal" not in selected and not all(k in selected for k in ("pa", "pb", "pc")):
        raise ValueError("configure ptotal or all of pa/pb/pc")
    bus = _window(pd.DataFrame(selected).sort_index(), cfg.get("train" if training else "infer"))
    if bus.empty:
        raise ValueError(f"{user_dir}: no bus data within time window")
    # Accept only correctly aligned five-minute readings; no shifting timestamps.
    aligned = ((bus.index.minute % 5 == 0) & (bus.index.second == 0) & (bus.index.microsecond == 0))
    bus = bus.loc[aligned]
    power_fields = ["ptotal"] if "ptotal" in bus else ["pa", "pb", "pc"]
    complete_rows = bus[power_fields].notna().all(axis=1)
    counts = complete_rows.resample("15min").sum()
    ag = bus.resample("15min").mean()
    good = counts >= int(min_bus_samples)
    ag.loc[~good, :] = np.nan
    ag["bus_kw"] = ag[power_fields].sum(axis=1, min_count=len(power_fields))
    ag["valid_bus_samples"] = counts.astype(int)
    if training:
        if not branches:
            raise ValueError(f"{user_dir}: training requires branch data")
        br = pd.concat([_read(p, "time") for p in branches]).sort_index()
        br = br.loc[~br.index.duplicated(keep="first")]
        lookup = {str(c).lower(): c for c in br.columns}
        cols = target_columns(cfg.get("target_col"))
        if any(c not in lookup for c in cols):
            raise ValueError(f"{user_dir}: missing target columns {cols}")
        vals = br[[lookup[c] for c in cols]].apply(pd.to_numeric, errors="coerce")
        target = vals.replace([np.inf, -np.inf], np.nan).sum(axis=1, min_count=len(cols)) * cfg["branch_scale"]
        # Do not shift or interpolate branch labels; preserve only exact grid points.
        ag["target_kw"] = target.reindex(ag.index)
    ag.index.name = "interval_start"
    return ag
