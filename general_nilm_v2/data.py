"""Independent CSV reader and fixed 15-minute interval alignment."""
from __future__ import annotations

import csv
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

from .config import BUS_FIELDS, target_columns

BUS = re.compile(r"^e241_(?P<device>[^_]+)_(?P<user>[^-]+)-Ch(?P<ch>\d+)-\d{6}-\d{6}(?:-1|-infer)?\.csv$")
BRANCH = re.compile(r"^(?P<user>[^-]+)-\d{6}-\d{6}(?:-1|-infer)?\.csv$")
SENTINELS = [-2147483648, 2147483647]
BUS_TIME_AGGREGATION = "containing_5min_slots_then_15min_left_closed"


def _headers(path: Path) -> list[str]:
    """Read exact UTF-8 CSV headers; reject ambiguous duplicate names."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), None)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError(f"{path}: invalid UTF-8 CSV header: {exc}") from exc
    if not header:
        raise ValueError(f"{path}: empty CSV header")
    seen, duplicates = set(), set()
    for col in header:
        if col in seen:
            duplicates.add(col)
        seen.add(col)
    if duplicates:
        raise ValueError(f"{path}: duplicate CSV columns: {', '.join(sorted(duplicates))}")
    return header


def _read(path: Path, timestamp: str) -> pd.DataFrame:
    header = _headers(path)
    if timestamp not in header:
        raise ValueError(f"{path}: missing {timestamp}; available columns: {header}")
    # Branch power names are case-insensitive; normalize before concatenation,
    # but fail if two columns in one file would resolve to the same target.
    if timestamp == "time":
        power_cols = [c.lower() for c in header if re.fullmatch(r"p[0-9]+", c, re.I)]
        if len(set(power_cols)) != len(power_cols):
            raise ValueError(f"{path}: ambiguous branch power columns (case-insensitive)")
    df = pd.read_csv(path).replace(SENTINELS, np.nan)
    if timestamp == "time":
        df = df.rename(columns={c: c.lower() for c in df.columns if re.fullmatch(r"p[0-9]+", str(c), re.I)})
    ts = pd.to_datetime(df.pop(timestamp), errors="coerce", format="mixed")
    if isinstance(ts.dtype, pd.DatetimeTZDtype) or not pd.api.types.is_datetime64_any_dtype(ts.dtype):
        raise ValueError(f"{path}: timezone-aware or mixed-timezone timestamps are unsupported; "
                         "provide consistently defined local naive times")
    invalid = int(ts.isna().sum())
    if invalid:
        warnings.warn(f"{path}: {invalid} invalid {timestamp} values ignored", UserWarning, stacklevel=2)
    df.index = ts
    df = df.loc[~df.index.isna()].sort_index(kind="stable")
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

    Inference never opens branch files. Measurements are assigned to their
    containing five-minute time slots without shifting or rounding timestamps.
    Full bins require three distinct valid slots by default; missing bins stay
    NaN and do not accrue energy.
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
    fmap = cfg["bus_field_map"]
    channels, missing_by_file = {}, {}
    for ch, paths in buses.items():
        parts = []
        for path in paths:
            part = _read(path, "event_time")
            absent = [field for field in BUS_FIELDS if field in fmap and int(fmap[field]["ch"]) == ch
                      and fmap[field]["column"] not in part.columns]
            if absent:
                missing_by_file[path.name] = absent
            parts.append(part)
        data = pd.concat(parts).sort_index(kind="stable")
        duplicates = int(data.index.duplicated(keep="first").sum())
        if duplicates:
            warnings.warn(f"{user_dir}: channel {ch} has {duplicates} overlapping timestamps; "
                          "keeping first file in filename order", UserWarning, stacklevel=2)
        channels[ch] = data.loc[~data.index.duplicated(keep="first")]
    selected, missing = {}, {}
    for field in BUS_FIELDS:
        spec = fmap.get(field)
        if spec is None:
            continue
        ch, col = int(spec["ch"]), spec["column"]
        if ch not in channels or col not in channels[ch]:
            missing[field] = f"{field} (channel {ch}, column {col})"
            continue
        # Mixed-type CSV columns may contain sentinel values as strings.
        v = pd.to_numeric(channels[ch][col], errors="coerce").replace(SENTINELS, np.nan)
        v *= float(spec.get("multiplier", 1.0))
        if field.startswith("p") and not field.startswith("pf"):
            v *= cfg["pt_ratio"] * cfg["ct_ratio"] / 1000.0
        elif field.startswith("i"):
            v *= cfg["ct_ratio"]
        elif field.startswith("u"):
            v *= cfg["pt_ratio"]
        selected[field] = v.replace([np.inf, -np.inf], np.nan)
    if "ptotal" in selected:
        power_fields = ["ptotal"]
    elif all(k in selected for k in ("pa", "pb", "pc")):
        power_fields = ["pa", "pb", "pc"]
    else:
        details = ", ".join(missing[k] for k in ("ptotal", "pa", "pb", "pc") if k in missing)
        raise ValueError(f"{user_dir}: bus power requires an available ptotal or all of pa/pb/pc; "
                         f"missing mapped power fields: {details or 'not configured'}")
    # Non-power fields are optional: do not invent measurement values. The
    # downstream features use available channels and disclose missing ones.
    optional_fields = [k for k in ("pa", "pb", "pc", "ia", "ib", "ic", "ua", "ub", "uc", "pfa", "pfb", "pfc")
                       if k in fmap and k not in power_fields]
    missing_optional = [missing[k] for k in optional_fields if k in missing]
    if "ptotal" in missing and power_fields == ["pa", "pb", "pc"]:
        warnings.warn(f"{user_dir}: mapped {missing['ptotal']} unavailable; using configured pa/pb/pc",
                      UserWarning, stacklevel=2)
    if missing_optional:
        warnings.warn(f"{user_dir}: optional mapped fields unavailable: " + ", ".join(missing_optional),
                      UserWarning, stacklevel=2)
    # Entirely absent optional fields were already reported above. Report
    # per-file omissions separately only when the field exists in another file.
    partial_by_file = {name: [field for field in fields if field not in missing]
                       for name, fields in missing_by_file.items()}
    partial_by_file = {name: fields for name, fields in partial_by_file.items() if fields}
    if partial_by_file:
        warnings.warn(f"{user_dir}: some bus files lack mapped columns: " +
                      "; ".join(f"{name}: {','.join(fields)}" for name, fields in partial_by_file.items()),
                      UserWarning, stacklevel=2)
    all_bus = pd.DataFrame(selected).sort_index()
    window = cfg.get("train" if training else "infer")
    bus = _window(all_bus, window)
    if bus.empty:
        time_range = f"{all_bus.index.min()} to {all_bus.index.max()}" if len(all_bus) else "no parseable timestamps"
        raise ValueError(f"{user_dir}: no bus data within time window {window}; observed bus range: {time_range}")
    # A measurement belongs to its containing [slot_start, slot_start+5min)
    # interval, not to the nearest tick. No timestamp is shifted across a
    # boundary, and multiple readings in one slot count only once.
    exact = ((bus.index.minute % 5 == 0) & (bus.index.second == 0) & (bus.index.microsecond == 0)
             & (bus.index.nanosecond == 0))
    off_grid = int((~exact).sum())
    if off_grid:
        warnings.warn(f"{user_dir}: {off_grid}/{len(bus)} timestamps are off the exact 5-minute grid; "
                      "aggregating within their containing 5-minute slots, without shifting timestamps",
                      UserWarning, stacklevel=2)
    complete_rows = bus[power_fields].notna().all(axis=1)
    slot = bus.resample("5min", label="left", closed="left").mean()
    power_slot = bus[power_fields].where(complete_rows, np.nan).resample(
        "5min", label="left", closed="left").mean()
    good_slots = power_slot.notna().all(axis=1)
    counts = good_slots.resample("15min", label="left", closed="left").sum()
    ag = slot.resample("15min", label="left", closed="left").mean()
    ag[power_fields] = power_slot.resample("15min", label="left", closed="left").mean()
    good = counts >= int(min_bus_samples)
    ag.loc[~good, :] = np.nan
    ag["bus_kw"] = ag[power_fields].sum(axis=1, min_count=len(power_fields))
    if ag["bus_kw"].notna().sum() == 0:
        raise ValueError(f"{user_dir}: mapped power fields {power_fields} have no complete 15-minute bins "
                         f"with min_bus_samples={min_bus_samples} in the configured window; check numeric "
                         "values, timestamps, per-file columns and sample alignment; "
                         f"raw window: {bus.index.min()} to {bus.index.max()}, "
                         f"off-grid timestamps: {off_grid}/{len(bus)}, "
                         f"maximum distinct valid slots per 15min: {int(counts.max())}")
    ag["valid_bus_samples"] = counts.astype(int)
    # Track partial as well as entirely absent optional measurements without
    # mistaking a real zero for a missing value.
    optional_counts = slot.notna().resample("15min", label="left", closed="left").sum()
    for field in optional_fields:
        ag["optional_count_" + field] = optional_counts[field] if field in optional_counts else 0
    no_values = [field for field in optional_fields if field in selected and
                 not optional_counts[field].gt(0).any()]
    if no_values:
        warnings.warn(f"{user_dir}: optional fields have no numeric samples in the configured window: " +
                      ", ".join(no_values), UserWarning, stacklevel=2)
    if training:
        if not branches:
            raise ValueError(f"{user_dir}: training requires branch data")
        cols = target_columns(cfg.get("target_col"))
        branch_parts = [_read(p, "time") for p in branches]
        missing_branch_by_file = {path.name: [col for col in cols if col not in part.columns]
                                  for path, part in zip(branches, branch_parts)
                                  if any(col not in part.columns for col in cols)}
        if missing_branch_by_file:
            warnings.warn(f"{user_dir}: some branch files lack target columns: " +
                          "; ".join(f"{name}: {','.join(fields)}" for name, fields in missing_branch_by_file.items()),
                          UserWarning, stacklevel=2)
        br = pd.concat(branch_parts).sort_index(kind="stable")
        duplicates = int(br.index.duplicated(keep="first").sum())
        if duplicates:
            warnings.warn(f"{user_dir}: branch data has {duplicates} overlapping timestamps; "
                          "keeping first file in filename order", UserWarning, stacklevel=2)
        br = br.loc[~br.index.duplicated(keep="first")]
        lookup = {str(c).lower(): c for c in br.columns}
        if any(c not in lookup for c in cols):
            raise ValueError(f"{user_dir}: missing target columns {cols}")
        vals = br[[lookup[c] for c in cols]].apply(pd.to_numeric, errors="coerce").replace(SENTINELS, np.nan)
        target = vals.replace([np.inf, -np.inf], np.nan).sum(axis=1, min_count=len(cols)) * cfg["branch_scale"]
        # Do not shift or interpolate branch labels; preserve only exact grid points.
        ag["target_kw"] = target.reindex(ag.index)
        valid_target = np.isfinite(ag["target_kw"]) & (ag["target_kw"] >= 0) & ag["bus_kw"].notna()
        if not valid_target.any():
            raise ValueError(f"{user_dir}: no nonnegative target values aligned with valid bus bins; "
                             f"check target columns {cols}, numeric values, time window and 15-minute grid")
    ag.index.name = "interval_start"
    ag.attrs["data_quality"] = {"power_fields": power_fields, "optional_fields": optional_fields,
                                "missing_mapped_fields": [missing[k] for k in missing],
                                "optional_fields_without_numeric_values": no_values,
                                "valid_bus_intervals": int(ag["bus_kw"].notna().sum()),
                                "aligned_target_intervals": int(valid_target.sum()) if training else None,
                                "bus_missing_by_file": missing_by_file,
                                "branch_missing_by_file": missing_branch_by_file if training else {},
                                "min_bus_samples": int(min_bus_samples),
                                "bus_time_aggregation": BUS_TIME_AGGREGATION,
                                "bus_timestamps_in_window": int(len(bus)),
                                "bus_off_grid_timestamps": off_grid,
                                "bus_first_timestamp": str(bus.index.min()),
                                "bus_last_timestamp": str(bus.index.max())}
    return ag
