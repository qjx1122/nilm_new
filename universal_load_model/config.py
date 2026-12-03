"""Strict input whitelist; old per-user tuning fields are never read."""
from __future__ import annotations
import json
import math
import re
from pathlib import Path
import yaml

USER = re.compile(r"^[0-9]+_[0-9]+$")
BUS_FIELDS = ("pa", "pb", "pc", "ptotal", "ia", "ib", "ic", "ua", "ub", "uc", "pfa", "pfb", "pfc")
ALLOW = ("target_col", "target_semantic", "pt_ratio", "ct_ratio", "branch_scale", "train", "infer", "bus_field_map")


def load_config(user_file, field_file):
    with Path(user_file).open(encoding="utf-8-sig") as f:
        raw = json.load(f)
    with Path(field_file).open(encoding="utf-8-sig") as f:
        fields = yaml.safe_load(f)
    if not isinstance(raw, dict) or not isinstance(fields, dict) or not isinstance(fields.get("bus_field_map"), dict):
        raise ValueError("user config and bus_field_map must be mappings")
    return raw, fields["bus_field_map"]


def resolve(raw, user, fields):
    if not USER.fullmatch(user):
        raise ValueError(f"invalid user key: {user!r}")
    defaults, entry = raw.get("_default") or {}, raw.get(user) or {}
    if not isinstance(defaults, dict) or not isinstance(entry, dict):
        raise ValueError(f"{user}: user config must be a mapping")
    cfg = {k: defaults[k] for k in ALLOW if k in defaults}
    cfg.update({k: entry[k] for k in ALLOW if k in entry})
    cfg.setdefault("bus_field_map", fields)
    mapping = cfg["bus_field_map"]
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{user}: bus_field_map must be nonempty")
    for field in BUS_FIELDS:
        if field not in mapping:
            continue
        spec = mapping[field]
        try:
            channel = int(spec["ch"]); column = spec["column"]; multiplier = float(spec.get("multiplier", 1))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{user}: invalid bus_field_map.{field}") from exc
        if channel < 0 or not isinstance(column, str) or not column.strip() or not math.isfinite(multiplier) or multiplier == 0:
            raise ValueError(f"{user}: invalid bus_field_map.{field}")
    for k in ("pt_ratio", "ct_ratio", "branch_scale"):
        try:
            cfg[k] = float(cfg.get(k, 1.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{user}: invalid {k}") from exc
        if not math.isfinite(cfg[k]) or cfg[k] <= 0:
            raise ValueError(f"{user}: {k} must be finite and positive")
    return cfg


def target_cols(value):
    if not isinstance(value, str):
        raise ValueError("target_col is required for training or power evaluation")
    parts = [s.strip().lower() for s in value.split("+")]
    if not parts or any(not re.fullmatch(r"p[0-9]+", x) for x in parts) or len(set(parts)) != len(parts):
        raise ValueError(f"invalid target_col: {value!r}")
    return parts
