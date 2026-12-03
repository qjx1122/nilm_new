"""Whitelist configuration: legacy state/model tuning fields never enter this package."""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

# Do not copy or validate other keys. In particular legacy state thresholds,
# postprocessing, pbus mode, and split strategy are intentionally ignored.
ALLOWED = ("target_col", "target_semantic", "pt_ratio", "ct_ratio", "branch_scale", "train", "infer", "bus_field_map")
USER_PATTERN = re.compile(r"^[0-9]+_[0-9]+$")


def load_config(user_config: str | Path, field_map_config: str | Path) -> tuple[dict, dict]:
    with open(user_config, encoding="utf-8") as f:
        raw = json.load(f)
    with open(field_map_config, encoding="utf-8") as f:
        base = yaml.safe_load(f) or {}
    if not isinstance(raw, dict) or not isinstance(base, dict):
        raise ValueError("configuration must be a mapping")
    mapping = base.get("bus_field_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("bus_field_map is required")
    # base_config is read only for field mapping, never for legacy training settings.
    return raw, mapping


def resolve_user_config(raw: dict, user: str, field_map: dict) -> dict:
    if not USER_PATTERN.fullmatch(user):
        raise ValueError(f"invalid user key: {user!r}")
    defaults = raw.get("_default") or {}
    entry = raw.get(user) or {}
    if not isinstance(defaults, dict) or not isinstance(entry, dict):
        raise ValueError(f"{user}: configuration must be a mapping")
    cfg = {key: defaults[key] for key in ALLOWED if key in defaults}
    cfg.update({key: entry[key] for key in ALLOWED if key in entry})
    cfg.setdefault("bus_field_map", field_map)
    for key in ("pt_ratio", "ct_ratio", "branch_scale"):
        cfg[key] = float(cfg.get(key, 1.0))
        if not 0 < cfg[key] < float("inf"):
            raise ValueError(f"{user}: {key} must be finite and positive")
    return cfg


def target_columns(spec: str) -> list[str]:
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("target_col must be configured for supervised training")
    parts = [s.strip().lower() for s in spec.split("+")]
    if any(not re.fullmatch(r"p[0-9]+", s) for s in parts) or len(set(parts)) != len(parts):
        raise ValueError(f"invalid target_col: {spec!r}")
    return parts
