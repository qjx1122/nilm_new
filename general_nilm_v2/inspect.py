"""Header-only diagnostics; never substitutes inferred columns or values."""
from __future__ import annotations

import re
from pathlib import Path

from .config import BUS_FIELDS, target_columns, validate_field_map
from .data import BRANCH, BUS, _headers


def inspect_user(user_dir: Path, cfg: dict, *, training: bool) -> dict:
    user_dir = Path(user_dir)
    device, user = user_dir.name.split("_", 1)
    mapping = cfg["bus_field_map"]
    validate_field_map(mapping)
    report = {"user_key": user_dir.name, "directory": str(user_dir),
              "scope": "train" if training else "infer", "inspection": "headers_only",
              "errors": [], "warnings": [], "bus_fields": {}, "bus_files": [], "branch_files": []}
    errors, warnings = report["errors"], report["warnings"]
    if not user_dir.is_dir():
        errors.append(f"missing user directory: {user_dir}")
        report["status"] = "error"
        return report
    channels = {}
    branch = []
    for path in sorted(user_dir.glob("*.csv")):
        bm, br = BUS.fullmatch(path.name), BRANCH.fullmatch(path.name)
        if bm:
            if bm["device"] != device or bm["user"] != user:
                errors.append(f"bus identity mismatch: {path.name}")
                continue
            try:
                header = _headers(path)
            except (ValueError, OSError) as exc:
                errors.append(str(exc)); continue
            channel = int(bm["ch"])
            channels.setdefault(channel, []).append((path.name, header))
            report["bus_files"].append({"file": path.name, "channel": channel, "columns": header})
            if "event_time" not in header:
                errors.append(f"{path.name}: missing event_time")
        elif br:
            if br["user"] != user:
                errors.append(f"branch identity mismatch: {path.name}")
                continue
            if not training:
                continue  # Infer mode does not open branch files, including headers.
            try:
                header = _headers(path)
            except (ValueError, OSError) as exc:
                errors.append(str(exc)); continue
            if "time" not in header:
                errors.append(f"{path.name}: missing time")
            pnames = [c.lower() for c in header if re.fullmatch(r"p[0-9]+", c, re.I)]
            if len(pnames) != len(set(pnames)):
                errors.append(f"{path.name}: ambiguous branch power columns (case-insensitive)")
            branch.append((path.name, set(pnames)))
            report["branch_files"].append({"file": path.name, "columns": header})
        else:
            errors.append(f"unrecognized CSV filename: {path.name}")
    if not channels:
        errors.append("no readable bus files")
    for field in BUS_FIELDS:
        spec = mapping.get(field)
        if spec is None:
            continue
        ch, col = int(spec["ch"]), spec["column"]
        files = channels.get(ch, [])
        present = [name for name, header in files if col in header]
        absent = [name for name, header in files if col not in header]
        status = "absent" if not present else ("partial" if absent else "present")
        report["bus_fields"][field] = {"channel": ch, "column": col, "status": status,
                                       "present_in": present, "missing_in": absent}
    available = {field for field, v in report["bus_fields"].items() if v["status"] != "absent"}
    if "ptotal" in available:
        power = ["ptotal"]
    elif {"pa", "pb", "pc"}.issubset(available):
        power = ["pa", "pb", "pc"]
    else:
        power = []
        errors.append("bus power requires a mapped ptotal or all of pa/pb/pc to exist in the specified channels")
    report["power_fields"] = power
    for field, info in report["bus_fields"].items():
        if info["status"] != "present":
            warnings.append(f"{field} (channel {info['channel']}, column {info['column']}): {info['status']}")
    if training:
        try:
            targets = target_columns(cfg.get("target_col"))
        except ValueError as exc:
            errors.append(str(exc)); targets = []
        if not branch:
            errors.append("no readable branch files")
        target_report = {}
        for target in targets:
            present = [name for name, cols in branch if target in cols]
            absent = [name for name, cols in branch if target not in cols]
            status = "absent" if not present else ("partial" if absent else "present")
            target_report[target] = {"status": status, "present_in": present, "missing_in": absent}
            if status == "absent":
                errors.append(f"required target column {target} is absent from all branch files")
            elif status == "partial":
                warnings.append(f"required target column {target} is missing in some branch files")
        report["target_fields"] = target_report
    report["status"] = "error" if errors else "warning" if warnings else "ok"
    return report
