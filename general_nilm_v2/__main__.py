"""CLI: isolated train, leave-one-user-out and bus-only inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .config import USER_PATTERN, load_config, resolve_user_config
from .data import load_user
from .inspect import inspect_user
from .pipeline import _write_json, load_bundle, new_output, save_bundle, train_bundle, write_prediction


def _users(root: Path, requested):
    if requested:
        users = sorted(set(requested))
    else:
        users = sorted(p.name for p in root.iterdir() if p.is_dir() and USER_PATTERN.fullmatch(p.name))
    if not users or any(not USER_PATTERN.fullmatch(u) or not (root / u).is_dir() for u in users):
        raise ValueError("missing or invalid training user directory")
    return users


def main(argv=None):
    parser = argparse.ArgumentParser(description="Independent general NILM v2")
    parser.add_argument("--stage", required=True, choices=("train", "loo", "infer", "inspect"))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--user-config", required=True, help="existing user JSON, restricted whitelist")
    parser.add_argument("--field-map-config", default="configs/general_nilm_v2.yaml", help="only bus_field_map is read")
    parser.add_argument("--target-semantic", help="explicit shared business target semantic")
    parser.add_argument("--output-root", default="outputs/general_nilm_v2")
    parser.add_argument("--users", nargs="+")
    parser.add_argument("--user-key")
    parser.add_argument("--model-dir")
    parser.add_argument("--inspect-scope", choices=("train", "infer"), default="train",
                        help="inspect CSV headers for train or infer without fitting")
    parser.add_argument("--state-truth-root", help="optional independent state truth CSVs, <user_key>.csv")
    parser.add_argument("--bus-includes-target", action="store_true", help="explicitly confirmed bus/target containment")
    parser.add_argument("--min-bus-samples", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args(argv)
    raw, field_map = load_config(args.user_config, args.field_map_config)
    data = Path(args.data_root)
    if args.stage == "inspect":
        if args.users and args.user_key:
            raise ValueError("inspect accepts --users or --user-key, not both")
        requested = args.users or ([args.user_key] if args.user_key else None)
        root = data / ("trains" if args.inspect_scope == "train" else "infers")
        if not requested:
            users = _users(root, None)
        else:
            users = sorted(set(requested))
            if any(not USER_PATTERN.fullmatch(u) for u in users):
                raise ValueError("invalid user key")
        reports = []
        for user in users:
            user_dir = root / user
            if args.inspect_scope == "infer" and not user_dir.is_dir():
                user_dir = data / "trains" / user
            try:
                cfg = resolve_user_config(raw, user, field_map)
                reports.append(inspect_user(user_dir, cfg, training=args.inspect_scope == "train"))
            except (ValueError, OSError) as exc:
                reports.append({"user_key": user, "status": "error", "errors": [str(exc)]})
        status = "error" if any(r["status"] == "error" for r in reports) else "warning" if any(r["status"] == "warning" for r in reports) else "ok"
        print(json.dumps({"status": status, "scope": args.inspect_scope, "users": reports}, ensure_ascii=False, indent=2))
        return 1 if status == "error" else 0
    if args.stage in ("train", "loo"):
        root = data / "trains"
        users = _users(root, args.users)
        if args.stage == "loo" and len(users) < 3:
            raise ValueError("LOO requires at least three users")
        cfgs = {u: resolve_user_config(raw, u, field_map) for u in users}
        sems = {str(c["target_semantic"]).strip() for c in cfgs.values() if c.get("target_semantic")}
        semantic = args.target_semantic or (next(iter(sems)) if len(sems) == 1 and all(c.get("target_semantic") for c in cfgs.values()) else None)
        if not semantic:
            raise ValueError("provide --target-semantic or configure the same target_semantic for every user")
        for u, c in cfgs.items():
            if c.get("target_semantic") and str(c["target_semantic"]).strip() != semantic:
                raise ValueError(f"{u}: target semantic mismatch")
        frames = {u: load_user(root / u, cfgs[u], training=True, min_bus_samples=args.min_bus_samples) for u in users}
        out = new_output(args.output_root, args.stage)
        if args.stage == "train":
            model, meta = train_bundle(frames, cfgs, semantic=semantic)
            meta["min_bus_samples"] = args.min_bus_samples
            save_bundle(out, model, meta)
            (out / "_DONE").write_text("ok\n", encoding="utf-8")
        else:
            summary = []
            for held in users:
                train_users = [u for u in users if u != held]
                model, meta = train_bundle({u: frames[u] for u in train_users},
                                           {u: cfgs[u] for u in train_users}, semantic=semantic)
                meta["held_out_user"] = held
                meta["min_bus_samples"] = args.min_bus_samples
                fold = out / ("loo_hold_" + held); fold.mkdir()
                save_bundle(fold, model, meta)
                truth = Path(args.state_truth_root) / (held + ".csv") if args.state_truth_root else None
                if truth and not truth.is_file():
                    raise ValueError(f"independent state truth is missing: {truth}")
                result = write_prediction(fold, frames[held], model, meta,
                                          bus_includes_target=args.bus_includes_target, truth_path=truth)
                _write_json(fold / "evaluation_context.json", {"held_out_user": held,
                                                               "user_config": cfgs[held],
                                                               "data_quality": frames[held].attrs.get("data_quality", {}),
                                                               "bus_includes_target": args.bus_includes_target,
                                                               "independent_state_truth_supplied": bool(truth)})
                (fold / "_DONE").write_text("ok\n", encoding="utf-8")
                summary.append({"user_key": held, "power": result.get("power"), "state": result["state"]})
            _write_json(out / "loo_summary.json", summary)
            (out / "_DONE").write_text("ok\n", encoding="utf-8")
    else:
        if not args.user_key or not args.model_dir:
            raise ValueError("infer requires --user-key and --model-dir")
        cfg = resolve_user_config(raw, args.user_key, field_map)
        model, meta = load_bundle(args.model_dir)
        semantic = args.target_semantic or cfg.get("target_semantic")
        if cfg.get("target_semantic") and str(cfg["target_semantic"]).strip() != str(semantic).strip():
            raise ValueError("inference target_semantic conflicts with user configuration")
        if not semantic or str(semantic).strip() != str(meta["target_semantic"]).strip():
            raise ValueError("inference requires a target_semantic matching the model")
        root = data / "infers" / args.user_key
        if not root.is_dir():
            root = data / "trains" / args.user_key
        frame = load_user(root, cfg, training=False, min_bus_samples=int(meta.get("min_bus_samples", 3)))
        out = new_output(args.output_root, "infer")
        truth = Path(args.state_truth_root) / (args.user_key + ".csv") if args.state_truth_root else None
        if truth and not truth.is_file():
            raise ValueError(f"independent state truth is missing: {truth}")
        write_prediction(out, frame, model, meta, bus_includes_target=args.bus_includes_target, truth_path=truth)
        _write_json(out / "meta.json", {"schema": meta["schema"], "user_key": args.user_key,
                                        "target_semantic": semantic, "user_config": cfg,
                                        "data_quality": frame.attrs.get("data_quality", {}),
                                        "model_dir": str(Path(args.model_dir).resolve()),
                                        "state_available": meta["state_available"],
                                        "state_probability_threshold": meta["state_probability_threshold"],
                                        "bus_includes_target": args.bus_includes_target})
        (out / "_DONE").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "output_dir": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"general_nilm_v2: {exc}", file=sys.stderr)
        raise SystemExit(1)
