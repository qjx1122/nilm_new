"""Standalone CLI. Inference predictions are frozen before any evaluation labels are read."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .config import USER, load_config, resolve
from . import __version__
from .provenance import provenance
from .data import load_bus, load_state, load_target
from .metrics import evaluate
from .runner import (_predict, _truth_path, comparison, dump, new_run, read_model, save_model, prepare_prediction,
                     train_all, write_result, write_training)


def _find_users(root, requested):
    if requested:
        users = sorted(set(requested))
    else:
        if not root.is_dir():
            raise ValueError(f"missing data root: {root}")
        users = sorted(p.name for p in root.iterdir() if p.is_dir() and USER.fullmatch(p.name))
    if not users or any(not USER.fullmatch(u) or not (root/u).is_dir() for u in users):
        raise ValueError("invalid user key or missing user directory")
    return users


def _semantic(cfgs, specified):
    values = {str(v["target_semantic"]).strip() for v in cfgs.values() if v.get("target_semantic")}
    selected = specified or (next(iter(values)) if len(values) == 1 and all(v.get("target_semantic") for v in cfgs.values()) else None)
    if not selected or any(v and v != selected for v in values):
        raise ValueError("provide a shared --target-semantic consistent with all user configurations")
    return selected


def _root_for_infer(data, user):
    infer = data/"infers"/user
    return infer if infer.is_dir() else data/"trains"/user


def _freeze_compare(preds, actual, truth, user, weak=None):
    # Every model's comparison uses exactly the same support, not its preferred subset.
    n = len(next(iter(preds.values())))
    pcommon = np.ones(n, dtype=bool)
    scommon = np.ones(n, dtype=bool)
    for pred in preds.values():
        pcommon &= np.isfinite(pred.target_kw.to_numpy(float))
        scommon &= pd.to_numeric(pred.state, errors="coerce").notna().to_numpy()
    common_actual = np.where(pcommon, actual, np.nan) if actual is not None else None
    common_truth = np.where(scommon, truth, np.nan) if truth is not None else None
    common_weak = np.where(scommon, weak, np.nan) if weak is not None else None
    reports = {name: evaluate(pred, common_actual, common_truth, common_weak) for name, pred in preds.items()}
    return reports, comparison(reports, user)


def _summary(rows):
    out = {}
    for name in sorted({r["model"] for r in rows}):
        subset = [r for r in rows if r["model"] == name]
        p = [r for r in subset if r["power_status"] == "ok"]
        s = [r for r in subset if r["state_status"] == "ok" and r["state_f1_independent"] is not None]
        weak = [r["state_f1_weak_consistency"] for r in subset if r["state_f1_weak_consistency"] is not None]
        n = sum(r["power_n"] for r in p)
        ey = sum(r["actual_kwh_common"] for r in p); ep = sum(r["predicted_kwh_common"] for r in p)
        out[name] = {"users": len(subset), "users_with_power": len(p),
                     "macro_mae_kw": float(np.mean([r["mae_kw"] for r in p])) if p else None,
                     "worst_user_mae_kw": max((r["mae_kw"] for r in p), default=None),
                     "micro_mae_kw": sum(r["mae_kw"]*r["power_n"] for r in p)/n if n else None,
                     "aggregate_sae": abs(ep-ey)/ey if ey > 1e-12 else None,
                     "macro_independent_state_f1": float(np.mean([r["state_f1_independent"] for r in s])) if s else None,
                     "users_with_independent_state_f1": len(s),
                     "macro_weak_label_consistency_f1_not_true": float(np.mean(weak)) if weak else None,
                     "users_with_weak_consistency": len(weak)}
    return out


def _main(argv=None):
    parser = argparse.ArgumentParser(description="Independent multi-model generalized load identification")
    parser.add_argument("--stage", choices=("train", "loo", "infer"), required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--user-config", required=True)
    parser.add_argument("--field-map-config", default="configs/universal_load_model/bus_fields.yaml")
    parser.add_argument("--target-semantic")
    parser.add_argument("--users", nargs="+")
    parser.add_argument("--user-key")
    parser.add_argument("--models", nargs="+", choices=("linear", "tree", "tcn", "transformer"), default=["linear", "tree", "tcn", "transformer"])
    parser.add_argument("--model-root", help="directory containing model subdirectories from a train run or LOO fold")
    parser.add_argument("--output-root", default="outputs/universal_load_model")
    parser.add_argument("--state-truth-root", help="independent <user_key>.csv state labels")
    parser.add_argument("--evaluate-branch", action="store_true", help="read branch truth only after inference predictions are frozen")
    parser.add_argument("--bus-includes-target", action="store_true")
    parser.add_argument("--min-slots", type=int, choices=(1,2,3), default=3)
    parser.add_argument("--tcn-epochs", type=int, default=8)
    parser.add_argument("--transformer-epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.tcn_epochs < 1 or args.transformer_epochs < 1:
        raise ValueError("sequence model epochs must be positive")
    models = list(dict.fromkeys(args.models))
    version = provenance("V2", __version__, args.stage, models)
    data = Path(args.data_root); raw, mapping = load_config(args.user_config, args.field_map_config)
    if args.stage in ("train", "loo"):
        root = data/"trains"; users = _find_users(root, args.users)
        if len(users) < (3 if args.stage == "loo" else 2):
            raise ValueError("loo requires at least three users; train requires at least two")
        configs = {u: resolve(raw, u, mapping) for u in users}
        semantic = _semantic(configs, args.target_semantic)
        frames = {}
        for u in users:
            print(f"loading {u} ({len(frames)+1}/{len(users)})", file=sys.stderr, flush=True)
            frames[u] = load_bus(root/u, configs[u], mode="train", min_slots=args.min_slots)
        out = new_run(args.output_root, args.stage)
        dump(out/"version.json", version)
        dump(out/"run_manifest.json", {"provenance": version, "stage": args.stage, "users": users, "models": models,
                                       "target_semantic": semantic, "min_slots": args.min_slots, "seed": args.seed})
        if args.stage == "train":
            bundles, records = train_all(frames, configs, {u: root/u for u in users}, models, semantic=semantic,
                                         state_root=args.state_truth_root, seed=args.seed, tcn_epochs=args.tcn_epochs, transformer_epochs=args.transformer_epochs, version=version)
            for name, bundle in bundles.items():
                bundle["meta"]["min_slots"] = args.min_slots
                folder = out/"models"/name; save_model(folder, bundle); write_training(folder, bundle, records)
                (folder/"_DONE").write_text("ok\n", encoding="utf-8")
            training_rows = []
            for rec in records:
                all_preds = {name: _predict(bundle, rec["frame"]) for name, bundle in bundles.items()}
                for split_name, mask in (("train", rec["train_days_mask"]), ("validation", rec["val_days_mask"])):
                    split_preds = {name: pred.loc[mask].reset_index(drop=True) for name, pred in all_preds.items()}
                    truth = rec["truth"][mask]
                    truth = truth if np.isfinite(truth).any() else None
                    _, split_rows = _freeze_compare(split_preds, rec["actual"][mask], truth, rec["user"], rec["weak"][mask])
                    for row in split_rows: row["split"] = split_name
                    training_rows.extend(split_rows)
            pd.DataFrame(training_rows).to_csv(out/"model_comparison.csv", index=False)
            pd.DataFrame(training_rows).to_csv(out/"metrics_by_user.csv", index=False)
            dump(out/"metrics_summary.json", {"train": _summary([r for r in training_rows if r["split"] == "train"]),
                                              "validation": _summary([r for r in training_rows if r["split"] == "validation"]),
                                              "note": "training/validation are not held-out user results"})
        else:
            rows = []; reports_by_user = {}
            for i, held in enumerate(users):
                train_users = [u for u in users if u != held]
                print(f"fold {i+1}/{len(users)}: hold {held}", file=sys.stderr, flush=True)
                bundles, records = train_all({u: frames[u] for u in train_users}, {u: configs[u] for u in train_users},
                                             {u: root/u for u in train_users}, models, semantic=semantic,
                                             state_root=args.state_truth_root, seed=args.seed, tcn_epochs=args.tcn_epochs, transformer_epochs=args.transformer_epochs, version=version)
                fold = out/("loo_hold_"+held); fold.mkdir()
                dump(fold/"version.json", version)
                for name, bundle in bundles.items():
                    bundle["meta"]["min_slots"] = args.min_slots
                    save_model(fold/"models"/name, bundle); write_training(fold/"models"/name, bundle, records)
                # No held-out target/state has been loaded or used to train or choose model parameters.
                preds = {name: prepare_prediction(_predict(bundle, frames[held]), other=args.bus_includes_target) for name, bundle in bundles.items()}
                for name, pred in preds.items():
                    pred.to_csv(fold/"models"/name/"predictions_15min.csv", index=False)
                (fold/"_PREDICTIONS_FROZEN").write_text("ok\n", encoding="utf-8")
                actual = load_target(root/held, configs[held], frames[held].index).to_numpy(float)
                path = _truth_path(args.state_truth_root, held)
                truth = load_state(path, frames[held].index).to_numpy(float) if path else None
                reports = {}
                for name, pred in preds.items():
                    folder = fold/"models"/name
                    reports[name] = write_result(folder, pred, actual, truth)
                    (folder/"_DONE").write_text("ok\n", encoding="utf-8")
                common, comparable_rows = _freeze_compare(preds, actual, truth, held)
                rows.extend(comparable_rows); reports_by_user[held] = reports
                dump(fold/"comparison_common_support.json", common)
                dump(fold/"evaluation_context.json", {"held_user": held, "user_config": configs[held],
                                                        "data_quality": frames[held].attrs.get("quality", {}),
                                                        "state_truth_supplied": bool(path), "bus_includes_target": args.bus_includes_target})
                (fold/"_DONE").write_text("ok\n", encoding="utf-8")
            pd.DataFrame(rows).to_csv(out/"metrics_by_user.csv", index=False)
            pd.DataFrame(rows).to_csv(out/"model_comparison.csv", index=False)
            dump(out/"metrics_summary.json", _summary(rows)); dump(out/"metrics_details.json", reports_by_user)
        (out/"_DONE").write_text("ok\n", encoding="utf-8")
    else:
        if not args.user_key or not args.model_root or not USER.fullmatch(args.user_key):
            raise ValueError("infer requires a valid --user-key and --model-root")
        cfg = resolve(raw, args.user_key, mapping)
        semantic = _semantic({args.user_key: cfg}, args.target_semantic)
        bundles = {name: read_model(Path(args.model_root)/name) for name in models}
        for name, bundle in bundles.items():
            if bundle["meta"]["target_semantic"] != semantic:
                raise ValueError(f"{name}: target semantic mismatch")
        slots = {b["meta"].get("min_slots") for b in bundles.values()}
        if len(slots) != 1 or None in slots:
            raise ValueError("models disagree on preprocessing slot policy")
        source = _root_for_infer(data, args.user_key)
        frame = load_bus(source, cfg, mode="infer", min_slots=next(iter(slots)))
        out = new_run(args.output_root, "infer")
        version["training_provenance_by_model"] = {name: bundle["meta"].get("provenance") for name, bundle in bundles.items()}
        dump(out/"version.json", version)
        preds = {name: prepare_prediction(_predict(bundle, frame), other=args.bus_includes_target) for name, bundle in bundles.items()}
        for name, pred in preds.items():
            folder = out/"models"/name; folder.mkdir(parents=True)
            pred.to_csv(folder/"predictions_15min.csv", index=False)
        (out/"_PREDICTIONS_FROZEN").write_text("ok\n", encoding="utf-8")
        # Only after every prediction has been frozen may optional labels be opened.
        actual = load_target(source, cfg, frame.index).to_numpy(float) if args.evaluate_branch else None
        path = _truth_path(args.state_truth_root, args.user_key)
        truth = load_state(path, frame.index).to_numpy(float) if path else None
        reports = {name: write_result(out/"models"/name, pred, actual, truth) for name, pred in preds.items()}
        common, rows = _freeze_compare(preds, actual, truth, args.user_key)
        pd.DataFrame(rows).to_csv(out/"model_comparison.csv", index=False)
        dump(out/"comparison_common_support.json", common); dump(out/"metrics_summary.json", reports)
        dump(out/"run_manifest.json", {"provenance": version, "stage": "infer", "user_key": args.user_key, "models": models,
                                       "user_config": cfg, "data_quality": frame.attrs.get("quality", {}),
                                       "branch_evaluated_after_freeze": args.evaluate_branch,
                                       "state_truth_supplied": bool(path), "bus_includes_target": args.bus_includes_target})
        (out/"_DONE").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "output_dir": str(out)}, ensure_ascii=False))
    return 0


def main(argv=None):
    # Prevent excessive native BLAS/OpenMP threads on small CPU folds.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _main(argv)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, ImportError) as exc:
        print(f"universal_load_model: {exc}", file=sys.stderr)
        raise SystemExit(1)
