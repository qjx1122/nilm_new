#!/usr/bin/env python3
"""通用（pooled）负荷辨识入口 —— 新增链路，不影响单用户链路。

    # 训练通用模型（部分用户池化）
    python scripts/run_v3_pooled.py --time-filter-config configs/time_filters_v3_group11.json \
        --base-config configs/base_v3_group_oof.yaml --target-col p1 --stage train

    # LOUO 泛化评估（留一用户）
    python scripts/run_v3_pooled.py --time-filter-config configs/time_filters_v3_group11.json \
        --base-config configs/base_v3_group_oof.yaml --target-col p1 --stage train --loo

    # 新用户零样本推理（只有总线亦可）
    python scripts/run_v3_pooled.py --time-filter-config configs/time_filters_v3_group11.json \
        --base-config configs/base_v3_group_oof.yaml --target-col p1 --stage infer \
        --user-key <device>_<user>

    # 批量推理（固定模型）
    python scripts/run_v3_pooled.py ... --stage infer --universal-dir <bundle> \
        --user-keys <user1> <user2>

    # 指定池内用户子集
    python scripts/run_v3_pooled.py ... --users <uk1> <uk2> ...

产物：outputs_v3/universal/<target_col>/train/<ts>/（模型/全局Scaler/LOUO汇总）
      outputs_v3/universal/<target_col>/infer/<ts>/（inference_result.csv）
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from nilm.v3_runtime.common.logging import get_logger, setup_logging  # noqa: E402
from nilm.v3_runtime.data_io.discovery import scan_root  # noqa: E402
from nilm.v3_runtime.pooled_task import run_pooled_infer, run_pooled_train  # noqa: E402
from nilm.v3_runtime.pipeline.user_config import (load_time_filter_config,  # noqa: E402
                                       resolve_user_config)

log = get_logger("cli.pooled")


def write_batch_summary(folder, model_dir, requested, rows, complete=False):
    summary = {"schema": "v3_batch_inference/1", "universal_dir": str(model_dir),
               "requested_users": requested, "complete": complete,
               "n_requested": len(requested), "n_completed": len(rows),
               "n_succeeded": sum(r["status"] == "OK" for r in rows),
               "n_failed": sum(r["status"] != "OK" for r in rows),
               "execution_succeeded": complete and all(r["status"] == "OK" for r in rows),
               "note": "Execution success is NOT model acceptance; unscored users have null metrics.",
               "users": rows}
    tmp = folder/"summary.tmp"
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(folder/"summary.json")
    fields = ["user_key", "status", "message", "output_dir", "seconds", "evaluation_status",
              "is_training_user", "time_window_mode", "f1", "precision", "recall", "fpr", "tp", "fp", "fn", "tn",
              "mae", "rmse", "r2", "sae", "relative_mae", "n_predictable", "n_scored", "scored_fraction"]
    with (folder/"summary.csv.tmp").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            ev = row.get("metrics") or {}
            state, power, coverage = (ev.get("deployed_state") or {}, ev.get("power") or {}, ev.get("coverage") or {})
            flat = {**state, **power, **coverage, **row, "evaluation_status": ev.get("status")}
            writer.writerow({k: flat.get(k) for k in fields})
    (folder/"summary.csv.tmp").replace(folder/"summary.csv")


def run_batch_infer(users, scans, tcfg, base_cfg, output_root, model_dir, tc,
                    extend_nontraining=False, train_scans=None):
    from nilm.v3_runtime.pipeline.inference_windows import training_users, select_windows, merge_scans
    trained = None
    if extend_nontraining:
        try:
            trained = training_users(model_dir)
        except (ValueError, OSError) as exc:
            log.error("Cannot determine fixed-model training membership: %s", exc)
            return 1
    folder = output_root/"batch_infer"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    log.info("Batch inference summary directory: %s", folder)
    write_batch_summary(folder, model_dir, users, rows)
    for user in users:
        started = time.perf_counter()
        row = {"user_key": user, "status": "FAILED", "message": "", "output_dir": None, "metrics": None}
        try:
            scan = scans.get(user)
            if scan is None or not scan.ok:
                raise ValueError(f"No usable data for {user}: {getattr(scan, 'message', 'not found')}")
            cfg = resolve_user_config(user, tcfg)
            row.update(is_training_user=None, time_window_mode="infer_only")
            if extend_nontraining:
                cfg = select_windows(user, cfg, trained)
                selection = cfg['_inference_selection']
                row.update(is_training_user=selection['is_training_user'], time_window_mode=selection['mode'])
                if not selection['is_training_user']:
                    scan = merge_scans(scan, (train_scans or {}).get(user))
            result = run_pooled_infer(user, scan, cfg, base_cfg, output_root,
                                      universal_dir=model_dir, target_col=tc)
            row.update(status=result.status, message=result.message, output_dir=result.output_dir,
                       metrics=result.metrics)
        except Exception as exc:
            row["message"] = str(exc)
            log.exception("[%s] batch inference failed; continuing", user)
        row["seconds"] = time.perf_counter()-started
        rows.append(row)
        write_batch_summary(folder, model_dir, users, rows)
        log.info("[%s] batch infer -> %s (%s)", user, row["status"], row["output_dir"])
    write_batch_summary(folder, model_dir, users, rows, complete=True)
    log.info("Batch inference summary: %s", folder)
    return 0 if all(r["status"] == "OK" for r in rows) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="通用（pooled）负荷辨识：部分用户池化训练 + 新用户零样本推理")
    parser.add_argument("--time-filter-config", required=True, help="用户 JSON 配置（§12）")
    parser.add_argument("--base-config", default="configs/base_v3_group_oof.yaml")
    parser.add_argument("--data-root", default="data_v3")
    parser.add_argument("--output-root", default="outputs_v3")
    parser.add_argument('--allow-unqualified-power', action='store_true',
                        help='Research only: allow inference of new bundles failing inner power constraints')
    parser.add_argument("--target-col", default=None, help="目标通道（默认取 base pooled.target_col）")
    parser.add_argument("--stage", choices=["train", "infer", "all"], default="train")
    parser.add_argument("--users", nargs="*", default=None, help="训练用户子集（默认全部 trains 用户）；批量推理使用 --user-keys")
    inference_users = parser.add_mutually_exclusive_group()
    inference_users.add_argument("--user-key", default=None, help="单用户推理（兼容原命令）")
    inference_users.add_argument("--user-keys", nargs="+", help="批量推理用户列表；须显式指定 --universal-dir")
    parser.add_argument("--universal-dir", default=None, help="通用模型目录（默认最新 universal train）")
    parser.add_argument("--nontraining-train-and-infer", action="store_true",
                        help="批量推理时仅对固定模型的非训练用户合并 train/infer 时间窗及两个数据目录")
    parser.add_argument("--inner-split-strategy", choices=["auto", "time", "stratified_by_state", "stratified_by_level"],
                        help="仅覆盖本折训练用户内部日划分，留出站点仍全部test")
    parser.add_argument("--loo", action="store_true", help="留一用户（LOUO）泛化评估")
    args = parser.parse_args()

    if args.nontraining_train_and_infer and not args.user_keys:
        parser.error("--nontraining-train-and-infer requires --user-keys")
    if args.user_keys and args.stage == "train":
        parser.error("--user-keys is for infer/all; use --users for training")
    if args.user_keys and not args.universal_dir:
        parser.error("batch inference requires --universal-dir to pin one model bundle")
    if args.stage in {"infer", "all"} and not (args.user_key or args.user_keys):
        parser.error("inference requires --user-key or --user-keys")
    from nilm.v3_runtime.common.isolation import verify_data, claim_output
    verify_data(args.data_root)
    claim_output(args.output_root)
    setup_logging()
    tcfg = load_time_filter_config(args.time_filter_config)
    with open(args.base_config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    if args.allow_unqualified_power:
        base_cfg.setdefault('pooled', {})['allow_unqualified_power_infer'] = True
    if args.inner_split_strategy:
        base_cfg.setdefault("pooled", {})["inner_split_strategy_override"] = args.inner_split_strategy
    tc = args.target_col or (base_cfg.get("pooled") or {}).get("target_col") or "p1"

    data_root, output_root = Path(args.data_root), Path(args.output_root)
    stages = ("train", "infer") if args.stage == "all" else (args.stage,)

    if "train" in stages:
        scans = {r.user_key: r for r in scan_root(data_root / "trains", "train") if r.ok}
        if args.users:
            scans = {k: v for k, v in scans.items() if k in set(args.users)}
        if (base_cfg.get('pooled') or {}).get('power_development'):
            if not args.users or set(scans) != set(args.users):
                log.error('Development requires all explicitly requested users; missing/invalid users cannot be silently skipped')
                return 1
        if not scans:
            log.error("trains 下无可用用户（data_root=%s）", data_root / "trains")
            return 1
        user_cfgs = {}
        for uk in scans:
            try:
                user_cfgs[uk] = resolve_user_config(uk, tcfg)
            except Exception as e:
                log.warning("跳过 %s 配置错误: %s", uk, e)
        if (base_cfg.get('pooled') or {}).get('power_development') and set(user_cfgs) != set(scans):
            log.error('Development user configuration incomplete; refusing partial experiment')
            return 1
        res = run_pooled_train(sorted(scans.keys()), scans, user_cfgs, base_cfg,
                               output_root, target_col=tc, loo=args.loo)
        log.info("pooled train -> %s %s (%s)", res.status, res.message, res.output_dir)
        if res.status != "OK":
            return 1

    if "infer" in stages:
        # 推理用户可能在 trains 或 infers 下，优先 infers
        infer_scans = {r.user_key: r for r in scan_root(data_root / "infers", "infer")}
        # Inference fallback must not require branch labels in trains/ either.
        train_scans = {r.user_key: r for r in scan_root(data_root / "trains", "infer")}
        if args.user_keys:
            model_dir = Path(args.universal_dir).resolve()
            if not (model_dir/"meta.json").is_file():
                log.error("Invalid fixed model directory: %s", model_dir)
                return 1
            # Preserve input order, process duplicates only once. infers takes priority.
            users = list(dict.fromkeys(args.user_keys))
            return run_batch_infer(users, {**train_scans, **infer_scans}, tcfg, base_cfg,
                                   output_root, model_dir, tc,
                                   extend_nontraining=args.nontraining_train_and_infer, train_scans=train_scans)
        scan = infer_scans.get(args.user_key) or train_scans.get(args.user_key)
        if scan is None or not scan.ok:
            log.error("找不到推理用户 %s 的可用数据", args.user_key)
            return 1
        try:
            user_cfg = resolve_user_config(args.user_key, tcfg)
        except Exception as e:
            log.error("推理用户配置错误: %s", e)
            return 1
        res = run_pooled_infer(args.user_key, scan, user_cfg, base_cfg, output_root,
                               universal_dir=args.universal_dir, target_col=tc)
        log.info("pooled infer -> %s %s (%s)", res.status, res.message, res.output_dir)
        if res.status != "OK":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
