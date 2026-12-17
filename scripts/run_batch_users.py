#!/usr/bin/env python3
"""批量用户执行入口（指南 §12 规定入口）：

    python run_batch_users.py --time-filter-config <path_to_json>

扩展参数：
    --user-key <device>_<user>   单用户模式（只执行指定 user_key）
    --stage train|infer|all      执行阶段（默认 all = train→infer）
    --no-resume                  禁用断点续跑
    --force                      强制重新训练/推理（忽略已完成产物，优先级高于断点续跑）
    --data-root / --output-root / --base-config

单用户与多用户走同一代码路径（§13）：单用户 = users=[一个 key] 的批量执行。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nilm.common.logging import get_logger, setup_logging  # noqa: E402
from nilm.pipeline.batch import run_batch  # noqa: E402

log = get_logger("cli.batch")


def run_parameterized_batch(args) -> int:
    """Sequential single-user orchestration; child batch calls have no overrides.

    Reuses the exact single-user parser/overlay/calibration/save implementation.
    Failures are isolated, and a nonzero exit is returned if any user failed.
    """
    import csv
    from datetime import datetime
    from scripts import auto_run_steps2to5 as single
    from nilm.common.contracts import TRAINS_DIR, INFERS_DIR
    from nilm.data_io.discovery import scan_root
    from nilm.pipeline.user_config import load_time_filter_config, list_user_keys

    cfg_path = Path(args.time_filter_config)
    cfg = load_time_filter_config(cfg_path)
    scans = scan_root(Path(args.data_root) / (INFERS_DIR if args.stage == "infer" else TRAINS_DIR),
                      "infer" if args.stage == "infer" else "train")
    if args.stage == "all":
        scans += scan_root(Path(args.data_root) / INFERS_DIR, "infer")
    keys = ([args.user_key] if args.user_key else
            sorted(set(list_user_keys(cfg) if args.stage != "infer" else []) |
                   {r.user_key for r in scans}))
    if not keys:
        log.warning("未发现待执行用户；不备份配置")
        from nilm.pipeline.batch_report import write_batch_report
        empty_dir = Path(args.output_root) / "batch" / ("parameterized_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        log.info("空任务汇总: %s", write_batch_report(empty_dir, [], cfg))
        return 0
    rows = []
    stage_rows = []
    # One backup per invocation, BEFORE any user's overlay/save/new-user writes.
    with single.batch_config_backup(cfg_path):
        for key in keys:
            argv = ["--user-key", key, "--time-filter-config", str(cfg_path),
                    "--base-config", args.base_config, "--data-root", args.data_root,
                    "--output-root", args.output_root, "--stage", args.stage]
            for dest, flag in OVERRIDE_FLAGS:
                value = getattr(args, dest)
                if value is not None:
                    argv += [flag, str(value)]
            if args.save_config:
                argv.append("--save-config")
            if args.no_resume:
                argv.append("--no-resume")
            if args.force:
                argv.append("--force")
            modes = ("train", "infer") if args.stage == "all" else (args.stage,)
            before = {mode: set((Path(args.output_root) / key / mode).glob("*/_DONE"))
                      for mode in modes}
            before_reports = set((Path(args.output_root) / "batch").glob("*/batch_status.csv"))
            try:
                code = single.main(argv)
                status, message = ("FINISHED", "检查各用户底层批量状态表和_DONE确认训练是否通过")
                if code:
                    status, message = "FAILED", f"exit={code}"
                else:
                    missing = []
                    for mode in modes:
                        after = set((Path(args.output_root) / key / mode).glob("*/_DONE"))
                        if not after or ((args.force or args.no_resume) and not (after - before[mode])):
                            missing.append(mode)
                    if missing:
                        status, message = "FAILED", "无有效完成产物: " + ",".join(missing)
                    else:
                        status, message = "OK", "所有请求阶段均有_DONE（重跑时检查新_DONE）"
            except (Exception, SystemExit) as exc:
                status, message = "FAILED", str(exc)
                log.exception("用户 %s 执行失败，继续后续用户", key)
            rows.append(dict(user_key=key, status=status, message=message))
            # Child reports identify exact attempted directories, including quality failures.
            found = {}
            after_reports = set((Path(args.output_root) / "batch").glob("*/batch_status.csv"))
            for child_report in sorted(after_reports - before_reports):
                with child_report.open(encoding="utf-8-sig", newline="") as f:
                    for record in csv.DictReader(f):
                        if record.get("user_key") == key and record.get("mode") in modes:
                            found[record["mode"]] = record
            for mode in modes:
                record = found.get(mode)
                if record is None:
                    after = set((Path(args.output_root) / key / mode).glob("*/_DONE"))
                    fresh = after - before[mode]
                    chosen = sorted(fresh or (after if not (args.force or args.no_resume) else set()))
                    record = dict(user_key=key, mode=mode, status="FAILED", message=message, output_dir="")
                    if chosen:
                        record.update(status="OK" if fresh else "SKIPPED_RESUME",
                                      output_dir=str(chosen[-1].parent))
                record["orchestration_status"] = status
                record["orchestration_message"] = message
                stage_rows.append(record)
                if record["status"] not in {"OK", "SKIPPED_RESUME"}:
                    rows[-1].update(status="FAILED")
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    report = root / ("parameterized_batch_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv")
    with report.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["user_key", "status", "message"])
        writer.writeheader()
        writer.writerows(rows)
    from nilm.pipeline.batch_report import write_batch_report
    # Read final artifacts AFTER single-user threshold synchronization/save has finished.
    summary_dir = root / "batch" / ("parameterized_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    import copy
    report_config = copy.deepcopy(cfg)
    param_names = dict(zip([dest for dest, _ in OVERRIDE_FLAGS],
                          ["on_thr_w", "decision_thr_w", "post_min_on", "post_fill_short_off", "pbus_mode", "split_strategy"]))
    for key in keys:
        entry = report_config.setdefault(key, {})
        for dest, _ in OVERRIDE_FLAGS:
            if getattr(args, dest) is not None:
                entry[param_names[dest]] = getattr(args, dest)
    summary_csv = write_batch_report(summary_dir, stage_rows, report_config)
    log.info("用户指标/时间段/定参汇总: %s", summary_csv)
    log.info("参数化批量调用汇总: %s", report)
    return int(any(row["status"] == "FAILED" for row in rows))


OVERRIDE_FLAGS = (
    ("on_thr", "--on-thr"), ("decision_thr", "--decision-thr"),
    ("min_on", "--min-on"), ("fill_off", "--fill-off"),
    ("pbus_mode", "--pbus-mode"), ("split_strategy", "--split-strategy"),
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="NILM 多算法模型批量用户执行（指南 V2.1 §12/§13）")
    parser.add_argument("--time-filter-config", required=True, help="用户 JSON 配置（§12）")
    parser.add_argument("--user-key", default=None,
                        help="单用户模式：只执行该 user_key（<device>_<user>）")
    parser.add_argument("--stage", choices=["train", "infer", "all"], default="all")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--base-config", default="configs/default.yaml")
    parser.add_argument("--no-resume", action="store_true", help="禁用断点续跑")
    parser.add_argument("--force", action="store_true",
                        help="强制重新训练/推理：忽略已完成产物（_DONE）重新执行，"
                             "产物写入新时间戳目录（优先级高于断点续跑）")
    from scripts import auto_run_steps2to5 as single
    parser.add_argument("--on-thr", type=single._parse_on_thr_arg, default=None)
    parser.add_argument("--decision-thr", type=single._parse_decision_thr_arg, default=None)
    parser.add_argument("--min-on", type=single._parse_postproc_arg, default=None)
    parser.add_argument("--fill-off", type=single._parse_postproc_arg, default=None)
    parser.add_argument("--pbus-mode", choices=["auto", "raw", "scaled"], default=None)
    parser.add_argument("--split-strategy", choices=["auto", "stratified_day", "stratified",
                        "time", "global_stratified", "stratified_by_state"], default=None)
    parser.add_argument("--save-config", action="store_true")
    args = parser.parse_args(argv)

    setup_logging()
    if args.save_config or any(getattr(args, dest) is not None for dest, _ in OVERRIDE_FLAGS):
        return run_parameterized_batch(args)
    stages = ("train", "infer") if args.stage == "all" else (args.stage,)
    user_keys = [args.user_key] if args.user_key else None
    mode_desc = f"单用户[{args.user_key}]" if args.user_key else "多用户批量"
    log.info("启动 %s 执行: stages=%s, config=%s, force=%s",
             mode_desc, stages, args.time_filter_config, args.force)

    info = run_batch(args.time_filter_config, base_config_path=args.base_config,
                     data_root=args.data_root, output_root=args.output_root,
                     stages=stages, user_keys=user_keys, resume=not args.no_resume,
                     force=args.force)
    log.info("状态汇总: %s", info["summary"])
    log.info("批量状态表: %s", info["status_csv"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
