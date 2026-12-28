#!/usr/bin/env python3
"""批量用户执行入口（指南 §12 规定入口）：

    python run_batch_users.py --time-filter-config <path_to_json>

扩展参数：
    --user-key <device>_<user>   单用户模式（只执行指定 user_key）
    --user-keys <key1> <key2>    仅执行指定多个用户（train/infer/all）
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
from nilm.common.contracts import SPLIT_STRATEGIES
from nilm.pipeline.batch import run_batch  # noqa: E402

log = get_logger("cli.batch")


def run_parameterized_batch(args) -> int:
    """Sequential single-user execution with ONE final four-file batch report."""
    import copy
    import json
    import tempfile
    from scripts import auto_run_steps2to5 as single
    from nilm.common.contracts import TRAINS_DIR, INFERS_DIR
    from nilm.data_io.discovery import scan_root
    from nilm.pipeline.user_config import load_time_filter_config, list_user_keys
    from nilm.pipeline.batch_report import create_summary_dir, write_batch_report

    cfg_path = Path(args.time_filter_config)
    cfg = load_time_filter_config(cfg_path)
    scans = scan_root(Path(args.data_root) / (INFERS_DIR if args.stage == "infer" else TRAINS_DIR),
                      "infer" if args.stage == "infer" else "train")
    if args.stage == "all":
        scans += scan_root(Path(args.data_root) / INFERS_DIR, "infer")
    configured_users = set(list_user_keys(cfg))
    selected = args.selected_user_keys
    if args.config_users_only and selected and set(selected) - configured_users:
        raise ValueError("--config-users-only: 指定用户不在配置文件中: " +
                         ",".join(sorted(set(selected) - configured_users)))
    keys = (selected if selected is not None else
            sorted(configured_users) if args.config_users_only else
            sorted((configured_users if args.stage != "infer" else set()) |
                   {r.user_key for r in scans}))
    summary_dir = create_summary_dir(args.output_root)
    stage_rows = []
    failed = False
    report_config = copy.deepcopy(cfg)
    # Share the single-user CLI→config contract; never fill absent flags with
    # parser defaults or values resolved from another user in this batch.
    param_names = single.CLI_CONFIG_FIELDS
    # The child handoff is temporary IPC, not a per-user CSV/report directory.
    # It is removed on exit; all persistent batch reporting happens below once.
    from contextlib import nullcontext
    with single.batch_config_backup(cfg_path) if keys else nullcontext():
        for key in keys:
            entry = report_config.setdefault(key, {})
            argv = ["--user-key", key, "--time-filter-config", str(cfg_path),
                    "--base-config", args.base_config, "--data-root", args.data_root,
                    "--output-root", args.output_root, "--stage", args.stage]
            for dest, flag in OVERRIDE_FLAGS:
                value = getattr(args, dest)
                if value is not None:
                    argv += [flag, str(value)]
                    entry[param_names[dest]] = value
            for enabled, flag in ((args.save_config, "--save-config"),
                                  (args.no_resume, "--no-resume"), (args.force, "--force")):
                if enabled:
                    argv.append(flag)
            modes = ("train", "infer") if args.stage == "all" else (args.stage,)
            before = {mode: set((Path(args.output_root) / key / mode).glob("*/_DONE")) for mode in modes}
            found = {}
            status, message = "OK", ""
            with tempfile.TemporaryDirectory(prefix="nilm_batch_result_") as handoff:
                token = single._batch_child_options.set(("--batch-result-dir", handoff))
                try:
                    code = single.main(argv)
                    if code:
                        status, message = "FAILED", f"exit={code}"
                except (Exception, SystemExit) as exc:
                    status, message = "FAILED", str(exc)
                    log.exception("用户 %s 执行失败，继续后续用户", key)
                finally:
                    single._batch_child_options.reset(token)
                for result_file in sorted(Path(handoff).glob("*.json")):
                    for record in json.loads(result_file.read_text(encoding="utf-8")):
                        if record.get("user_key") == key and record.get("mode") in modes:
                            found[record["mode"]] = record
            for mode in modes:
                record = found.get(mode)
                if record is None:
                    after = set((Path(args.output_root) / key / mode).glob("*/_DONE"))
                    fresh = after - before[mode]
                    chosen = sorted(fresh or (after if not (args.force or args.no_resume) else set()))
                    record = dict(user_key=key, mode=mode, status="FAILED", message=message or "无有效完成产物", output_dir="")
                    if chosen:
                        record.update(status="OK" if fresh else "SKIPPED_RESUME", message="",
                                      output_dir=str(chosen[-1].parent))
                record["orchestration_status"] = status
                record["orchestration_message"] = message
                stage_rows.append(record)
                failed |= status == "FAILED" or record["status"] not in {"OK", "SKIPPED_RESUME"}
    # Read final metrics and parameters AFTER calibration/synchronization.
    log.info("批量汇总: %s", write_batch_report(summary_dir, stage_rows, report_config))
    return int(failed)


OVERRIDE_FLAGS = (
    ("on_thr", "--on-thr"), ("decision_thr", "--decision-thr"),
    ("min_on", "--min-on"), ("fill_off", "--fill-off"),
    ("pbus_mode", "--pbus-mode"), ("split_strategy", "--split-strategy"),
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="NILM 多算法模型批量用户执行（指南 V2.1 §12/§13）")
    parser.add_argument("--time-filter-config", required=True, help="用户 JSON 配置（§12）")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--user-key", default=None,
                           help="单用户模式：只执行该 user_key（<device>_<user>）")
    selection.add_argument("--user-keys", nargs="+", default=None, metavar="USER_KEY",
                           help="仅执行指定多个用户，空格分隔；适用train/infer/all，重复用户自动去重")
    parser.add_argument("--stage", choices=["train", "infer", "all"], default="all")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--base-config", default="configs/default.yaml")
    parser.add_argument("--config-users-only", action="store_true",
                        help="仅处理指定JSON中的用户；排除data额外用户，适用train/infer/all")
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
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default=None,
                        help="数据集按日划分；stratified_by_level按目标档位分层，支持固定阈值或auto独立训练日校准")
    parser.add_argument("--save-config", action="store_true")
    parser.add_argument("--batch-result-dir", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    from nilm.common.contracts import split_user_key
    if args.user_keys and any(split_user_key(key) is None for key in args.user_keys):
        parser.error("--user-keys 每项必须为合法<device>_<user>，请用空格分隔")
    args.selected_user_keys = (list(dict.fromkeys(args.user_keys)) if args.user_keys is not None
                               else [args.user_key] if args.user_key else None)

    setup_logging()
    if args.save_config or any(getattr(args, dest) is not None for dest, _ in OVERRIDE_FLAGS):
        return run_parameterized_batch(args)
    stages = ("train", "infer") if args.stage == "all" else (args.stage,)
    user_keys = args.selected_user_keys
    mode_desc = f"指定用户[{','.join(user_keys)}]" if user_keys else "多用户批量"
    log.info("启动 %s 执行: stages=%s, config=%s, force=%s",
             mode_desc, stages, args.time_filter_config, args.force)

    info = run_batch(args.time_filter_config, base_config_path=args.base_config,
                     data_root=args.data_root, output_root=args.output_root,
                     stages=stages, user_keys=user_keys, resume=not args.no_resume,
                     force=args.force, **({"config_users_only": True} if args.config_users_only else {}), **({"write_reports": False} if args.batch_result_dir else {}))
    if args.batch_result_dir:
        import json
        from dataclasses import asdict
        from uuid import uuid4
        handoff = Path(args.batch_result_dir)
        handoff.mkdir(parents=True, exist_ok=True)
        (handoff / (uuid4().hex + ".json")).write_text(
            json.dumps([asdict(row) for row in info["rows"]], ensure_ascii=False), encoding="utf-8")
    log.info("状态汇总: %s", info["summary"])
    log.info("批量状态表: %s", info["status_csv"])
    return int(not info["rows"] or any(row.status not in {"OK", "SKIPPED_RESUME"} for row in info["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
