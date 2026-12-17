#!/usr/bin/env python3
"""Safely preview/delete single-user train/infer runs by directory timestamp.

Default is dry-run. Actual deletion requires BOTH --execute and --yes.
Time refers to run directory creation timestamp, not dates inside the dataset.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import re
import shutil
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nilm.common.contracts import RE_USER_DIR
from nilm.pipeline.user_config import load_time_filter_config, list_user_keys

RUN_NAME = re.compile(r"^(\d{8}_\d{6})(?:_([1-9]\d*))?$")


def parse_time(value):
    for fmt, kind in (("%Y-%m-%d", "date"), ("%Y%m%d", "date"),
                      ("%Y%m%d_%H%M%S", "time"), ("%Y-%m-%dT%H:%M:%S", "time"),
                      ("%Y-%m-%d %H:%M:%S", "time")):
        try:
            parsed = datetime.strptime(value, fmt)
            # strptime permits non-zero-padded values; require the documented form.
            if parsed.strftime(fmt) == value:
                return kind, parsed
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f"无效日期/时间: {value!r}；使用YYYY-MM-DD或YYYYMMDD_HHMMSS")


def _no_links(path):
    for part in (path, *path.parents):
        try:
            attrs = getattr(part.lstat(), "st_file_attributes", 0)
        except FileNotFoundError:
            continue
        if (part.is_symlink() or attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                or (hasattr(part, "is_junction") and part.is_junction())):
            raise ValueError(f"拒绝符号链接/junction路径: {part}")


def validate_root(output_root, data_root):
    output = Path(output_root).absolute()
    data = Path(data_root).resolve()
    _no_links(output)
    output = output.resolve()
    if (output == ROOT or output in ROOT.parents or output == data or output in data.parents
            or data in output.parents or output == ROOT / ".git" or ROOT / ".git" in output.parents):
        raise ValueError(f"不安全的output-root: {output}；不得指向仓库根/上级、data或.git")
    return output


def select_users(args):
    if args.user_key:
        keys = set(args.user_key)
    elif args.config_users_only:
        if not args.time_filter_config:
            raise ValueError("--config-users-only须指定--time-filter-config")
        keys = set(list_user_keys(load_time_filter_config(args.time_filter_config)))
    else:
        keys = set()
        # Select user directories, not only users whose CSV data passes training validation.
        for mode in (("train", "infer") if args.stage == "all" else (args.stage,)):
            root = Path(args.data_root) / ("trains" if mode == "train" else "infers")
            _no_links(root.absolute())
            if root.is_dir():
                for path in root.iterdir():
                    if RE_USER_DIR.fullmatch(path.name) and path.is_dir():
                        _no_links(path.absolute())
                        keys.add(path.name)
    for key in keys:
        if not RE_USER_DIR.fullmatch(key):
            raise ValueError(f"非法user_key: {key!r}")
    return sorted(keys)


def plan_deletions(output, users, stages, times):
    """Validate the complete plan before any destructive operation."""
    targets = []
    for user in users:
        for stage in stages:
            parent = output / user / stage
            _no_links(parent)
            if not parent.is_dir():
                continue
            for run in sorted(parent.iterdir()):
                match = RUN_NAME.fullmatch(run.name)
                if not match:
                    continue
                try:
                    stamp = datetime.strptime(match[1], "%Y%m%d_%H%M%S")
                except ValueError:
                    continue
                if not any(stamp.date() == point.date() if kind == "date" else stamp == point
                           for kind, point in times):
                    continue
                _no_links(run)
                if run.is_dir():
                    targets.append(run)
    return targets


def delete_target(path, output, users, stages, times):
    """Recheck containment/shape/links immediately before deleting a planned run."""
    _no_links(path)
    relative = path.relative_to(output)
    if (len(relative.parts) != 3 or relative.parts[0] not in users
            or relative.parts[1] not in stages or not RUN_NAME.fullmatch(relative.parts[2])):
        raise ValueError(f"拒绝删除非用户运行目录: {path}")
    if path not in plan_deletions(output, [relative.parts[0]], [relative.parts[1]], times):
        raise ValueError(f"目录已变化或不再符合时间条件: {path}")
    shutil.rmtree(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--user-key", nargs="+", action="extend", help="一个或多个完整用户键，可重复传入")
    selection.add_argument("--all-data-users", action="store_true", help="扫描data中对应阶段的全部用户")
    selection.add_argument("--config-users-only", action="store_true", help="仅指定JSON的全部合法用户键")
    parser.add_argument("--time-filter-config", help="配置用户选择使用的JSON，不会写回或备份")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--stage", choices=["train", "infer", "all"], default="all")
    parser.add_argument("--at", nargs="+", action="extend", required=True, type=parse_time,
                        help="运行日期或精确到秒的时间；可多选。精确时间包含同秒_n目录")
    parser.add_argument("--execute", action="store_true", help="启用删除；须同时传--yes")
    parser.add_argument("--yes", action="store_true", help="确认执行已选择范围的永久删除")
    args = parser.parse_args(argv)
    if args.execute != args.yes:
        parser.error("实际删除必须同时指定--execute和--yes；不传两者为预览")
    try:
        output = validate_root(args.output_root, args.data_root)
        users = select_users(args)
        stages = ("train", "infer") if args.stage == "all" else (args.stage,)
        targets = plan_deletions(output, users, stages, args.at)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{'DELETE' if args.execute else 'DRY-RUN'} users={len(users)} directories={len(targets)} root={output}")
    for target in targets:
        print(target)
    if not args.execute:
        print("仅预览，未删除文件。确认后使用相同参数追加 --execute --yes。")
        return 0
    failed = 0
    for target in targets:
        try:
            delete_target(target, output, users, stages, args.at)
            print(f"DELETED {target}")
        except (ValueError, OSError) as exc:
            failed += 1
            print(f"FAILED {target}: {exc}", file=sys.stderr)
    print(f"删除完成: succeeded={len(targets) - failed} failed={failed}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
