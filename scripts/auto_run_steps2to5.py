#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键执行 TUNING_GUIDE Step 2~5（训练 → 窗口自检 → 推理 → 阈值扫描）

来源：TUNING_GUIDE.md v1.1 §3 Step 2-5（已对齐 base_optimal lag5[5,1,2,3,4] + 4模型择优）
新增：适配新用户 800080270733_4206673297219（及任意 --user-key），兼容 Windows PowerShell（* 通配由脚本内部展开，已修复 threshold_sweep May-2026-09-19）

用法（仓库根目录）：
  # 新用户 733 一键（默认自动补 time_filters.json 缺省配置 target p1/on10/decision30/day_gate）
  python scripts/auto_run_steps2to5.py --user-key 800080270733_4206673297219
  # 覆盖目标/阈值（脚本参数优先于 time_filters.json：已传且与配置不同则用临时 overlay 跑，不写回原文件）
  python scripts/auto_run_steps2to5.py --user-key 800080270733_4206673297219 --target-col p2 --on-thr 10 --decision-thr 30
  # 未传的参数沿用 time_filters.json 现有值；新用户未传则用默认 p1/10/30（同样走 overlay，原文件不动）
  # 仅推理/仅训练
  python scripts/auto_run_steps2to5.py --user-key 800080270733_4206673297219 --stage infer
  # 强制重跑
  python scripts/auto_run_steps2to5.py --user-key 800080270733_4206673297219 --force

Windows PowerShell (test_gpu)：
  conda activate test_gpu
  python scripts/auto_run_steps2to5.py --user-key 800080270733_4206673297219

产物：outputs/<user>/train/<ts>/{metrics_by_split,chain,train_predictions,branch_sessions,train_window_index,_DONE}
      outputs/<user>/infer/<ts>/{inference_result,offline_metrics,metrics_daily_chain}
"""
from __future__ import annotations
import argparse, json, logging, subprocess, sys, glob
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nilm.common.contracts import SPLIT_STRATEGIES

DEFAULT_TF = ROOT / "configs/time_filters.json"
DEFAULT_BASE = ROOT / "configs/base_optimal.yaml"

def log(s, tag="INFO"):
    print(f"[{tag}] {s}")

def sh(cmd, **kw):
    log(" ".join(cmd) if isinstance(cmd, list) else cmd, "RUN")
    rc = subprocess.run(cmd, shell=False, **kw)
    if rc.returncode != 0:
        log(f"命令失败 exit={rc.returncode}: {' '.join(cmd) if isinstance(cmd,list) else cmd}", "FAIL")
        raise SystemExit(rc.returncode)
    return rc

def _write_overlay(tf_path: Path, cfg: dict, user_key: str) -> Path:
    """把覆盖后的配置写入临时 overlay 文件（已有用户覆盖时用，原文件不动）。"""
    overlay = tf_path.parent / f"{tf_path.stem}.overlay.{user_key}.json"
    overlay.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return overlay

_batch_child_options = ContextVar("single_user_batch_child_options", default=())
_batch_backup = ContextVar("single_user_batch_backup", default=None)


@contextmanager
def batch_config_backup(tf_path: Path):
    """Snapshot once before the first user; reuse it for all subsequent writes."""
    tf_path = tf_path.resolve()
    cfg = json.loads(tf_path.read_text(encoding="utf-8"))
    backup = _write_cfg_with_backup(tf_path, cfg)
    token = _batch_backup.set((tf_path, backup))
    try:
        yield backup
    finally:
        _batch_backup.reset(token)


def _write_cfg_with_backup(tf_path: Path, cfg: dict) -> Path:
    """新用户补配置时备份原文件后写回（Windows 下 rename 目标已存在会 FileExistsError(183)，用时间戳+replace 兜底）"""
    scope = _batch_backup.get()
    if scope is not None:
        original, backup = scope
        if tf_path.resolve() != original:
            raise ValueError("batch backup scope cannot write another config")
        tf_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        return backup
    bak = tf_path.with_suffix(".bak.auto")
    if bak.exists():
        from datetime import datetime
        bak = tf_path.with_suffix(f".bak.auto.{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        if bak.exists():
            bak.unlink()
    try:
        tf_path.rename(bak)
    except FileExistsError:
        tf_path.replace(bak)
    tf_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return bak

def _parse_on_thr_arg(val: str):
    norm = val.strip().lower()
    if norm == "auto":
        return "auto"
    try:
        return float(val)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--on-thr 须为正数或 'auto': {val!r}") from e


def _parse_decision_thr_arg(val: str):
    norm = val.strip().lower()
    if norm in ("auto", "on_thr"):
        return norm
    try:
        return float(val)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--decision-thr 须为正数、'auto' 或 'on_thr': {val!r}") from e


def _parse_postproc_arg(val: str):
    norm = val.strip().lower()
    if norm == "auto":
        return "auto"
    try:
        iv = int(val)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"游程参数须为 0..96 整数或 'auto': {val!r}") from e
    if iv < 0 or iv > 96:
        raise argparse.ArgumentTypeError(f"游程参数须在 0..96 范围内: {iv}")
    return iv


CLI_CONFIG_FIELDS = {
    "on_thr": "on_thr_w", "decision_thr": "decision_thr_w", "min_on": "post_min_on",
    "fill_off": "post_fill_short_off", "pbus_mode": "pbus_mode", "split_strategy": "split_strategy",
}


def effective_training_options(cfg, user_key, **overrides):
    """Resolve after per-field CLI overrides, including explicit auto and zero.

    New-user historical auto defaults apply only where no user/_default value
    exists. Does not create a file or mutate caller configuration.
    """
    from copy import deepcopy
    from nilm.pipeline.user_config import resolve_user_config
    candidate = deepcopy(cfg)
    entry = candidate.setdefault(user_key, {})
    defaults = candidate.get("_default") or {}
    if user_key not in cfg:
        for field in CLI_CONFIG_FIELDS.values():
            if field not in entry and field not in defaults:
                entry[field] = "auto"
    for name, field in CLI_CONFIG_FIELDS.items():
        if overrides.get(name) is not None:
            entry[field] = overrides[name]
    return resolve_user_config(user_key, candidate)


def ensure_user_config(user_key: str, tf_path: Path, target_col=None, on_thr=None,
                       decision_thr=None, pbus_mode=None, min_on=None, fill_off=None,
                       split_strategy=None) -> Path:
    """已有用户：脚本参数优先但不写回（overlay）；新用户：补原文件（带备份）。

    返回本次运行实际使用的配置路径：已有用户无覆盖返回原文件，有覆盖返回
    overlay；新用户写回原文件后返回原文件。target_col/on_thr/decision_thr/pbus_mode/
    min_on/fill_off/split_strategy 为 None 表示未传，沿用配置值；新用户未传则默认 p1 / 全 auto。
    """
    cfg = json.loads(tf_path.read_text(encoding="utf-8"))
    if user_key in cfg:
        cur = cfg[user_key]
        # Compare against raw effective settings; validate only AFTER CLI wins.
        eff_cur = {**(cfg.get("_default") or {}), **cur}
        effective_training_options(cfg, user_key, on_thr=on_thr, decision_thr=decision_thr,
                                   min_on=min_on, fill_off=fill_off, pbus_mode=pbus_mode,
                                   split_strategy=split_strategy)
        updates = {}
        if target_col is not None and eff_cur.get("target_col", cur.get("target_col")) != target_col:
            updates["target_col"] = target_col
        if on_thr is not None and eff_cur.get("on_thr_w", cur.get("on_thr_w")) != on_thr:
            updates["on_thr_w"] = on_thr
        if decision_thr is not None and eff_cur.get("decision_thr_w", cur.get("decision_thr_w")) != decision_thr:
            updates["decision_thr_w"] = decision_thr
        eff_cur_pbus = eff_cur.get("pbus_mode") or cur.get("pbus_mode") or "auto"
        if pbus_mode is not None and eff_cur_pbus != pbus_mode:
            updates["pbus_mode"] = pbus_mode
        if min_on is not None and eff_cur.get("post_min_on", cur.get("post_min_on", 1)) != min_on:
            updates["post_min_on"] = min_on
        if fill_off is not None and eff_cur.get("post_fill_short_off", cur.get("post_fill_short_off", 3)) != fill_off:
            updates["post_fill_short_off"] = fill_off
        eff_cur_split = eff_cur.get("split_strategy") or cur.get("split_strategy") or "stratified_day"
        if split_strategy is not None and eff_cur_split != split_strategy:
            updates["split_strategy"] = split_strategy
        if not updates:
            log(f"time_filters.json 已含 {user_key} → 沿用（target={eff_cur.get('target_col', cur.get('target_col'))} "
                f"on={eff_cur.get('on_thr_w', cur.get('on_thr_w'))} "
                f"dec={eff_cur.get('decision_thr_w', cur.get('decision_thr_w'))} pbus_mode={eff_cur_pbus} "
                f"min_on={eff_cur.get('post_min_on', cur.get('post_min_on', 1))} "
                f"fill_off={eff_cur.get('post_fill_short_off', cur.get('post_fill_short_off', 3))} "
                f"split={eff_cur_split})")
            return tf_path
        old = {k: cur.get(k, eff_cur.get(k)) for k in updates}
        cur.update(updates)
        overlay = _write_overlay(tf_path, cfg, user_key)
        log(f"time_filters.json 已含 {user_key} → 脚本参数覆盖（{old} → {updates}），原文件未动，本次用 overlay {overlay.name}", "WARN")
        return overlay
    effective = effective_training_options(cfg, user_key, on_thr=on_thr, decision_thr=decision_thr,
                                           min_on=min_on, fill_off=fill_off, pbus_mode=pbus_mode,
                                           split_strategy=split_strategy)
    cfg[user_key] = {
        "target_col": target_col if target_col is not None else "p1",
        "on_thr_w": effective["on_thr_w"],
        "decision_thr_w": effective["decision_thr_w"],
        "pbus_mode": effective["pbus_mode"],
        "post_min_on": effective["post_min_on"],
        "post_fill_short_off": effective["post_fill_short_off"],
        "split_strategy": effective["split_strategy"],
        "quality": {"day_gate": True, "min_on_day_ratio": 0.2},
        "train": {"include": [["2025-07-10","2026-06-30"]]},
        "infer": {"include": [["2026-07-01","2026-07-31"]]}
    }
    bak = _write_cfg_with_backup(tf_path, cfg)
    log(f"新用户 {user_key} → 已补原 time_filters.json（target={cfg[user_key]['target_col']} on={cfg[user_key]['on_thr_w']} "
        f"dec={cfg[user_key]['decision_thr_w']} pbus_mode={cfg[user_key]['pbus_mode']} "
        f"min_on={cfg[user_key]['post_min_on']} fill_off={cfg[user_key]['post_fill_short_off']} "
        f"split={cfg[user_key]['split_strategy']}），原文件备份 {bak.name}", "WARN")
    log("  → 请按 TUNING_GUIDE §1 核实 target_col 是否为真实 pN（错则似 OQ-13/800 PAUSED 全返工）", "WARN")
    return tf_path

def step2_train(user_key, tf, base, data_root, out_root, force, no_resume=False):
    cmd = [sys.executable, "scripts/run_batch_users.py",
           "--time-filter-config", str(tf),
           "--base-config", str(base),
           "--data-root", str(data_root),
           "--output-root", str(out_root),
           "--user-key", user_key, "--stage", "train"]
    if force: cmd.append("--force")
    if no_resume: cmd.append("--no-resume")
    cmd.extend(_batch_child_options.get())
    root = out_root / user_key / "train"
    before = set(root.glob("*/_DONE"))
    sh(cmd)  # Non-zero child status aborts before checks, synchronization or save.
    after = set(root.glob("*/_DONE"))
    eligible = after - before if force or no_resume else after
    valid = [p for p in eligible if (p.parent / "meta.json").is_file()]
    if not valid:
        raise SystemExit("Step2训练失败：未找到本次有效完成产物（禁止回退历史_DONE或写回配置）")
    chosen = max(valid, key=lambda p: p.stat().st_mtime_ns)
    log(f"Step2 训练 OK → {chosen.parent}")
    return chosen.parent

def step3_window_check(user_key, out_root, train_dir=None):
    import pandas
    pattern = str(out_root / user_key / "train" / "*" / "train_window_index.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        log(f"Step3 跳过：未找到 {pattern}", "WARN")
        return
    f = str(Path(train_dir) / "train_window_index.csv") if train_dir else files[-1]
    w = pandas.read_csv(f)
    s = pandas.to_datetime(w.win_end) - pandas.to_datetime(w.win_start)
    cross = int((s > pandas.Timedelta("23h45m")).sum())
    log(f"Step3 窗口自检 {f} → windows {len(w)} cross_gap {cross} max {s.max()} (期望 cross_gap 0, max 23.75h) {'✓' if cross==0 else '✗ W-1 污染'}")

def step5_infer(user_key, tf, base, data_root, out_root, force, no_resume=False):
    cmd = [sys.executable, "scripts/run_batch_users.py",
           "--time-filter-config", str(tf),
           "--base-config", str(base),
           "--data-root", str(data_root),
           "--output-root", str(out_root),
           "--user-key", user_key, "--stage", "infer"]
    if force: cmd.append("--force")
    if no_resume: cmd.append("--no-resume")
    cmd.extend(_batch_child_options.get())
    try:
        sh(cmd)
    except SystemExit as e:
        # 允许缺 infer 目录的空批次（batch.py v2026-09-18 已改为返回 DATA_MISSING 并写 batch_status.csv）
        batch_csvs = sorted((out_root / "batch").glob("*/batch_status.csv"), key=lambda p: p.stat().st_mtime)
        if batch_csvs:
            try:
                import pandas as _pd
                _df = _pd.read_csv(batch_csvs[-1])
                _has_missing = ((_df["user_key"] == user_key) & (_df["mode"] == "infer") & (_df["status"].str.contains("DATA_MISSING"))).any()
                if _has_missing:
                    log(f"Step5 跳过：data/infers/{user_key} 不存在（无推理数据，阈值 infer 链将跳过）— batch_status {batch_csvs[-1]}", "WARN")
                    return
            except Exception:
                pass
        raise
    outs = sorted((out_root / user_key / "infer").glob("*/_DONE")) if (out_root/user_key/"infer").exists() else []
    if outs:
        log(f"Step5 推理 OK → {outs[-1].parent}")
    else:
        log("Step5 未产出 infer/_DONE（可能无 infer 数据或被跳过，查 batch_status.csv）", "WARN")

def _ensure_nilm_console_logger():
    if not logging.getLogger("nilm").handlers and "pytest" not in sys.modules:
        from nilm.common.logging import setup_logging
        setup_logging()


def step_sync_decision_thr(
    user_key: str,
    out_root: Path,
    effective_tf: Path,
    orig_tf: Path,
    stage: str,
    explicit_on_arg=None,
    explicit_dec_arg=None,
    explicit_min_on_arg=None,
    explicit_fill_off_arg=None,
    target_col_arg=None,
    pbus_mode_arg=None,
    split_strategy_arg=None,
    save_config: bool = False,
    force: bool = False,
    ran_train: bool = False,
    ran_infer: bool = False,
    fresh_train_done: bool = True,
    fresh_infer_done: bool = True,
) -> dict | None:
    """零重训收口同步 train 与 infer 的 decision_thr_w 与游程参数（支持 auto 双链联合寻优与显式数值同步）。

    原配置文件（time_filters.json）写回契约：
    - 显式传 'auto' 的自动定参项（--on-thr/--decision-thr/--min-on/--fill-off/--pbus-mode/--split-strategy）：
      仅当同时显式传 --force 与 --save-config 时，不论原 JSON 中是否已有固定值，均同步更新新自动值至原 JSON；
      否则（未传 --force 或未传 --save-config），绝不将新自动值更新至原 JSON。
    """
    from nilm.common.logging import get_logger, yellow_text
    from nilm.pipeline.auto_thresholds import (
        calibrate_and_sync_joint_decision_thr,
        sync_decision_thr_artifacts,
    )
    from nilm.pipeline.user_config import load_time_filter_config, resolve_user_config
    from nilm.pipeline.user_task import latest_done_dir

    _ensure_nilm_console_logger()
    ulog = get_logger("cli.auto_run")

    tr_dir = latest_done_dir(out_root / user_key / "train")
    inf_dir = latest_done_dir(out_root / user_key / "infer")

    is_auto_on = isinstance(explicit_on_arg, str) and explicit_on_arg.strip().lower() == "auto"
    is_auto_dec = isinstance(explicit_dec_arg, str) and explicit_dec_arg.strip().lower() == "auto"
    is_auto_mo = isinstance(explicit_min_on_arg, str) and explicit_min_on_arg.strip().lower() == "auto"
    is_auto_fo = isinstance(explicit_fill_off_arg, str) and explicit_fill_off_arg.strip().lower() == "auto"
    is_auto_pbus = isinstance(pbus_mode_arg, str) and pbus_mode_arg.strip().lower() == "auto"
    is_auto_split = isinstance(split_strategy_arg, str) and split_strategy_arg.strip().lower() == "auto"
    any_explicit_auto = is_auto_on or is_auto_dec or is_auto_mo or is_auto_fo or is_auto_pbus or is_auto_split

    has_explicit_num_on = isinstance(explicit_on_arg, (int, float)) and not isinstance(explicit_on_arg, bool)
    has_explicit_num_dec = isinstance(explicit_dec_arg, (int, float)) and not isinstance(explicit_dec_arg, bool)
    has_explicit_on_thr_dec = isinstance(explicit_dec_arg, str) and explicit_dec_arg.strip().lower() == "on_thr"
    has_explicit_num_mo = isinstance(explicit_min_on_arg, int) and not isinstance(explicit_min_on_arg, bool)
    has_explicit_num_fo = isinstance(explicit_fill_off_arg, int) and not isinstance(explicit_fill_off_arg, bool)
    has_explicit_fixed_pbus = pbus_mode_arg in ("raw", "scaled")
    has_explicit_fixed_split = split_strategy_arg in SPLIT_STRATEGIES and split_strategy_arg != "auto"

    if stage == "sync-thr":
        use_infer_meta = inf_dir is not None
    elif ran_infer:
        use_infer_meta = bool(fresh_infer_done) if force else (inf_dir is not None)
    else:
        use_infer_meta = False

    eff_dec_cfg = explicit_dec_arg
    eff_min_on_cfg = explicit_min_on_arg
    eff_fill_off_cfg = explicit_fill_off_arg
    if effective_tf.exists():
        raw_cfg = load_time_filter_config(effective_tf)
        rcfg = resolve_user_config(user_key, raw_cfg)
        if eff_dec_cfg is None:
            eff_dec_cfg = rcfg.get("decision_thr_w", "auto")
        if eff_min_on_cfg is None:
            eff_min_on_cfg = rcfg.get("post_min_on", 1)
        if eff_fill_off_cfg is None:
            eff_fill_off_cfg = rcfg.get("post_fill_short_off", 3)

    sync_out: dict | None = None
    if stage == "sync-thr" and (has_explicit_num_dec or has_explicit_num_mo or has_explicit_num_fo):
        if tr_dir is None and inf_dir is None:
            log(f"sync-thr 跳过：未找到 {user_key} 的已完成 train/infer 产物", "WARN")
            return None
        tr_meta_tmp = json.loads((tr_dir / "meta.json").read_text(encoding="utf-8")) if (tr_dir and (tr_dir / "meta.json").exists()) else {}
        inf_meta_tmp = json.loads((inf_dir / "meta.json").read_text(encoding="utf-8")) if (inf_dir and (inf_dir / "meta.json").exists()) else {}
        target_dec = (
            float(explicit_dec_arg)
            if has_explicit_num_dec
            else float(inf_meta_tmp.get("decision_thr_w", tr_meta_tmp.get("decision_thr_w", 10.0)))
        )
        sync_out = sync_decision_thr_artifacts(
            user_key=user_key,
            train_dir=tr_dir,
            infer_dir=inf_dir,
            new_dec_thr=target_dec,
            reason="explicit_sync",
            new_post_min_on=int(explicit_min_on_arg) if has_explicit_num_mo else None,
            new_post_fill_short_off=int(explicit_fill_off_arg) if has_explicit_num_fo else None,
        )
        ulog.warning("%s", yellow_text(
            f"[{user_key}] [DEC-THR-SYNC] 已按显式参数零重训同步刷新双侧产物 -> "
            f"decision_thr_w={target_dec:.4g}, post_min_on={sync_out.get('new_post_min_on')}, "
            f"post_fill_short_off={sync_out.get('new_post_fill_short_off')} "
            f"(train: {sync_out.get('previous_train_decision_thr_w')}->{target_dec:.4g}, "
            f"infer: {sync_out.get('previous_infer_decision_thr_w')}->{target_dec:.4g})"
        ))
    elif eff_dec_cfg == "auto" or eff_min_on_cfg == "auto" or eff_fill_off_cfg == "auto":
        if use_infer_meta and tr_dir is not None and inf_dir is not None:
            sync_out = calibrate_and_sync_joint_decision_thr(
                user_key,
                tr_dir,
                inf_dir,
                force_auto_dec=is_auto_dec,
                force_auto_min_on=is_auto_mo,
                force_auto_fill_off=is_auto_fo,
            )
        elif stage == "sync-thr":
            log(f"sync-thr(auto) 需同时具备 train 与 infer 已完成产物（当前 train={tr_dir}, infer={inf_dir}）", "WARN")

    if save_config and orig_tf.exists():
        cfg_disk = json.loads(orig_tf.read_text(encoding="utf-8"))
        orig_entry = dict(cfg_disk.get(user_key) or {})
        entry = dict(orig_entry)
        tr_meta = json.loads((tr_dir / "meta.json").read_text(encoding="utf-8")) if (tr_dir and (tr_dir / "meta.json").exists()) else {}
        inf_meta = (
            json.loads((inf_dir / "meta.json").read_text(encoding="utf-8"))
            if (use_infer_meta and inf_dir and (inf_dir / "meta.json").exists())
            else {}
        )
        chain_meta = inf_meta if use_infer_meta else tr_meta

        stage_was_skipped = (
            (stage == "train" and not ran_train)
            or (stage == "infer" and not ran_infer)
            or (stage == "all" and not ran_train and not ran_infer)
        )
        auto_ready_train = (
            not stage_was_skipped
            and bool(tr_meta)
            and not (ran_train and force and not fresh_train_done)
        )
        if stage == "infer":
            auto_ready_chain = (
                not stage_was_skipped
                and bool(inf_meta)
                and not (ran_infer and force and not fresh_infer_done)
            )
        elif use_infer_meta:
            auto_ready_chain = not stage_was_skipped and bool(inf_meta or tr_meta)
        else:
            auto_ready_chain = auto_ready_train

        allow_explicit_auto_save = bool(force and save_config) and not stage_was_skipped
        skipped_auto_fields: list[str] = []

        if target_col_arg is not None and (not any_explicit_auto or allow_explicit_auto_save or any((
            has_explicit_num_on, has_explicit_num_dec, has_explicit_on_thr_dec,
            has_explicit_num_mo, has_explicit_num_fo, has_explicit_fixed_pbus,
        ))):
            entry["target_col"] = target_col_arg
        elif not any_explicit_auto and tr_meta.get("target_cols") and "target_col" not in entry:
            entry["target_col"] = "+".join(tr_meta["target_cols"])

        # 1) on_thr_w
        if is_auto_on:
            if allow_explicit_auto_save:
                on_val = tr_meta.get("on_thr_w") if auto_ready_train else None
                if isinstance(on_val, (int, float)) and not isinstance(on_val, bool):
                    entry["on_thr_w"] = float(on_val)
            else:
                skipped_auto_fields.append("on_thr_w")
        elif has_explicit_num_on:
            entry["on_thr_w"] = float(explicit_on_arg)
        elif not (any_explicit_auto and not force) and entry.get("on_thr_w") in (None, "auto"):
            on_val = tr_meta.get("on_thr_w")
            if isinstance(on_val, (int, float)) and not isinstance(on_val, bool):
                entry["on_thr_w"] = float(on_val)

        # 2) decision_thr_w
        if is_auto_dec:
            if allow_explicit_auto_save:
                dec_val = chain_meta.get("decision_thr_w", tr_meta.get("decision_thr_w")) if auto_ready_chain else None
                if isinstance(dec_val, (int, float)) and not isinstance(dec_val, bool):
                    entry["decision_thr_w"] = float(dec_val)
            else:
                skipped_auto_fields.append("decision_thr_w")
        elif has_explicit_num_dec:
            entry["decision_thr_w"] = float(explicit_dec_arg)
        elif has_explicit_on_thr_dec:
            entry["decision_thr_w"] = "on_thr"
        elif not (any_explicit_auto and not force) and entry.get("decision_thr_w") in (None, "auto"):
            dec_val = chain_meta.get("decision_thr_w", tr_meta.get("decision_thr_w"))
            if isinstance(dec_val, (int, float)) and not isinstance(dec_val, bool):
                entry["decision_thr_w"] = float(dec_val)

        # 3) post_min_on
        if is_auto_mo:
            if allow_explicit_auto_save:
                mo_val = chain_meta.get("post_min_on", tr_meta.get("post_min_on")) if auto_ready_chain else None
                if isinstance(mo_val, int) and not isinstance(mo_val, bool):
                    entry["post_min_on"] = int(mo_val)
            else:
                skipped_auto_fields.append("post_min_on")
        elif has_explicit_num_mo:
            entry["post_min_on"] = int(explicit_min_on_arg)
        elif not (any_explicit_auto and not force) and entry.get("post_min_on") in (None, "auto"):
            mo_val = chain_meta.get("post_min_on", tr_meta.get("post_min_on"))
            if isinstance(mo_val, int) and not isinstance(mo_val, bool):
                entry["post_min_on"] = int(mo_val)

        # 4) post_fill_short_off
        if is_auto_fo:
            if allow_explicit_auto_save:
                fo_val = chain_meta.get("post_fill_short_off", tr_meta.get("post_fill_short_off")) if auto_ready_chain else None
                if isinstance(fo_val, int) and not isinstance(fo_val, bool):
                    entry["post_fill_short_off"] = int(fo_val)
            else:
                skipped_auto_fields.append("post_fill_short_off")
        elif has_explicit_num_fo:
            entry["post_fill_short_off"] = int(explicit_fill_off_arg)
        elif not (any_explicit_auto and not force) and entry.get("post_fill_short_off") in (None, "auto"):
            fo_val = chain_meta.get("post_fill_short_off", tr_meta.get("post_fill_short_off"))
            if isinstance(fo_val, int) and not isinstance(fo_val, bool):
                entry["post_fill_short_off"] = int(fo_val)

        # 5) pbus_mode（固化决议后的具体模式 'raw'/'scaled'，而非 'auto' 字符串）
        resolved_pbus = tr_meta.get("pbus_mode") or inf_meta.get("pbus_mode")
        if is_auto_pbus:
            if allow_explicit_auto_save:
                pbus_val = resolved_pbus if (auto_ready_train or auto_ready_chain) else None
                if pbus_val in ("raw", "scaled"):
                    entry["pbus_mode"] = str(pbus_val)
            else:
                skipped_auto_fields.append("pbus_mode")
        elif has_explicit_fixed_pbus:
            entry["pbus_mode"] = pbus_mode_arg
        elif not (any_explicit_auto and not force) and entry.get("pbus_mode") in (None, "auto"):
            if resolved_pbus in ("raw", "scaled"):
                entry["pbus_mode"] = str(resolved_pbus)

        # 6) split_strategy
        if is_auto_split:
            if allow_explicit_auto_save:
                if auto_ready_train or auto_ready_chain:
                    entry["split_strategy"] = "auto"
            else:
                skipped_auto_fields.append("split_strategy")
        elif has_explicit_fixed_split:
            entry["split_strategy"] = split_strategy_arg

        if skipped_auto_fields:
            ulog.warning("%s", yellow_text(
                f"[{user_key}] [AUTO-SAVE-SKIPPED] 显式 auto 参数 {skipped_auto_fields} 未更新至 {orig_tf.name} "
                f"（须同时显式传 --force 与 --save-config 才同步更新新自动值至原 JSON）"
            ))

        has_non_auto_change = entry != orig_entry
        if has_non_auto_change or not skipped_auto_fields:
            if target_col_arg is not None and not skipped_auto_fields:
                entry["target_col"] = target_col_arg
            elif tr_meta.get("target_cols") and "target_col" not in entry and not skipped_auto_fields:
                entry["target_col"] = "+".join(tr_meta["target_cols"])
            cfg_disk[user_key] = entry
            bak = _write_cfg_with_backup(orig_tf, cfg_disk)
            if not skipped_auto_fields and effective_tf != orig_tf and effective_tf.exists():
                effective_tf.unlink(missing_ok=True)
            ulog.warning("%s", yellow_text(
                f"[{user_key}] [AUTO-SAVE-CONFIG] 已固化阈值与后处理参数至 {orig_tf.name} "
                f"(on_thr_w={entry.get('on_thr_w')}, decision_thr_w={entry.get('decision_thr_w')}, "
                f"post_min_on={entry.get('post_min_on')}, post_fill_short_off={entry.get('post_fill_short_off')}, "
                f"pbus_mode={entry.get('pbus_mode')}；原配置已备份至 {bak.name})"
            ))

    return sync_out


def _detect_sweep_model_cols(out_root: Path, user_key: str, csv_train: str) -> tuple[str, str, str, str]:
    """按 infer/meta.json -> train/meta.json 自动匹配 Step4 扫描模型列与游程参数。"""
    import pandas as _pd
    from nilm.pipeline.user_task import latest_done_dir

    model = "transformer"
    min_on, fill_off = "1", "3"
    tr_dir = latest_done_dir(out_root / user_key / "train")
    inf_dir = latest_done_dir(out_root / user_key / "infer")
    if inf_dir and (inf_dir / "meta.json").exists():
        im = json.loads((inf_dir / "meta.json").read_text(encoding="utf-8"))
        model = str(im.get("model") or model)
        min_on = str(im.get("post_min_on", min_on))
        fill_off = str(im.get("post_fill_short_off", fill_off))
    elif tr_dir and (tr_dir / "meta.json").exists():
        tm = json.loads((tr_dir / "meta.json").read_text(encoding="utf-8"))
        model = str(tm.get("best_model") or model)
        min_on = str(tm.get("post_min_on", min_on))
        fill_off = str(tm.get("post_fill_short_off", fill_off))

    cols = set(_pd.read_csv(csv_train, nrows=1).columns)
    if f"pred_{model}" not in cols:
        avail = [c[len("pred_"):] for c in cols if c.startswith("pred_") and not c.startswith("pred_state_")]
        if avail:
            model = avail[0]
    return f"pred_{model}", f"pred_state_{model}", min_on, fill_off


def step4_threshold(user_key, out_root, pred_col_train=None, state_col_train=None):
    sweep_grid = "10,30,50,100,150,200,250,300,350,400,500"
    pat_train = str(out_root / user_key / "train" / "*" / "predictions" / "train_predictions.csv")
    files = sorted(glob.glob(pat_train))
    min_on, fill_off = "1", "3"
    if files:
        csv_train = files[-1]
        auto_p, auto_s, min_on, fill_off = _detect_sweep_model_cols(out_root, user_key, csv_train)
        p_col = pred_col_train or auto_p
        s_col = state_col_train or auto_s
        log(f"Step4 test链阈值扫描: {csv_train} ({p_col})")
        sh([sys.executable, "scripts/threshold_sweep.py",
            "--csv", csv_train,
            "--pred-col", p_col, "--state-col", s_col,
            "--split", "test",
            "--thresholds", sweep_grid,
            "--min-on", min_on, "--fill-off", fill_off])
    else:
        log(f"Step4 test链跳过：未找到 {pat_train}", "WARN")
    pat_infer = str(out_root / user_key / "infer" / "*" / "predictions" / "inference_result.csv")
    files2 = sorted(glob.glob(pat_infer))
    if files2:
        csv_infer = files2[-1]
        log(f"Step4 infer链阈值扫描: {csv_infer}")
        sh([sys.executable, "scripts/threshold_sweep.py",
            "--csv", csv_infer,
            "--pred-col", "pred", "--state-col", "pred_state",
            "--thresholds", sweep_grid,
            "--min-on", min_on, "--fill-off", fill_off])
    else:
        log(f"Step4 infer链跳过：未找到 {pat_infer}（先完成 Step5 推理）", "WARN")

def main(argv=None):
    ap = argparse.ArgumentParser(description="一键执行 TUNING_GUIDE Step2-5（ train → 窗口 → infer → 双链阈值收口 → 扫描）")
    ap.add_argument("--user-key", default="800080270733_4206673297219", help="用户键 <device>_<user>（默认新户733）")
    ap.add_argument("--time-filter-config", default=str(DEFAULT_TF))
    ap.add_argument("--base-config", default=str(DEFAULT_BASE))
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--target-col", default=None, help="目标通道；已传且与 time_filters.json 不同则用 overlay 覆盖跑（不写回原文件），未传沿用（新用户默认 p1）")
    ap.add_argument("--on-thr", type=_parse_on_thr_arg, default=None,
                    help="on_thr_w（支持正数或 'auto'）；已传且与配置不同则 overlay 覆盖，未传沿用（新用户默认 auto）")
    ap.add_argument("--decision-thr", type=_parse_decision_thr_arg, default=None,
                    help="decision_thr_w（支持正数、'auto' 或 'on_thr'）；已传且与配置不同则 overlay 覆盖，未传沿用（新用户默认 auto）")
    ap.add_argument("--min-on", type=_parse_postproc_arg, default=None,
                    help="post_min_on（支持 0..96 整数或 'auto'）；已传且与配置不同则 overlay 覆盖，未传沿用（新用户默认 auto）")
    ap.add_argument("--fill-off", type=_parse_postproc_arg, default=None,
                    help="post_fill_short_off（支持 0..96 整数或 'auto'）；已传且与配置不同则 overlay 覆盖，未传沿用（新用户默认 auto）")
    ap.add_argument("--pbus-mode", choices=["auto", "raw", "scaled"], default=None,
                    help="pbus_mode（auto=默认先试raw+欠拟合经val双向验收后红色熔断切scaled，默认；raw=锁死未缩放+分摊；scaled=锁死z-score+改学）")
    ap.add_argument("--split-strategy",
                    choices=SPLIT_STRATEGIES,
                    default=None,
                    help="split_strategy（auto=基于每日数据质量与开/关工况连续块自动划分，新户默认；stratified_by_level=按每日目标开机均值档位分层，支持固定阈值或auto独立训练日校准）")
    ap.add_argument("--stage", choices=["all","train","infer","threshold","sync-thr"], default="all",
                    help="all=2+3+5+双链收口+4 完整；threshold=仅 Step4；sync-thr=零重训同步刷新 train+infer 的 decision_thr_w 与游程参数")
    ap.add_argument("--save-config", action="store_true",
                    help="将最终定稿的阈值写回原 time_filters.json（自动备份 .bak.auto）；显式传 auto 项时须同时传 --force 才更新新自动值至原配置")
    ap.add_argument("--force", action="store_true", help="--force 忽略 _DONE 重跑")
    ap.add_argument("--skip-train", action="store_true", help="跳过 Step2（已有训练）")
    ap.add_argument("--skip-infer", action="store_true", help="跳过 Step5")
    ap.add_argument("--no-resume", action="store_true", help="禁用断点续跑（不等同显式force定参写回授权）")
    args = ap.parse_args(argv)

    user_key = args.user_key
    tf = Path(args.time_filter_config)
    base = Path(args.base_config)
    data_root = Path(args.data_root)
    out_root = Path(args.output_root)

    log(f"用户 {user_key}  Stage={args.stage}  TF={tf}  Base={base}  Data={data_root}  Out={out_root}")

    # Validate before overlays/config creation or any training subprocess starts.
    if args.stage in ("all", "train") and not args.skip_train:
        from math import isfinite
        source_cfg = json.loads(tf.read_text(encoding="utf-8"))
        effective_user = effective_training_options(source_cfg, user_key,
            **{name: getattr(args, name) for name in CLI_CONFIG_FIELDS})
        strategy = effective_user["split_strategy"]
        threshold = effective_user["on_thr_w"]
        if strategy == "stratified_by_level" and (isinstance(threshold, bool) or (threshold != "auto" and (not isinstance(threshold, (int, float))
                                                  or not isfinite(threshold) or threshold <= 0))):
            ap.error("按档位划分要求正开启阈值或auto独立训练日校准")
    effective_tf = tf
    if args.stage in ("all","train","infer"):
        effective_tf = ensure_user_config(user_key, tf, args.target_col, args.on_thr,
                                          args.decision_thr, args.pbus_mode,
                                          args.min_on, args.fill_off,
                                          args.split_strategy)

    ran_train = args.stage in ("all", "train") and not args.skip_train
    ran_infer = args.stage in ("all", "infer") and not args.skip_infer
    pre_tr_dones = set((out_root / user_key / "train").glob("*/_DONE")) if (out_root / user_key / "train").exists() else set()
    pre_inf_dones = set((out_root / user_key / "infer").glob("*/_DONE")) if (out_root / user_key / "infer").exists() else set()

    if ran_train:
        current_train_dir = step2_train(user_key, effective_tf, base, data_root, out_root, args.force, **({"no_resume": True} if args.no_resume else {}))
    if args.stage in ("all","train"):
        try:
            step3_window_check(user_key, out_root, train_dir=current_train_dir if ran_train else None)
        except Exception as e:
            log(f"Step3 异常: {e}", "WARN")
    if ran_infer:
        step5_infer(user_key, effective_tf, base, data_root, out_root, args.force, **({"no_resume": True} if args.no_resume else {}))

    post_tr_dones = set((out_root / user_key / "train").glob("*/_DONE")) if (out_root / user_key / "train").exists() else set()
    post_inf_dones = set((out_root / user_key / "infer").glob("*/_DONE")) if (out_root / user_key / "infer").exists() else set()
    fresh_train_done = bool(post_tr_dones - pre_tr_dones)
    fresh_infer_done = bool(post_inf_dones - pre_inf_dones)

    # 双链联合阈值收口 / 零重训同步刷新（Step5 之后、Step4 扫描之前执行，确保 train 与 infer 100% 一致）
    if args.stage in ("all", "infer", "sync-thr"):
        step_sync_decision_thr(
            user_key=user_key,
            out_root=out_root,
            effective_tf=effective_tf,
            orig_tf=tf,
            stage=args.stage,
            explicit_on_arg=args.on_thr,
            explicit_dec_arg=args.decision_thr,
            explicit_min_on_arg=args.min_on,
            explicit_fill_off_arg=args.fill_off,
            target_col_arg=args.target_col,
            pbus_mode_arg=args.pbus_mode,
            split_strategy_arg=args.split_strategy,
            save_config=args.save_config,
            force=args.force,
            ran_train=ran_train,
            ran_infer=ran_infer,
            fresh_train_done=fresh_train_done,
            fresh_infer_done=fresh_infer_done,
        )
    elif args.save_config and args.stage == "train":
        step_sync_decision_thr(
            user_key=user_key,
            out_root=out_root,
            effective_tf=effective_tf,
            orig_tf=tf,
            stage=args.stage,
            explicit_on_arg=args.on_thr,
            explicit_dec_arg=args.decision_thr,
            explicit_min_on_arg=args.min_on,
            explicit_fill_off_arg=args.fill_off,
            target_col_arg=args.target_col,
            pbus_mode_arg=args.pbus_mode,
            split_strategy_arg=args.split_strategy,
            save_config=True,
            force=args.force,
            ran_train=ran_train,
            ran_infer=ran_infer,
            fresh_train_done=fresh_train_done,
            fresh_infer_done=fresh_infer_done,
        )

    if args.stage in ("all","threshold"):
        step4_threshold(user_key, out_root)

    log(f"一键完成 {user_key}  Step2-5 → 产出 outputs/{user_key}/{{train,infer}}/<ts>/  后续 Step6 审计见 TUNING_GUIDE §3")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
