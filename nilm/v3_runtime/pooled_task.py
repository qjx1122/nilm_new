"""跨用户通用（pooled）任务编排 —— 新增链路，不影响单用户链路。

与单用户链路（user_task.py）的关系：
- 运行实现位于 nilm.v3_runtime 私有命名空间，与单用户底层模块隔离；
- 差异包括「独立预处理实现 + 池化拼接 + cap 归一化 + 全局 Scaler + LOUO 切分 + 通用模型落盘」；
- 产物目录：outputs/universal/<target_col>/train/<ts>/（与 outputs/<user>/ 隔离）；
- 推理：新用户（可只有总线）用通用模型零样本推理，cap 仅由其总线估计。

对外暴露：run_pooled_train / run_pooled_infer / latest_universal_dir。
"""

from __future__ import annotations

import hashlib
import json
import traceback
import time
from nilm.v3_runtime.pipeline.fold_cache import fingerprint, restore, save as save_checkpoint, timing
from dataclasses import dataclass
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nilm.v3_runtime.analysis import identifiability_report
from nilm.v3_runtime import __version__ as pooled_package_version
from nilm.v3_runtime.common.provenance import provenance
from nilm.v3_runtime.common.contracts import (INFER_RESULT_COLUMNS, INFERENCE_RESULT_REL,
                                   Status, split_user_key)
from nilm.v3_runtime.common.logging import get_logger
from nilm.v3_runtime.common.schema import bus_total
from nilm.v3_runtime.common.timefilter import filter_dataframe, apply_time_filter
from nilm.v3_runtime.data_io.csv_source import CsvBranchLoader, CsvBusLoader
from nilm.v3_runtime.data_io.validator import (daily_quality_table, invalid_data_days,
                                    quality_report)
from nilm.v3_runtime.evaluation import evaluate_all, evaluate_daily
from nilm.v3_runtime.pipeline.group_oof import (group_folds, build_oof, apply_power_calibration, separate_acceptance)
from nilm.v3_runtime.pipeline.state_objective import state_policy_rank
from nilm.v3_runtime.pipeline.state_calibration import select_state_policy
from nilm.v3_runtime.pipeline.power_policy import power_diagnostics, fusion_is_safe, reweight_high_power
from nilm.v3_runtime.preprocess.bus_health import audit_bus_sources, apply_active_power_polarity
from nilm.v3_runtime.pipeline.state_acceptance import evaluate_state_acceptance
from nilm.v3_runtime.models import MODEL_REGISTRY
from nilm.v3_runtime.models.base import BaseModel
from nilm.v3_runtime.models.constraints import apply_constraints
from nilm.v3_runtime.pipeline.auto_thresholds import (
    resolve_auto_postprocess_and_decision_thr,
    resolve_infer_postprocess_params,
    resolve_infer_thresholds,
    resolve_train_on_thr_w,
)
from nilm.v3_runtime.postprocess.state import postprocess_state, state_probability
from nilm.v3_runtime.pipeline.pooled_policy import policy_threshold, postprocess_contiguous
from nilm.v3_runtime.pipeline.bus_fallback import (apply_reference_cap, resolve_fold_caps,
                                                       fit_time_prior, time_prior_probability)
from nilm.v3_runtime.preprocess.align import align_frames, resample_bus
from nilm.v3_runtime.preprocess.clean import Cleaner
from nilm.v3_runtime.preprocess.dataset import DEFAULT_WINDOW, drop_invalid_rows
from nilm.v3_runtime.preprocess.features import build_features
from nilm.v3_runtime.preprocess.normalize import (apply_branch_scale, apply_pt_ct,
                                       compute_cap_details, denormalize_target,
                                       normalize_features, normalize_target)
from nilm.v3_runtime.preprocess.pooled_splits import (assign_pooled_splits, louo_folds,
                                           split_mask_for_index)
from nilm.v3_runtime.preprocess.scaling import TrainFitScaler
from nilm.v3_runtime.preprocess.target import build_target, parse_target_col, resolve_target_cols

log = get_logger("pipeline.pooled_task")

DONE_MARKER = "_DONE"
NON_SCALED_COLS = {"slot", "hour", "minute", "day_of_week", "is_weekend",
                   "month", "day_of_year", "pbus"}


def _explicit_user_setting(user_cfg: dict, key: str):
    """Return a user config override, ignoring resolver-injected hardcoded defaults."""
    provenance = user_cfg.get("_provenance") or {}
    if provenance.get(key) == "default(硬编码)":
        return None
    return user_cfg.get(key)


def _target_component_count(target_spec, resolved_cols: list[str] | None = None) -> int:
    """Count additive target components; inference can derive this from configured target_col.

    This is deliberately named component count (not appliance count): one branch
    may represent more than one physical appliance. It is a known configuration
    covariate, never inferred from held-out target labels.
    """
    if resolved_cols:
        return len(resolved_cols)
    if target_spec is None:
        return 1
    return len(parse_target_col(str(target_spec)))


class PooledTaskError(Exception):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class PooledResult:
    status: str
    message: str = ""
    output_dir: str | None = None
    metrics: dict | None = None


def _new_outdir(output_root: Path, target_col: str, mode: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(output_root) / "universal" / target_col / mode
    out = base / stamp
    n = 1
    while out.exists():
        out = base / f"{stamp}_{n}"
        n += 1
    out.mkdir(parents=True)
    return out


def latest_universal_dir(output_root: Path, target_col: str, mode: str = "train") -> Path | None:
    root = Path(output_root) / "universal" / target_col / mode
    if not root.is_dir():
        return None
    done = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / DONE_MARKER).exists()]
    return done[-1] if done else None


def _dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")


def _load_user_preprocessed(user_key: str, scan, user_cfg: dict, base_cfg: dict,
                            target_col_override: str | None = None,
                            need_branch: bool = True, stage: str = "train") -> dict:
    """单用户预处理（与 user_task.train 前半段同口径），返回归一化后样本。

    返回 dict: feat_norm(DataFrame), y_phys(Series), y_norm(Series),
               index, cap, on_thr_w, feature_names, bus_al(15min总线),
               target_cols, ident(dict)
    """
    if stage not in {"train", "infer"}:
        raise ValueError(f"invalid pooled preprocessing stage: {stage!r}")
    need_branch = need_branch and stage == "train"
    pp = base_cfg.get("preprocess", {})
    qcfg = base_cfg.get("quality", {})
    field_map = user_cfg.get("bus_field_map") or base_cfg.get("bus_field_map")
    if not field_map:
        raise PooledTaskError(Status.SCHEMA_UNCONFIRMED,
                              f"[{user_key}] 未配置 bus_field_map")
    dcfg = base_cfg.get("data", {})
    sentinels = dcfg.get("sentinel_values")
    bus_raw, bus_schema = CsvBusLoader().load(
        scan.bus_files, field_map, sentinels=sentinels,
        derive_phase_from_ptotal=bool(dcfg.get("derive_phase_from_ptotal", False)))
    fatal = [i for i in bus_schema["issues"] if "SCHEMA_UNCONFIRMED" in i or "不存在" in i or "缺少列" in i]
    if fatal:
        raise PooledTaskError(Status.SCHEMA_UNCONFIRMED, f"[{user_key}] " + "; ".join(fatal))

    allow_negative = bool(pp.get("allow_negative_power", False))
    cleaner = Cleaner(clip_negative=not allow_negative,
                      max_gap_interp=int(pp.get("max_gap_interp", 2)))
    source_policy = (base_cfg.get("pooled") or {}).get("bus_source_policy", "audit")
    polarity = float(user_cfg.get("bus_active_power_polarity", 1.0))
    _, uncorrected_source = audit_bus_sources(bus_raw, "audit")
    bus_raw = apply_active_power_polarity(bus_raw, polarity)
    bus_raw, bus_source_raw = audit_bus_sources(bus_raw, source_policy)
    bus_source_raw["active_power_polarity"] = polarity
    bus_source_raw["uncorrected_source"] = uncorrected_source
    bus_c = cleaner.transform(bus_raw)
    # PT/CT 变比（与 on_thr_w 同级，默认 1.0=不校正）：总线二次侧->一次侧。
    # 质量打分（BOUNDS 1000V 二次侧 sanity 上限）必须在校正前（二次侧）执行，
    # 校正推迟至 day_gate 之后、ident/特征/cap 之前（一次侧 kW）。
    pt_ratio = float(user_cfg.get("pt_ratio", 1.0))
    ct_ratio = float(user_cfg.get("ct_ratio", 1.0))
    # 分路一次侧单位换算（到 kW 填 1000.0，默认 1.0=W 历史不变）
    branch_scale = float(user_cfg.get("branch_scale", 1.0))

    branch_c = None
    target = None
    target_cols: list[str] = []
    if need_branch:
        if not scan.branch_files:
            raise PooledTaskError(Status.DATA_MISSING_BRANCH_LABEL,
                                  f"[{user_key}] 缺少分路标签 CSV")
        branch_raw, branch_schema = CsvBranchLoader().load(scan.branch_files, sentinels=sentinels)
        if branch_schema["issues"]:
            raise PooledTaskError(Status.DATA_MISSING_BRANCH_LABEL,
                                  f"[{user_key}] " + "; ".join(branch_schema["issues"]))
        branch_c = cleaner.transform(branch_raw)
        if branch_scale != 1.0:
            branch_c = apply_branch_scale(branch_c, branch_scale)
            log.info("[%s] 分路单位换算 branch_scale=%.4g（到 kW）", user_key, branch_scale)
        tc = target_col_override or user_cfg.get("target_col")
        target_cols = resolve_target_cols(tc, branch_c)
        invalid_ch = [c for c in branch_c.columns if c not in target_cols]
        if invalid_ch:
            log.info("[%s] 丢弃无效分路通道 %s（仅保留 %s）", user_key, invalid_ch, target_cols)
            branch_c = branch_c[target_cols]
        target = build_target(branch_c, target_cols)
    # Inference never reads labels here: cap, features and rows are bus-only.

    bus15, _ = resample_bus(bus_c, strategy=pp.get("agg_strategy"))
    if need_branch:
        bus_al, branch_al = align_frames(bus15, branch_c,
                                         min_overlap=float(pp.get("min_overlap", 0.3)))
        target = target.loc[branch_al.index]
    else:
        bus_al, branch_al = bus15, branch_c

    # The execution stage is independent of scan.mode and label availability.
    # Inference may use trains/ files, but must never inherit the train window.
    tspec = user_cfg.get(stage) or {}
    def coverage(index):
        return {"n_points": len(index), "start": index.min().isoformat() if len(index) else None,
                "end": index.max().isoformat() if len(index) else None}
    time_filter_audit = {"stage": stage, "include": tspec.get("include") or [],
                         "exclude": tspec.get("exclude") or [],
                         "source_bus": coverage(bus_al.index),
                         "source_bus_files": [str(p) for p in scan.bus_files],
                         "source_branch_files": [str(p) for p in scan.branch_files]}

    windows = user_cfg.get("_inference_time_windows") if stage == "infer" else None
    time_filter_audit["selection"] = user_cfg.get("_inference_selection", {"mode": "infer_only" if stage == "infer" else "train_only"})
    if windows is not None:
        mask = pd.Series(False, index=bus_al.index)
        for window in windows:
            mask |= apply_time_filter(bus_al.index, window.get("include"), window.get("exclude"))
        bus_al = bus_al.loc[mask]
        if branch_al is not None:
            branch_al = branch_al.loc[branch_al.index.intersection(bus_al.index)]
        if target is not None:
            target = target.loc[target.index.intersection(bus_al.index)]
        # A union of independently excluded windows cannot be represented by one include/exclude pair.
        time_filter_audit.update(include=None, exclude=None, windows=windows)
        log.info("[%s] union inference windows=%s", user_key, windows)
    elif tspec.get("include") or tspec.get("exclude"):
        bus_al = filter_dataframe(bus_al, tspec.get("include"), tspec.get("exclude"))
        if branch_al is not None:
            branch_al = filter_dataframe(branch_al, tspec.get("include"), tspec.get("exclude"))
        if target is not None:
            target = target.loc[target.index.intersection(bus_al.index)]

    time_filter_audit["filtered_bus"] = coverage(bus_al.index)
    log.info("[%s] 时间过滤 stage=%s include=%s exclude=%s before=%s after=%s",
             user_key, stage, time_filter_audit["include"], time_filter_audit["exclude"],
             time_filter_audit["source_bus"], time_filter_audit["filtered_bus"])
    if bus_al.empty:
        raise PooledTaskError(Status.INSUFFICIENT_TIME_RANGE,
                              f"[{user_key}] {stage} 时间过滤后无母线数据: {tspec}")

    # 无效天剔除
    daily_thr = float(qcfg.get("max_daily_missing_rate", 1.0))
    bad_days = set(invalid_data_days(bus_al, 96, daily_thr))
    if branch_al is not None:
        bad_days |= set(invalid_data_days(branch_al, 96, daily_thr))
    if bad_days:
        bus_al = bus_al[~bus_al.index.normalize().isin(bad_days)]
        if branch_al is not None:
            branch_al = branch_al[~branch_al.index.normalize().isin(bad_days)]
        if target is not None:
            target = target[~target.index.normalize().isin(bad_days)]
        log.warning("[%s] 剔除无效天 %d 天", user_key, len(bad_days))

    # day_gate：只保留双达标天（与单用户同口径，简化版：无 branch 时跳过）
    day_gate = bool((user_cfg.get("quality") or {}).get("day_gate") or qcfg.get("day_gate", False))
    if day_gate and branch_al is not None and target is not None:
        min_score = float(qcfg.get("min_score", 70))
        daily_q = daily_quality_table(bus_al, branch_al, 96, min_score, allow_negative)
        qual = set(daily_q.loc[daily_q["qualified"] == 1, "date"].astype(str))
        kept = sorted({d.strftime("%Y-%m-%d") for d in bus_al.index.normalize()}
                      | {d.strftime("%Y-%m-%d") for d in branch_al.index.normalize()})
        drop_days = sorted(set(kept) - qual)
        if not qual.intersection(kept):
            raise PooledTaskError(Status.DATA_QUALITY_FAILED,
                                  f"[{user_key}] 无双达标天")
        if drop_days:
            drop_set = {pd.Timestamp(d) for d in drop_days}
            bus_al = bus_al[~bus_al.index.normalize().isin(drop_set)]
            branch_al = branch_al[~branch_al.index.normalize().isin(drop_set)]
            target = target[~target.index.normalize().isin(drop_set)]
            log.warning("[%s] day_gate 剔除非双达标天 %d 天", user_key, len(drop_days))

    if len(bus_al) < 96 * float(qcfg.get("min_days", 3)):
        raise PooledTaskError(Status.INSUFFICIENT_TIME_RANGE,
                              f"[{user_key}] 有效数据不足（{len(bus_al)/96:.1f} 天）")

    # PT/CT 校正（二次侧->一次侧 kW）：质量已在二次侧打分，此后才转一次侧 kW
    # 供 ident/特征/cap 使用（pt/ct=1.0 时仅功率 W->kW /1000）
    bus_al = apply_pt_ct(bus_al, pt_ratio, ct_ratio)
    bus_al, bus_source_final = audit_bus_sources(bus_al, source_policy)
    if not bus_source_final["available"]:
        log.warning("[%s] 母线功率不可用，需核对映射/单位/PTCT；诊断=%s", user_key, bus_source_final)
    elif bus_source_raw["recovered"] or bus_source_final["recovered"]:
        log.warning("[%s] 已显式改用实测三相和，请确认计量范围一致", user_key)
    log.info("[%s] PT/CT 校正 pt=%.4g ct=%.4g（综合 %.4g，功率转 kW）",
             user_key, pt_ratio, ct_ratio, pt_ratio * ct_ratio)

    if isinstance(user_cfg.get("on_thr_w"), str) and user_cfg["on_thr_w"].strip().lower() == "auto":
        if target is not None and need_branch:
            eff_on_thr, _ = resolve_train_on_thr_w(
                user_key, user_cfg, target, pbus_pool=bus_total(bus_al).reindex(target.index)
            )
        else:
            eff_on_thr = 10.0
    else:
        eff_on_thr = float(user_cfg["on_thr_w"])

    ident = {}
    if target is not None:
        try:
            ident = identifiability_report(bus_al, target, on_thr_w=eff_on_thr)
        except Exception as e:
            log.warning("[%s] 可辨识性分析跳过: %s", user_key, e)

    fc = {**base_cfg.get("features", {}), **(user_cfg.get("features") or {})}
    feat = build_features(bus_al, lags=tuple(fc.get("lags", [5, 1, 2, 3, 4])),
                          rolling_windows=tuple(fc.get("rolling_windows", ["1h", "6h", "24h"])))
    # The universal target may be one branch or an additive composite. Expose
    # the configured component count to the model; bus-only inference obtains it
    # from target_col config, never from held-out target values.
    target_spec = (target_col_override or user_cfg.get("target_col") or
                   (base_cfg.get("pooled") or {}).get("target_col"))
    target_component_count = _target_component_count(target_spec, target_cols)
    feat["target_component_count"] = float(target_component_count)
    cap_q = float((base_cfg.get("pooled") or {}).get("cap_quantile", 0.95))
    cap_diagnostics = compute_cap_details(bus_total(bus_al), quantile=cap_q)
    cap = cap_diagnostics["cap"]
    feat_norm = normalize_features(feat, cap)

    if target is not None:
        f, y_phys = drop_invalid_rows(feat_norm, target)
        # drop_invalid_rows 已按 feat_norm 索引对齐；y_phys 为物理瓦数
        y_norm = normalize_target(y_phys, cap)
    else:
        f = feat_norm.dropna()
        y_phys, y_norm = None, None
    if len(f) < 2 * int(base_cfg.get("dataset", {}).get("window", DEFAULT_WINDOW)):
        raise PooledTaskError(Status.INSUFFICIENT_TIME_RANGE,
                              f"[{user_key}] 有效样本 {len(f)} 不足")
    daily_q_for_split = None
    if branch_al is not None:
        try:
            daily_q_for_split = daily_quality_table(
                bus_al, branch_al, 96, float(qcfg.get("min_score", 70)), allow_negative)
        except Exception as e:
            log.warning("[%s] split daily_quality 计算失败，auto split 使用有效点覆盖率回退: %s", user_key, e)
    time_filter_audit["output"] = coverage(f.index)
    log.info("[%s] 预处理输出 stage=%s coverage=%s", user_key, stage, time_filter_audit["output"])
    return {
        "time_filter_audit": time_filter_audit,
        "user_key": user_key, "feat": f, "y_phys": y_phys, "y_norm": y_norm,
        "daily_quality": daily_q_for_split,
        "index": f.index, "cap": cap, "cap_diagnostics": cap_diagnostics,
        "bus_source_diagnostics": {"raw": bus_source_raw, "processed": bus_source_final}, "on_thr_w": eff_on_thr,
        "target_col_spec": user_cfg.get("target_col") or target_col_override,
        "target_cols": target_cols,
        "target_component_count": target_component_count,
        "target_semantic": user_cfg.get("target_semantic"),
        "pbus_mode_configured": user_cfg.get("pbus_mode"),
        # A resolver-injected single-user hardcoded default must not override
        # the pooled base strategy; explicit user/time_filters values do.
        "split_strategy_configured": _explicit_user_setting(user_cfg, "split_strategy"),
        "on_thr_configured": user_cfg.get("on_thr_w"),
        "power_level_options": user_cfg.get("power_level_split") or {},
        "level_target": target,
        "feature_config": fc,
        "infer_model_configured": user_cfg.get("infer_model"),
        "postprocess_configured": {
            "decision_thr_w": user_cfg.get("decision_thr_w"),
            "post_min_on": user_cfg.get("post_min_on"),
            "post_fill_short_off": user_cfg.get("post_fill_short_off"),
        },
        "pt_ratio": pt_ratio, "ct_ratio": ct_ratio, "branch_scale": branch_scale,
        "feature_names": [str(c) for c in f.columns],
        "bus_al": bus_al, "branch_al": branch_al,
        "ident": ident,
    }


def _concat_pooled(pre: dict[str, dict], day_assign: dict[str, dict[str, str]]):
    """拼接池化矩阵：返回 dict 含 X_norm/y_norm/y_phys/pbus/index/user/split。"""
    Xs, yns, yps, pbus_list, idx_list, user_list, split_list = [], [], [], [], [], [], []
    for uk, d in pre.items():
        assign = day_assign[uk]
        for split in ("train", "val", "test"):
            m = split_mask_for_index(d["index"], assign, split)
            if not m.any():
                continue
            Xs.append(d["feat"].to_numpy(np.float64)[m.to_numpy()])
            yns.append(d["y_norm"].to_numpy(np.float64)[m.to_numpy()][:, None])
            yps.append(d["y_phys"].to_numpy(np.float64)[m.to_numpy()][:, None])
            # pbus 物理值：从 feat 的 pbus 列（归一化前需还原）—— feat 已归一化，
            # 用 bus_al 的 pbus 按 index 取
            pbus_phys = bus_total(d["bus_al"]).reindex(d["index"]).to_numpy(np.float64)[m.to_numpy()]
            pbus_list.append(pbus_phys)
            idx_list.append(d["index"][m.to_numpy()])
            user_list.extend([uk] * int(m.sum()))
            split_list.extend([split] * int(m.sum()))
    if not Xs:
        raise PooledTaskError(Status.INSUFFICIENT_TIME_RANGE, "池化拼接后无样本")
    return {
        "X": np.vstack(Xs), "y_norm": np.vstack(yns), "y_phys": np.vstack(yps),
        "pbus": np.concatenate(pbus_list),
        "index": pd.DatetimeIndex(np.concatenate(idx_list)),
        "user": np.array(user_list), "split": np.array(split_list),
    }


def _eval_per_user(y_phys: np.ndarray, y_hat_phys: np.ndarray,
                   user_arr: np.ndarray, on_thr_map: dict[str, float],
                   metric_names: list[str]) -> dict:
    """按用户 on_thr 逐用户评估再宏平均（池化 F1 必须按用户阈值）。"""
    per_user: dict[str, dict] = {}
    for uk in sorted(set(user_arr.tolist())):
        m = user_arr == uk
        if m.sum() == 0:
            continue
        per_user[uk] = evaluate_all(y_phys[m], y_hat_phys[m], metric_names,
                                    on_thr_w=on_thr_map[uk])
    # 宏平均：各指标 macro 在用户间取均值
    agg: dict[str, dict] = {}
    for name in metric_names:
        vals = [per_user[uk][name]["macro"] for uk in per_user]
        agg[name] = {"macro": float(np.mean(vals)) if vals else float("nan"),
                     "per_user": {uk: per_user[uk][name]["macro"] for uk in per_user}}
    return {"per_user": per_user, "pooled_macro": agg}


def _select_macro_state_threshold(y_true: np.ndarray, state_probability: np.ndarray,
                                  user_arr: np.ndarray, on_thr_map: dict[str, float]) -> tuple[float, dict]:
    """Select one global state-head threshold from a training-only calibration block."""
    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(state_probability, dtype=float).reshape(-1)
    users = np.asarray(user_arr)
    if not (len(y) == len(p) == len(users)) or len(y) == 0:
        raise ValueError("threshold calibration inputs must be non-empty and row-aligned")
    best = None
    for threshold in np.arange(0.025, 0.976, 0.025):
        scores = []
        for user in np.unique(users):
            mask = users == user
            truth = y[mask] >= float(on_thr_map[user])
            if not truth.any() or not (~truth).any():
                continue
            pred = p[mask] >= threshold
            tp = int(np.sum(truth & pred)); fp = int(np.sum(~truth & pred)); fn = int(np.sum(truth & ~pred))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            scores.append(2 * precision * recall / (precision + recall)
                          if precision + recall else 0.0)
        if not scores:
            return 0.5, {"source": "no_two_class_calibration_users",
                         "calibration_users": sorted(set(users.tolist())), "n_samples": int(len(y))}
        macro_f1 = float(np.mean(scores))
        candidate = (state_policy_rank(scores), -abs(float(threshold) - 0.5), float(threshold), macro_f1)
        if best is None or candidate > best:
            best = candidate
    return best[2], {"macro_f1": best[3], "selection_objective": "worst_leave_one_user_out_f1_shortfall_below_0.8", "calibration_users": sorted(set(users.tolist())),
                     "n_samples": int(len(y)), "threshold_grid": [0.025, 0.975, 0.025]}


def _macro_power_validation_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                                    user_arr: np.ndarray, caps_by_user: dict[str, float]) -> dict:
    """User-macro power error summary; normalization uses configured bus cap, not test labels."""
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_pred, dtype=float).reshape(-1)
    users = np.asarray(user_arr)
    if not (len(y) == len(p) == len(users)) or not len(y):
        raise ValueError("power validation inputs must be non-empty and row-aligned")
    relative_mae, sae = [], []
    for user in sorted(set(users.tolist())):
        mask = users == user
        cap = max(float(caps_by_user[user]), 1e-9)
        relative_mae.append(float(np.mean(np.abs(y[mask] - p[mask])) / cap))
        total = abs(float(np.sum(y[mask])))
        sae.append(float(abs(np.sum(p[mask]) - np.sum(y[mask])) / max(total, 1e-9)))
    return {"macro_relative_mae": float(np.mean(relative_mae)),
            "macro_sae": float(np.mean(sae)), "users": sorted(set(users.tolist()))}


def _select_model_by_validation(metrics_by_model: dict[str, dict],
                                power_mae_tolerance: float = 0.10) -> tuple[str | None, dict]:
    """Prefer event F1 only among models within a bounded validation power-error margin."""
    candidates = {name: m for name, m in metrics_by_model.items()
                  if m.get("macro_relative_mae") is not None and
                  m.get("event_f1") is not None}
    if not candidates:
        return None, {"eligible_models": [], "fallback": "no_policy_validation_metrics"}
    best_error = min(float(m["macro_relative_mae"]) for m in candidates.values())
    limit = best_error * (1.0 + max(0.0, float(power_mae_tolerance)))
    eligible = {name: m for name, m in candidates.items()
                if float(m["macro_relative_mae"]) <= limit + 1e-12}
    selected = max(eligible, key=lambda name: (
        float(eligible[name]["event_f1"]),
        -float(eligible[name].get("macro_sae", float("inf"))),
        -float(eligible[name]["macro_relative_mae"]),
        name == "ridge"))
    return selected, {"eligible_models": sorted(eligible),
                      "best_macro_relative_mae": best_error,
                      "power_mae_tolerance": float(power_mae_tolerance),
                      "eligibility_limit": limit,
                      "tie_break_order": ["event_f1_desc", "macro_sae_asc",
                                          "macro_relative_mae_asc", "ridge_preference"]}


def _binary_state_metrics(y_true: np.ndarray, pred_state: np.ndarray, on_thr: float) -> dict:
    truth = np.asarray(y_true).reshape(-1) >= float(on_thr)
    pred = np.asarray(pred_state, dtype=bool).reshape(-1)
    tp = int(np.sum(truth & pred)); fp = int(np.sum(~truth & pred))
    fn = int(np.sum(truth & ~pred)); tn = int(np.sum(~truth & ~pred))
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"f1": f1, "precision": precision, "recall": recall,
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _partition_validation_days(user_arr: np.ndarray, index: pd.DatetimeIndex,
                               validation_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Split each user's validation days into model-stop, calibration, and policy-score blocks.

    Chronological blocks avoid point-level leakage. Users with fewer than three
    validation days are recorded as insufficient for an independent policy score.
    """
    model_mask = np.zeros(len(validation_mask), dtype=bool)
    calibration_mask = np.zeros(len(validation_mask), dtype=bool)
    policy_mask = np.zeros(len(validation_mask), dtype=bool)
    day_key = pd.DatetimeIndex(index).normalize()
    assignments = {}
    for uk in sorted(set(np.asarray(user_arr)[validation_mask].tolist())):
        ix = np.flatnonzero(validation_mask & (np.asarray(user_arr) == uk))
        days = sorted(pd.DatetimeIndex(day_key[ix]).unique())
        if not days:
            continue
        if len(days) >= 3:
            n_model = max(1, len(days) // 3)
            n_cal = max(1, (len(days) - n_model) // 2)
            model_days = days[:n_model]
            calibration_days = days[n_model:n_model + n_cal]
            policy_days = days[n_model + n_cal:]
        elif len(days) == 2:
            model_days, calibration_days, policy_days = days[:1], days[1:], []
        else:
            model_days, calibration_days, policy_days = days, [], []
        model_mask[ix] = day_key[ix].isin(model_days)
        calibration_mask[ix] = day_key[ix].isin(calibration_days)
        policy_mask[ix] = day_key[ix].isin(policy_days)
        assignments[uk] = {
            "model_stop_days": [d.strftime("%Y-%m-%d") for d in model_days],
            "calibration_days": [d.strftime("%Y-%m-%d") for d in calibration_days],
            "policy_score_days": [d.strftime("%Y-%m-%d") for d in policy_days],
        }
    return model_mask, calibration_mask, policy_mask, assignments


def _user_state_balanced_weights(user_arr: np.ndarray, state_arr: np.ndarray,
                                 power: float = 0.5) -> np.ndarray:
    """Equalize user mass, then softly balance on/off groups within each user.

    ``power=0`` is exactly user-balanced sampling; ``power=1`` fully equalizes
    present states per user; intermediate values use a tempered inverse-frequency
    correction to avoid extreme weights for rare states.
    """
    users = np.asarray(user_arr)
    states = np.asarray(state_arr, dtype=bool).reshape(-1)
    if len(users) != len(states) or len(users) == 0:
        raise ValueError("user_arr and state_arr must be non-empty and have equal length")
    power = float(power)
    if not 0.0 <= power <= 1.0:
        raise ValueError("state_balance_power must be between 0 and 1")
    weights = np.zeros(len(users), dtype=np.float64)
    unique_users = np.unique(users)
    per_user_mass = 1.0 / len(unique_users)
    for user in unique_users:
        ix = np.flatnonzero(users == user)
        present, counts = np.unique(states[ix], return_counts=True)
        n_states = len(present)
        count_by_state = dict(zip(present.tolist(), counts.tolist()))
        factors = np.asarray([
            (len(ix) / (n_states * count_by_state[bool(s)])) ** power
            for s in states[ix]
        ], dtype=np.float64)
        weights[ix] = factors * (per_user_mass / factors.sum())
    # Mean-one weights preserve the optimizer's loss scale.
    weights *= len(weights) / weights.sum()
    return weights.astype(np.float32)


def _adjust_regression_state_weights(weights: np.ndarray, user_arr: np.ndarray, state_arr: np.ndarray,
                                     on_weight: float = 1.0, off_weight: float = 1.0) -> np.ndarray:
    """Reweight on/off regression errors while preserving each training user's mass."""
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    users = np.asarray(user_arr).reshape(-1)
    states = np.asarray(state_arr, dtype=bool).reshape(-1)
    on_weight, off_weight = float(on_weight), float(off_weight)
    if not (len(weights) == len(users) == len(states)) or not len(weights):
        raise ValueError("regression weights, user and state arrays must be non-empty and aligned")
    if (not np.all(np.isfinite(weights)) or np.any(weights < 0)
            or not np.isfinite(on_weight) or not np.isfinite(off_weight)
            or on_weight <= 0 or off_weight <= 0):
        raise ValueError("regression state weights must be finite and positive")
    result = weights * np.where(states, on_weight, off_weight)
    for user in np.unique(users):
        mask = users == user
        total, adjusted = weights[mask].sum(), result[mask].sum()
        if total <= 0 or adjusted <= 0:
            raise ValueError("each training user must have positive regression weight")
        result[mask] *= total / adjusted
    return result.astype(np.float32)


def _postprocessed_eval(y_phys: np.ndarray, pred_phys: np.ndarray, user_arr: np.ndarray,
                        index: pd.DatetimeIndex, on_thr_map: dict[str, float],
                        decision_thr: float | dict, min_on: int, fill_off: int) -> dict:
    per_user = {}
    for uk in sorted(set(user_arr.tolist())):
        ix = np.flatnonzero(user_arr == uk)
        order = np.argsort(index[ix].asi8)
        ix = ix[order]
        threshold = policy_threshold(decision_thr, on_thr_map[uk]) if isinstance(decision_thr, dict) else decision_thr
        state = postprocess_contiguous(np.asarray(pred_phys)[ix].reshape(-1), index[ix],
                                       threshold, min_on, fill_off)
        per_user[uk] = _binary_state_metrics(np.asarray(y_phys)[ix], state, on_thr_map[uk])
    macro = {k: float(np.mean([v[k] for v in per_user.values()]))
             for k in next(iter(per_user.values()))} if per_user else {}
    return {"per_user": per_user, "macro": macro}


def _select_relative_power_policy(y, pred, users, index, on_thr_map, absolute_policy,
                                  ratios=(0.5, 0.8, 1.0, 1.5, 2.0),
                                  minimum_gain=0.01, max_worst_drop=0.05):
    """Compare anchored policies to the existing absolute policy on policy days.

    Only users with both states are scored, to avoid a one-class validation
    block dominating policy selection. No held-out user is supplied by callers.
    """
    users = np.asarray(users)
    y = np.asarray(y).reshape(-1)
    usable = []
    for user in sorted(set(users.tolist())):
        truth = y[users == user] >= float(on_thr_map[user])
        if len(truth) and truth.any() and (~truth).any():
            usable.append(user)
    if len(usable) < 2:
        return absolute_policy, {"source": "absolute_fallback_insufficient_two_class_policy_users",
                                 "eligible_users": usable, "candidate_scores": {}}
    mask = np.isin(users, usable)
    yy, pp, uu, ii = y[mask], np.asarray(pred).reshape(-1)[mask], users[mask], index[mask]

    def score(policy):
        ev = _postprocessed_eval(yy, pp, uu, ii, on_thr_map, policy,
                                 policy["post_min_on"], policy["post_fill_short_off"])
        return {"macro": ev["macro"], "per_user": ev["per_user"],
                "min_user_f1": min(x["f1"] for x in ev["per_user"].values())}

    baseline = score(absolute_policy)
    scores = {"absolute_baseline": baseline}
    best_policy, best_score = absolute_policy, baseline
    for ratio in ratios:
        ratio = float(ratio)
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("pooled relative threshold ratios must be finite and positive")
        for min_on in (1, 2, 3, 4):
            for fill_off in (0, 1, 2, 3):
                candidate = {"threshold_mode": "on_thr_ratio", "decision_thr_ratio": ratio,
                             "post_min_on": min_on, "post_fill_short_off": fill_off}
                result = score(candidate)
                key = f"ratio{ratio:g}_min{min_on}_fill{fill_off}"
                scores[key] = result
                if (result["min_user_f1"] >= baseline["min_user_f1"] - max_worst_drop
                    and (state_policy_rank(v["f1"] for v in result["per_user"].values()), -min_on, -fill_off) >
                        (state_policy_rank(v["f1"] for v in best_score["per_user"].values()),
                         -best_policy["post_min_on"], -best_policy["post_fill_short_off"])):
                    best_policy, best_score = candidate, result
    if (state_policy_rank(v["f1"] for v in best_score["per_user"].values())[0] >=
            state_policy_rank(v["f1"] for v in baseline["per_user"].values())[0] - 1e-12
            and best_score["macro"]["f1"] < baseline["macro"]["f1"] + minimum_gain):
        best_policy = absolute_policy
    return best_policy, {"source": "training_validation_policy_days_only",
                         "eligible_users": usable, "minimum_macro_f1_gain": minimum_gain,
                         "max_worst_user_f1_drop": max_worst_drop, "candidate_scores": scores}


def _select_deployment_state_path(power_eval: dict, state_eval: dict | None,
                                  minimum_gain: float = 0.01, max_worst_drop: float = 0.05):
    """Select once on training policy days, never separately on held-out users."""
    if not state_eval or not power_eval.get("per_user"):
        return "power", {"reason": "no_independent_state_policy_validation"}
    power_users, state_users = power_eval["per_user"], state_eval["per_user"]
    if set(power_users) != set(state_users):
        return "power", {"reason": "inconsistent_policy_users"}
    users = sorted(u for u, v in power_users.items()
                   if v["tp"] + v["fn"] > 0 and v["fp"] + v["tn"] > 0)
    if len(users) < 2:
        return "power", {"reason": "insufficient_two_class_policy_users", "validation_users": users}
    pm = float(np.mean([power_users[u]["f1"] for u in users]))
    sm = float(np.mean([state_users[u]["f1"] for u in users]))
    pw = min(power_users[u]["f1"] for u in users)
    sw = min(state_users[u]["f1"] for u in users)
    pr = state_policy_rank(power_users[u]["f1"] for u in users)
    sr = state_policy_rank(state_users[u]["f1"] for u in users)
    better = sr[0] > pr[0] + 1e-12 or (sr[0] >= pr[0] - 1e-12 and sm >= pm + minimum_gain)
    selected = "state_head" if better and sw >= pw - max_worst_drop else "power"
    return selected, {"reason": "training_validation_policy_days_only", "power_macro_f1": pm,
                      "state_macro_f1": sm, "power_min_user_f1": pw, "state_min_user_f1": sw,
                      "power_stability_rank": pr, "state_stability_rank": sr,
                      "stability_scope": "leave_one_validation_user_out_scores_not_model_retraining",
                      "selection_objective": "worst_leave_one_user_out_f1_shortfall_below_0.8",
                      "minimum_macro_f1_gain": minimum_gain, "max_worst_user_f1_drop": max_worst_drop,
                      "validation_users": users}


def _train_one_fold(pre, train_users, test_users, base_cfg, out, fold_tag, version=None):
    folder = Path(out)/fold_tag if fold_tag else Path(out)
    started = time.perf_counter()
    cache = bool((base_cfg.get("pooled") or {}).get("fold_cache_root"))
    key = fingerprint(pre, train_users, test_users, base_cfg) if cache else None
    if cache:
        hit = restore(folder, key)
        if hit is not None:
            log.info("[%s] checkpoint hit: skipping completed fold", fold_tag)
            timing(folder, "cache_hit", time.perf_counter()-started)
            return hit
        # Invalidate the old success marker before any interrupted replacement.
        (folder/"checkpoint.json").unlink(missing_ok=True)
    try:
        result = _train_one_fold_impl(pre, train_users, test_users, base_cfg, out, fold_tag, version)
        if cache:
            save_checkpoint(folder, key, result)
        timing(folder, "fold_total", time.perf_counter()-started, complete=True)
        return result
    except Exception:
        timing(folder, "fold_total", time.perf_counter()-started, complete=False)
        raise


def _train_one_fold_impl(pre: dict[str, dict], train_users: list[str], test_users: list[str],
                    base_cfg: dict, out: Path, fold_tag: str, version: dict | None = None) -> dict:
    """单折训练：train_users 内切 train/val，test_users 整体 test。"""
    phase_started = time.perf_counter()
    pooled_cfg = base_cfg.get("pooled") or {}
    if any(spec.get('params', {}).get('power_independent_encoder') for spec in base_cfg.get('models', [])):
        development = pooled_cfg.get('power_development') or {}
        if not development.get('training_selection_groups') or not development.get('selection_epochs'):
            raise ValueError('independent power encoder is research-only and requires fixed-budget training-pool selection')
    light_inner = bool(pooled_cfg.get("inner_lightweight", False))
    nested_cfg = pooled_cfg.get("group_oof") or {}
    frozen = None
    if pooled_cfg.get('power_development') and (nested_cfg.get('enabled') or not light_inner):
        raise ValueError('power development requires non-nested lightweight export, never legacy diagnostics')
    if nested_cfg.get("enabled", False):
        if any(spec.get("params", {}).get("state_gate_enabled", False) for spec in base_cfg.get("models", [])):
            raise ValueError("OOF raw-power cache requires state_gate_enabled=false")
        site_map = pooled_cfg.get("site_groups") or {}
        if pooled_cfg.get("site_groups_confirmed") is not True or not set(train_users+test_users) <= set(site_map):
            raise ValueError("OOF requires a confirmed site mapping for every fold user")
        if {site_map[u] for u in train_users} & {site_map[u] for u in test_users}:
            raise ValueError("outer train/test physical groups overlap")
        if set(train_users) & set(test_users):
            raise ValueError("outer train/test overlap")
        # Never expose outer held-out features or labels to inner model refits.
        if any(pre[u].get("cap_diagnostics", {}).get("fallback_used") for u in train_users):
            raise ValueError("group OOF requires healthy training buses; repair invalid input first")
        frozen = build_oof({u: pre[u] for u in train_users}, train_users, base_cfg,
                           Path(out)/fold_tag/"inner_oof", _train_one_fold, version)
    timing(Path(out)/fold_tag, "inner_oof", time.perf_counter()-phase_started)
    phase_started = time.perf_counter()
    # A failed bus quantile must never silently become a label scale of 1.
    # The reference uses only this fold's training-user bus measurements.
    pre, reference_cap = resolve_fold_caps(pre, train_users)
    for uk in train_users + test_users:
        if pre[uk].get("cap_diagnostics", {}).get("fallback_used"):
            log.warning("[%s] [%s] 总线 cap 无效 (%s)；采用训练户母线参考 %.6g，状态使用低可信时间先验",
                        fold_tag, uk, pre[uk]["cap_diagnostics"].get("reason"), reference_cap)
    val_ratio = float(pooled_cfg.get("val_ratio", 0.2))
    base_strategy = str(pooled_cfg.get("split_strategy", "stratified_by_state"))
    strategies = {
        uk: str(pooled_cfg.get("inner_split_strategy_override") or pre[uk].get("split_strategy_configured") or base_strategy)
        for uk in train_users
    }
    user_frames = {
        uk: (d["index"], d["y_phys"], d["on_thr_w"], d.get("daily_quality"),
             pd.Series(True, index=d["index"]))
        for uk, d in pre.items()
    }
    level_options = {}
    for uk in train_users:
        if strategies[uk] == "stratified_by_level":
            configured = pre[uk].get("on_thr_configured", pre[uk]["on_thr_w"])
            if isinstance(configured, (str, bool)):
                raise ValueError(f"{uk}: stratified_by_level requires a fixed numeric on_thr_w, not auto")
            level_options[uk] = {**(pooled_cfg.get("power_level_split") or {}), **pre[uk].get("power_level_options", {})}
            # Match single-user daily means before split-specific feature loss.
            user_frames[uk] = (pre[uk]["index"], pre[uk].get("level_target", pre[uk]["y_phys"]), pre[uk]["on_thr_w"])
    power_level_audit = {}
    day_assign = assign_pooled_splits(user_frames, train_users, test_users,
                                      val_ratio=val_ratio, strategy=strategies,
                                      power_level_options=level_options, audit=power_level_audit)
    # Copy fold state: nested folds must not mutate shared preprocessed inputs.
    pre = {u: dict(d) for u, d in pre.items()}
    for uk in level_options:
        d = pre[uk]
        features, targets = [], []
        source_target = d.get("level_target", d["y_phys"])
        fc = d["feature_config"]
        for split in ("train", "val"):
            bus_mask = split_mask_for_index(d["bus_al"].index, day_assign[uk], split)
            if not bus_mask.any():
                continue
            part = build_features(d["bus_al"].loc[bus_mask], lags=tuple(fc.get("lags", [5, 1, 2, 3, 4])),
                                  rolling_windows=tuple(fc.get("rolling_windows", ["1h", "6h", "24h"])))
            part["target_component_count"] = float(d["target_component_count"])
            part, y_part = drop_invalid_rows(normalize_features(part, d["cap"]), source_target)
            # Do not restore rows/days outside the original candidate feature pool.
            part = part.loc[part.index.intersection(d["index"])]
            features.append(part)
            targets.append(y_part.reindex(part.index))
        if not features:
            raise ValueError(f"{uk}: no usable features after level splitting")
        d["feat"] = pd.concat(features).sort_index()
        d["index"] = d["feat"].index
        d["y_phys"] = pd.concat(targets).reindex(d["index"])
        d["y_norm"] = normalize_target(d["y_phys"], d["cap"])
        for row in power_level_audit[uk]["daily"]:
            row["effective_points"] = int((d["index"].normalize() == pd.Timestamp(row["date"])).sum())
        power_level_audit[uk]["feature_isolation"] = "independent_train_val_features; no fallback"
        power_level_audit[uk]["effective_by_level"] = {
            label: {split: sum(r["startup_level"] == label and r["split"] == split and r["effective_points"] > 0
                              for r in power_level_audit[uk]["daily"]) for split in ("train", "val")}
            for label in power_level_audit[uk]["by_level"]}
    data = _concat_pooled(pre, day_assign)
    names = pre[train_users[0]]["feature_names"]
    # 特征列一致性校验
    for uk in train_users + test_users:
        if pre[uk]["feature_names"] != names:
            raise PooledTaskError(Status.FAILED,
                                  f"[{uk}] 特征列与池不一致: {pre[uk]['feature_names']} vs {names}")
    X, y_norm, y_phys = data["X"], data["y_norm"], data["y_phys"]
    split_arr, user_arr, idx_all = data["split"], data["user"], data["index"]
    on_thr_map = {uk: pre[uk]["on_thr_w"] for uk in pre}

    scale_cols = [i for i, c in enumerate(names) if c not in NON_SCALED_COLS]
    m_train = split_arr == "train"
    m_val = split_arr == "val"
    m_test = split_arr == "test"
    m_val_model, m_val_calibration, m_val_policy, validation_day_partitions = \
        _partition_validation_days(user_arr, idx_all, m_val)
    if power_level_audit and not m_val.any():
        raise PooledTaskError(Status.INSUFFICIENT_TIME_RANGE, "档位分层后val为空；增加合格日期或调整比例，不回退其他策略")
    if m_train.sum() == 0:
        raise PooledTaskError(Status.INSUFFICIENT_TIME_RANGE, f"[{fold_tag}] train 为空")

    time_prior = ({'available': False} if pooled_cfg.get('power_development') else
                  fit_time_prior(y_phys, user_arr, idx_all, m_train, on_thr_map))
    if time_prior.get("available"):
        # Calibrate only on training users' held-back calibration days. No
        # held-out-user labels or model fits are used to choose this threshold.
        eligible = []
        for user in sorted(set(user_arr[m_val_calibration].tolist())):
            mask = m_val_calibration & (user_arr == user)
            labels = y_phys[mask, 0] >= float(on_thr_map[user])
            if len(labels) >= 16 and labels.any() and (~labels).any():
                eligible.append(user)
        mask = m_val_calibration & np.isin(user_arr, eligible)
        if len(eligible) >= 2:
            probs = time_prior_probability(time_prior, idx_all[mask])
            threshold, cal = _select_macro_state_threshold(y_phys[mask, 0], probs, user_arr[mask], on_thr_map)
            time_prior.update(threshold=threshold, threshold_source="training_users_calibration_days_only",
                              threshold_calibration=cal)
    bus_fallback_policy = {"schema": "bus_fallback/1", "reference_cap": reference_cap,
                           "reference_source": "median_valid_training_user_bus_caps",
                           "reference_training_users": list(train_users), "time_prior": time_prior}

    # Missing-bus targets can train a low-confidence time prior, but must not
    # teach the signal model that zero bus corresponds to arbitrary branch power.
    excluded_signal_users = sorted(u for u in train_users
        if pre[u].get("cap_diagnostics", {}).get("fallback_used", False))
    if bool(pooled_cfg.get("exclude_unavailable_bus_from_signal_training", True)):
        signal_ok = ~np.isin(user_arr, excluded_signal_users)
        m_train = m_train & signal_ok
        m_val_model, m_val_calibration, m_val_policy, validation_day_partitions = \
            _partition_validation_days(user_arr, idx_all, m_val & signal_ok)
        if not m_train.any():
            raise PooledTaskError(Status.INSUFFICIENT_TIME_RANGE, "no healthy-bus signal training samples")
    else:
        excluded_signal_users = []

    if pooled_cfg.get('power_development') and not m_val_model.any():
        raise ValueError('power development requires nonempty model-validation days; cannot train without validation')

    # Resolve one global pbus transform per fold. AUTO is a deterministic fallback
    # alias (no raw/scaled candidate model fits); held-out LOUO labels are untouched.
    configured_modes = {str(d.get("pbus_mode_configured")).lower()
                        for d in pre.values() if d.get("pbus_mode_configured")}
    requested_mode = str(pooled_cfg.get("pbus_mode") or
                         (next(iter(configured_modes)) if len(configured_modes) == 1 else
                          ("auto" if configured_modes else "raw"))).lower()
    if requested_mode not in {"raw", "scaled", "auto"}:
        raise PooledTaskError(Status.FAILED, f"pooled.pbus_mode must be raw/scaled/auto, got {requested_mode}")
    # AUTO is retained as a compatibility setting, but it no longer trains raw
    # and scaled candidate models. Resolve it deterministically to the configured
    # fallback (raw by default), eliminating two extra Transformer fits per LOO fold.
    auto_fallback = str(pooled_cfg.get("pbus_mode_auto_fallback", "raw")).lower()
    if auto_fallback not in {"raw", "scaled"}:
        raise PooledTaskError(Status.FAILED,
                              f"pooled.pbus_mode_auto_fallback must be raw/scaled, got {auto_fallback}")
    selected_mode = auto_fallback if requested_mode == "auto" else requested_mode
    pbus_auto_validation = {
        "requested": requested_mode,
        "selected": selected_mode,
        "candidate_training": False,
        "reason": "candidate_training_disabled; deterministic configured fallback" \
                  if requested_mode == "auto" else "explicit_mode",
        "fallback_mode": auto_fallback if requested_mode == "auto" else None,
    }
    if requested_mode == "auto":
        log.info("[%s] pbus_mode=auto 不再训练 raw/scaled 候选模型，使用 fallback=%s",
                 fold_tag, selected_mode)

    pbus_idx = names.index("pbus") if "pbus" in names else None
    if selected_mode == "scaled" and pbus_idx is not None and pbus_idx not in scale_cols:
        scale_cols.append(pbus_idx)
    scaler = TrainFitScaler().fit(X[m_train], cols=scale_cols)
    Xs = scaler.transform(X)

    metric_names = base_cfg.get("metrics", ["mae", "rmse", "r2", "sae", "f1"])
    allow_negative = bool(base_cfg.get("preprocess", {}).get("allow_negative_power", False))
    results_by_split: dict[str, dict] = {}
    postprocessed_results_by_split: dict[str, dict] = {}
    per_user_rows: list[dict] = []
    postprocessed_rows: list[dict] = []
    postprocess_calibration_by_model: dict[str, dict] = {}
    daily_rows: list[pd.DataFrame] = []
    power_bin_rows: list[dict] = []
    training_weight_summary_by_model: dict[str, dict] = {}
    state_gate_calibration_by_model: dict[str, dict] = {}
    state_head_rows: list[dict] = []
    state_head_post_rows: list[dict] = []
    deployed_state_rows: list[dict] = []
    state_reference_rows = []
    foundation_export = (bool(pooled_cfg.get('power_foundation_export')) and not light_inner
                         and bool(pooled_cfg.get('group_oof', {}).get('enabled')))
    foundation_state_rows, foundation_power_rows = [], []
    record_state_reference = any(spec.get('params', {}).get('freeze_state_decision', False)
                                 for spec in base_cfg.get('models', []))
    model_selection_validation: dict[str, dict] = {}
    state_power_fusion_by_model: dict[str, dict] = {}
    fusion_metric_rows: list[dict] = []
    oof_prediction_rows = []
    calibrated_power_rows = []
    fold_out = out / fold_tag if fold_tag else out
    fold_out.mkdir(parents=True, exist_ok=True)
    if power_level_audit:
        _dump(fold_out / "power_level_split.json", power_level_audit)
        pd.DataFrame([dict(user_key=u, **r) for u, a in power_level_audit.items() for r in a["daily"]]).to_csv(
            fold_out / "power_level_split_days.csv", index=False, encoding="utf-8-sig")
    version = version or provenance("V3", pooled_package_version, "loo" if fold_tag else "train",
                                    [s["name"] for s in base_cfg.get("models", [])])
    _dump(fold_out / "version.json", version)

    timing(fold_out, "fold_preparation", time.perf_counter()-phase_started)
    for spec in base_cfg.get("models", []):
        mname, params = spec["name"], dict(spec.get("params", {}))
        model = MODEL_REGISTRY.create(mname, **params)
        fit_kwargs = {}
        training_weight_summary = {}
        # Equalize total contribution by training user, with optional tempered
        # on/off balancing inside each user. State labels come only from the
        # current fold's training targets and each user's configured on threshold.
        if mname == "ridge":
            train_user = user_arr[m_train]
            train_idx = np.flatnonzero(m_train)
            train_state = np.asarray([y_phys[i, 0] >= on_thr_map[user_arr[i]] for i in train_idx], dtype=bool)
            # Ridge trains in normalized target units, so off_weight must use
            # physical, per-user state labels rather than off_thr_w against y_norm.
            fit_kwargs["state_target"] = train_state
            if bool(pooled_cfg.get("ridge_user_balanced", False)):
                fit_kwargs["sample_weight"] = _user_state_balanced_weights(train_user, train_state, power=0.0)
            for uk in np.unique(train_user):
                um = train_user == uk
                weights = fit_kwargs.get("sample_weight", np.ones(len(train_user)))
                training_weight_summary[str(uk)] = {
                    "n_off": int(np.sum(um & ~train_state)), "n_on": int(np.sum(um & train_state)),
                    "user_weight_total_before_off_weight": float(np.sum(weights[um])),
                    "off_weight": float(params.get("off_weight", 1.0)),
                }
        if mname == "transformer" and bool(params.get("user_balanced", False)):
            train_user = user_arr[m_train]
            train_idx = np.flatnonzero(m_train)
            train_state = np.asarray([
                y_phys[i, 0] >= on_thr_map[user_arr[i]] for i in train_idx
            ], dtype=bool)
            # Optional, training-only on/off regression ablations. Preserve each
            # user's total mass independently of their on/off proportions.
            fit_kwargs["sample_weight"] = _user_state_balanced_weights(
                train_user, train_state,
                power=float(pooled_cfg.get("transformer_regression_state_balance_power", 0.0)))
            fit_kwargs["sample_weight"] = _adjust_regression_state_weights(
                fit_kwargs["sample_weight"], train_user, train_state,
                on_weight=pooled_cfg.get("transformer_regression_on_weight", 1.0),
                off_weight=pooled_cfg.get("transformer_regression_off_weight", 1.0))
            if bool(params.get("state_head_enabled", False)):
                state_power = float(params.get("state_balance_power", 0.5))
                fit_kwargs["state_target"] = train_state.astype(np.float32)
                fit_kwargs["state_sample_weight"] = _user_state_balanced_weights(
                    train_user, train_state, power=state_power)
                if m_val_model.any():
                    val_idx = np.flatnonzero(m_val_model)
                    fit_kwargs["state_target_val"] = np.asarray([
                        y_phys[i, 0] >= on_thr_map[user_arr[i]] for i in val_idx
                    ], dtype=np.float32)
            for uk in np.unique(train_user):
                um = train_user == uk
                training_weight_summary[str(uk)] = {
                    "n_off": int(np.sum(um & ~train_state)),
                    "n_on": int(np.sum(um & train_state)),
                    "regression_user_weight_total": float(fit_kwargs["sample_weight"][um].sum()),
                    "regression_on_weight_total": float(fit_kwargs["sample_weight"][um & train_state].sum()),
                    "regression_off_weight_total": float(fit_kwargs["sample_weight"][um & ~train_state].sum()),
                    "classifier_balanced_weight_total": (
                        float(fit_kwargs["state_sample_weight"][um].sum())
                        if "state_sample_weight" in fit_kwargs else None),
                }
        if mname == "transformer" and "sample_weight" in fit_kwargs:
            high_factor = float(pooled_cfg.get("transformer_high_power_weight", 1.0))
            fit_kwargs["sample_weight"] = reweight_high_power(
                fit_kwargs["sample_weight"], y_phys[m_train, 0], user_arr[m_train],
                on_thr_map, high_factor)
            for uk, item in training_weight_summary.items():
                item["high_power_weight_factor"] = high_factor
                item["final_regression_weight_total"] = float(
                    fit_kwargs["sample_weight"][user_arr[m_train] == uk].sum())
        training_weight_summary_by_model[mname] = training_weight_summary
        if mname == 'transformer' and params.get('power_validation') == 'user_constraints':
            fit_kwargs['power_context'] = dict(users=user_arr[m_train], index=idx_all[m_train])
            fit_kwargs['power_val_context'] = dict(users=user_arr[m_val_model], index=idx_all[m_val_model],
                constraints=pooled_cfg.get('power_constraints', pooled_cfg.get('group_oof', {})))
        fit_started = time.perf_counter()
        model.fit(Xs[m_train], y_norm[m_train], feature_names=names,
                  X_val=(Xs[m_val_model] if m_val_model.any() else None),
                  y_val=(y_norm[m_val_model] if m_val_model.any() else None),
                  index=idx_all[m_train],
                  val_index=(idx_all[m_val_model] if m_val_model.any() else None), **fit_kwargs)
        timing(fold_out, "model_fit", time.perf_counter()-fit_started, model=mname)
        if hasattr(model, 'training_identity_'):
            _dump(fold_out / f'{mname}_fit_identity.json', model.training_identity_)
        if hasattr(model, 'pretraining_snapshot_'):
            _dump(fold_out / f'{mname}_pretraining_snapshot.json', model.pretraining_snapshot_)
        if hasattr(model, 'adapter_training_'):
            _dump(fold_out / f'{mname}_adapter_training.json', model.adapter_training_)
        prediction_started = time.perf_counter()
        if light_inner and pooled_cfg.get('power_development'):
            from nilm.v3_runtime.pipeline.power_development import export_predictions
            oof_prediction_rows.extend(export_predictions(model, params, Xs, data, pre,
                {'train': m_train, 'validation_model': m_val_model,
                 'validation_calibration': m_val_calibration, 'validation_policy': m_val_policy,
                 'development': m_test}))
            timing(fold_out, 'development_prediction', time.perf_counter()-prediction_started, model=mname)
            continue
        if light_inner:
            caps = np.array([pre[u]["cap"] for u in user_arr[m_test]])
            raw = model.predict(Xs[m_test], index=idx_all[m_test])
            raw = denormalize_target(np.asarray(raw).reshape(-1), caps).reshape(-1, 1)
            raw = apply_constraints(raw, data["pbus"][m_test], nonnegative=not allow_negative,
                                    sum_consistency=False)
            reference_raw = raw
            if params.get('freeze_state_decision', False):
                reference_raw = model.predict_state_power(Xs[m_test], index=idx_all[m_test])
                reference_raw = denormalize_target(reference_raw.reshape(-1), caps).reshape(-1, 1)
                reference_raw = apply_constraints(reference_raw, data['pbus'][m_test],
                    nonnegative=not allow_negative, sum_consistency=False)
            prob = (model.predict_state_probability(Xs[m_test], index=idx_all[m_test])
                    if bool(params.get("state_head_enabled", False)) and hasattr(model, "predict_state_probability")
                    else None)
            for ix, user in enumerate(user_arr[m_test]):
                oof_prediction_rows.append(dict(model=mname, user_key=user,
                    timestamp=idx_all[m_test][ix].isoformat(), truth=float(y_phys[m_test][ix, 0]),
                    raw_power=float(raw[ix, 0]), state_raw_power=float(reference_raw[ix, 0]),
                    cap=float(pre[user]["cap"]),
                    on_threshold=float(on_thr_map[user]),
                    probability=float(np.asarray(prob).reshape(-1)[ix]) if prob is not None else np.nan))
            timing(fold_out, "oof_prediction", time.perf_counter()-prediction_started, model=mname)
            continue
        state_predict = model.predict_state_power if params.get('freeze_state_decision', False) else model.predict
        state_gate_calibration_by_model[mname] = {"enabled": False}
        if (mname == "transformer" and bool(params.get("state_head_enabled", False))
                and hasattr(model, "predict_state_probability")):
            if m_val_calibration.any():
                cal_prob = model.predict_state_probability(
                    Xs[m_val_calibration], index=idx_all[m_val_calibration])
                cal_info = select_state_policy(
                    y_phys[m_val_calibration, 0], cal_prob, user_arr[m_val_calibration],
                    idx_all[m_val_calibration], on_thr_map)
                cal_threshold = cal_info["threshold"]
                model.set_state_gate_threshold(cal_threshold)
                state_gate_calibration_by_model[mname] = {
                    "enabled": True, "threshold": cal_threshold,
                    "source": "training_validation_calibration_days_only", **cal_info,
                }
            else:
                state_gate_calibration_by_model[mname] = {
                    "enabled": True,
                    "threshold": float(params.get("state_gate_threshold", 0.5)),
                    "source": "configured_fallback_no_calibration_days",
                    "n_samples": 0,
                }
                model.set_state_gate_threshold(state_gate_calibration_by_model[mname]["threshold"])

        # Shared deployment postprocessing is calibrated per training user on
        # that user's inner train/val only, then aggregated (median); held-out
        # test labels are never passed to the calibration helper.
        calibrated = []
        calibration_excluded = {}
        if m_val_calibration.any():
            for uk in train_users:
                tr_u = m_train & (user_arr == uk)
                va_u = m_val_calibration & (user_arr == uk)
                if not tr_u.any() or not va_u.any():
                    continue
                p_tr_n = state_predict(Xs[tr_u], index=idx_all[tr_u]).reshape(-1)
                p_va_n = state_predict(Xs[va_u], index=idx_all[va_u]).reshape(-1)
                cap_tr = np.array([pre[u]["cap"] for u in user_arr[tr_u]])
                cap_va = np.array([pre[u]["cap"] for u in user_arr[va_u]])
                p_tr = denormalize_target(p_tr_n, cap_tr)
                p_va = denormalize_target(p_va_n, cap_va)
                p_tr = apply_constraints(p_tr[:, None], data["pbus"][tr_u],
                                         nonnegative=not bool(base_cfg.get("preprocess", {}).get("allow_negative_power", False)),
                                         sum_consistency=False)[:, 0]
                p_va = apply_constraints(p_va[:, None], data["pbus"][va_u],
                                         nonnegative=not bool(base_cfg.get("preprocess", {}).get("allow_negative_power", False)),
                                         sum_consistency=False)[:, 0]
                info = resolve_auto_postprocess_and_decision_thr(
                    y_train=y_phys[tr_u].reshape(-1), y_val=y_phys[va_u].reshape(-1),
                    pred_val=p_va, val_index=idx_all[va_u], on_thr_w=on_thr_map[uk],
                    cfg_decision_thr_w="auto", cfg_post_min_on="auto",
                    cfg_post_fill_off="auto", pred_train=p_tr,
                    train_index=idx_all[tr_u], calibrated_model=mname,
                    pbus_mode=selected_mode)
                if info[3].get("eval_split") != "val" or info[4].get("eval_split") != "val":
                    reason = f"helper_eval_split={info[3].get('eval_split')}/{info[4].get('eval_split')}"
                    calibration_excluded[uk] = reason
                    log.warning("[%s] %s 后处理校准跳过：验证集不可用（%s），不以 train 代替 val",
                                fold_tag, uk, reason)
                    continue
                calibrated.append((uk, info[0], info[1], info[2]))
        calibration_candidates = {}
        selected_aggregation = "median"
        if calibrated:
            vals = np.asarray([x[1:] for x in calibrated], dtype=float)
            candidate_params = {
                "median": np.median(vals, axis=0),
                "mean": np.mean(vals, axis=0),
                "q25": np.quantile(vals, 0.25, axis=0),
                "q75": np.quantile(vals, 0.75, axis=0),
            }
            # Policy selection is scored on a chronological validation block not
            # used to fit model weights or generate per-user calibration choices.
            if m_val_policy.any():
                va_caps = np.asarray([pre[u]["cap"] for u in user_arr[m_val_policy]])
                va_pred_n = state_predict(Xs[m_val_policy], index=idx_all[m_val_policy]).reshape(-1)
                va_pred = denormalize_target(va_pred_n, va_caps)
                va_pred = apply_constraints(va_pred[:, None], data["pbus"][m_val_policy],
                                            nonnegative=not bool(base_cfg.get("preprocess", {}).get("allow_negative_power", False)),
                                            sum_consistency=False)[:, 0]
                for policy, params_vec in candidate_params.items():
                    dthr, min_on, fill_off = params_vec
                    ev = _postprocessed_eval(y_phys[m_val_policy], va_pred,
                                             user_arr[m_val_policy], idx_all[m_val_policy],
                                             on_thr_map, float(dthr), max(1, int(round(min_on))),
                                             max(0, int(round(fill_off))))
                    calibration_candidates[policy] = {
                        "decision_thr_w": float(dthr), "post_min_on": max(1, int(round(min_on))),
                        "post_fill_short_off": max(0, int(round(fill_off))),
                        "policy_validation_macro": ev["macro"],
                    }
                selected_aggregation = max(
                    calibration_candidates,
                    key=lambda p: (calibration_candidates[p]["policy_validation_macro"].get("f1", 0.0),
                                   calibration_candidates[p]["policy_validation_macro"].get("precision", 0.0),
                                   p == "median"))
                cal_source = "day_crossfit_calibration_and_policy_selection"
            else:
                # Too few validation days for independent selection: retain robust
                # median rather than choosing a policy on its calibration days.
                selected_aggregation = "median"
                dthr, min_on, fill_off = candidate_params["median"]
                calibration_candidates["median"] = {
                    "decision_thr_w": float(dthr),
                    "post_min_on": max(1, int(round(min_on))),
                    "post_fill_short_off": max(0, int(round(fill_off))),
                    "policy_validation_macro": None,
                    "selection_fallback": "insufficient_policy_score_days",
                }
                cal_source = "median_fallback_insufficient_policy_days"
            chosen = calibration_candidates[selected_aggregation]
            global_decision = chosen["decision_thr_w"]
            global_min_on = chosen["post_min_on"]
            global_fill_off = chosen["post_fill_short_off"]
        else:
            global_decision = float(np.median([on_thr_map[u] for u in train_users]))
            global_min_on, global_fill_off = 1, 3
            cal_source = "fallback_no_usable_validation"
        absolute_policy = {"threshold_mode": "absolute", "decision_thr_w": global_decision,
                           "post_min_on": global_min_on, "post_fill_short_off": global_fill_off}
        power_policy, relative_info = absolute_policy, {"source": "fallback_no_policy_days"}
        if not bool(pooled_cfg.get("relative_threshold_enabled", True)):
            relative_info = {"source": "disabled_by_config"}
        postprocess_calibration_by_model[mname] = {
            **power_policy,
            # For relative policies this is only a reference value; resolve per user.
            "decision_thr_w": (policy_threshold(power_policy, float(np.median([on_thr_map[u] for u in train_users])))
                               if power_policy.get("threshold_mode") == "on_thr_ratio" else global_decision),
            "relative_policy_selection": relative_info,
            "post_min_on": power_policy["post_min_on"],
            "post_fill_short_off": power_policy["post_fill_short_off"],
            "source": cal_source,
            "calibrated_users": [x[0] for x in calibrated],
            "excluded_users": calibration_excluded,
            "selection_split": "separate_training_validation_day_blocks",
            "validation_day_partitions_by_user": validation_day_partitions,
            "aggregation": selected_aggregation,
            "aggregation_candidates_validation": calibration_candidates,
            "per_user_validation_choices": {
                x[0]: {"decision_thr_w": x[1], "post_min_on": x[2], "post_fill_short_off": x[3]}
                for x in calibrated
            },
        }
        # State threshold and run-length parameters are fitted jointly above on
        # calibration days. Policy days remain independent for path comparison.
        state_power_fusion_by_model[mname] = {"alpha": 0.0, "source": "disabled_no_state_head"}
        if m_val_policy.any():
            policy_mask = m_val_policy
            sel_norm = state_predict(Xs[policy_mask], index=idx_all[policy_mask]).reshape(-1)
            sel_caps = np.asarray([pre[u]["cap"] for u in user_arr[policy_mask]])
            sel_power = denormalize_target(sel_norm, sel_caps)
            sel_power = apply_constraints(
                sel_power[:, None], data["pbus"][policy_mask],
                nonnegative=not allow_negative, sum_consistency=False)[:, 0]
            state_cal = state_gate_calibration_by_model.get(mname, {})
            sel_state_probability = None
            if (state_cal.get("enabled") and hasattr(model, "predict_state_probability")):
                sel_state_probability = model.predict_state_probability(
                    Xs[policy_mask], index=idx_all[policy_mask])
                # Validation-only soft-gating ablation. Keep alpha=0 unless it
                # gives a material macro normalized-MAE gain on policy days.
                caps_by_user = {u: float(pre[u]["cap"]) for u in np.unique(user_arr[policy_mask])}
                fusion_candidates = {}
                fusion_diagnostics = {}
                for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                    candidate_power = sel_power * (1.0 - alpha + alpha * sel_state_probability)
                    fusion_diagnostics[str(alpha)] = power_diagnostics(
                        y_phys[policy_mask, 0], candidate_power, user_arr[policy_mask],
                        caps_by_user, on_thr_map)
                    fusion_candidates[str(alpha)] = _macro_power_validation_metrics(
                        y_phys[policy_mask, 0], candidate_power, user_arr[policy_mask], caps_by_user)
                safe_alphas = [float(k) for k in fusion_candidates
                               if k == "0.0" or fusion_is_safe(fusion_diagnostics["0.0"], fusion_diagnostics[k])]
                best_alpha = max(safe_alphas,
                                 key=lambda a: (-fusion_candidates[str(a)]["macro_relative_mae"], -a))
                raw_error = fusion_candidates["0.0"]["macro_relative_mae"]
                best_error = fusion_candidates[str(best_alpha)]["macro_relative_mae"]
                if best_alpha > 0 and best_error > raw_error * 0.98:
                    best_alpha = 0.0
                state_power_fusion_by_model[mname] = {
                    "alpha": float(best_alpha),
                    "source": "training_validation_policy_days_only",
                    "selection_metric": "user_macro_mae_normalized_by_bus_cap",
                    "minimum_relative_improvement": 0.02,
                    "candidate_metrics": fusion_candidates,
                    "candidate_per_user_power_diagnostics": fusion_diagnostics,
                    "safe_alphas": safe_alphas,
                    "per_user_band_guard": {"relative_tolerance": .10, "cap_normalized_slack": .001},
                }
            deployed_power = (sel_power if sel_state_probability is None else
                              sel_power * (1.0 - state_power_fusion_by_model[mname]["alpha"] +
                                           state_power_fusion_by_model[mname]["alpha"] * sel_state_probability))
            # The deployed power can be state-fused. Select the relative policy
            # against exactly that power, not the pre-fusion regression output.
            if bool(pooled_cfg.get("relative_threshold_enabled", True)):
                power_policy, relative_info = _select_relative_power_policy(
                    y_phys[policy_mask], deployed_power, user_arr[policy_mask], idx_all[policy_mask],
                    on_thr_map, absolute_policy,
                    ratios=pooled_cfg.get("relative_threshold_ratios", [0.5, 0.8, 1.0, 1.5, 2.0]))
                relative_info["prediction_variant"] = "deployed_power_after_state_fusion"
                pp = postprocess_calibration_by_model[mname]
                pp.update(power_policy)
                if power_policy.get("threshold_mode") == "on_thr_ratio":
                    pp["decision_thr_w"] = policy_threshold(
                        power_policy, float(np.median([on_thr_map[u] for u in train_users])))
                pp["relative_policy_selection"] = relative_info
            caps_by_user = {u: float(pre[u]["cap"]) for u in np.unique(user_arr[policy_mask])}
            power_metrics = _macro_power_validation_metrics(
                y_phys[policy_mask, 0], deployed_power, user_arr[policy_mask], caps_by_user)
            pp = postprocess_calibration_by_model[mname]
            power_event_eval = _postprocessed_eval(
                y_phys[policy_mask], deployed_power, user_arr[policy_mask],
                idx_all[policy_mask], on_thr_map, pp,
                pp["post_min_on"], pp["post_fill_short_off"])
            state_event_eval = None
            if sel_state_probability is not None:
                state_thr = float(state_cal["threshold"])
                state_event_eval = _postprocessed_eval(
                    y_phys[policy_mask], sel_state_probability, user_arr[policy_mask],
                    idx_all[policy_mask], on_thr_map, state_thr,
                    int(state_cal.get("post_min_on", 1)),
                    int(state_cal.get("post_fill_short_off", 0)))
            if bool(pooled_cfg.get("state_path_selection_enabled", True)):
                state_path, path_info = _select_deployment_state_path(power_event_eval, state_event_eval)
            else:
                state_path = "state_head" if state_event_eval is not None else "power"
                path_info = {"reason": "disabled_by_config_legacy_preference"}
            state_cal["deployment_state_path"] = state_path
            state_cal["deployment_state_path_selection"] = path_info
            event_eval = state_event_eval if state_path == "state_head" else power_event_eval
            event_f1 = float(event_eval["macro"].get("f1", 0.0))
            event_source = "state_head_postprocessed" if state_path == "state_head" else "power_regression_postprocessed"
            power_metrics.update({"event_f1": event_f1, "event_f1_source": event_source,
                                  "macro_mae_w": float(np.mean([
                                      np.mean(np.abs(deployed_power[user_arr[policy_mask] == u] -
                                                     y_phys[policy_mask, 0][user_arr[policy_mask] == u]))
                                      for u in np.unique(user_arr[policy_mask])])),
                                  "source": "training_validation_policy_days_only"})
            model_selection_validation[mname] = power_metrics
        if "deployment_state_path" not in state_gate_calibration_by_model[mname]:
            legacy_head = (not bool(pooled_cfg.get("state_path_selection_enabled", True))
                           and state_gate_calibration_by_model[mname].get("enabled", False))
            state_gate_calibration_by_model[mname].update({
                "deployment_state_path": "state_head" if legacy_head else "power",
                "deployment_state_path_selection": {"reason": "no_policy_days_fallback"},
            })
        if frozen is not None:
            chosen = frozen["state_by_model"][mname]["policy"]
            # OOF policies run on RAW signal power/probabilities; fusion is disabled to match cache.
            state_power_fusion_by_model[mname] = {"alpha": 0.0, "source": "frozen_inner_group_oof"}
            state_gate_calibration_by_model[mname].update({
                "source": "frozen_inner_group_oof",
                "deployment_state_path": chosen["path"],
                "deployment_state_path_selection": {"source": "actual_inner_group_refits",
                    "training_users": frozen["training_users"],
                    "oof_rank": frozen["state_by_model"][mname]["rank"]}})
            if chosen["path"] == "state_head":
                state_gate_calibration_by_model[mname].update(threshold=chosen["threshold"],
                    post_min_on=chosen["post_min_on"], post_fill_short_off=chosen["post_fill_short_off"])
            else:
                postprocess_calibration_by_model[mname].update(threshold_mode=chosen["threshold_mode"],
                    decision_thr_ratio=chosen["threshold"], decision_thr_w=chosen["threshold"],
                    post_min_on=chosen["post_min_on"],
                    post_fill_short_off=chosen["post_fill_short_off"], source="frozen_inner_group_oof")
        model.save(fold_out / "models" / f"{mname}.pkl")
        if hasattr(model, 'adapter_training_'):
            _dump(fold_out / 'models' / f'{mname}_adapter_training.json', model.adapter_training_)
        results_by_split[mname] = {}
        postprocessed_results_by_split[mname] = {}
        for split, m in (("train", m_train), ("val", m_val), ("test", m_test)):
            if m.sum() == 0:
                continue
            y_hat_norm = model.predict(Xs[m], index=idx_all[m])
            # 还原物理域：逐样本 cap
            caps = np.array([pre[uk]["cap"] for uk in user_arr[m]])
            y_hat_phys = denormalize_target(y_hat_norm[:, 0], caps)[:, None] \
                if y_hat_norm.ndim == 2 else denormalize_target(y_hat_norm, caps)[:, None]
            y_hat_phys = apply_constraints(y_hat_phys, data["pbus"][m],
                                           nonnegative=not allow_negative,
                                           sum_consistency=False)
            reference_phys = y_hat_phys
            if params.get('freeze_state_decision', False):
                reference_norm = model.predict_state_power(Xs[m], index=idx_all[m]).reshape(-1)
                reference_phys = denormalize_target(reference_norm, caps).reshape(-1, 1)
                reference_phys = apply_constraints(reference_phys, data['pbus'][m],
                    nonnegative=not allow_negative, sum_consistency=False)
            state_probability = None
            state_cal = state_gate_calibration_by_model.get(mname, {})
            if state_cal.get("enabled") and hasattr(model, "predict_state_probability"):
                state_probability = model.predict_state_probability(Xs[m], index=idx_all[m])
                state_decision = state_probability >= float(state_cal["threshold"])
                for uk in sorted(set(user_arr[m].tolist())):
                    ux = np.flatnonzero(user_arr[m] == uk)
                    state_metrics = _binary_state_metrics(
                        y_phys[m][ux, 0], state_decision[ux], on_thr_map[uk])
                    state_head_rows.append({"fold": fold_tag, "model": mname,
                                            "split": split, "user_key": uk,
                                            **state_metrics,
                                            "state_probability_threshold": state_cal["threshold"]})
                state_post = _postprocessed_eval(
                    y_phys[m], state_probability, user_arr[m], idx_all[m], on_thr_map,
                    float(state_cal["threshold"]), int(state_cal.get("post_min_on", 1)),
                    int(state_cal.get("post_fill_short_off", 3)))
                for uk, vals in state_post["per_user"].items():
                    state_head_post_rows.append({"fold": fold_tag, "model": mname,
                                                 "split": split, "user_key": uk,
                                                 **vals,
                                                 "state_probability_threshold": state_cal["threshold"],
                                                 "post_min_on": state_cal.get("post_min_on", 1),
                                                 "post_fill_short_off": state_cal.get("post_fill_short_off", 3)})
            if split == "test" and pooled_cfg.get("export_oof_predictions", False):
                for ix, user in enumerate(user_arr[m]):
                    oof_prediction_rows.append(dict(model=mname, user_key=user,
                        timestamp=idx_all[m][ix].isoformat(), truth=float(y_phys[m][ix, 0]),
                        raw_power=float(y_hat_phys[ix, 0]), state_raw_power=float(reference_phys[ix, 0]),
                        cap=float(pre[user]["cap"]),
                        on_threshold=float(on_thr_map[user]),
                        probability=float(state_probability[ix]) if state_probability is not None else np.nan))
            if frozen is not None:
                policy = frozen["power_by_model"][mname]
                corrected = apply_power_calibration(y_hat_phys[:, 0], caps, policy)
                ce = _eval_per_user(y_phys[m], corrected[:, None], user_arr[m], on_thr_map,
                                    ["mae", "rmse", "r2", "sae"])
                for user, vals in ce["per_user"].items():
                    calibrated_power_rows.append(dict(fold=fold_tag, model=mname, split=split,
                        user_key=user, variant="oof_calibrated_power",
                        **{k: v["macro"] for k,v in vals.items()},
                        relative_mae=vals["mae"]["macro"]/float(pre[user]["cap"]),
                        gain=policy["gain"], offset_cap=policy["offset_cap"]))
            fusion_info = state_power_fusion_by_model.get(mname, {})
            fusion_alpha = float(fusion_info.get("alpha", 0.0))
            deployed_power = y_hat_phys.copy()
            if state_probability is not None and fusion_alpha > 0:
                deployed_power[:, 0] *= (1.0 - fusion_alpha + fusion_alpha * state_probability)
            if foundation_export and split == 'test':
                final_power = corrected if frozen is not None else deployed_power[:, 0]
                for ix, user in enumerate(user_arr[m]):
                    foundation_power_rows.append(dict(model=mname,user_key=user,
                        timestamp=idx_all[m][ix].isoformat(),truth=float(y_phys[m][ix,0]),
                        raw_power=float(y_hat_phys[ix,0]),deployed_power=float(final_power[ix]),
                        cap=float(pre[user]['cap']),on_threshold=float(on_thr_map[user])))
            for variant, variant_power in (("raw_regression", y_hat_phys),
                                           ("state_probability_soft_fusion", deployed_power)):
                v_eval = _eval_per_user(y_phys[m], variant_power, user_arr[m], on_thr_map,
                                        [x for x in metric_names if x in {"mae", "rmse", "r2", "sae"}])
                for uk, vals in v_eval["per_user"].items():
                    fusion_metric_rows.append({"fold": fold_tag, "model": mname, "split": split,
                                               "variant": variant, "user_key": uk,
                                               "fusion_alpha": fusion_alpha if variant != "raw_regression" else 0.0,
                                               **{k: v["macro"] for k, v in vals.items()}})
            ev = _eval_per_user(y_phys[m], y_hat_phys, user_arr[m], on_thr_map, metric_names)
            results_by_split[mname][split] = ev["pooled_macro"]
            pp = postprocess_calibration_by_model[mname]
            state_power = reference_phys if params.get('freeze_state_decision', False) else deployed_power
            pp_ev = _postprocessed_eval(y_phys[m], state_power[:, 0], user_arr[m], idx_all[m],
                                        on_thr_map, pp,
                                        pp["post_min_on"], pp["post_fill_short_off"])
            postprocessed_results_by_split[mname][split] = pp_ev["macro"]
            for uk, vals in pp_ev["per_user"].items():
                postprocessed_rows.append({"fold": fold_tag, "model": mname, "split": split,
                                           "user_key": uk, **vals,
                                           "decision_thr_w": policy_threshold(pp, on_thr_map[uk]),
                                           "threshold_mode": pp.get("threshold_mode", "absolute"),
                                           "post_min_on": pp["post_min_on"],
                                           "post_fill_short_off": pp["post_fill_short_off"]})
            path = state_cal.get("deployment_state_path", "power")
            selected_ev = state_post if path == "state_head" and state_probability is not None else pp_ev
            for uk, vals in selected_ev["per_user"].items():
                use_prior = bool(pre[uk].get("cap_diagnostics", {}).get("fallback_used"))
                user_path = path
                if use_prior:
                    if not time_prior.get("available"):
                        raise PooledTaskError(Status.FAILED, "bus cap 无效且训练状态先验不可用")
                    ux = np.flatnonzero(user_arr[m] == uk)
                    prior_prob = time_prior_probability(time_prior, idx_all[m][ux])
                    prior_state = postprocess_contiguous(prior_prob, idx_all[m][ux],
                                                         time_prior["threshold"], 1, 0)
                    vals = _binary_state_metrics(y_phys[m][ux], prior_state, on_thr_map[uk])
                    user_path = "time_prior_bus_unavailable"
                deployed_state_rows.append({"fold": fold_tag, "model": mname, "split": split,
                                            "user_key": uk, "state_path": user_path, **vals,
                                            "on_thr_w": on_thr_map[uk],
                                            "decision_thr_w": policy_threshold(pp, on_thr_map[uk]),
                                            "state_probability_threshold": (time_prior["threshold"] if use_prior else state_cal.get("threshold") if path == "state_head" else None),
                                            "post_min_on": (1 if use_prior else state_cal.get("post_min_on") if path == "state_head" else pp["post_min_on"]),
                                            "post_fill_short_off": (0 if use_prior else state_cal.get("post_fill_short_off") if path == "state_head" else pp["post_fill_short_off"])})
                if split == 'test' and (record_state_reference or foundation_export):
                    ux = np.flatnonzero(user_arr[m] == uk)
                    if use_prior:
                        point_state = prior_state
                    elif path == 'state_head' and state_probability is not None:
                        point_state = postprocess_contiguous(state_probability[ux], idx_all[m][ux],
                            state_cal['threshold'], state_cal['post_min_on'], state_cal['post_fill_short_off'])
                    else:
                        point_state = postprocess_contiguous(state_power[ux, 0], idx_all[m][ux],
                            policy_threshold(pp, on_thr_map[uk]), pp['post_min_on'], pp['post_fill_short_off'])
                    if foundation_export:
                        from nilm.v3_runtime.postprocess.state import state_probability as power_state_probability
                        point_probability = (prior_prob if use_prior else state_probability[ux]
                            if path == 'state_head' and state_probability is not None
                            else power_state_probability(state_power[ux,0],policy_threshold(pp,on_thr_map[uk])))
                        for j, ix in enumerate(ux):
                            foundation_state_rows.append(dict(model=mname,user_key=uk,
                                timestamp=idx_all[m][ix].isoformat(),pred_state=int(point_state[j]),
                                pred_prob=float(point_probability[j]),state_power=float(state_power[ix,0]),
                                state_path=user_path))
                    for j, ix in enumerate(ux):
                        state_reference_rows.append(dict(model=mname, user_key=uk,
                            timestamp=idx_all[m][ix].isoformat(),
                            reference_power=float(state_power[ix, 0]),
                            optimized_power=float(y_hat_phys[ix, 0]), pred_state=int(point_state[j])))
            for uk in sorted(set(user_arr[m].tolist())):
                row = {"fold": fold_tag, "model": mname, "split": split, "user_key": uk}
                for mn in metric_names:
                    row[mn] = ev["per_user"][uk][mn]["macro"]
                per_user_rows.append(row)
            # 日级（物理域，按用户 on_thr 的能力口径近似：用各用户 on_thr 的中位仅作日级诊断，
            # 精确 F1 以 per_user_rows 为准）
            try:
                for uk in sorted(set(user_arr[m].tolist())):
                    ux = np.flatnonzero(user_arr[m] == uk)
                    daily = evaluate_daily(y_phys[m][ux], y_hat_phys[ux], idx_all[m][ux], metric_names,
                                           on_thr_w=on_thr_map[uk])
                    daily.insert(0, "user_key", uk)
                    daily.insert(0, "split", split)
                    daily.insert(0, "model", mname)
                    daily.insert(0, "fold", fold_tag)
                    daily_rows.append(daily)
            except Exception as e:
                log.warning("日级评估跳过: %s", e)
            # User × target-power-band diagnostics. Bands are defined relative to
            # the user's bus-derived cap; test labels are used only to describe
            # errors, never to fit or select the model/calibration.
            for uk in sorted(set(user_arr[m].tolist())):
                ux = np.flatnonzero(user_arr[m] == uk)
                yt_u = y_phys[m][ux].reshape(-1)
                yp_u = y_hat_phys[ux].reshape(-1)
                cap_u = max(float(pre[uk]["cap"]), 1e-9)
                # Power bands must be disjoint even when on_thr exceeds a cap fraction.
                on_u = float(on_thr_map[uk])
                bounds = [("off", -np.inf, on_u),
                          ("low", on_u, max(on_u, 0.1 * cap_u)),
                          ("mid", max(on_u, 0.1 * cap_u), max(on_u, 0.25 * cap_u)),
                          ("high", max(on_u, 0.25 * cap_u), max(on_u, 0.5 * cap_u)),
                          ("peak", max(on_u, 0.5 * cap_u), np.inf)]
                for band, lo, hi in bounds:
                    bm = (yt_u >= lo) & (yt_u < hi)
                    if not bm.any():
                        continue
                    err = yp_u[bm] - yt_u[bm]
                    power_bin_rows.append({"fold": fold_tag, "model": mname,
                                           "split": split, "user_key": uk,
                                           "target_power_band": band, "n_points": int(bm.sum()),
                                           "true_mean_w": float(np.mean(yt_u[bm])),
                                           "pred_mean_w": float(np.mean(yp_u[bm])),
                                           "mae_w": float(np.mean(np.abs(err))),
                                           "bias_w": float(np.mean(err)),
                                           "rmse_w": float(np.sqrt(np.mean(err ** 2))),
                                           "cap_w": cap_u})
            log.info("[%s] %s %s pooled_macro F1=%.4f R2=%.4f",
                     fold_tag, mname, split,
                     ev["pooled_macro"].get("f1", {}).get("macro", float("nan")),
                     ev["pooled_macro"].get("r2", {}).get("macro", float("nan")))

        timing(fold_out, "diagnostics_and_predictions", time.perf_counter()-prediction_started, model=mname)
    output_started = time.perf_counter()
    if light_inner:
        development = bool(pooled_cfg.get('power_development'))
        pd.DataFrame(oof_prediction_rows).to_csv(fold_out/('development_predictions.csv' if development else 'oof_predictions.csv'), index=False)
        if development:
            _dump(fold_out/'development_scope.json', dict(evaluation_scope='development', power_release_status='research_only'))
        _dump(fold_out/"meta.json", dict(train_users=train_users, test_users=test_users,
            inner_lightweight=True, evaluation_scope='development' if development else 'inner_oof',
            power_release_status='research_only' if development else 'inner_cache', feature_names=names,
            caps={u: float(pre[u]['cap']) for u in train_users+test_users},
            split_days_by_user=day_assign, validation_day_partitions=validation_day_partitions,
            power_level_split=power_level_audit, split_strategy_effective_by_train_user=strategies,
            training_models=base_cfg.get('models', []), provenance=version))
        (fold_out/DONE_MARKER).write_text("complete", encoding="utf-8")
        timing(fold_out, "output_write", time.perf_counter()-output_started)
        return {"inner_lightweight": True}
    if oof_prediction_rows:
        pd.DataFrame(oof_prediction_rows).to_csv(fold_out/"oof_predictions.csv", index=False)
    if calibrated_power_rows:
        pd.DataFrame(calibrated_power_rows).to_csv(fold_out/"metrics_calibrated_power_by_user.csv", index=False)
    # 落盘
    split_rows = []
    for mname, by in results_by_split.items():
        for split, mm in by.items():
            row = {"fold": fold_tag, "model": mname, "split": split}
            for mn in metric_names:
                row[mn] = mm[mn]["macro"]
            split_rows.append(row)
    pd.DataFrame(split_rows).to_csv(fold_out / "metrics_by_split.csv", index=False, encoding="utf-8")
    pd.DataFrame(per_user_rows).to_csv(fold_out / "metrics_by_user.csv", index=False, encoding="utf-8")
    pd.DataFrame(power_bin_rows).to_csv(
        fold_out / "metrics_by_power_band.csv", index=False, encoding="utf-8")
    pd.DataFrame(postprocessed_rows).to_csv(
        fold_out / "metrics_postprocessed_by_user.csv", index=False, encoding="utf-8")
    pd.DataFrame(state_head_rows).to_csv(
        fold_out / "metrics_state_head_by_user.csv", index=False, encoding="utf-8")
    pd.DataFrame(state_head_post_rows).to_csv(
        fold_out / "metrics_state_head_postprocessed_by_user.csv", index=False, encoding="utf-8")
    pd.DataFrame(deployed_state_rows).to_csv(
        fold_out / "metrics_deployed_state_by_user.csv", index=False, encoding="utf-8")
    pd.DataFrame(fusion_metric_rows).to_csv(
        fold_out / "metrics_power_fusion_by_user.csv", index=False, encoding="utf-8")
    pp_split_rows = [{"fold": fold_tag, "model": mname, "split": split, **vals}
                     for mname, by in postprocessed_results_by_split.items()
                     for split, vals in by.items()]
    pd.DataFrame(pp_split_rows).to_csv(
        fold_out / "metrics_postprocessed_by_split.csv", index=False, encoding="utf-8")
    if daily_rows:
        pd.concat(daily_rows, ignore_index=True).to_csv(
            fold_out / "metrics_daily.csv", index=False, encoding="utf-8")
    if state_reference_rows:
        pd.DataFrame(state_reference_rows).to_csv(fold_out/'state_reference_predictions.csv', index=False)
    selection_cfg = pooled_cfg.get("model_selection") or {}
    selected_model, model_selection_decision = _select_model_by_validation(
        model_selection_validation,
        power_mae_tolerance=float(selection_cfg.get("power_mae_tolerance", 0.10)))
    model_selection_decision["selection_source"] = "training_validation_policy_days_only"
    if selected_model is None:
        selected_model = (base_cfg.get("models") or [{"name": "ridge"}])[0]["name"]
    if frozen is not None:
        selected_model = frozen["selected_state_model"]
        model_selection_decision = {"selection_source": "actual_inner_group_refits",
                                    "state_model": selected_model,
                                    "power_model": frozen["selected_power_model"]}
    config_snapshot = {
        "seed": base_cfg.get("seed"),
        "models": base_cfg.get("models", []),
        "pooled": base_cfg.get("pooled", {}),
        "dataset": base_cfg.get("dataset", {}),
        "preprocess": base_cfg.get("preprocess", {}),
        "features": base_cfg.get("features", {}),
    }
    config_json = json.dumps(config_snapshot, sort_keys=True, ensure_ascii=False, default=str)
    train_sample_count_by_user = {
        uk: int(np.sum(m_train & (user_arr == uk))) for uk in train_users
    }
    _dump(fold_out / "meta.json", {
        "provenance": version,
        "fold": fold_tag, "train_users": train_users, "test_users": test_users,
        "config_sha256": hashlib.sha256(config_json.encode("utf-8")).hexdigest(),
        "training_config_snapshot": config_snapshot,
        "state_reference_by_model": {spec['name']: ('pre_adapter_shared_encoder_reference_heads'
            if spec.get('params', {}).get('freeze_state_decision', False) else 'legacy')
            for spec in base_cfg.get('models', [])},
        "train_sample_count_by_user": train_sample_count_by_user,
        "training_weight_summary_by_model": training_weight_summary_by_model,
        "state_gate_calibration_by_model": state_gate_calibration_by_model,
        "model_selection_validation": model_selection_validation,
        "model_selection_validation_scope": ("reference_state_diagnostics_not_power_selection" if record_state_reference
            else "legacy_in_user_diagnostics_not_used_for_frozen_selection" if frozen else "training_validation_policy_days"),
        "model_selection_decision": model_selection_decision,
        "selected_model_by_validation": selected_model,
        "selected_power_model_by_validation": frozen["selected_power_model"] if frozen else selected_model,
        "group_oof_policy": frozen,
        "state_power_fusion_by_model": state_power_fusion_by_model,
        "feature_names": names, "scale_cols": scale_cols, "scaler": scaler.state(),
        "pbus_mode_configured_by_user": {uk: pre[uk].get("pbus_mode_configured") for uk in pre},
        "infer_model_configured_by_user": {uk: pre[uk].get("infer_model_configured") for uk in pre},
        "pbus_mode_requested": requested_mode, "pbus_mode_selected": selected_mode,
        "pbus_mode_auto_validation": pbus_auto_validation,
        "split_strategy_configured_by_user": {uk: pre[uk].get("split_strategy_configured") for uk in pre},
        "split_strategy_effective_by_train_user": strategies,
        "split_days_by_user": day_assign,
        "power_level_split": power_level_audit,
        "val_ratio": val_ratio,
        "postprocess_validation_calibration_by_model": postprocess_calibration_by_model,
        "single_user_postprocess_configured_by_user": {
            uk: pre[uk].get("postprocess_configured") for uk in pre
        },
        "metrics_postprocessed_by_split": postprocessed_results_by_split,
        "models": [s["name"] for s in base_cfg.get("models", [])],
        "target_col": (base_cfg.get("pooled") or {}).get("target_col"),
        "target_semantic": next((d.get("target_semantic") for d in pre.values()
                                  if d.get("target_semantic")), None),
        "model_target_key": next((d.get("target_semantic") for d in pre.values()
                                   if d.get("target_semantic")), None)
                            or (base_cfg.get("pooled") or {}).get("target_col") or "p1",
        "target_col_by_user": {uk: d.get("target_col_spec") for uk, d in pre.items()},
        "target_cols_by_user": {uk: d.get("target_cols", []) for uk, d in pre.items()},
        "target_component_count_by_user": {
            uk: int(d.get("target_component_count", 1)) for uk, d in pre.items()
        },
        "signal_training_excluded_users": excluded_signal_users,
        "effective_signal_train_samples_by_user": {u: int(np.sum(m_train & (user_arr == u))) for u in train_users},
        "cap_quantile": float((base_cfg.get("pooled") or {}).get("cap_quantile", 0.95)),
        "caps": {uk: pre[uk]["cap"] for uk in pre},
        "time_filter_audit_by_user": {uk: pre[uk].get("time_filter_audit") for uk in pre},
        "cap_diagnostics_by_user": {uk: pre[uk].get("cap_diagnostics") for uk in pre},
        "bus_source_diagnostics_by_user": {uk: pre[uk].get("bus_source_diagnostics") for uk in pre},
        "bus_source_policy": pooled_cfg.get("bus_source_policy", "audit"),
        "bus_fallback_policy": bus_fallback_policy,
        "on_thr_map": on_thr_map,
        "pt_ct_map": {uk: {"pt_ratio": pre[uk].get("pt_ratio", 1.0),
                           "ct_ratio": pre[uk].get("ct_ratio", 1.0),
                           "branch_scale": pre[uk].get("branch_scale", 1.0)} for uk in pre},
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    })
    if foundation_export:
        from nilm.v3_runtime.pipeline.power_foundation import export_inputs
        export_inputs(fold_out,data,Xs,m_train,m_test,foundation_state_rows,foundation_power_rows,
            selected_model,frozen['selected_power_model'] if frozen else selected_model,pooled_cfg['site_groups'])
    (fold_out / DONE_MARKER).write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
    timing(fold_out, "output_write", time.perf_counter()-output_started)
    return {"results_by_split": results_by_split, "per_user_rows": per_user_rows,
            "postprocessed_rows": postprocessed_rows,
            "deployed_state_rows": deployed_state_rows,
            "state_head_rows": state_head_rows, "state_head_post_rows": state_head_post_rows,
            "selected_model_by_validation": selected_model,
            "calibrated_power_rows": calibrated_power_rows,
            "selected_power_model_by_validation": frozen["selected_power_model"] if frozen else selected_model,
            "scaler": scaler, "feature_names": names}


def run_pooled_train(user_keys: list[str], scans: dict, user_cfgs: dict,
                     base_cfg: dict, output_root: str | Path,
                     target_col: str | None = None, loo: bool = False) -> PooledResult:
    """池化训练：多用户拼接 -> 全局 Scaler -> 通用模型。loo=True 时做 LOUO。"""
    out_root = Path(output_root)
    if loo:
        auto_users = [uk for uk in user_keys if str(user_cfgs.get(uk, {}).get("on_thr_w", "")).strip().lower() == "auto"]
        if auto_users:
            return PooledResult(Status.FAILED, "LOO 严禁从留出用户标签估计 on_thr_w；请为以下用户提供部署时已知的数值阈值: " + ", ".join(auto_users))
    tc = target_col or (base_cfg.get("pooled") or {}).get("target_col") or "p1"
    pooled_cfg = base_cfg.get("pooled") or {}
    expected_semantic = pooled_cfg.get("target_semantic")
    per_user_specs = {uk: (user_cfgs.get(uk, {}).get("target_col") or tc) for uk in user_keys}
    per_user_semantics = {
        uk: (user_cfgs.get(uk, {}).get("target_semantic") or expected_semantic)
        for uk in user_keys
    }
    configured_semantics = {str(v).strip() for v in per_user_semantics.values() if v is not None}
    semantic_mode = bool(configured_semantics)
    if semantic_mode:
        missing_semantics = [uk for uk, value in per_user_semantics.items() if value is None]
        if missing_semantics:
            return PooledResult(Status.FAILED,
                                "target_semantic 已启用，但以下用户未配置规范语义：" + ", ".join(missing_semantics))
        if len(configured_semantics) != 1:
            return PooledResult(Status.FAILED,
                                f"池内 target_semantic 不一致：{sorted(configured_semantics)}")
        semantic = next(iter(configured_semantics))
        if (Path(semantic).name != semantic or "/" in semantic or "\\" in semantic
                or semantic in {".", ".."}):
            return PooledResult(Status.FAILED, "target_semantic 必须是安全的单级目录标识（不可含路径分隔符）")
        keep, skip = list(user_keys), []
        output_key = semantic
    else:
        # 向后兼容旧行为：无规范语义时只训练与任务级 target_col 一致的用户。
        keep, skip = [], []
        for uk in user_keys:
            u_tc = user_cfgs.get(uk, {}).get("target_col")
            if u_tc is None or str(u_tc).replace(" ", "").lower() == str(tc).replace(" ", "").lower():
                keep.append(uk)
            else:
                skip.append(uk)
        semantic = None
        output_key = tc
    version = provenance("V3", pooled_package_version, "loo" if loo else "train",
                         [s["name"] for s in base_cfg.get("models", [])])
    cache_root = (base_cfg.get("pooled") or {}).get("fold_cache_root")
    out = Path(cache_root) if cache_root else _new_outdir(out_root, output_key, "train")
    out.mkdir(parents=True, exist_ok=True)
    try:
        _dump(out / "version.json", version)
        if skip:
            log.warning("target_col=%s 分组：跳过 %s（未启用共同 target_semantic 或 target_col 不匹配）", tc, skip)
        if len(keep) < 2 and not loo:
            # 非 LOO 允许单用户池（退化为单用户训练的池化封装），但告警
            log.warning("池内仅 %d 个用户，通用模型泛化存疑", len(keep))
        if not keep:
            raise PooledTaskError(Status.FAILED, f"无与 target_col={tc} 匹配的用户")

        pre: dict[str, dict] = {}
        for uk in keep:
            pre[uk] = _load_user_preprocessed(uk, scans[uk], user_cfgs[uk], base_cfg,
                                              target_col_override=per_user_specs[uk], need_branch=True, stage="train")
            pre[uk]["target_semantic"] = semantic
            log.info("[%s] cap=%.1f on_thr=%.1f n=%d", uk, pre[uk]["cap"],
                     pre[uk]["on_thr_w"], len(pre[uk]["feat"]))

        if pooled_cfg.get('power_development'):
            from nilm.v3_runtime.pipeline.power_development import run_development
            result = run_development(pre, keep, base_cfg, out, _train_one_fold, version)
            return PooledResult(Status.OK, 'Research execution completed; NOT acceptance', str(out), metrics=result)
        if loo:
            site_map = pooled_cfg.get("site_groups")
            if site_map:
                folds = [(tr, held, "loo_site_"+group) for tr, held, group in group_folds(
                    keep, site_map, pooled_cfg.get("site_groups_confirmed", False))]
            else:
                if (pooled_cfg.get("group_oof") or {}).get("enabled"):
                    raise ValueError("group OOF requires explicit confirmed site mapping")
                folds = [(tr, [held], "loo_hold_"+held) for tr, held in louo_folds(keep)]
            louo_rows: list[dict] = []
            louo_postprocessed_rows: list[dict] = []
            louo_deployed_rows: list[dict] = []
            selected_state_rows: list[dict] = []
            selected_power_rows = []
            louo_state_rows: list[dict] = []
            louo_state_post_rows: list[dict] = []
            for train_users, held_users, tag in folds:
                res = _train_one_fold(pre, train_users, held_users, base_cfg, out, tag, version)
                selected_power_rows.extend(row for row in res.get("calibrated_power_rows", [])
                    if row["split"] == "test" and row["model"] == res["selected_power_model_by_validation"])
                selected_state_rows.extend(row for row in res["deployed_state_rows"]
                                           if row["split"] == "test" and
                                           row["model"] == res["selected_model_by_validation"])
                for row in res["per_user_rows"]:
                    if row["split"] == "test":
                        louo_rows.append(row)
                for row in res["postprocessed_rows"]:
                    if row["split"] == "test":
                        louo_postprocessed_rows.append(row)
                for key, dst in (("deployed_state_rows", louo_deployed_rows),
                                 ("state_head_rows", louo_state_rows),
                                 ("state_head_post_rows", louo_state_post_rows)):
                    dst.extend(row for row in res[key] if row["split"] == "test")
            state_columns = ["fold", "model", "split", "user_key", "f1", "precision", "recall",
                             "accuracy", "tp", "fp", "fn", "tn", "state_probability_threshold"]
            pd.DataFrame(louo_deployed_rows).to_csv(out / "louo_deployed_state_summary.csv", index=False)
            pd.DataFrame(louo_state_rows, columns=state_columns).to_csv(out / "louo_state_head_summary.csv", index=False)
            pd.DataFrame(louo_state_post_rows, columns=state_columns + ["post_min_on", "post_fill_short_off"]).to_csv(
                out / "louo_state_head_postprocessed_summary.csv", index=False)
            louo_df = pd.DataFrame(louo_rows)
            louo_post_df = pd.DataFrame(louo_postprocessed_rows)
            louo_df.to_csv(out / "louo_summary.csv", index=False, encoding="utf-8")
            louo_post_df.to_csv(out / "louo_postprocessed_summary.csv", index=False, encoding="utf-8")
            # 汇总：原始功率阈值口径与部署后处理状态口径分别汇总。
            summary = {}
            post_summary = {}
            if not louo_post_df.empty:
                for mname, g in louo_post_df.groupby("model"):
                    post_summary[mname] = {
                        "f1_mean": float(g["f1"].mean()),
                        "f1_min": float(g["f1"].min()),
                        "precision_mean": float(g["precision"].mean()),
                        "recall_mean": float(g["recall"].mean()),
                        "fp_sum": int(g["fp"].sum()), "fn_sum": int(g["fn"].sum()),
                        "n_users": int(g["user_key"].nunique()),
                    }
            _dump(out / "louo_postprocessed_summary.json", post_summary)
            if not louo_df.empty:
                for mname, g in louo_df.groupby("model"):
                    summary[mname] = {
                        "f1_mean": float(g["f1"].mean()) if "f1" in g else None,
                        "f1_min": float(g["f1"].min()) if "f1" in g else None,
                        "r2_mean": float(g["r2"].mean()) if "r2" in g else None,
                        "n_users": int(g["user_key"].nunique()),
                    }
            _dump(out / "louo_summary.json", summary)
            group_cfg = pooled_cfg.get("group_oof") or {}
            acceptance = evaluate_state_acceptance(pd.DataFrame(selected_state_rows), keep,
                threshold=float(group_cfg.get("state_f1_target", .8)))
            if group_cfg.get("enabled"):
                pd.DataFrame(selected_power_rows).to_csv(out/"louo_selected_calibrated_power.csv", index=False)
                _dump(out/"separate_acceptance.json", separate_acceptance(
                    selected_state_rows, selected_power_rows, keep, group_cfg))
            _dump(out / "loo_state_acceptance.json", acceptance)
            log.info("LOUO 逐户 F1 > %s 验收: %s", acceptance["threshold_exclusive"], acceptance["passed"])
            log.info("LOUO 汇总: %s", summary)
            return PooledResult(Status.OK, f"loo folds={len(folds)}", str(out),
                                metrics={"raw": summary, "postprocessed": post_summary,
                                         "state_acceptance": acceptance})
        else:
            res = _train_one_fold(pre, keep, [], base_cfg, out, "", version)
            # 非 LOO 时 test 为空（train/val 切分），best 模型按 val F1 选
            return PooledResult(Status.OK, f"users={len(keep)}", str(out),
                                metrics=res["results_by_split"])
    except PooledTaskError as e:
        log.error("pooled train %s: %s", e.status, e)
        return PooledResult(e.status, str(e), str(out))
    except Exception as e:  # noqa: BLE001
        log.error("pooled train 未分类错误: %s\n%s", e, traceback.format_exc())
        return PooledResult(Status.FAILED, str(e), str(out))


def run_pooled_infer(user_key: str, scan, user_cfg: dict, base_cfg: dict,
                     output_root: str | Path, universal_dir: str | Path | None = None,
                     target_col: str | None = None) -> PooledResult:
    """新用户零样本推理：通用模型 + 本用户 cap/on_thr 校准。"""
    out_root = Path(output_root)
    tc = target_col or (base_cfg.get("pooled") or {}).get("target_col") or "p1"
    pooled_cfg = base_cfg.get("pooled") or {}
    target_semantic = user_cfg.get("target_semantic") or pooled_cfg.get("target_semantic")
    target_key = str(target_semantic).strip() if target_semantic else tc
    if (Path(target_key).name != target_key or "/" in target_key or "\\" in target_key
            or target_key in {".", ".."}):
        return PooledResult(Status.FAILED, "target semantic/output key must be a safe single-level name")
    version = provenance("V3", pooled_package_version, "infer")
    out = _new_outdir(out_root, target_key, "infer")
    try:
        _dump(out / "version.json", version)
        train_dir = Path(universal_dir) if universal_dir else latest_universal_dir(out_root, target_key, "train")
        if train_dir is None or not (train_dir / "meta.json").exists():
            raise PooledTaskError(Status.MODEL_NOT_FOUND,
                                  f"找不到通用模型产物（target_col={tc}）")
        meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
        if meta.get('power_release_status') == 'research_only':
            raise PooledTaskError(Status.FAILED, 'Power development artifacts are research_only and cannot be deployed; no model weights exported')
        trained_semantic = meta.get("target_semantic")
        if trained_semantic and not target_semantic:
            raise PooledTaskError(Status.MODEL_NOT_FOUND,
                                  "该模型使用 target_semantic 训练；推理用户/基础配置也必须声明同一语义")
        if trained_semantic and str(trained_semantic).strip() != str(target_semantic).strip():
            raise PooledTaskError(Status.MODEL_NOT_FOUND,
                                  f"目标语义不匹配：模型={trained_semantic!r}, 用户配置={target_semantic!r}")
        if (meta.get('provenance') or {}).get('model_version') != 'V3':
            raise ValueError('V3 inference requires a V3 model bundle; V1/V2 reuse forbidden')
        names = meta["feature_names"]

        infer_target_spec = user_cfg.get("target_col") or tc
        fallback_info = meta.get("bus_fallback_policy")
        # New bundles must use the same bus quantile used during training.
        # Old bundles retain their prior configuration-driven behavior.
        preprocess_cfg = base_cfg
        if fallback_info and "cap_quantile" in meta:
            preprocess_cfg = {**base_cfg, "pooled": {**pooled_cfg, "cap_quantile": meta["cap_quantile"]}}
        if "bus_source_policy" in meta:
            preprocess_cfg = {**preprocess_cfg, "pooled": {**preprocess_cfg.get("pooled", {}),
                              "bus_source_policy": meta["bus_source_policy"]}}
        pre = _load_user_preprocessed(user_key, scan, user_cfg, preprocess_cfg,
                                      target_col_override=infer_target_spec, need_branch=False, stage="infer")
        bus_unavailable = bool(pre.get("cap_diagnostics", {}).get("fallback_used"))
        if bus_unavailable:
            if not fallback_info or not fallback_info.get("time_prior", {}).get("available"):
                raise PooledTaskError(Status.FAILED, "总线 cap 无效；旧模型缺少训练期回退策略，请重新训练")
            pre = apply_reference_cap(pre, fallback_info["reference_cap"])
            log.warning("[%s] 总线 cap 无效：使用训练用户母线参考尺度和低可信时间先验；功率不可视为可靠", user_key)
        feat = pre["feat"]
        missing = [c for c in names if c not in feat.columns]
        if missing:
            raise PooledTaskError(Status.FAILED, f"推理特征缺列: {missing}")
        feat = feat[names]
        valid = feat.dropna()
        if len(valid) == 0:
            raise PooledTaskError(Status.INSUFFICIENT_TIME_RANGE, "推理区间无有效样本")

        scaler = TrainFitScaler.from_state(meta["scaler"])
        X = scaler.transform(valid.to_numpy(np.float64))
        model_name = (user_cfg.get("infer_model") or base_cfg.get("infer_model") or
                      meta.get("selected_model_by_validation") or meta["models"][0])
        frozen = meta.get("group_oof_policy")
        if (frozen and frozen.get('power_release_status') == 'not_qualified'
                and not (base_cfg.get('pooled') or {}).get('allow_unqualified_power_infer', False)):
            raise PooledTaskError(Status.FAILED,
                'Power bundle is not qualified; research inference requires explicit --allow-unqualified-power')
        if frozen and model_name != meta["selected_model_by_validation"]:
            raise PooledTaskError(Status.FAILED, "OOF bundle forbids infer_model override; remove config override")
        model_path = train_dir / "models" / f"{model_name}.pkl"
        if not model_path.exists():
            raise PooledTaskError(Status.MODEL_NOT_FOUND, f"模型文件缺失: {model_path}")
        model = BaseModel.load(model_path)
        state_predict = (model.predict_state_power if getattr(model, 'params', {}).get('freeze_state_decision', False)
                         else model.predict)
        pred_norm = state_predict(X, index=valid.index).reshape(-1)
        pred = denormalize_target(pred_norm, pre["cap"])
        allow_negative = bool(base_cfg.get("preprocess", {}).get("allow_negative_power", False))
        pred = apply_constraints(pred[:, None], valid["pbus"].to_numpy() * pre["cap"],
                                 nonnegative=not allow_negative, sum_consistency=False)[:, 0]

        user_post_proxy = (meta.get("postprocess_map") or {}).get(user_key) or {}
        pooled_cal = (meta.get("postprocess_validation_calibration_by_model") or {}).get(model_name) or {}
        user_meta_proxy = {
            "on_thr_w": (meta.get("on_thr_map") or {}).get(user_key, pre["on_thr_w"]),
            "decision_thr_w": pooled_cal.get("decision_thr_w",
                                               (meta.get("decision_thr_map") or {}).get(user_key)),
            "post_min_on": pooled_cal.get("post_min_on", user_post_proxy.get("post_min_on")),
            "post_fill_short_off": pooled_cal.get("post_fill_short_off",
                                                   user_post_proxy.get("post_fill_short_off")),
        }
        # A pooled validation-calibrated shared policy takes precedence over the
        # new user's single-user inference settings; those remain recorded in config.
        infer_cfg = dict(user_cfg)
        if pooled_cal:
            infer_cfg.update({"decision_thr_w": "auto", "post_min_on": "auto",
                              "post_fill_short_off": "auto"})
        on_thr, dec_thr, threshold_info = resolve_infer_thresholds(
            user_key, infer_cfg, user_meta_proxy, model_name=model_name
        )
        if pooled_cal.get("threshold_mode") == "on_thr_ratio":
            dec_thr = policy_threshold(pooled_cal, on_thr)
            threshold_info.update({"decision_thr_w": dec_thr,
                                   "decision_thr_w_source": "pooled_on_thr_ratio"})
        post_min_on, post_fill_off, postproc_info = resolve_infer_postprocess_params(
            user_key, infer_cfg, user_meta_proxy, model_name=model_name
        )
        state_gate_by_model = (meta.get("state_gate_calibration_by_model") or {}).get(model_name, {})
        deployment_path = state_gate_by_model.get("deployment_state_path", "state_head")
        head_prob = None
        if state_gate_by_model.get("enabled") and hasattr(model, "predict_state_probability"):
            head_prob = model.predict_state_probability(X, index=valid.index)
        fusion_info = (meta.get("state_power_fusion_by_model") or {}).get(model_name, {})
        fusion_alpha = float(fusion_info.get("alpha", 0.0)) if head_prob is not None else 0.0
        if fusion_alpha > 0:
            pred = pred * (1.0 - fusion_alpha + fusion_alpha * np.asarray(head_prob, dtype=float))
            pred = apply_constraints(pred[:, None], valid["pbus"].to_numpy() * pre["cap"],
                                     nonnegative=not allow_negative, sum_consistency=False)[:, 0]
        if deployment_path == "state_head" and head_prob is not None:
            pred_prob = head_prob
            state_thr = float(state_gate_by_model.get("threshold", 0.5))
            state_min_on = int(state_gate_by_model.get("post_min_on", post_min_on))
            state_fill_off = int(state_gate_by_model.get("post_fill_short_off", post_fill_off))
            pred_state = postprocess_contiguous(pred_prob, valid.index, state_thr, state_min_on, state_fill_off)
        else:
            state_thr = None
            pred_state = postprocess_contiguous(pred, valid.index, dec_thr, post_min_on, post_fill_off)
            pred_prob = state_probability(pred, dec_thr)

        if bus_unavailable:
            prior = fallback_info["time_prior"]
            pred_prob = time_prior_probability(prior, valid.index)
            state_thr = float(prior["threshold"])
            state_min_on, state_fill_off = 1, 0
            pred_state = postprocess_contiguous(pred_prob, valid.index, state_thr, state_min_on, state_fill_off)
            deployment_path = "time_prior_bus_unavailable"

        power_model_name = model_name
        if frozen:
            power_model_name = meta["selected_power_model_by_validation"]
            if power_model_name == model_name and not getattr(model, 'params', {}).get('freeze_state_decision', False):
                raw_power = pred
            else:
                power_model = model if power_model_name == model_name else BaseModel.load(train_dir/"models"/f"{power_model_name}.pkl")
                raw_power = denormalize_target(power_model.predict(X, index=valid.index).reshape(-1), pre["cap"])
                raw_power = apply_constraints(raw_power[:, None], valid["pbus"].to_numpy()*pre["cap"],
                    nonnegative=not allow_negative, sum_consistency=False)[:, 0]
            pred = apply_power_calibration(raw_power, pre["cap"], frozen["power_by_model"][power_model_name])
        _, user_id = split_user_key(user_key) or ("", user_key)
        from nilm.v3_runtime.evaluation.inference import load_truth, score, score_daily
        truth, observed, label_info = load_truth(scan, user_cfg, base_cfg, infer_target_spec, valid.index)
        # Compatibility for injected preprocessed fixtures without a file scan.
        if scan is None and pre.get("y_phys") is not None:
            truth = pre["y_phys"].reindex(valid.index)
            observed = np.isfinite(truth.to_numpy(float))
            label_info = {"status": "preprocessed_labels"}
        target_np = truth.to_numpy(dtype=float)
        evaluation, scored_mask = score(target_np, observed, pred, pred_state,
                                        on_thr, pre["cap"], label_info, power_metric_names=base_cfg.get("metrics"))
        evaluation["coverage"]["bus_time_filter"] = pre.get("time_filter_audit")
        evaluation["quality"] = {"state": "low_confidence_training_time_prior" if bus_unavailable else "model_prediction",
                                 "power": "unreliable_bus_cap" if bus_unavailable else "model_prediction"}
        daily_metrics, daily_audit = score_daily(
            user_key, valid.index, target_np, observed, pred, pred_state, on_thr, pre["cap"],
            label_info, power_metric_names=base_cfg.get("metrics"), quality=evaluation["quality"])
        daily_metrics.to_csv(out/"offline_daily_metrics.csv", index=False, encoding="utf-8-sig")
        _dump(out/"offline_daily_evaluation.json", daily_audit)
        evaluation["daily"] = {"metrics_file": "offline_daily_metrics.csv",
                               "audit_file": "offline_daily_evaluation.json",
                               "n_days_predictable": daily_audit["n_days_predictable"],
                               "n_days_scored": daily_audit["n_days_scored"]}
        _dump(out/"offline_evaluation.json", evaluation)
        if label_info["status"] in {"label_error", "no_labels"}:
            log.warning("[%s] offline evaluation: %s", user_key, label_info)
        if evaluation["power"] is not None:
            # Compatibility filename, now regression-only. No ambiguous F1 here.
            _dump(out/"offline_metrics.json", {
                k:{"per_branch":[v], "macro":v} for k,v in evaluation["power"].items()})
            _dump(out/"offline_postprocessed_metrics.json", evaluation["deployed_state"])
            _dump(out/"offline_power_threshold_state_diagnostics.json",
                  evaluation["power_threshold_diagnostics"])
            if state_thr is not None:
                name = "offline_time_prior_metrics.json" if bus_unavailable else "offline_state_head_metrics.json"
                _dump(out/name, {**_binary_state_metrics(target_np[scored_mask],
                    pred_prob[scored_mask]>=state_thr, on_thr),
                    "state_probability_threshold": state_thr, "state_path": deployment_path,
                    "scope": "raw_probability_before_temporal_postprocess"})
        target_state = np.where(np.isfinite(target_np), (target_np>=on_thr).astype(float), np.nan)
        # Interpolated labels are visible in CSV, but never silently scored.
        target_observed = observed & np.isfinite(target_np)
        result_csv = out / INFERENCE_RESULT_REL
        result_csv.parent.mkdir(parents=True, exist_ok=True)
        df_result = pd.DataFrame({
            "timestamp": valid.index.strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": user_id, "target": target_np,
            "target_state": pd.array([int(v) if not np.isnan(v) else None for v in target_state],
                                     dtype="Int64"),
            "on_thr_w": on_thr, "pred": pred, "pred_state": pred_state.astype(int),
            "decision_thr_w": dec_thr, "pred_prob": np.round(pred_prob, 6),
        })
        df_result = df_result[INFER_RESULT_COLUMNS]
        df_result["target_observed"] = target_observed.astype(int)
        df_result["evaluation_scored"] = scored_mask.astype(int)
        df_result.to_csv(result_csv, index=False)
        version["models"] = [model_name]
        version["training_provenance"] = meta.get("provenance")
        _dump(out / "version.json", version)
        _dump(out / "meta.json", {
            "provenance": version,
            "user_key": user_key, "mode": "infer", "model": model_name,
            "power_model": power_model_name, "power_output_variant": "oof_calibrated_power" if frozen else "legacy_fused_power",
            "power_release_status": frozen.get('power_release_status', 'legacy_unqualified') if frozen else 'legacy_unqualified',
            "research_unqualified_power_override": bool((base_cfg.get('pooled') or {}).get('allow_unqualified_power_infer', False)),
            "state_reference_mode": (meta.get('state_reference_by_model') or {}).get(model_name, 'legacy'),
            "universal_dir": str(train_dir), "cap": pre["cap"], "n_points": len(valid),
            "target_component_count": int(pre.get("target_component_count", 1)),
            "target_col_spec": infer_target_spec,
            "on_thr_w": on_thr, "decision_thr_w": dec_thr,
            "post_min_on": post_min_on, "post_fill_short_off": post_fill_off,
            "state_probability_threshold": state_thr,
            "state_power_fusion_alpha": fusion_alpha,
            "state_power_fusion_source": fusion_info.get("source") if fusion_alpha > 0 else None,
            "state_post_min_on": (state_min_on if state_thr is not None else None),
            "state_post_fill_short_off": (state_fill_off if state_thr is not None else None),
            "postprocess": postproc_info, "threshold_resolution": threshold_info,
            "bus_source_diagnostics": pre.get("bus_source_diagnostics"),
            "deployment_state_path": deployment_path if state_thr is not None else "power",
            "state_quality": "low_confidence_training_time_prior" if bus_unavailable else "model_prediction",
            "power_quality": "unreliable_bus_cap" if bus_unavailable else "model_prediction",
            "evaluation": evaluation,
            "time_filter_audit": pre.get("time_filter_audit"),
            "cap_diagnostics": pre.get("cap_diagnostics"),
            "fallback_prior_threshold_source": fallback_info["time_prior"].get("threshold_source") if bus_unavailable else None,
            "power_threshold_mode": pooled_cal.get("threshold_mode", "absolute"),
            "power_threshold_ratio": pooled_cal.get("decision_thr_ratio"),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        })
        (out / DONE_MARKER).write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
        log.info("[%s] 通用推理完成：%d 点 -> %s", user_key, len(valid), result_csv)
        return PooledResult(Status.OK, f"model={model_name}, n={len(valid)}", str(out),
                            metrics=evaluation)
    except PooledTaskError as e:
        log.error("[%s] %s: %s", user_key, e.status, e)
        return PooledResult(e.status, str(e), str(out))
    except Exception as e:  # noqa: BLE001
        log.error("[%s] 未分类错误: %s\n%s", user_key, e, traceback.format_exc())
        return PooledResult(Status.FAILED, str(e), str(out))
