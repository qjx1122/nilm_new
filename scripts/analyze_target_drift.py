#!/usr/bin/env python3
"""Read-only within-user target branch temporal drift audit; never trains a model."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml

from nilm.common.contracts import RE_USER_DIR, parse_branch_filename
from nilm.common.timefilter import filter_dataframe
from nilm.data_io.csv_source import CsvBranchLoader
from nilm.pipeline.user_config import list_user_keys, load_time_filter_config, resolve_user_config
from nilm.preprocess.target import resolve_target_cols, build_target
from nilm.analysis.target_drift import analyze_frame, gate_target_quality, DEFAULT_POWER_BIN_EDGES, validate_power_bin_edges
from nilm.analysis.drift_csv import CSV_HEADERS, write_drift_csv


def select_users(args, cfg):
    if args.user_key:
        keys = set(args.user_key)
    elif args.config_users_only:
        keys = set(list_user_keys(cfg))
    else:
        keys = set()
        for stage in (("train", "infer") if args.stage == "all" else (args.stage,)):
            root = Path(args.data_root) / ("trains" if stage == "train" else "infers")
            if root.is_dir():
                keys.update(p.name for p in root.iterdir() if p.is_dir() and RE_USER_DIR.fullmatch(p.name))
    if any(not RE_USER_DIR.fullmatch(key) for key in keys):
        raise ValueError("用户键须为完整<device>_<user>")
    return sorted(keys)


def inventory(files):
    result, all_times = [], []
    for path in files:
        frame = pd.read_csv(path, usecols=["time"])
        times = pd.to_datetime(frame["time"], errors="coerce")
        all_times.extend(times.dropna().tolist())
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        result.append(dict(file=str(path), sha256=digest.hexdigest(), rows=len(frame),
                           invalid_timestamp_rows=int(times.isna().sum()),
                           within_file_duplicate_timestamps=int(times.dropna().duplicated().sum())))
    duplicates = int(pd.Index(all_times).duplicated().sum())
    return result, duplicates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--user-key", nargs="+", action="extend", help="单户或指定多户，可重复")
    choice.add_argument("--all-data-users", action="store_true")
    choice.add_argument("--config-users-only", action="store_true")
    parser.add_argument("--time-filter-config", required=True)
    parser.add_argument("--base-config", default="configs/base_optimal.yaml")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="outputs/target_drift")
    parser.add_argument("--stage", choices=["train", "infer", "all"], default="train")
    parser.add_argument("--target-col", help="显式覆盖所有用户的目标列，例如p1+p2；未指定则遵循配置")
    parser.add_argument("--on-thr", type=float, help="分析用固定阈值，单位与缩放后分路一致")
    parser.add_argument("--reference-days", type=int, default=28)
    parser.add_argument("--window-days", type=int, default=7)
    parser.add_argument("--sample-minutes", type=int, default=15)
    parser.add_argument("--min-samples", type=int, default=96)
    parser.add_argument("--min-coverage", type=float, default=.8)
    parser.add_argument("--power-bin-edges", nargs="+", type=float, default=list(DEFAULT_POWER_BIN_EDGES),
                        help="每日目标开机功率区间边界（W），仅保留高于实际开启阈值的边界，严格递增；自动增加正负无穷尾区间")
    args = parser.parse_args(argv)
    try:
        validate_power_bin_edges(args.power_bin_edges)
    except ValueError as exc:
        parser.error(str(exc))
    if (min(args.reference_days, args.window_days, args.sample_minutes, args.min_samples) <= 0
            or 1440 % args.sample_minutes or not 0 < args.min_coverage <= 1
            or (args.on_thr is not None and (not np.isfinite(args.on_thr) or args.on_thr <= 0))):
        parser.error("日期窗口/样本数须正数，sample-minutes须整除1440，coverage在(0,1]，阈值有限正数")
    cfg = load_time_filter_config(args.time_filter_config)
    base = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8")) or {}
    users = select_users(args, cfg)
    output = Path(args.output_root) / datetime.now().strftime("drift_%Y%m%d_%H%M%S_%f")
    data_root = Path(args.data_root).resolve()
    if output.resolve() == data_root or data_root in output.resolve().parents:
        parser.error("分析输出不可写入data-root内部")
    output.mkdir(parents=True, exist_ok=False)
    tables = {key: [] for key in ("daily", "windows", "profiles", "comparisons", "gaps", "daily_power_bins", "power_bins")}
    statuses, manifests = [], []
    quality_rows, quality_days = [], []
    for user in users:
        # Resolve existing explicit ID aliases without silently substituting p1.
        effective_cfg = dict(cfg)
        if user not in cfg:
            aliases = [alias for alias, key in (cfg.get("_user_id_map") or {}).items() if key == user]
            if len(aliases) == 1 and aliases[0] in cfg:
                effective_cfg[user] = cfg[aliases[0]]
        for stage in (("train", "infer") if args.stage == "all" else (args.stage,)):
            status = dict(user_key=user, stage=stage)
            manifest = dict(user_key=user, stage=stage)
            try:
                user_cfg = resolve_user_config(user, effective_cfg)
                explicit_target = args.target_col or (effective_cfg.get(user) or {}).get("target_col") or (cfg.get("_default") or {}).get("target_col")
                if not explicit_target:
                    raise ValueError("缺少明确target_col；请在用户/_default配置或--target-col指定，禁止猜测目标分路")
                root = Path(args.data_root) / ("trains" if stage == "train" else "infers") / user
                files = sorted(p for p in root.glob("*.csv") if (meta := parse_branch_filename(p.name)) and meta.user == user.split("_", 1)[1])
                if not files:
                    raise ValueError(f"缺少目标分路CSV: {root}")
                manifest["files"], manifest["duplicate_timestamp_rows_keep_first"] = inventory(files)
                frame, schema = CsvBranchLoader().load(files, sentinels=(base.get("data") or {}).get("sentinel_values"))
                manifest["loader_report"] = schema
                cols = resolve_target_cols(explicit_target, frame)
                scale = float(user_cfg.get("branch_scale", 1.))
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError("branch_scale须有限正数")
                spec = user_cfg.get(stage) or {}
                frame = filter_dataframe(frame[cols].astype(float) * scale, spec.get("include"), spec.get("exclude"))
                frame = frame.replace([np.inf, -np.inf], np.nan)
                if frame.empty:
                    raise ValueError("配置时间过滤后无样本")
                quality_cfg = {**(base.get("quality") or {}), **(user_cfg.get("quality") or {})}
                quality_gate = gate_target_quality(frame, cols, quality_cfg, args.sample_minutes, spec,
                    allow_negative_power=bool((base.get("preprocess") or {}).get("allow_negative_power", False)))
                manifest.update(target_cols=cols, branch_scale=scale, time_filter=spec,
                                quality_gate={key: value for key, value in quality_gate.items() if key != "frame"})
                quality_rows.extend(dict(user_key=user, stage=stage, **record) for record in quality_gate["overall"])
                quality_days.extend(dict(user_key=user, stage=stage, **record) for record in quality_gate["daily"])
                status.update(target_col="+".join(cols), quality_passed=quality_gate["passed"],
                              qualified_days=len(quality_gate["qualified_days"]),
                              rejected_days=len(quality_gate["rejected_days"]),
                              observed_days=len(quality_gate["observed_days"]),
                              no_data_days=len(quality_gate["no_data_days"]))
                if not quality_gate["passed"]:
                    status.update(status="DATA_QUALITY_FAILED", message="; ".join(quality_gate["reasons"]))
                    statuses.append(status)
                    manifests.append(manifest)
                    continue
                frame = quality_gate["frame"]
                # Keep excluded/bad dates out of all subsequent grids/statistics.
                analysis_spec = {**spec, "exclude": list(spec.get("exclude") or []) +
                                 [[day, day] for day in quality_gate["rejected_days"]]}
                baseline = build_target(frame.loc[frame.index < frame.index.min().normalize() + pd.Timedelta(days=args.reference_days)], cols).dropna()
                if len(baseline) < args.min_samples:
                    raise ValueError("参考段有效目标样本不足，不能建立可靠参考/阈值")
                threshold_cfg = dict(user_cfg)
                if args.on_thr is not None:
                    threshold_cfg["on_thr_w"] = args.on_thr
                from nilm.pipeline.auto_thresholds import resolve_train_on_thr_w
                threshold, decision = resolve_train_on_thr_w(user, threshold_cfg, baseline)
                if not np.isfinite(threshold) or threshold <= 0:
                    raise ValueError("分析阈值须有限正数")
                manifest.update(target_cols=cols, branch_scale=scale, time_filter=spec,
                                on_thr=threshold, on_thr_decision=decision,
                                reference_threshold_context="reference target only; no bus context; diagnostic not production calibration",
                                negative_policy="preserved", interpolation="none", power_unit="configured scaled branch power; runtime convention W")
                result = analyze_frame(frame, cols, threshold, args.window_days, args.reference_days,
                                       args.min_samples, args.min_coverage, args.sample_minutes, analysis_spec, args.power_bin_edges)
                for key, records in result.items():
                    tables[key].extend(dict(user_key=user, stage=stage, on_thr_w=threshold, **record) for record in records)
                target = build_target(frame, cols)
                status.update(status="OK", target_col="+".join(cols), start=str(frame.index.min()), end=str(frame.index.max()),
                              target_valid_points=int(target.notna().sum()), on_thr_w=threshold,
                              duplicate_timestamp_rows=manifest["duplicate_timestamp_rows_keep_first"],
                              invalid_timestamp_rows=sum(item["invalid_timestamp_rows"] for item in manifest["files"]),
                              comparison_rows=len(result["comparisons"]),
                              reliable_comparisons=sum(r["status"] == "OK" for r in result["comparisons"]))
            except Exception as exc:
                status.update(status="FAILED", message=f"{type(exc).__name__}: {exc}")
            statuses.append(status)
            manifests.append(manifest)
    write_drift_csv(pd.DataFrame(statuses, columns=list(dict.fromkeys(
        ["user_key", "stage", "status", "message"] + [k for r in statuses for k in r]))), output / "status.csv")
    for filename, records in (("quality.csv", quality_rows), ("quality_daily.csv", quality_days)):
        columns = list(dict.fromkeys(["user_key", "stage", "channel", "qualified", "reason"] + [key for row in records for key in row]))
        write_drift_csv(pd.DataFrame(records, columns=columns), output / filename)
    for key, records in tables.items():
        required = ["user_key", "stage", "channel"]
        if key == "daily_power_bins":
            required += ["date", "on_thr_w", "power_bin_id", "power_bin_label", "power_bin_lower_w",
                         "power_bin_upper_w", "daily_expected_points", "daily_valid_points", "daily_missing_points", "daily_on_points", "daily_off_points", "power_bin_status",
                         "bin_points", "bin_ratio", "bin_observed_minutes", "bin_mean_w", "bin_min_w", "bin_max_w",
                         "bin_on_points", "bin_energy_proxy_kwh"]
        if key == "power_bins":
            required += ["start", "end_exclusive", "on_thr_w", "analyzed_days", "total_expected_points",
                         "total_valid_points", "total_missing_points", "total_on_points", "total_off_points",
                         "on_observed_days", "power_bin_status", "power_bin_id", "power_bin_label",
                         "power_bin_lower_w", "power_bin_upper_w", "bin_observed_days", "bin_points", "bin_ratio",
                         "bin_observed_minutes", "bin_mean_w", "bin_min_w", "bin_max_w", "bin_on_points", "bin_energy_proxy_kwh"]
        columns = list(dict.fromkeys(required + [k for r in records for k in r]))
        write_drift_csv(pd.DataFrame(records, columns=columns), output / (key + ".csv"))
    (output / "csv_headers.json").write_text(json.dumps(CSV_HEADERS, ensure_ascii=False, indent=2), encoding="utf-8")
    source_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                     [Path(args.time_filter_config), Path(args.base_config), Path(__file__), ROOT / "nilm/analysis/target_drift.py", ROOT / "nilm/data_io/validator.py", ROOT / "nilm/analysis/drift_csv.py"]}
    summary = ["# 用户内部/时序漂移描述性分析", "", "仅分析有目标数据且当天分路质量得分达标的日期；覆盖率仅针对所选日期，不代表全日历覆盖。无数据/低分日期见manifest和quality_daily。先核查status、覆盖率和gaps；不作因果归因或自动报警。", ""]
    for status in statuses:
        summary += [f"## {status['user_key']} / {status['stage']}", "", f"状态：{status['status']}；{status.get('message', '')}", ""]
        selected = [row for row in tables["comparisons"] if row["user_key"] == status["user_key"]
                    and row["stage"] == status["stage"] and row["channel"] == "target"
                    and row["comparison"] == "reference" and row["status"] == "OK"]
        if status["status"] == "DATA_QUALITY_FAILED":
            summary += ["目标分路质量不达标：未定阈值、未进行漂移分析，参见quality.csv及quality_daily.csv。", ""]
            continue
        if not selected:
            summary += ["无可可靠比较的后续窗口：可能时段不足或覆盖不足，不能据此判定无漂移。", ""]
        for row in sorted(selected, key=lambda r: r.get("wasserstein_over_reference_scale", 0), reverse=True)[:5]:
            summary += [f"- {row['current_start']} 至 {row['current_end_exclusive']}（右端不含）："
                        f"KS={row['ks_distance']:.4g}，W1={row['wasserstein']:.4g}，"
                        f"参考尺度归一W1={row['wasserstein_over_reference_scale']:.4g}，"
                        f"均值变化={row['mean_change']:.4g}，开机占比变化={row.get('on_ratio_change', float('nan')):.4g}。"]
        summary.append("")
    (output / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(dict(arguments=vars(args), users=users,
        csv_header_language="zh-CN", csv_header_mapping="csv_headers.json",
        source_sha256=source_hashes, numpy=np.__version__, pandas=pd.__version__, artifacts=manifests), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output / "README.md").write_text(
        "# 目标负荷时序漂移分析\n\n"
        "power_bins.csv是每用户每阶段整个筛选时间段的目标开机功率区间汇总，daily_power_bins.csv为每日明细。"
        "仅统计有限且功率>=实际目标开启阈值的采样点，关机点不纳入区间或估算电量。"
        "区间从实际开启阈值起，左含右不含，只保留高于阈值的配置边界，末区间至正无穷；不是设备真实档位识别。"
        "占比=区间开机点数/全时段开机点数，按每日点数累加而非平均每日占比。"
        "全关合格日保留日明细及总量上下文，但不贡献开机样本；无开机样本时状态NO_ON_SAMPLES、占比留空。"
        "实际纳入天数不含无数据日及低分日，起止日期只表示跨度；各用户阈值不同可能导致区间下界不同。"
        "观测时长为点数乘采样分钟，不是连续运行时长；电量仅为开机样本估算、不补缺失。"
        "只输出target避免重复累计组成分路，实际阈值见表，配置边界及采样间隔见manifest.arguments。\n\n"
        "所有CSV表头为中文，编码UTF-8 BOM；文件名和数据值保持原样。csv_headers.json提供英文字段到中文表头的完整对照。"
        "分析通道中target表示配置的目标负荷（单分路或多分路之和），p1/p2等为组成分路，不是额外独立证据。"
        "数据阶段train/infer分别表示训练数据/推理数据；状态OK/FAILED/DATA_QUALITY_FAILED/INSUFFICIENT_DATA分别表示成功/执行失败/质量不达标/比较样本不足。"
        "窗口角色reference/monitor表示参考段/监测段，比较方式reference/previous表示固定参考/前一有样本窗口。"
        "画像维度hour的时段编号为0至23点，weekday为0周一至6周日；比例均为0至1，不是百分数。"
        "变化量均为当前减对照；对照在previous比较中不是固定参考段。功率/电量单位以配置缩放正确为前提。\n\nRead status.csv first. Comparisons are exploratory effect sizes, not IID significance tests or causal diagnoses. "
        "Only days with finite aggregate target data are eligible; all-zero days count as observed. Within-day missing slots remain missing. Calendar windows are not compressed; empty windows are omitted. Target/component daily scores must reach quality.min_score; overall quality is diagnostic only, not a veto. No passing days means no drift rows. Bad-quality days are excluded. Reference is the first qualified reference-days calendar span; monitor windows never refit histogram bins/threshold. "
        "Compare overall vs on/off conditional changes and hour/weekday profiles; check coverage and gaps before interpreting drift. "
        "PSI/JS use reference-quantile bins including tail bins and smoothing; do not apply universal alarm thresholds. "
        "Energy is sampled-power rectangular proxy in configured scaled units/1000, not measured energy. "
        "NaNs/negative power not repaired, no interpolation, no bus alignment or production joint bus-day gates/model splits: this is NOT a production training replay. "
        "Component rows have no separate device on/off threshold; target rows describe the aggregate. "
        "stage=all analyzes each data root separately, not a concatenated train-vs-infer hypothesis test. "
        "No comparison rows means no later monitoring period, not proof of stability.\n", encoding="utf-8")
    print(f"分析结果: {output}")
    print(pd.DataFrame(statuses).to_string(index=False) if statuses else "无待分析用户")
    return int(any(row["status"] != "OK" for row in statuses))


if __name__ == "__main__":
    raise SystemExit(main())
