"""Descriptive user levels fitted to pooled train+infer daily ON means."""
import numpy as np
import pandas as pd


def fit_daily_levels(target, threshold, abs_gap=100., relative_gap=.2, margin_w=30., margin_ratio=.05):
    """Deterministic sorted complete-span grouping, each observed day weighted once.

    A group span may not exceed max(abs_gap, relative_gap * group minimum).
    Levels are empirical day-mean ranges, NOT physical device modes.
    """
    if not np.isfinite([threshold, abs_gap, relative_gap]).all() or threshold <= 0 or abs_gap < 0 or relative_gap < 0:
        raise ValueError("阈值须正数，档位绝对/相对容差须有限非负")
    daily = []
    for day, values in target.groupby(target.index.normalize()):
        finite = values[np.isfinite(values)]
        if finite.empty:
            continue
        on = finite[finite >= threshold]
        daily.append(dict(date=str(day.date()), startup_mean_w=float(on.mean()) if len(on) else None,
                          startup_level="未开机" if on.empty else None, level_on_points=len(on)))
    active = sorted((r for r in daily if r['startup_mean_w'] is not None), key=lambda r: (r['startup_mean_w'], r['date']))
    groups = []
    for row in active:
        if not groups or row['startup_mean_w'] - groups[-1][0]['startup_mean_w'] > max(abs_gap, relative_gap * groups[-1][0]['startup_mean_w']):
            groups.append([])
        groups[-1].append(row)
    levels = []
    for number, group in enumerate(groups, 1):
        name = f"档位{number}"
        for row in group:
            row['startup_level'] = name
        values = [r['startup_mean_w'] for r in group]
        levels.append(dict(channel="target", startup_level=name, level_min_w=min(values), level_max_w=max(values),
                           level_center_w=float(np.mean(values)), level_days=len(group),
                           level_day_ratio=len(group) / len(active), level_total_days=len(daily),
                           level_total_on_days=len(active), level_on_points=sum(r['level_on_points'] for r in group),
                           on_thr_w=threshold, level_abs_gap_w=abs_gap, level_relative_gap=relative_gap,
                           level_status="OK"))
    if not levels:
        levels.append(dict(channel="target", startup_level="未开机", level_status="NO_ON_SAMPLES",
                           level_total_days=len(daily), level_total_on_days=0, on_thr_w=threshold,
                           level_abs_gap_w=abs_gap, level_relative_gap=relative_gap))
    add_decision_bounds(levels, threshold, margin_w, margin_ratio)
    return levels, {row['date']: row for row in daily}


def add_decision_bounds(levels, threshold, margin_w=30., margin_ratio=.05):
    """Expand empirical bounds; split conflicts in empirical inter-level gaps.

    Split at (observed upper of lower level + observed lower of upper level)/2,
    not center midpoint, so no fitted daily sample changes its original level.
    """
    if not np.isfinite([margin_w, margin_ratio]).all() or margin_w < 0 or margin_ratio < 0:
        raise ValueError("判定裕度须为有限非负数")
    active = [r for r in levels if r["level_status"] == "OK"]
    for row in active:
        margin = max(margin_w, margin_ratio * row["level_center_w"])
        low = max(threshold, row["level_min_w"] - margin)
        high = row["level_max_w"] + margin
        row.update(decision_margin_w=margin, decision_margin_abs_w=margin_w, decision_margin_ratio=margin_ratio,
                   decision_raw_lower_w=low, decision_raw_upper_w=high,
                   decision_lower_w=low, decision_upper_w=high,
                   decision_lower_inclusive=True, decision_upper_inclusive=True,
                   decision_left_trimmed=False, decision_right_trimmed=False)
    for lower, upper in zip(active[:-1], active[1:]):
        if lower["decision_raw_upper_w"] >= upper["decision_raw_lower_w"]:
            boundary = (lower["level_max_w"] + upper["level_min_w"]) / 2
            lower.update(decision_upper_w=boundary, decision_upper_inclusive=False, decision_right_trimmed=True)
            upper.update(decision_lower_w=boundary, decision_left_trimmed=True)


def classify_daily_mean(value, levels, threshold):
    """Classify using frozen decision bounds; never refit or force nearest level."""
    if value is None or not np.isfinite(value):
        return "无有效启动均值"
    if value < threshold:
        return "低于开启阈值"
    for row in levels:
        if row["level_status"] != "OK":
            continue
        if value >= row["decision_lower_w"] and (value < row["decision_upper_w"] or
                (row["decision_upper_inclusive"] and value == row["decision_upper_w"])):
            return row["startup_level"]
    return "未匹配"
