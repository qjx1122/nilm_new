"""Descriptive user levels fitted to pooled train+infer daily ON means."""
import numpy as np
import pandas as pd


def fit_daily_levels(target, threshold, abs_gap=100., relative_gap=.2):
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
    return levels, {row['date']: row for row in daily}
