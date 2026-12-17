"""Descriptive within-user target drift, with frozen reference distributions.

No IID p-values, model selection, causal attribution or automatic data correction.
Missing points remain missing. Energy is a nominal rectangular sampled-power proxy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def distribution_change(reference, current, bins=10):
    a = np.sort(np.asarray(reference, float))
    b = np.sort(np.asarray(current, float))
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return {}
    grid = np.unique(np.concatenate([a, b]))
    ca = np.searchsorted(a, grid, side="right") / len(a)
    cb = np.searchsorted(b, grid, side="right") / len(b)
    # Exact empirical 1D Wasserstein distance; KS is an effect size, not a p-value.
    wasserstein = float(np.sum(np.abs(ca[:-1] - cb[:-1]) * np.diff(grid)))
    edges = np.r_[-np.inf, np.unique(np.quantile(a, np.linspace(0, 1, bins + 1))), np.inf]
    pa = np.histogram(a, edges)[0].astype(float) + 1e-6
    pb = np.histogram(b, edges)[0].astype(float) + 1e-6
    pa, pb = pa / pa.sum(), pb / pb.sum()
    midpoint = (pa + pb) / 2
    scale = max(float(np.quantile(a, .75) - np.quantile(a, .25)), abs(float(a.mean())), 1e-9)
    return dict(ks_distance=float(np.max(np.abs(ca - cb))), wasserstein=wasserstein,
                wasserstein_over_reference_scale=wasserstein / scale,
                psi=float(np.sum((pb - pa) * np.log(pb / pa))),
                js_divergence=float(.5 * np.sum(pa * np.log(pa / midpoint) + pb * np.log(pb / midpoint))),
                histogram_edges_json=__import__("json").dumps(
                    [None if not np.isfinite(x) else float(x) for x in edges]),
                mean_change=float(b.mean() - a.mean()),
                mean_change_over_reference_scale=float((b.mean() - a.mean()) / scale),
                median_change=float(np.median(b) - np.median(a)))


def summarize(series, threshold=None, sample_minutes=15):
    finite = series[np.isfinite(series)]
    result = dict(expected_points=len(series), valid_points=len(finite),
                  missing_points=len(series) - len(finite),
                  coverage=len(finite) / len(series) if len(series) else 0.)
    if not len(finite):
        return result
    result.update(mean=float(finite.mean()), std=float(finite.std(ddof=0)),
                  minimum=float(finite.min()), maximum=float(finite.max()),
                  negative_ratio=float((finite < 0).mean()), zero_ratio=float((finite == 0).mean()),
                  sampled_energy_proxy=float(finite.sum() * sample_minutes / 60 / 1000))
    for q in (1, 5, 10, 25, 50, 75, 90, 95, 99):
        result[f"p{q:02d}"] = float(finite.quantile(q / 100))
    if threshold is not None:
        on = finite[finite >= threshold]
        off = finite[finite < threshold]
        result.update(on_ratio=len(on) / len(finite), on_points=len(on), off_points=len(off),
                      on_mean=float(on.mean()) if len(on) else None,
                      on_p50=float(on.median()) if len(on) else None,
                      on_p95=float(on.quantile(.95)) if len(on) else None,
                      off_mean=float(off.mean()) if len(off) else None)
        # NaN breaks runs; never join sessions across gaps or day boundaries.
        active = (series >= threshold) & series.notna()
        boundary = (active != active.shift()) | (series.index.to_series().diff() != pd.Timedelta(minutes=sample_minutes)) | (series.index.normalize() != series.index.normalize().to_series(index=series.index).shift())
        lengths = active.groupby(boundary.cumsum()).agg(["first", "size"])
        runs = lengths.loc[lengths["first"], "size"]
        result.update(on_sessions=len(runs), on_session_median_points=float(runs.median()) if len(runs) else None)
    return result


def target_observed_days(frame, target_cols):
    """Dates with at least one finite aggregate target sample (zero is valid)."""
    target = frame[target_cols].replace([np.inf, -np.inf], np.nan).sum(axis=1, skipna=False)
    return target.index[target.notna()].normalize().unique()


def analyze_frame(frame, target_cols, threshold, window_days=7, reference_days=28,
                  min_samples=96, min_coverage=.8, sample_minutes=15, time_spec=None, power_bin_edges=None):
    """Return daily/window/profile/comparison/gap tables on a midnight-aligned grid."""
    frame = frame.sort_index().replace([np.inf, -np.inf], np.nan)
    if frame.empty:
        raise ValueError("时间过滤后无分路数据")
    step = pd.Timedelta(minutes=sample_minutes)
    start, end = frame.index.min().normalize(), frame.index.max().normalize() + pd.Timedelta(days=1)
    grid = pd.date_range(start, end, freq=step, inclusive="left")
    if len(frame.index.difference(grid)):
        raise ValueError("分路时间戳未对齐指定采样网格，请调整--sample-minutes；未自动移动或丢弃时间戳")
    if time_spec:
        from nilm.common.timefilter import apply_time_filter
        grid = grid[apply_time_filter(grid, time_spec.get("include"), time_spec.get("exclude")).to_numpy()]
    observed_days = target_observed_days(frame.reindex(grid), target_cols)
    grid = grid[grid.normalize().isin(observed_days)]
    if not len(grid):
        raise ValueError("无有目标负荷分路数据的日期")
    start, end = grid.min().normalize(), grid.max().normalize() + pd.Timedelta(days=1)
    frame = frame.reindex(grid)
    # Any missing component makes the aggregate target missing.
    target = frame[target_cols].sum(axis=1, skipna=False)
    channels = {"target": target, **{str(col): frame[col] for col in target_cols}}
    reference_end = min(start + pd.Timedelta(days=reference_days), end)
    daily, windows, profiles, comparisons, gaps = [], [], [], [], []
    reference = {name: values.loc[values.index < reference_end] for name, values in channels.items()}
    segments = [(start, reference_end, "reference")]
    point = reference_end
    while point < end:
        right = min(point + pd.Timedelta(days=window_days), end)
        segments.append((point, right, "monitor"))
        point = right
    for name, values in channels.items():
        thr = threshold if name == "target" else None
        previous = None
        previous_id = None
        for number, (left, right, role) in enumerate(segments):
            segment = values.loc[(values.index >= left) & (values.index < right)]
            if segment.empty:
                continue
            windows.append(dict(channel=name, window_id=number, role=role, start=str(left), end_exclusive=str(right),
                                **summarize(segment, thr, sample_minutes)))
            if role == "monitor":
                for kind, other in (("reference", reference[name]), ("previous", previous)):
                    stats_a, stats_b = summarize(other), summarize(segment)
                    enough = (stats_a["valid_points"] >= min_samples and stats_b["valid_points"] >= min_samples
                              and min(stats_a["coverage"], stats_b["coverage"]) >= min_coverage)
                    row = dict(channel=name, window_id=number, comparison=kind,
                               reference_window_id=0 if kind == "reference" else previous_id,
                               reference_start=str(other.index.min()), reference_end=str(other.index.max()),
                               current_start=str(left), current_end_exclusive=str(right),
                               reference_points=stats_a["valid_points"], current_points=stats_b["valid_points"],
                               reference_coverage=stats_a["coverage"], current_coverage=stats_b["coverage"],
                               status="OK" if enough else "INSUFFICIENT_DATA")
                    if enough:
                        row.update(distribution_change(other, segment))
                        if thr is not None:
                            a, b = other.dropna(), segment.dropna()
                            row["on_ratio_change"] = float((b >= thr).mean() - (a >= thr).mean())
                            for label, mask_a, mask_b in (("on", a >= thr, b >= thr), ("off", a < thr, b < thr)):
                                row[label + "_reference_points"], row[label + "_current_points"] = int(mask_a.sum()), int(mask_b.sum())
                                if min(mask_a.sum(), mask_b.sum()) >= min_samples:
                                    row.update({label + "_" + key: value for key, value in distribution_change(a[mask_a], b[mask_b]).items()})
                    comparisons.append(row)
            previous = segment
            previous_id = number
        for date, segment in values.groupby(values.index.normalize()):
            daily.append(dict(channel=name, date=str(date.date()), **summarize(segment, thr, sample_minutes)))
        for number, (left, right, role) in enumerate(segments):
            segment = values.loc[(values.index >= left) & (values.index < right)]
            for dimension, labels in (("hour", segment.index.hour), ("weekday", segment.index.dayofweek)):
                for slot, samples in segment.groupby(labels):
                    profiles.append(dict(channel=name, window_id=number, role=role, dimension=dimension, slot=int(slot),
                                         **summarize(samples, thr, sample_minutes)))
        missing = values.isna()
        group = ((missing != missing.shift()) | (values.index.to_series().diff() != step)).cumsum()
        for _, samples in values[missing].groupby(group[missing]):
            gaps.append(dict(channel=name, start=str(samples.index.min()), end=str(samples.index.max()),
                             missing_points=len(samples), nominal_minutes=len(samples) * sample_minutes))
    # Derived descriptive calendar-pattern shift relative to the same calendar slot.
    profile_table = pd.DataFrame(profiles)
    for row in comparisons:
        if row["status"] != "OK":
            continue
        for dimension in ("hour", "weekday"):
            selected = profile_table[(profile_table.channel == row["channel"]) & (profile_table.dimension == dimension)]
            base_id = row["reference_window_id"]
            a = selected[selected.window_id == base_id].set_index("slot")
            b = selected[selected.window_id == row["window_id"]].set_index("slot")
            joined = a[["mean", "valid_points"]].join(b[["mean", "valid_points"]], lsuffix="_a", rsuffix="_b").dropna()
            if len(joined):
                row[dimension + "_matched_slots"] = len(joined)
                row[dimension + "_profile_mean_abs_change"] = float((joined.mean_a - joined.mean_b).abs().mean())
    power_daily = daily_power_bins(target, threshold, sample_minutes, power_bin_edges)
    return {"daily": daily, "windows": windows, "profiles": profiles, "comparisons": comparisons, "gaps": gaps,
            "daily_power_bins": power_daily, "power_bins": aggregate_power_bins(power_daily)}


def gate_target_quality(frame, target_cols, quality, sample_minutes=15, time_spec=None,
                        allow_negative_power=False):
    """Select observed days passing branch daily scores BEFORE drift statistics.

    Only dates with finite aggregate target samples are eligible. Within-day
    missing timestamps remain NaN; excluded calendar intervals are not missing. No cleaning/interpolation repairs the input.
    """
    from nilm.common.timefilter import apply_time_filter
    from nilm.data_io.validator import quality_report, _day_score

    min_score = float(quality.get("min_score", 50))
    if not np.isfinite(min_score) or not 0 <= min_score <= 100:
        raise ValueError("quality.min_score须在[0,100]")
    if frame.empty:
        raise ValueError("无目标数据可进行质量检查")
    start, end = frame.index.min().normalize(), frame.index.max().normalize() + pd.Timedelta(days=1)
    grid = pd.date_range(start, end, freq=pd.Timedelta(minutes=sample_minutes), inclusive="left")
    if len(frame.index.difference(grid)):
        raise ValueError("分路时间戳未对齐采样网格，未移动或丢弃时间戳")
    spec = time_spec or {}
    grid = grid[apply_time_filter(grid, spec.get("include"), spec.get("exclude")).to_numpy()]
    data = frame[target_cols].replace([np.inf, -np.inf], np.nan).reindex(grid)
    observed_days = target_observed_days(data, target_cols)
    no_data_days = sorted(set(grid.normalize()) - set(observed_days))
    grid = grid[grid.normalize().isin(observed_days)]
    data = data.reindex(grid)
    target = data.sum(axis=1, skipna=False)
    channels = {str(col): data[col] for col in target_cols}
    channels["target"] = target
    reports, daily, reasons = [], [], []
    day_pass = {day: True for day in grid.normalize().unique()}

    for name, values in channels.items():
        report = quality_report(values.to_frame(name="p1"), "branch", 1440 // sample_minutes,
                                allow_negative_power=allow_negative_power)
        report.update(channel=name, eligible_points=len(values), valid_points=int(values.notna().sum()),
                      coverage_rate=float(values.notna().mean()) if len(values) else 0.,
                      scope="observed_days_diagnostic_only")
        reports.append(report)
        for day, samples in values.groupby(values.index.normalize()):
            score, missing = _day_score(samples.to_frame(name="p1"), 1440 // sample_minutes,
                                        allow_negative_power)
            qualified = bool(samples.notna().any() and score >= min_score)
            daily.append(dict(channel=name, date=str(day.date()), quality_score=score,
                              missing_rate=missing, score_threshold=min_score,
                              valid_points=int(samples.notna().sum()), qualified=qualified,
                              reason="" if qualified else "无有效数据或当天质量得分低于门槛"))
            day_pass[day] &= qualified
    good_days = sorted(day for day, passed in day_pass.items() if passed)
    bad_days = sorted(day for day, passed in day_pass.items() if not passed)
    if not good_days:
        reasons.append("无目标分路有数据且当天质量得分达标的日期")
    passed = not reasons
    filtered = data[data.index.normalize().isin(good_days)] if passed else data.iloc[:0]
    return dict(passed=passed, reasons=reasons, limits={"min_score": min_score, "scope": "observed_day_score_only"}, overall=reports, daily=daily,
                qualified_days=[str(day.date()) for day in good_days],
                rejected_days=[str(day.date()) for day in bad_days],
                observed_days=[str(day.date()) for day in sorted(observed_days)],
                no_data_days=[str(day.date()) for day in no_data_days], frame=filtered)


DEFAULT_POWER_BIN_EDGES = (0., 10., 100., 200., 300., 500., 800., 1000., 1500., 2000., 3000.)


def validate_power_bin_edges(edges):
    """Finite strictly increasing boundaries; infinite tails are added automatically."""
    values = np.asarray(edges, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or not (np.diff(values) > 0).all():
        raise ValueError("功率区间边界须为有限数值、严格递增且不重复，至少一个边界")
    return values


def daily_power_bins(target, threshold, sample_minutes=15, edges=None):
    """Disjoint [left,right) bins on finite ON target samples (power >= threshold).

    Call with the quality-selected target. Missing samples are not zero or energy.
    Include empty bins so daily proportions have a stable, comparable schema.
    """
    boundaries = validate_power_bin_edges(DEFAULT_POWER_BIN_EDGES if edges is None else edges)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("开机功率统计阈值须为有限正数")
    cuts = np.r_[threshold, boundaries[boundaries > threshold], np.inf]
    rows = []
    for day, samples in target.groupby(target.index.normalize()):
        finite = samples[np.isfinite(samples)]
        if not len(finite):
            continue
        active = finite[finite >= threshold]
        assignments = np.searchsorted(cuts[1:-1], active.to_numpy(), side="right")
        for number, (left, right) in enumerate(zip(cuts[:-1], cuts[1:])):
            values = active.iloc[np.flatnonzero(assignments == number)]
            rows.append(dict(channel="target", date=str(day.date()), power_bin_id=number,
                power_bin_label=f"[{'-∞' if np.isneginf(left) else f'{left:g}'}, {'+∞' if np.isposinf(right) else f'{right:g}'}) W",
                power_bin_lower_w=None if not np.isfinite(left) else float(left),
                power_bin_upper_w=None if not np.isfinite(right) else float(right),
                daily_expected_points=len(samples), daily_valid_points=len(finite),
                daily_on_points=len(active), daily_off_points=len(finite) - len(active),
                power_bin_status="OK" if len(active) else "NO_ON_SAMPLES",
                daily_missing_points=len(samples) - len(finite),
                bin_points=len(values), bin_ratio=len(values) / len(active) if len(active) else None,
                bin_observed_minutes=len(values) * sample_minutes,
                bin_mean_w=float(values.mean()) if len(values) else None,
                bin_min_w=float(values.min()) if len(values) else None,
                bin_max_w=float(values.max()) if len(values) else None,
                bin_on_points=int((values >= threshold).sum()),
                bin_energy_proxy_kwh=float(values.sum() * sample_minutes / 60 / 1000)))
    return rows


def aggregate_power_bins(daily_rows):
    """Pool daily bin sufficient statistics; never average daily proportions."""
    if not daily_rows:
        return []
    dates = sorted({row["date"] for row in daily_rows})
    # Daily denominators repeat for each bin: count them exactly once per date.
    days = {row["date"]: row for row in daily_rows}
    total_valid = sum(row["daily_valid_points"] for row in days.values())
    total_expected = sum(row["daily_expected_points"] for row in days.values())
    total_on = sum(row["daily_on_points"] for row in days.values())
    rows = []
    for number in sorted({row["power_bin_id"] for row in daily_rows}):
        group = [row for row in daily_rows if row["power_bin_id"] == number]
        first = group[0]
        count = sum(row["bin_points"] for row in group)
        nonempty = [row for row in group if row["bin_points"]]
        rows.append(dict(channel="target", start=dates[0],
            end_exclusive=str((pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)).date()),
            analyzed_days=len(dates), on_observed_days=sum(row["daily_on_points"] > 0 for row in days.values()),
            total_on_points=total_on, total_off_points=total_valid - total_on,
            power_bin_status="OK" if total_on else "NO_ON_SAMPLES",
            total_expected_points=total_expected,
            total_valid_points=total_valid, total_missing_points=total_expected - total_valid,
            power_bin_id=number, power_bin_label=first["power_bin_label"],
            power_bin_lower_w=first["power_bin_lower_w"], power_bin_upper_w=first["power_bin_upper_w"],
            bin_observed_days=len(nonempty), bin_points=count, bin_ratio=count / total_on if total_on else None,
            bin_observed_minutes=sum(row["bin_observed_minutes"] for row in group),
            bin_mean_w=sum(row["bin_mean_w"] * row["bin_points"] for row in nonempty) / count if count else None,
            bin_min_w=min(row["bin_min_w"] for row in nonempty) if count else None,
            bin_max_w=max(row["bin_max_w"] for row in nonempty) if count else None,
            bin_on_points=sum(row["bin_on_points"] for row in group),
            bin_energy_proxy_kwh=sum(row["bin_energy_proxy_kwh"] for row in group)))
    return rows
