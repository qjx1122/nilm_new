"""Shared daily power-level strata, independent of single-user/V3 runtimes."""
import numpy as np

def power_level_day_labels(index, target, on_thr_w, options=None):
    """Training-pool-only, target-informed strata; never reads inference CSVs."""
    from nilm.analysis.power_levels import fit_daily_levels
    if target is None or on_thr_w is None or not np.isfinite(on_thr_w) or on_thr_w <= 0:
        raise ValueError("stratified_by_level需要有效target和固定正开启阈值")
    opts = options or {}
    allowed = {"abs_gap", "relative_gap", "margin_w", "margin_ratio"}
    if not isinstance(opts, dict) or set(opts) - allowed:
        raise ValueError(f"power_level_split仅支持{sorted(allowed)}")
    candidate_days = set(index.normalize())
    source = target.loc[target.index.normalize().isin(candidate_days)].replace([np.inf, -np.inf], np.nan)
    levels, daily = fit_daily_levels(source, on_thr_w, **opts)
    labels = {d: daily.get(str(d.date()), {}).get("startup_level", "无有效目标") for d in sorted(index.normalize().unique())}
    return labels, levels, daily

