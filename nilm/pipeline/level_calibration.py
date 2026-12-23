"""Label-independent training-day reservation for one-shot level calibration."""
import numpy as np
import pandas as pd
from nilm.common.timefilter import apply_time_filter


class CalibrationRejected(ValueError):
    """Expected calibration rejection with machine-readable audit evidence."""
    def __init__(self, message, decision=None):
        self.decision = dict(decision or {})
        self.decision.update(frozen=False, status="rejected")
        super().__init__(message)


def calibration_training_days(index, user_cfg):
    """Explicit train anchors, otherwise chronological training-ratio prefix.

    Evaluation includes and training excludes are never calibration candidates.
    Partial-day specifications are rejected instead of widening their scope.
    """
    days = index.normalize()
    unique = days.unique().sort_values()
    spec = user_cfg.get('splits') or {}
    train = spec.get('train') or {}
    eligible = apply_time_filter(index, train.get('include'), train.get('exclude'))
    for name in ('val', 'test'):
        section = spec.get(name) or {}
        if section.get('include'):
            eligible &= ~apply_time_filter(index, section['include'], None)
    for day in unique:
        values = eligible.loc[days == day]
        if values.any() and not values.all():
            raise CalibrationRejected('档位自动校准要求整日splits配置，不能拆分校准日期')
    candidates = unique[[bool(eligible.loc[days == day].all()) for day in unique]]
    source = 'splits.train.include'
    if not train.get('include'):
        source = 'chronological_training_prefix'
        count = int(np.floor(len(unique) * user_cfg['split_ratios'][0]))
        candidates = candidates[:count]
    if len(candidates) == 0:
        raise CalibrationRejected('档位自动校准无可用训练日期，请配置splits.train.include或固定on_thr_w')
    return candidates, source


def freeze_level_threshold(target, pbus, user_cfg, estimator=None):
    """Called exactly once on quality-filtered training data, before strata fit."""
    if estimator is None:
        from nilm.pipeline.auto_thresholds import resolve_auto_on_thr_w
        estimator = resolve_auto_on_thr_w
    days, source = calibration_training_days(target.index, user_cfg)
    selected = target.index.normalize().isin(days)
    sample = target.loc[selected].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sample) < 96:
        raise CalibrationRejected('档位自动校准有效训练样本不足96点，请扩展训练日期或固定on_thr_w')
    threshold, decision = estimator(sample, fallback_thr_w=10., pbus_pool=pbus.reindex(sample.index))
    decision = dict(decision)
    decision.update(calibration_dates=[str(d.date()) for d in days],
                    calibration_source=source, calibration_samples=len(sample),
                    frozen=False, status="candidate", calibration_eval_overlap=False,
                    candidate_on_thr_w=float(threshold), resolved_on_thr_w=float(threshold))
    if not np.isfinite(threshold) or threshold <= 0 or decision.get('confidence') != 'high':
        raise CalibrationRejected('档位自动校准低置信或无效，禁止冻结回退阈值；请人工核实并设置固定on_thr_w。'
                         f' decision={decision}', decision)
    decision.update(frozen=True, status="accepted")
    return float(threshold), decision, days


def reserve_calibration_masks(masks, index, days):
    """Reserve calibration days for training; no post-hoc empty-split repair."""
    selected = index.normalize().isin(days)
    result = {name: mask.copy() for name, mask in masks.items()}
    result['train'].loc[selected] = True
    for name in ('val', 'test'):
        result[name].loc[selected] = False
        if not result[name].any():
            raise CalibrationRejected(f'锁定校准训练日期后{name}为空；请减少校准日期或扩展数据，不回退/重划校准集')
    return result
