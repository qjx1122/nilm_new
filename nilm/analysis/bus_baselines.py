"""Read-only quality-qualified daily bus baselines; all power inputs are kW."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

DAILY_COLUMNS = ['日期', '总线有效点数', '目标有效点数', '目标是否确认全关', '总线日电量_kWh', '目标日电量_kWh']
COMPARISON_COLUMNS = ['日期', '基线日期', '最近全关日期', '共同点数', '总线对比有效点数',
    '当日总线日电量_kWh', '基线总线日电量_kWh', '最近全关日总线日电量_kWh',
    '分路目标负荷总电量_kWh', '分路目标负荷占比', '总线日变化电量_kWh', '总线开关日变化电量_kWh']
CURVE_COLUMNS = ['日期', '时刻', '当日总线_KW', '基线总线_KW', '关机日总线_KW',
                 '总线变化_KW', '开关日变化_KW', '目标负荷_KW', '目标负荷占比']
RELATION_COLUMNS = ['日期', '状态', '基线日期', '说明', '共同点数', '曲线相关系数',
                    '曲线MAE_kW', '曲线RMSE_kW', '共同点变化电量_kWh', '共同点目标电量_kWh']


def _fill_day(curve):
    """Carry the previous value, then fill only leading gaps from the next one."""
    return curve.ffill().bfill()


def _holiday_status(day):
    """Official mainland-China holiday breaks, NOT ordinary weekends/makeup days.

    None means the installed calendar cannot verify the date; such a date must
    not silently become a supposedly non-holiday off-day baseline.
    """
    from chinese_calendar import get_holiday_detail
    try:
        is_off, name = get_holiday_detail(day.date())
    except NotImplementedError as exc:
        return None, str(exc)
    return bool(is_off and name is not None), name


def _corr(a, b):
    pair = pd.concat([a, b], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 3 or (pair.std() <= 1e-12).any():
        return None
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))


def _energy(curve):
    # Do not present partial-day sums as full-day energy.
    return float(curve.sum() * .25) if curve.count() == 96 else None


def _ratio(numerator, denominator):
    return numerator / denominator if (numerator is not None and denominator is not None
                                       and np.isfinite(denominator) and denominator != 0) else None


def analyze_bus_baselines(bus_kw, target_kw, quality, on_thr_kw, output_dir,
                          off_baseline_exclude_dates=None):
    """15-minute kW inputs; threshold in the SAME unit as target (kW).

    Previous baseline is the last qualified bus day (gaps allowed). Off baseline
    is strictly earlier, qualified on both sides, with all 96 target slots below
    threshold using observed samples. Baselines update after comparisons. Partial
    qualified bus/target days are forward-filled within the day for diagnostics only;
    leading gaps use the next same-day value; whole missing days stay missing.
    Official holidays and configured dates never replace the last off baseline. No model state
    is modified.
    """
    excluded = {pd.Timestamp(d).normalize() for d in (off_baseline_exclude_dates or [])}
    out = Path(output_dir) / 'bus_baselines'
    out.mkdir(parents=True, exist_ok=True)
    if bus_kw.index.has_duplicates or (target_kw is not None and target_kw.index.has_duplicates):
        raise ValueError('总线基线分析不接受重复时间戳')
    bus_kw = bus_kw.replace([np.inf, -np.inf], np.nan).sort_index()
    target_kw = target_kw.replace([np.inf, -np.inf], np.nan).sort_index() if target_kw is not None else None
    qualified, targets = {}, {}
    for row in quality.to_dict('records'):
        day = pd.Timestamp(row['date']).normalize()
        if not row['bus_score'] >= row['score_threshold']:
            continue
        grid = pd.date_range(day, periods=96, freq='15min')
        bus = pd.Series(bus_kw.reindex(grid).to_numpy(), index=range(96), dtype=float)
        if bus.count() == 0:
            continue  # e.g. branch-only date, outside bus CSV range
        qualified[day] = bus
        branch_ok = row.get('branch_score', -1) >= row['score_threshold']
        targets[day] = (pd.Series(target_kw.reindex(grid).to_numpy(), index=range(96), dtype=float)
                        if branch_ok and target_kw is not None else pd.Series(np.nan, index=range(96)))
    bus_filled_points = sum(int((curve.isna() & _fill_day(curve).notna()).sum())
                            for curve in qualified.values())
    qualified = {day: _fill_day(curve) for day, curve in qualified.items()}
    observed_targets = {day: curve.copy() for day, curve in targets.items()}
    filled_points = sum(int((curve.isna() & _fill_day(curve).notna()).sum()) for curve in targets.values())
    targets = {day: _fill_day(curve) for day, curve in targets.items()}
    daily, curves, comparisons, relations = [], [], [], []
    latest_off, previous = None, None
    skipped_off_dates = []
    threshold_ready = on_thr_kw is not None and np.isfinite(on_thr_kw) and on_thr_kw > 0
    empty = pd.Series(np.nan, index=range(96))
    for day in sorted(qualified):
        current, target = qualified[day], targets[day]
        baseline = qualified[previous] if previous is not None else empty
        off_baseline = qualified[latest_off] if latest_off is not None else empty
        delta, off_delta = current - baseline, current - off_baseline
        current_e, target_e = _energy(current), _energy(target)
        baseline_e, off_e = _energy(baseline), _energy(off_baseline)
        observed = observed_targets[day]
        off = bool(threshold_ready and observed.notna().all() and (observed < on_thr_kw).all())
        daily.append(dict(zip(DAILY_COLUMNS, [str(day.date()), int(current.count()), int(target.count()),
                                              off, current_e, target_e])))
        regular_common = delta.notna() & target.notna()
        comparisons.append(dict(zip(COMPARISON_COLUMNS, [str(day.date()),
            str(previous.date()) if previous is not None else None,
            str(latest_off.date()) if latest_off is not None else None,
            int(regular_common.sum()) if previous is not None else None,
            int(delta.count()) if previous is not None else None,
            current_e, baseline_e, off_e, target_e, _ratio(target_e, current_e),
            _energy(delta), _energy(off_delta)])))
        for kind, base_day, diff in [('常规基线', previous, delta), ('全关基线', latest_off, off_delta)]:
            common = diff.notna() & target.notna()
            count = int(common.sum())
            reason = ('无上个合格日' if kind == '常规基线' else '尚无确认全关记录') if base_day is None else (
                '目标缺失或质量不达标' if not target.count() else
                ('完整日' if count == 96 else '不完整日，仅比较共同点'))
            relations.append(dict(zip(RELATION_COLUMNS, [str(day.date()), kind,
                str(base_day.date()) if base_day is not None else None, reason, count, _corr(diff, target),
                float((diff[common]-target[common]).abs().mean()) if count else None,
                float(np.sqrt(((diff[common]-target[common])**2).mean())) if count else None,
                float(diff[common].sum()*.25) if count else None,
                float(target[common].sum()*.25) if count else None])))
        for slot in range(96):
            numerator, denominator = target.iloc[slot], current.iloc[slot]
            share = _ratio(float(numerator) if np.isfinite(numerator) else None,
                           float(denominator) if np.isfinite(denominator) else None)
            curves.append(dict(zip(CURVE_COLUMNS, [str(day.date()), f'{slot//4:02d}:{slot%4*15:02d}',
                current.iloc[slot], baseline.iloc[slot], off_baseline.iloc[slot], delta.iloc[slot],
                off_delta.iloc[slot], target.iloc[slot], share])))
        previous = day
        if off:
            if day in excluded:
                skipped_off_dates.append({'日期': str(day.date()), '原因': '用户配置全关基线不更新',
                                          '日历说明': None})
                continue
            holiday, holiday_name = _holiday_status(day)
            if holiday is False:
                latest_off = day
            else:
                skipped_off_dates.append({'日期': str(day.date()),
                    '原因': '法定节假日' if holiday else '节假日日历未覆盖',
                    '日历说明': holiday_name})
    frames = {'daily.csv': pd.DataFrame(daily, columns=DAILY_COLUMNS),
              'comparisons.csv': pd.DataFrame(comparisons, columns=COMPARISON_COLUMNS),
              'curves.csv': pd.DataFrame(curves, columns=CURVE_COLUMNS),
              'relationships.csv': pd.DataFrame(relations, columns=RELATION_COLUMNS)}
    for name, frame in frames.items():
        frame.to_csv(out / name, index=False, encoding='utf-8-sig')
    aggregate = []
    comp = frames['comparisons.csv']
    for kind, column in [('常规基线', '总线日变化电量_kWh'), ('全关基线', '总线开关日变化电量_kWh')]:
        group = comp
        paired = group[[column, '分路目标负荷总电量_kWh']].dropna()
        if not group.empty:
            aggregate.append({'状态': kind, '完整对比日数': len(paired),
                '日总量相关系数': _corr(paired[column], paired['分路目标负荷总电量_kWh'])})
    audit = {'开启阈值_kW': on_thr_kw, '全关日识别启用': bool(threshold_ready),
             '口径': '15分钟kW；电量=sum(kW)*0.25；占比为小数；保留负变化，总线与目标合格日内先前填、日初无前值再后填，剩余缺点不外推整日电量',
             '目标填充': '仅目标质量达标日内ffill后bfill；整日缺失不填，原始点不完整不确认全关',
             '全关基线节假日规则': '中国大陆官方放假日期不更新；普通周末不排除，调休工作日不视为节假日；日历未覆盖时保守跳过',
             '跳过更新全关基线日期': skipped_off_dates,
             '配置不更新全关基线日期': sorted(str(d.date()) for d in excluded),
             '目标填充点数': filled_points,
             '总线填充': '仅总线质量达标日内ffill后bfill；整日缺失不填，不跨日，不补造基线',
             '总线填充点数': bus_filled_points,
             '常规基线': '严格早于当前日的上一总线质量达标日，允许跨日历缺口',
             '作用域': '由调用方传入；训练侧为CSV全部日期，不按train/splits裁剪；基线不跨运行加载',
             '汇总': aggregate, '最近目标全关日期': str(latest_off.date()) if latest_off is not None else None}
    (out / 'summary.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    if latest_off is not None:
        pd.DataFrame({'基线日期': str(latest_off.date()),
                      '时刻': [f'{s//4:02d}:{s%4*15:02d}' for s in range(96)],
                      '总线负荷_KW': qualified[latest_off].to_numpy()}).to_csv(
                          out / 'latest_off_bus.csv', index=False, encoding='utf-8-sig')
    elif (out / 'latest_off_bus.csv').exists():
        (out / 'latest_off_bus.csv').unlink()
    html = ['<!doctype html><meta charset="utf-8"><title>总线基线分析</title>',
            '<h1>总线基线分析</h1><p>常规基线为上一合格日。仅总线达标日生成记录；目标另需分路达标。功率kW，占比为小数。相关不代表因果。</p>',
            pd.DataFrame(aggregate).to_html(index=False), comp.to_html(index=False),
            frames['relationships.csv'].to_html(index=False)]
    curve_frame = frames['curves.csv']
    for day, group in curve_frame.groupby('日期', sort=False):
        for label, column in [('常规基线', '总线变化_KW'), ('全关基线', '开关日变化_KW')]:
            values = group[[column, '目标负荷_KW']].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if not len(finite):
                continue
            lo, hi = min(0., float(finite.min())), max(1., float(finite.max()))
            html.append(f'<h3>{day} / {label}</h3><p>蓝：总线变化；红：目标负荷。缺点断线。</p><svg viewBox="0 0 960 230">')
            for col, color in [(0, '#2563eb'), (1, '#dc2626')]:
                path = []; previous_point = False
                for i, value in enumerate(values[:, col]):
                    if np.isfinite(value):
                        path.append(f'{"L" if previous_point else "M"}{i*10:.1f},{210-(value-lo)/(hi-lo)*190:.1f}')
                        previous_point = True
                    else:
                        previous_point = False
                html.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2"/>')
            html.append(f'<text x="0" y="225">00:00 — 23:45；纵轴 {lo:.3f} 至 {hi:.3f} kW</text></svg>')
    (out / 'report.html').write_text('\n'.join(html), encoding='utf-8')
    return audit
