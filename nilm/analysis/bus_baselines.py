"""Read-only daily bus baseline diagnostics. No model fitting or persistent state."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def _corr(a, b):
    pair = pd.concat([a, b], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 3 or (pair.std() <= 1e-12).any():
        return None
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))


def analyze_bus_baselines(bus_w, target_w, quality, on_thr_w, output_dir):
    """15-minute W inputs, quality scored before physical PT/CT conversion.

    Previous means previous calendar day, never previous qualified observation.
    Off-day baseline is strictly earlier; update AFTER comparisons. Off status
    requires qualified branch and all 96 finite slots below the frozen threshold.
    Missing points stay missing, signed deltas are never clipped to zero.
    """
    out = Path(output_dir) / 'bus_baselines'
    out.mkdir(parents=True, exist_ok=True)
    if bus_w.index.has_duplicates or (target_w is not None and target_w.index.has_duplicates):
        raise ValueError('总线基线分析不接受重复时间戳')
    bus_w = bus_w.replace([np.inf, -np.inf], np.nan).sort_index()
    target_w = target_w.replace([np.inf, -np.inf], np.nan).sort_index() if target_w is not None else None
    qualified, targets = {}, {}
    for row in quality.to_dict('records'):
        day = pd.Timestamp(row['date']).normalize()
        if row['bus_score'] < row['score_threshold']:
            continue
        grid = pd.date_range(day, periods=96, freq='15min')
        qualified[day] = pd.Series(bus_w.reindex(grid).to_numpy(), index=range(96), dtype=float)
        branch_ok = row.get('branch_score', -1) >= row['score_threshold']
        targets[day] = (pd.Series(target_w.reindex(grid).to_numpy(), index=range(96), dtype=float)
                        if branch_ok and target_w is not None else pd.Series(np.nan, index=range(96)))
    daily, curves, comparisons = [], [], []
    latest_off = None
    for day in sorted(qualified):
        current, target = qualified[day], targets[day]
        off = bool(on_thr_w is not None and np.isfinite(on_thr_w) and on_thr_w > 0
                   and target.notna().all() and (target < on_thr_w).all())
        daily.append({'日期': str(day.date()), '总线有效点数': int(current.count()),
                      '目标有效点数': int(target.count()), '目标是否确认全关': off,
                      '总线日电量_kWh': float(current.sum() * .25 / 1000) if current.count() == 96 else None,
                      '目标日电量_kWh': float(target.sum() * .25 / 1000) if target.count() == 96 else None})
        for kind, base_day in [('前一天', day - pd.Timedelta(days=1)), ('最近目标全关日', latest_off)]:
            baseline = qualified.get(base_day) if base_day is not None else None
            delta = current - baseline if baseline is not None else pd.Series(np.nan, index=range(96))
            common = delta.notna() & target.notna()
            count = int(common.sum())
            diff_energy = float(delta[common].sum() * .25 / 1000) if count else None
            target_energy = float(target[common].sum() * .25 / 1000) if count else None
            full = bool(delta.notna().all() and target.notna().all())
            reason = ('无此前确认全关日' if base_day is None else '基线日总线缺失或质量不达标') if baseline is None else (
                '目标缺失或质量不达标' if target.count() == 0 else ('完整日' if full else '不完整日，仅比较共同点'))
            comparisons.append({'日期': str(day.date()), '基线类型': kind,
                '基线日期': str(base_day.date()) if baseline is not None else None,
                '状态': reason, '共同点数': count,
                '总线对比有效点数': int(delta.count()),
                '当日总线日电量_kWh': float(current.sum()*.25/1000) if current.count() == 96 else None,
                '基线总线日电量_kWh': float(baseline.sum()*.25/1000) if baseline is not None and baseline.count() == 96 else None,
                '总线完整日变化电量_kWh': float(delta.sum()*.25/1000) if delta.count() == 96 else None,
                '曲线相关系数': _corr(delta, target),
                '曲线MAE_W': float((delta[common] - target[common]).abs().mean()) if count else None,
                '曲线RMSE_W': float(np.sqrt(((delta[common] - target[common])**2).mean())) if count else None,
                '共同点总线变化电量_kWh': diff_energy, '共同点目标电量_kWh': target_energy,
                '共同点电量差_kWh': diff_energy - target_energy if count else None,
                '完整日总线变化电量_kWh': diff_energy if full else None,
                '完整日目标电量_kWh': target_energy if full else None})
            for slot in range(96):
                curves.append({'日期': str(day.date()), '时刻': f'{slot//4:02d}:{slot%4*15:02d}',
                    '基线类型': kind, '基线日期': str(base_day.date()) if baseline is not None else None,
                    '当日总线_W': current.iloc[slot],
                    '基线总线_W': baseline.iloc[slot] if baseline is not None else None,
                    '总线变化_W': delta.iloc[slot], '目标负荷_W': target.iloc[slot]})
        if off:
            latest_off = day
    frames = {
        'daily.csv': pd.DataFrame(daily, columns=['日期','总线有效点数','目标有效点数','目标是否确认全关',
                                                '总线日电量_kWh','目标日电量_kWh']),
        'comparisons.csv': pd.DataFrame(comparisons, columns=[
            '日期','基线类型','基线日期','状态','共同点数','总线对比有效点数',
            '当日总线日电量_kWh','基线总线日电量_kWh','总线完整日变化电量_kWh',
            '曲线相关系数','曲线MAE_W','曲线RMSE_W',
            '共同点总线变化电量_kWh','共同点目标电量_kWh','共同点电量差_kWh',
            '完整日总线变化电量_kWh','完整日目标电量_kWh']),
        'curves.csv': pd.DataFrame(curves, columns=['日期','时刻','基线类型','基线日期',
                                                  '当日总线_W','基线总线_W','总线变化_W','目标负荷_W'])}

    for name, frame in frames.items():
        frame.to_csv(out / name, index=False, encoding='utf-8-sig')
    aggregate = []
    comp = frames['comparisons.csv']
    if not comp.empty:
        for kind, group in comp.groupby('基线类型'):
            aggregate.append({'基线类型': kind,
                '完整对比日数': int(group['完整日总线变化电量_kWh'].notna().sum()),
                '日总量相关系数': _corr(group['完整日总线变化电量_kWh'], group['完整日目标电量_kWh'])})
    audit = {'开启阈值_W': on_thr_w, '全关日识别启用': on_thr_w is not None,
             '口径': '15分钟W；电量=sum(W)*0.25/1000；不插补不截断负变化；仅诊断相关性非因果归因',
             '作用域': '本次运行时间范围内，基线不跨运行持久化、不读取其他运行或推理未来数据',
             '汇总': aggregate, '最近目标全关日期': str(latest_off.date()) if latest_off is not None else None}
    (out / 'summary.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    if latest_off is not None:
        pd.DataFrame({'基线日期': str(latest_off.date()),
                      '时刻': [f'{s//4:02d}:{s%4*15:02d}' for s in range(96)],
                      '总线负荷_W': qualified[latest_off].to_numpy()}).to_csv(
                          out / 'latest_off_bus.csv', index=False, encoding='utf-8-sig')
    elif (out / 'latest_off_bus.csv').exists():
        (out / 'latest_off_bus.csv').unlink()
    html = ['<!doctype html><meta charset="utf-8"><title>总线基线分析</title>',
            '<h1>总线基线分析</h1><p>仅分析总线质量达标日。目标关系仅在分路质量达标时计算。负变化保留；缺点不补零。相关不代表因果。</p>',
            pd.DataFrame(aggregate).to_html(index=False), comp.to_html(index=False)]
    curve_frame = frames['curves.csv']
    if not curve_frame.empty:
        for (day, kind), group in curve_frame.groupby(['日期', '基线类型'], sort=False):
            values = group[['总线变化_W', '目标负荷_W']].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if not len(finite):
                continue
            lo, hi = min(0., float(finite.min())), max(1., float(finite.max()))
            html.append(f'<h3>{day} / {kind}</h3><p>蓝：总线变化；红：目标负荷。缺点断线。</p><svg viewBox="0 0 960 230">')
            for column, color in [(0, '#2563eb'), (1, '#dc2626')]:
                path = []; previous = False
                for i, value in enumerate(values[:, column]):
                    if np.isfinite(value):
                        path.append(f'{"L" if previous else "M"}{i*10:.1f},{210-(value-lo)/(hi-lo)*190:.1f}')
                        previous = True
                    else:
                        previous = False
                html.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2"/>')
            html.append(f'<text x="0" y="225">00:00 — 23:45；纵轴 {lo:.1f} 至 {hi:.1f} W</text></svg>')
    (out / 'report.html').write_text('\n'.join(html), encoding='utf-8')
    return audit
