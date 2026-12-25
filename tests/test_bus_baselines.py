import numpy as np
import pandas as pd
import pytest
from nilm.analysis.bus_baselines import (analyze_bus_baselines, DAILY_COLUMNS,
    COMPARISON_COLUMNS, CURVE_COLUMNS)


def inputs():
    idx = pd.date_range('2026-03-02', periods=5*96, freq='15min')
    wave = .1 + np.arange(96, dtype=float)/1000
    target = pd.Series(np.concatenate([np.zeros(96),wave,2*wave,np.zeros(96),wave]), index=idx)
    bus = target + 1.
    q = pd.DataFrame([dict(date=f'2026-03-0{i+1}',bus_score=100,branch_score=100,
                           score_threshold=70) for i in range(1,6)])
    return bus,target,q


def test_previous_qualified_day_and_strictly_past_off_baseline(tmp_path):
    bus,target,q = inputs()
    q.loc[2,'bus_score'] = 0
    audit = analyze_bus_baselines(bus,target,q,.01,tmp_path)
    out = tmp_path/'bus_baselines'
    comp = pd.read_csv(out/'comparisons.csv')
    curves = pd.read_csv(out/'curves.csv')
    daily = pd.read_csv(out/'daily.csv')
    assert list(comp.columns) == COMPARISON_COLUMNS
    assert list(curves.columns) == CURVE_COLUMNS
    assert list(daily.columns) == DAILY_COLUMNS
    assert len(comp) == 4 and len(curves) == 4*96 and len(daily) == 4
    for frame in [comp,curves,daily]:
        assert '2026-03-04' not in set(frame['日期'])
    assert '状态' not in comp.columns
    regular = comp.set_index('日期')
    assert regular.loc['2026-03-05','基线日期'] == '2026-03-03'
    assert regular.loc['2026-03-05','总线日变化电量_kWh'] < 0
    off = comp.set_index('日期')
    assert pd.isna(off.loc['2026-03-02','最近全关日期'])
    assert off.loc['2026-03-05','最近全关日期'] == '2026-03-02'  # not self
    assert off.loc['2026-03-06','最近全关日期'] == '2026-03-05'
    assert off.loc['2026-03-05','最近全关日总线日电量_kWh'] == pytest.approx(24.)
    assert regular.loc['2026-03-05','基线总线日电量_kWh'] > 24.
    assert off.loc['2026-03-03','总线开关日变化电量_kWh'] == pytest.approx(target.iloc[96:192].sum()*.25)
    assert regular.loc['2026-03-03','分路目标负荷占比'] == pytest.approx(
        target.iloc[96:192].sum()/bus.iloc[96:192].sum())
    row = curves[curves['日期']=='2026-03-03'].iloc[0]
    assert row['当日总线_KW'] == pytest.approx(1.1)
    assert row['目标负荷_KW'] == pytest.approx(.1)
    assert row['总线变化_KW'] == pytest.approx(.1)
    assert row['目标负荷占比'] == pytest.approx(.1/1.1)
    assert audit['最近目标全关日期'] == '2026-03-05'
    assert len(pd.read_csv(out/'latest_off_bus.csv')) == 96
    relation = pd.read_csv(out/'relationships.csv')
    check = relation[(relation['日期']=='2026-03-03') & (relation['状态']=='全关基线')].iloc[0]
    assert check['曲线相关系数'] == pytest.approx(1)
    assert check['曲线MAE_kW'] == pytest.approx(0,abs=1e-12)
    assert (out/'report.html').exists()


def test_missing_branch_bad_branch_and_partial_off_not_baseline(tmp_path):
    bus,target,q = inputs()
    target.iloc[0] = np.nan
    q.loc[3,'branch_score'] = 0
    audit = analyze_bus_baselines(bus,target,q,.01,tmp_path)
    assert audit['最近目标全关日期'] is None
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    row = comp[comp['日期']=='2026-03-05'].iloc[0]
    assert row['共同点数'] == 0
    assert row['总线日变化电量_kWh'] < 0
    assert pd.isna(row['分路目标负荷总电量_kWh'])
    assert analyze_bus_baselines(bus,None,q,.01,tmp_path)['最近目标全关日期'] is None


def test_no_complete_day_extrapolation_and_empty_quality(tmp_path):
    bus,target,q = inputs()
    bus.iloc[96] = np.nan
    analyze_bus_baselines(bus,target,q,.01,tmp_path)
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    row = comp[comp['日期']=='2026-03-03'].iloc[0]
    assert row['共同点数'] == 96
    assert pd.notna(row['总线日变化电量_kWh'])
    q['bus_score'] = 0
    audit = analyze_bus_baselines(bus,target,q,.01,tmp_path)
    assert audit['汇总'] == []
    assert not (tmp_path/'bus_baselines/latest_off_bus.csv').exists()
    assert list(pd.read_csv(tmp_path/'bus_baselines/comparisons.csv').columns) == COMPARISON_COLUMNS


def test_pending_threshold_and_zero_denominator(tmp_path):
    bus,target,q = inputs()
    bus.iloc[96:192] = 0
    audit = analyze_bus_baselines(bus,target,q,None,tmp_path)
    assert audit['最近目标全关日期'] is None
    assert audit['全关日识别启用'] is False
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    assert comp[comp['日期']=='2026-03-03']['分路目标负荷占比'].isna().all()
    curves = pd.read_csv(tmp_path/'bus_baselines/curves.csv')
    assert curves[curves['日期']=='2026-03-03']['目标负荷占比'].isna().all()
    first = comp[comp['日期']=='2026-03-02']
    assert first['基线日期'].isna().all() and first['总线日变化电量_kWh'].isna().all()


def frame_for(bus):
    frame = pd.DataFrame(index=bus.index)
    for c in ['ua','ub','uc']: frame[c] = 220.
    for c in ['ia','ib','ic']: frame[c] = 5.
    for c in ['pfa','pfb','pfc']: frame[c] = .9
    for c in ['pa','pb','pc']: frame[c] = bus*1000/3  # raw bus W
    return frame


def test_pipeline_hook_units_and_all_training_csv_days(tmp_path):
    from nilm.pipeline.user_task import _write_bus_baseline_analysis
    bus,target,q = inputs()
    frame = frame_for(bus)
    # Full CSV scope, independent of a caller's narrow training date window.
    _write_bus_baseline_analysis(tmp_path,frame,target.to_frame('p1'),['p1'],.01,None,1,1,50,False)
    daily = pd.read_csv(tmp_path/'bus_baselines/daily.csv')
    assert len(daily) == 5
    assert daily.iloc[0]['总线日电量_kWh'] == pytest.approx(24.)
    assert daily.iloc[1]['目标日电量_kWh'] == pytest.approx(target.iloc[96:192].sum()*.25)
    # Regression: neither bus nor native kW branch is divided/multiplied by 1000 again.
    curves = pd.read_csv(tmp_path/'bus_baselines/curves.csv')
    assert curves.iloc[96]['目标负荷_KW'] == pytest.approx(.1)
    _write_bus_baseline_analysis(tmp_path,frame,None,None,.01,None,1,2,50,False)
    daily = pd.read_csv(tmp_path/'bus_baselines/daily.csv')
    assert len(daily) == 5 and daily.iloc[0]['总线日电量_kWh'] == pytest.approx(48.)
    assert daily['目标有效点数'].sum() == 0


def test_training_calls_do_not_pass_training_time_spec():
    import ast
    from pathlib import Path
    tree = ast.parse(Path('nilm/pipeline/user_task.py').read_text())
    train = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='run_user_train')
    calls = [n for n in ast.walk(train) if isinstance(n,ast.Call) and
             isinstance(n.func,ast.Name) and n.func.id=='_write_bus_baseline_analysis']
    assert len(calls) == 2
    assert all(isinstance(call.args[5],ast.Constant) and call.args[5].value is None for call in calls)


def test_partial_target_ffill_daily_only_and_no_fabricated_off(tmp_path):
    bus,target,q = inputs()
    target.iloc[100:103] = np.nan
    target.iloc[3*96+10] = np.nan  # otherwise all-zero day must not become confirmed off
    original = target.copy()
    audit = analyze_bus_baselines(bus,target,q,.01,tmp_path)
    pd.testing.assert_series_equal(original,target)
    assert audit['目标填充点数'] == 4
    curves = pd.read_csv(tmp_path/'bus_baselines/curves.csv')
    assert curves.loc[100:102,'目标负荷_KW'].tolist() == pytest.approx([original.iloc[99]]*3)
    day2 = pd.read_csv(tmp_path/'bus_baselines/daily.csv').iloc[1]
    assert day2['目标有效点数'] == 96
    assert day2['目标日电量_kWh'] == pytest.approx(original.iloc[96:192].ffill().sum()*.25)
    assert audit['最近目标全关日期'] == '2026-03-02'
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    assert len(comp) == 5 and comp['日期'].is_unique
    assert comp.iloc[4]['最近全关日期'] == '2026-03-02'


def test_ffill_does_not_cross_day_or_quality_gate(tmp_path):
    bus,target,q = inputs()
    target.iloc[96:98] = np.nan  # leading gap remains empty
    target.iloc[2*96:3*96] = np.nan  # entire missing day remains empty
    q.loc[3,'branch_score'] = 0  # no filling/inclusion of rejected target day
    analyze_bus_baselines(bus,target,q,.01,tmp_path)
    curves = pd.read_csv(tmp_path/'bus_baselines/curves.csv')
    assert curves.loc[96:97,'目标负荷_KW'].tolist() == pytest.approx([target.iloc[98]]*2)
    assert curves.loc[2*96:4*96-1,'目标负荷_KW'].isna().all()
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    assert pd.notna(comp.iloc[1]['分路目标负荷总电量_kWh'])


def test_bus_ffill_recomputes_comparisons_and_baselines_consistently(tmp_path):
    bus,target,q = inputs()
    bus.iloc[5:8] = np.nan  # off-day baseline itself has internal gaps
    bus.iloc[100:103] = np.nan
    original = bus.copy()
    audit = analyze_bus_baselines(bus,target,q,.01,tmp_path)
    pd.testing.assert_series_equal(bus,original)
    assert audit['总线填充点数'] == 6
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    curves = pd.read_csv(tmp_path/'bus_baselines/curves.csv')
    daily = pd.read_csv(tmp_path/'bus_baselines/daily.csv')
    assert curves.loc[100:102,'当日总线_KW'].tolist() == pytest.approx([original.iloc[99]]*3)
    assert curves.loc[101,'基线总线_KW'] == pytest.approx(1.)
    assert curves.loc[101,'关机日总线_KW'] == pytest.approx(1.)
    expected = original.iloc[96:192].ffill().sum()*.25
    assert comp.iloc[1]['当日总线日电量_kWh'] == pytest.approx(expected)
    assert daily.iloc[1]['总线日电量_kWh'] == pytest.approx(expected)
    assert comp.iloc[1]['基线总线日电量_kWh'] == pytest.approx(24.)
    assert comp.iloc[1]['最近全关日总线日电量_kWh'] == pytest.approx(24.)
    assert comp.iloc[1]['总线日变化电量_kWh'] == pytest.approx(expected-24.)
    assert comp.iloc[1]['总线开关日变化电量_kWh'] == pytest.approx(expected-24.)
    assert comp.iloc[1]['总线对比有效点数'] == 96
    assert comp.iloc[1]['分路目标负荷占比'] == pytest.approx(target.iloc[96:192].sum()*.25/expected)


def test_bus_ffill_does_not_create_days_or_leading_values(tmp_path):
    bus,target,q = inputs()
    bus.iloc[96:98] = np.nan  # no within-day previous value
    bus.iloc[2*96:3*96] = np.nan  # entirely empty day must not be created
    q.loc[3,'bus_score'] = 0  # cannot rescue a rejected day
    analyze_bus_baselines(bus,target,q,.01,tmp_path)
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    curves = pd.read_csv(tmp_path/'bus_baselines/curves.csv')
    assert set(comp['日期']) == {'2026-03-02','2026-03-03','2026-03-06'}
    assert pd.notna(comp.iloc[1]['当日总线日电量_kWh'])
    assert curves[curves['日期']=='2026-03-03'].iloc[:2]['当日总线_KW'].tolist() == pytest.approx([bus.iloc[98]]*2)
    assert comp.iloc[2]['基线日期'] == '2026-03-03'
    assert pd.isna(comp.iloc[0]['基线总线日电量_kWh'])
    assert pd.isna(comp.iloc[0]['最近全关日总线日电量_kWh'])


def test_off_holidays_do_not_replace_baseline_or_remove_daily_records(tmp_path):
    idx = pd.date_range('2025-12-31', periods=6*96, freq='15min')
    target = pd.Series(0.,index=idx)
    bus = pd.Series(1.,index=idx)
    q = pd.DataFrame([dict(date=str(day.date()),bus_score=100,branch_score=100,
                          score_threshold=70) for day in idx.normalize().unique()])
    audit = analyze_bus_baselines(bus,target,q,.01,tmp_path)
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv').set_index('日期')
    daily = pd.read_csv(tmp_path/'bus_baselines/daily.csv')
    assert len(daily) == 6 and daily['目标是否确认全关'].all()
    assert comp.loc['2026-01-02','基线日期'] == '2026-01-01'  # regular baseline still updates
    for date in ['2026-01-01','2026-01-02','2026-01-03','2026-01-04']:
        assert comp.loc[date,'最近全关日期'] == '2025-12-31'
    # Jan 4 is a makeup working Sunday, not a holiday.
    assert comp.loc['2026-01-05','最近全关日期'] == '2026-01-04'
    assert [r['日期'] for r in audit['跳过更新全关基线日期']] == ['2026-01-01','2026-01-02','2026-01-03']


def test_ordinary_weekend_is_allowed_and_unknown_calendar_is_audited(tmp_path):
    from nilm.analysis.bus_baselines import _holiday_status
    assert _holiday_status(pd.Timestamp('2026-03-07'))[0] is False  # ordinary Saturday
    for date, expected in [('2026-03-07','2026-03-07'),('2035-01-01',None),('2026-01-01',None)]:
        idx = pd.date_range(date, periods=96, freq='15min')
        q = pd.DataFrame([dict(date=date,bus_score=100,branch_score=100,score_threshold=70)])
        audit = analyze_bus_baselines(pd.Series(1.,idx),pd.Series(0.,idx),q,.01,tmp_path)
        assert audit['最近目标全关日期'] == expected
        if expected is None:
            assert audit['跳过更新全关基线日期']
            assert not (tmp_path/'bus_baselines/latest_off_bus.csv').exists()


def test_leading_fill_uses_next_value_internal_fill_uses_previous(tmp_path):
    bus,target,q = inputs()
    bus.iloc[96:98] = np.nan
    target.iloc[96:98] = np.nan
    bus.iloc[100:102] = np.nan
    target.iloc[100:102] = np.nan
    audit = analyze_bus_baselines(bus,target,q,.01,tmp_path)
    curves = pd.read_csv(tmp_path/'bus_baselines/curves.csv')
    for column, series in [('当日总线_KW',bus),('目标负荷_KW',target)]:
        assert curves.loc[96:97,column].tolist() == pytest.approx([series.iloc[98]]*2)
        assert curves.loc[100:101,column].tolist() == pytest.approx([series.iloc[99]]*2)
    assert audit['总线填充点数'] == 4 and audit['目标填充点数'] == 4


def test_configured_off_date_keeps_previous_off_baseline(tmp_path):
    bus, target, quality = inputs()
    audit = analyze_bus_baselines(bus, target, quality, .01, tmp_path,
                                  off_baseline_exclude_dates=['2026-03-05'])
    comp = pd.read_csv(tmp_path / 'bus_baselines/comparisons.csv').set_index('日期')
    assert comp.loc['2026-03-06', '最近全关日期'] == '2026-03-02'
    assert comp.loc['2026-03-06', '基线日期'] == '2026-03-05'
    assert audit['最近目标全关日期'] == '2026-03-02'
    assert audit['跳过更新全关基线日期'][0]['日期'] == '2026-03-05'
