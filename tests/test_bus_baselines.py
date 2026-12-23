import json
import numpy as np
import pandas as pd
import pytest
from nilm.analysis.bus_baselines import analyze_bus_baselines


def inputs():
    idx = pd.date_range('2026-01-01', periods=5*96, freq='15min')
    wave = 100 + np.arange(96, dtype=float)
    target = pd.Series(np.concatenate([np.zeros(96),wave,2*wave,np.zeros(96),wave]), index=idx)
    bus = target + 1000
    quality = pd.DataFrame([dict(date=f'2026-01-0{i}',bus_score=100,branch_score=100,
                                 score_threshold=70) for i in range(1,6)])
    return bus,target,quality


def test_calendar_previous_and_strictly_past_off_baseline(tmp_path):
    bus,target,q = inputs()
    q.loc[2,'bus_score'] = 0
    audit = analyze_bus_baselines(bus,target,q,10,tmp_path)
    out = tmp_path/'bus_baselines'
    comp = pd.read_csv(out/'comparisons.csv')
    assert '2026-01-03' not in set(comp['日期'])
    previous = comp[(comp['日期']=='2026-01-04') & (comp['基线类型']=='前一天')].iloc[0]
    assert pd.isna(previous['基线日期'])  # no previous-qualified fallback
    off = comp[comp['基线类型']=='最近目标全关日'].set_index('日期')
    assert pd.isna(off.loc['2026-01-01','基线日期'])
    assert off.loc['2026-01-04','基线日期'] == '2026-01-01'  # not self
    assert off.loc['2026-01-05','基线日期'] == '2026-01-04'
    assert off.loc['2026-01-02','曲线相关系数'] == pytest.approx(1)
    assert off.loc['2026-01-02','曲线MAE_W'] == 0
    assert off.loc['2026-01-02','完整日总线变化电量_kWh'] == pytest.approx(target.iloc[96:192].sum()*.25/1000)
    assert audit['最近目标全关日期'] == '2026-01-04'
    assert len(pd.read_csv(out/'latest_off_bus.csv')) == 96
    assert (out/'report.html').exists()


def test_missing_branch_bad_branch_and_partial_off_not_baseline(tmp_path):
    bus,target,q = inputs()
    target.iloc[0] = np.nan  # cannot confirm off from partial day
    q.loc[3,'branch_score'] = 0
    audit = analyze_bus_baselines(bus,target,q,10,tmp_path)
    assert audit['最近目标全关日期'] is None
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    row = comp[(comp['日期']=='2026-01-04') & (comp['基线类型']=='前一天')].iloc[0]
    assert row['共同点数'] == 0
    assert row['总线完整日变化电量_kWh'] < 0  # signed, still available without target
    assert pd.isna(row['完整日目标电量_kWh'])
    # A bus-only run can still compare total bus load, but cannot invent off days.
    assert analyze_bus_baselines(bus,None,q,10,tmp_path)['最近目标全关日期'] is None


def test_no_complete_day_extrapolation_and_empty_quality(tmp_path):
    bus,target,q = inputs()
    bus.iloc[100] = np.nan
    analyze_bus_baselines(bus,target,q,10,tmp_path)
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    row = comp[(comp['日期']=='2026-01-02') & (comp['基线类型']=='前一天')].iloc[0]
    assert row['共同点数'] == 95
    assert pd.isna(row['完整日总线变化电量_kWh'])
    assert not pd.isna(row['共同点总线变化电量_kWh'])
    q['bus_score'] = 0
    audit = analyze_bus_baselines(bus,target,q,10,tmp_path)
    assert audit['汇总'] == []
    assert not (tmp_path/'bus_baselines/latest_off_bus.csv').exists()


def test_pending_threshold_cannot_create_off_baseline(tmp_path):
    bus,target,q = inputs()
    audit = analyze_bus_baselines(bus,target,q,None,tmp_path)
    assert audit['最近目标全关日期'] is None
    assert audit['全关日识别启用'] is False
    comp = pd.read_csv(tmp_path/'bus_baselines/comparisons.csv')
    assert comp[comp['基线类型']=='前一天']['曲线相关系数'].notna().any()


def test_pipeline_hook_units_and_bus_only_quality(tmp_path):
    from nilm.pipeline.user_task import _write_bus_baseline_analysis
    bus,target,q = inputs()
    # Real quality scorer needs the canonical electrical fields.
    frame = pd.DataFrame(index=bus.index)
    for c in ['ua','ub','uc']:
        frame[c] = 220.
    for c in ['ia','ib','ic']:
        frame[c] = 5.
    for c in ['pfa','pfb','pfc']:
        frame[c] = .9
    for c in ['pa','pb','pc']:
        frame[c] = bus/3
    _write_bus_baseline_analysis(tmp_path,frame,None,None,10,{},1,2,50,False)
    daily = pd.read_csv(tmp_path/'bus_baselines/daily.csv')
    assert len(daily) == 5
    assert daily.iloc[0]['总线日电量_kWh'] == pytest.approx(48.)
    assert daily['目标有效点数'].sum() == 0
