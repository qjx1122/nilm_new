"""Synthetic diagnostic fixtures, no training or private data."""
import argparse

import numpy as np
import pandas as pd

from nilm.analysis.target_drift import analyze_frame, distribution_change, summarize
from scripts.analyze_target_drift import select_users

A = "800080270712_4206880368269"
B = "800080270733_4206673297219"


def test_effect_sizes_identical_constant_and_shift():
    same = distribution_change([1, 1, 1], [1, 1, 1])
    assert same["ks_distance"] == 0 and same["wasserstein"] == 0 and same["psi"] == 0
    shifted = distribution_change([1, 1], [3, 3])
    assert shifted["ks_distance"] == 1 and shifted["wasserstein"] == 2
    assert shifted["mean_change"] == 2
    assert distribution_change([], [1]) == {}


def test_reference_and_adjacent_changes_component_and_target():
    idx = pd.date_range("2026-01-01", periods=96 * 3, freq="15min")
    frame = pd.DataFrame({"p1": np.repeat([10., 20., 30.], 96), "p2": 5.}, index=idx)
    result = analyze_frame(frame, ["p1", "p2"], 20, window_days=1, reference_days=1, min_samples=24)
    target = [r for r in result["comparisons"] if r["channel"] == "target"]
    assert len(target) == 4
    assert target[0]["mean_change"] == 10
    assert target[0]["on_ratio_change"] == 1
    assert target[2]["mean_change"] == 20
    assert target[3]["mean_change"] == 10
    assert all(r["mean_change"] == 0 for r in result["comparisons"] if r["channel"] == "p2")
    assert len(result["daily"]) == 9


def test_nan_components_and_quality_gate_not_imputed():
    idx = pd.date_range("2026-01-01", periods=96 * 2, freq="15min")
    frame = pd.DataFrame({"p1": 10., "p2": 5.}, index=idx)
    frame.loc[idx[96:180], "p2"] = np.nan
    result = analyze_frame(frame, ["p1", "p2"], 10, window_days=1, reference_days=1, min_samples=24)
    comparison = next(r for r in result["comparisons"] if r["channel"] == "target")
    assert comparison["status"] == "INSUFFICIENT_DATA"
    assert "ks_distance" not in comparison
    assert any(r["channel"] == "target" and r["missing_points"] == 84 for r in result["gaps"])


def test_missing_timestamp_grid_and_no_cross_gap_sessions():
    idx = pd.date_range("2026-01-01", periods=96, freq="15min")
    frame = pd.DataFrame({"p1": 10.}, index=idx).drop(idx[40])
    result = analyze_frame(frame, ["p1"], 5, reference_days=1, min_samples=1)
    daily = result["daily"][0]
    assert daily["missing_points"] == 1 and daily["on_sessions"] == 2
    assert result["comparisons"] == []


def test_excluded_period_not_counted_as_missing():
    idx = pd.date_range("2026-01-01", periods=96 * 3, freq="15min")
    frame = pd.DataFrame({"p1": 10.}, index=idx)
    spec = {"exclude": [["2026-01-02", "2026-01-02"]]}
    result = analyze_frame(frame, ["p1"], 5, time_spec=spec)
    assert len(result["daily"]) == 4  # target and component on two included days
    assert result["gaps"] == []


def test_negative_preserved_and_session_threshold_semantics():
    idx = pd.date_range("2026-01-01", periods=4, freq="15min")
    stats = summarize(pd.Series([-2., 0., 10., np.nan], index=idx), 10)
    assert stats["negative_ratio"] == 1 / 3
    assert stats["on_points"] == 1 and stats["valid_points"] == 3


def test_user_selection_modes_and_no_extra_data(tmp_path):
    (tmp_path / "trains" / A).mkdir(parents=True)
    (tmp_path / "infers" / B).mkdir(parents=True)
    args = argparse.Namespace(user_key=None, config_users_only=True, stage="all", data_root=str(tmp_path))
    assert select_users(args, {A: {}, "_default": {}}) == [A]
    args.config_users_only = False
    assert select_users(args, {}) == [A, B]
    args.user_key = [B, A, A]
    assert select_users(args, {}) == [A, B]


def test_off_grid_timestamp_refused():
    import pytest
    frame = pd.DataFrame({"p1": [1.]}, index=pd.to_datetime(["2026-01-01 00:01:00"]))
    with pytest.raises(ValueError, match="网格"):
        analyze_frame(frame, ["p1"], 10)


def test_quality_only_observed_days_and_exclusion_not_missing():
    from nilm.analysis.target_drift import gate_target_quality
    idx = pd.date_range("2026-01-01", periods=96 * 3, freq="15min")
    frame = pd.DataFrame({"p1": 10.}, index=idx).drop(idx[96:192])
    quality = dict(min_score=70, min_coverage=.15, max_missing_rate=.9, min_days=1)
    result = gate_target_quality(frame, ["p1"], quality)
    assert result["passed"] and len(result["frame"]) == 192
    assert result["overall"][0]["coverage_rate"] == 1
    assert result["no_data_days"] == ["2026-01-02"]
    excluded = gate_target_quality(frame, ["p1"], quality, time_spec={"exclude": [["2026-01-02", "2026-01-02"]]})
    assert excluded["passed"] and len(excluded["frame"]) == 192


def test_quality_bad_day_removed_without_full_range_veto():
    from nilm.analysis.target_drift import gate_target_quality
    idx = pd.date_range("2026-01-01", periods=96 * 3, freq="15min")
    frame = pd.DataFrame({"p1": 10.}, index=idx)
    frame.loc[idx[96:144], "p1"] = np.nan
    result = gate_target_quality(frame, ["p1"], dict(min_score=70, min_days=2, max_missing_rate=.5))
    assert result["passed"]
    assert result["rejected_days"] == ["2026-01-02"]
    assert set(result["frame"].index.day) == {1, 3}


def test_quality_composite_and_negative_policy():
    from nilm.analysis.target_drift import gate_target_quality
    idx = pd.date_range("2026-01-01", periods=96, freq="15min")
    frame = pd.DataFrame({"p1": 100., "p2": np.nan}, index=idx)
    result = gate_target_quality(frame, ["p1", "p2"], dict(min_days=1))
    assert not result["passed"]
    assert next(r for r in result["overall"] if r["channel"] == "target")["valid_points"] == 0
    negative = pd.DataFrame({"p1": -1.}, index=idx)
    assert not gate_target_quality(negative, ["p1"], dict(min_days=1))["passed"]
    assert gate_target_quality(negative, ["p1"], dict(min_days=1), allow_negative_power=True)["passed"]
    zeros = negative * 0
    assert gate_target_quality(zeros, ["p1"], dict(min_days=1))["passed"]  # no invented all-off failure


def test_quality_failure_skips_threshold_and_analysis(tmp_path, monkeypatch):
    import json
    from scripts import analyze_target_drift as script
    from nilm.pipeline import auto_thresholds
    user = A
    directory = tmp_path / "data" / "trains" / user
    directory.mkdir(parents=True)
    idx = pd.date_range("2026-01-01", periods=96 * 3, freq="15min")
    frame = pd.DataFrame({"time": idx, "p1": 10.})
    frame.loc[0:191, "p1"] = np.nan
    frame.loc[[0, 96], "p1"] = 10.
    frame.to_csv(directory / "4206880368269-260101-260103.csv", index=False)
    cfg = tmp_path / "users.json"
    cfg.write_text(json.dumps({user: {"target_col": "p1", "on_thr_w": "auto"}}))
    base = tmp_path / "base.yaml"
    base.write_text("quality:\n  min_score: 90\n  min_days: 1\n")
    monkeypatch.setattr(script, "analyze_frame", lambda *a, **kw: __import__("pytest").fail("must skip drift"))
    monkeypatch.setattr(auto_thresholds, "resolve_train_on_thr_w", lambda *a, **kw: __import__("pytest").fail("must skip threshold"))
    out = tmp_path / "out"
    assert script.main(["--user-key", user, "--data-root", str(tmp_path / "data"),
                        "--time-filter-config", str(cfg), "--base-config", str(base), "--output-root", str(out)]) == 1
    report = next(out.iterdir())
    assert pd.read_csv(report / "status.csv").iloc[0]["状态"] == "DATA_QUALITY_FAILED"
    assert pd.read_csv(report / "comparisons.csv").empty
    assert pd.read_csv(report / "daily.csv").empty
    assert not pd.read_csv(report / "quality.csv").empty
    assert "未定阈值" in (report / "summary.md").read_text(encoding="utf-8")


def test_analysis_omits_no_target_days_and_empty_calendar_windows():
    idx = pd.date_range("2026-01-01", periods=96 * 6, freq="15min")
    frame = pd.DataFrame({"p1": np.nan, "p2": 100.}, index=idx)
    frame.loc[idx[:96], "p1"] = 0.  # observed all-off day
    frame.loc[idx[-96:], "p1"] = 20.
    frame.loc[idx[-95], "p1"] = np.nan  # within-day missing retained
    result = analyze_frame(frame, ["p1", "p2"], 10, reference_days=1, window_days=1, min_samples=1)
    target_days = [r for r in result["daily"] if r["channel"] == "target"]
    assert [r["date"] for r in target_days] == ["2026-01-01", "2026-01-06"]
    assert target_days[1]["missing_points"] == 1
    assert len([r for r in result["windows"] if r["channel"] == "target"]) == 2
    assert all(r["missing_points"] == 1 for r in result["gaps"])
    assert all(r["current_start"].startswith("2026-01-06") for r in result["comparisons"])


def test_daily_score_selection_ignores_overall_veto_and_min_days():
    from nilm.analysis.target_drift import gate_target_quality
    idx = pd.date_range("2026-01-01", periods=96 * 10, freq="15min")
    frame = pd.DataFrame({"p1": np.nan}, index=idx)
    frame.loc[idx[:96], "p1"] = 0.
    for day in range(1, 10):
        frame.loc[idx[day * 96], "p1"] = 10.
    result = gate_target_quality(frame, ["p1"], dict(min_score=70, min_days=100,
                               min_coverage=1., max_missing_rate=0.))
    assert result["passed"]
    assert result["qualified_days"] == ["2026-01-01"]
    assert len(result["rejected_days"]) == 9
    assert len(result["frame"]) == 96
    assert result["overall"][0]["quality_score"] < 70


def test_daily_score_boundary_and_composite_component_scores():
    from nilm.analysis.target_drift import gate_target_quality
    idx = pd.date_range("2026-01-01", periods=96, freq="15min")
    frame = pd.DataFrame({"p1": np.nan}, index=idx)
    frame.loc[idx[:48], "p1"] = 0.
    assert gate_target_quality(frame, ["p1"], {"min_score": 50})["passed"]
    assert not gate_target_quality(frame, ["p1"], {"min_score": 50.01})["passed"]
    composite = pd.DataFrame({"p1": -10., "p2": 100.}, index=idx)
    result = gate_target_quality(composite, ["p1", "p2"], {"min_score": 70})
    assert not result["passed"]  # positive sum cannot hide a bad component


def test_chinese_csv_headers_and_values_roundtrip(tmp_path):
    from nilm.analysis.drift_csv import CSV_HEADERS, write_drift_csv
    frame = pd.DataFrame({"channel": ["target"], "mean": [12.5], "status": ["OK"],
                          "on_ks_distance": [.2], "off_current_points": [96]})
    path = tmp_path / "table.csv"
    write_drift_csv(frame, path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    result = pd.read_csv(path)
    assert list(result.columns) == [CSV_HEADERS[c] for c in frame.columns]
    assert result.iloc[0]["分析通道"] == "target"
    assert result.iloc[0]["平均功率（W）"] == 12.5
    assert result.iloc[0]["状态"] == "OK"
    empty = tmp_path / "empty.csv"
    write_drift_csv(frame.iloc[:0], empty)
    assert pd.read_csv(empty).empty
    assert list(pd.read_csv(empty).columns) == list(result.columns)


def test_chinese_schema_covers_generated_drift_and_quality_fields(tmp_path):
    from nilm.analysis.drift_csv import write_drift_csv
    from nilm.analysis.target_drift import gate_target_quality
    idx = pd.date_range("2026-01-01", periods=96 * 3, freq="15min")
    frame = pd.DataFrame({"p1": np.tile(np.repeat([0., 20.], 48), 3)}, index=idx)
    frame.loc[idx[10], "p1"] = np.nan
    result = analyze_frame(frame, ["p1"], 10, reference_days=1, window_days=1, min_samples=1)
    quality = gate_target_quality(frame, ["p1"], {"min_score": 50})
    for name, rows in {**result, "quality": quality["overall"], "quality_daily": quality["daily"]}.items():
        write_drift_csv(pd.DataFrame(rows), tmp_path / (name + ".csv"))
    import pytest
    with pytest.raises(ValueError, match="缺少中文表头映射"):
        write_drift_csv(pd.DataFrame({"new_unknown_field": [1]}), tmp_path / "unknown.csv")


def test_whole_period_power_bins_weighted_from_daily():
    from nilm.analysis.target_drift import daily_power_bins, aggregate_power_bins
    idx = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 00:15", "2026-01-01 00:30",
                          "2026-01-03 00:00", "2026-01-03 00:15", "2026-01-03 00:30"])
    target = pd.Series([0., 10., np.nan, 100., 200., 300.], index=idx)
    daily = daily_power_bins(target, 10, edges=[0, 10, 100, 200])
    pooled = aggregate_power_bins(daily)
    assert len(pooled) == 3  # [10,100), [100,200), [200,+inf)
    assert sum(r["bin_points"] for r in pooled) == 4
    assert np.isclose(sum(r["bin_ratio"] for r in pooled), 1.)
    assert all(r["analyzed_days"] == 2 and r["total_missing_points"] == 1 for r in pooled)
    assert all(r["total_on_points"] == 4 and r["total_off_points"] == 1 for r in pooled)
    assert pooled[0]["bin_points"] == 1  # exact threshold included
    assert pooled[-1]["bin_points"] == 2
    assert pooled[-1]["bin_mean_w"] == 250
    assert pooled[-1]["bin_ratio"] == .5  # pooled 2/4, not daily mean
    assert pooled[-1]["bin_observed_days"] == 1
    assert np.isclose(sum(r["bin_energy_proxy_kwh"] for r in pooled), 610 * .25 / 1000)
    assert aggregate_power_bins([]) == []


def test_power_bin_validation_and_tails():
    import pytest
    from nilm.analysis.target_drift import daily_power_bins, validate_power_bin_edges
    for edges in ([], [1, 1], [2, 1], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            validate_power_bin_edges(edges)
    series = pd.Series([-2., 0., 10., np.inf], index=pd.date_range("2026-01-01", periods=4, freq="15min"))
    rows = daily_power_bins(series, 10, edges=[0, 10])
    assert [r["bin_points"] for r in rows] == [1]
    assert sum(r["bin_on_points"] for r in rows) == 1
    assert rows[0]["power_bin_lower_w"] == 10 and rows[-1]["power_bin_upper_w"] is None


def test_on_power_bins_no_on_and_nonstandard_threshold():
    from nilm.analysis.target_drift import daily_power_bins, aggregate_power_bins
    idx = pd.date_range("2026-01-01", periods=5, freq="15min")
    rows = daily_power_bins(pd.Series([0., 5., 20., 25., np.nan], index=idx), 25, edges=[0, 10, 100])
    assert rows[0]["power_bin_lower_w"] == 25
    assert sum(r["bin_points"] for r in rows) == 1
    assert rows[0]["bin_mean_w"] == 25
    off = daily_power_bins(pd.Series(0., index=idx), 25, edges=[0, 10, 100])
    pooled = aggregate_power_bins(off)
    assert all(r["bin_ratio"] is None and r["power_bin_status"] == "NO_ON_SAMPLES" for r in pooled)
    assert all(r["total_on_points"] == 0 and r["on_observed_days"] == 0 for r in pooled)
    assert all(r["bin_points"] == 0 and r["bin_mean_w"] is None and r["bin_energy_proxy_kwh"] == 0 for r in pooled)
