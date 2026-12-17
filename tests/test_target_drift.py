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


def test_quality_full_grid_gap_fails_and_exclusion_not_missing():
    from nilm.analysis.target_drift import gate_target_quality
    idx = pd.date_range("2026-01-01", periods=96 * 3, freq="15min")
    frame = pd.DataFrame({"p1": 10.}, index=idx).drop(idx[96:192])
    quality = dict(min_score=70, min_coverage=.15, max_missing_rate=.9, min_days=1)
    result = gate_target_quality(frame, ["p1"], quality)
    assert not result["passed"] and result["frame"].empty
    assert result["overall"][0]["coverage_rate"] == 2 / 3
    excluded = gate_target_quality(frame, ["p1"], quality, time_spec={"exclude": [["2026-01-02", "2026-01-02"]]})
    assert excluded["passed"] and len(excluded["frame"]) == 192


def test_quality_bad_day_removed_only_after_full_range_passes():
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
    frame = frame.drop(range(96, 192))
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
    assert pd.read_csv(report / "status.csv").iloc[0]["status"] == "DATA_QUALITY_FAILED"
    assert pd.read_csv(report / "comparisons.csv").empty
    assert pd.read_csv(report / "daily.csv").empty
    assert not pd.read_csv(report / "quality.csv").empty
    assert "未定阈值" in (report / "summary.md").read_text(encoding="utf-8")
