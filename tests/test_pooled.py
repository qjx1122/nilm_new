"""pooled 通用链路：normalize + pooled_splits + pooled_task 烟雾（新增，不影响单用户）。"""

import numpy as np
import pandas as pd
import pytest

from nilm.pooled_runtime.preprocess.normalize import (apply_branch_scale, apply_pt_ct,
                                       cap_from_bus, compute_cap,
                                       denormalize_target, normalize_features,
                                       normalize_target)
from nilm.pooled_runtime.preprocess.pooled_splits import (assign_pooled_splits, louo_folds,
                                           split_mask_for_index)


def test_compute_cap_and_roundtrip():
    s = pd.Series([0.0, 100.0, 200.0, 1000.0])
    cap = compute_cap(s, quantile=0.95)
    assert cap == pytest.approx(880.0)
    y = pd.Series([0.0, 100.0, 500.0])
    yn = normalize_target(y, cap)
    assert np.allclose(denormalize_target(yn.to_numpy(), cap), y.to_numpy())
    # 空/零回退
    assert compute_cap(pd.Series([], dtype=float)) == 1.0


def test_normalize_features_only_power_cols():
    idx = pd.date_range("2026-01-01", periods=3, freq="15min")
    feat = pd.DataFrame({
        "pbus": [100.0, 200.0, 300.0],
        "pa": [50.0, 100.0, 150.0],
        "ua": [220.0, 220.0, 220.0],
        "pfa": [0.9, 0.9, 0.9],
        "slot": [0, 1, 2],
        "roll_mean_p_1h": [100.0, 150.0, 200.0],
        "imb_p": [0.1, 0.2, 0.3],
    }, index=idx)
    out = normalize_features(feat, cap=100.0)
    assert out["pbus"].tolist() == [1.0, 2.0, 3.0]
    assert out["pa"].tolist() == [0.5, 1.0, 1.5]
    assert out["roll_mean_p_1h"].tolist() == [1.0, 1.5, 2.0]
    # 非功率列不变
    assert out["ua"].tolist() == [220.0, 220.0, 220.0]
    assert out["slot"].tolist() == [0, 1, 2]
    assert out["imb_p"].tolist() == [0.1, 0.2, 0.3]
    # 原表不变
    assert feat["pbus"].tolist() == [100.0, 200.0, 300.0]


def test_cap_from_bus():
    idx = pd.date_range("2026-01-01", periods=4, freq="15min")
    bus = pd.DataFrame({"pa": [10.0, 20.0, 30.0, 40.0],
                        "pb": [0.0, 0.0, 0.0, 0.0],
                        "pc": [0.0, 0.0, 0.0, 0.0]}, index=idx)
    assert cap_from_bus(bus, quantile=0.5) == pytest.approx(25.0)


def test_louo_folds():
    folds = louo_folds(["b", "a", "c"])
    assert len(folds) == 3
    for train, held in folds:
        assert held not in train and len(train) == 2
    with pytest.raises(ValueError):
        louo_folds(["only_one"])


def _make_user_frame(n_days=10, on=True):
    idx = pd.date_range("2026-01-01", periods=96 * n_days, freq="15min")
    y = pd.Series(500.0 if on else 5.0, index=idx)
    return idx, y, 10.0


def test_assign_pooled_splits_loo_and_time():
    frames = {"u1": _make_user_frame(10, True), "u2": _make_user_frame(10, False),
              "u3": _make_user_frame(10, True)}
    # LOO: u3 整体 test，u1/u2 内切 train/val
    assign = assign_pooled_splits(frames, ["u1", "u2"], ["u3"], val_ratio=0.2)
    assert set(assign["u3"].values()) == {"test"}
    assert set(assign["u1"].values()) <= {"train", "val"}
    # 日粒度互斥完备
    for uk in ("u1", "u2"):
        assert len(assign[uk]) == 10
    # mask 对齐
    idx, _, _ = frames["u1"]
    m = split_mask_for_index(idx, assign["u1"], "train")
    assert m.sum() > 0 and m.sum() < len(idx)
    # time 策略
    assign_t = assign_pooled_splits(frames, ["u1"], [], val_ratio=0.2, strategy="time")
    assert set(assign_t["u1"].values()) <= {"train", "val"}
    with pytest.raises(ValueError):
        assign_pooled_splits(frames, ["u1"], [], strategy="unknown")


def test_pooled_split_strategy_ignores_resolver_default_but_honors_explicit_override():
    from nilm.pipeline.pooled_task import _explicit_user_setting

    assert _explicit_user_setting({"split_strategy": "stratified_day",
                                   "_provenance": {"split_strategy": "default(硬编码)"}},
                                  "split_strategy") is None
    assert _explicit_user_setting({"split_strategy": "auto",
                                   "_provenance": {"split_strategy": "user-key"}},
                                  "split_strategy") == "auto"


def test_assign_pooled_splits_auto_inner_partition_and_held_user():
    frames = {"u1": _make_user_frame(24, True), "u2": _make_user_frame(24, False),
              "held": _make_user_frame(12, True)}
    assigned = assign_pooled_splits(frames, ["u1", "u2"], ["held"],
                                    val_ratio=0.2, strategy={"u1": "auto", "u2": "auto"})
    assert set(assigned["held"].values()) == {"test"}
    for uk in ("u1", "u2"):
        assert set(assigned[uk].values()) == {"train", "val"}
        assert len(assigned[uk]) == 24


def test_pooled_task_smoke(tmp_path):
    """pooled_task 端到端烟雾：合成 2 用户 -> 训练 -> 新用户推理（ridge only 快速）。"""
    from pathlib import Path

    import yaml
    from nilm.pooled_runtime.data_io.discovery import scan_root
    from nilm.pipeline.pooled_task import run_pooled_infer, run_pooled_train

    data_root = tmp_path / "data"
    (data_root / "trains").mkdir(parents=True)
    (data_root / "infers").mkdir(parents=True)
    rng = np.random.default_rng(0)
    # 2 个训练用户：总线 5min(288/天) + 分路 15min(96/天)，10 天
    for uk, scale in (("800080270001_4200000000001", 1.0), ("800080270002_4200000000002", 2.0)):
        device, user = uk.split("_")
        d = data_root / "trains" / uk
        d.mkdir(parents=True)
        idx5 = pd.date_range("2026-01-01", periods=288 * 10, freq="5min")
        on = (idx5.hour >= 8) & (idx5.hour < 18)
        # kW 口径：raw 功率 5e8 -> 二次 5e5W -> 一次 500kW（与分路 400kW 对齐）
        pbus = np.where(on, 500.0 * scale, 20.0 * scale) * 1e6 + rng.normal(0, 5e6, len(idx5))
        bus = pd.DataFrame({
            "event_time": idx5.strftime("%Y-%m-%d %H:%M:%S"),
            "load_iden_data9": 220000.0, "load_iden_data45": 220000.0, "load_iden_data81": 220000.0,
            "load_iden_data1": pbus / 220000.0, "load_iden_data37": 0.0, "load_iden_data73": 0.0,
            "load_iden_data7": pbus, "load_iden_data43": 0.0, "load_iden_data79": 0.0,
            "load_iden_data8": 0.95, "load_iden_data44": 0.95, "load_iden_data80": 0.95,
        })
        bus.to_csv(d / f"e241_{device}_{user}-Ch1-260101-260110.csv", index=False)
        idx15 = pd.date_range("2026-01-01", periods=96 * 10, freq="15min")
        on15 = (idx15.hour >= 8) & (idx15.hour < 18)
        target = np.where(on15, 400.0 * scale, 0.0) + rng.normal(0, 3, len(idx15))
        # Two physical channels are configured as the same device semantic across users.
        br = pd.DataFrame({"time": idx15.strftime("%Y-%m-%d %H:%M:%S"),
                           "p1": target, "p2": target})
        br.to_csv(d / f"{user}-260101-260110.csv", index=False)
    # 推理用户：只有总线
    uk_new = "800080270003_4200000000003"
    device, user = uk_new.split("_")
    d = data_root / "infers" / uk_new
    d.mkdir(parents=True)
    idx5 = pd.date_range("2026-01-01", periods=288 * 5, freq="5min")
    on = (idx5.hour >= 8) & (idx5.hour < 18)
    pbus = np.where(on, 500.0, 20.0) * 1e6 + rng.normal(0, 5e6, len(idx5))
    bus = pd.DataFrame({
        "event_time": idx5.strftime("%Y-%m-%d %H:%M:%S"),
        "load_iden_data9": 220000.0, "load_iden_data45": 220000.0, "load_iden_data81": 220000.0,
        "load_iden_data1": pbus / 220000.0, "load_iden_data37": 0.0, "load_iden_data73": 0.0,
        "load_iden_data7": pbus, "load_iden_data43": 0.0, "load_iden_data79": 0.0,
        "load_iden_data8": 0.95, "load_iden_data44": 0.95, "load_iden_data80": 0.95,
    })
    bus.to_csv(d / f"e241_{device}_{user}-Ch1-260101-260105.csv", index=False)

    base_cfg = yaml.safe_load(open("configs/base_universal.yaml", encoding="utf-8"))
    # 烟雾只用 ridge（transformer 慢），epochs 不影响 ridge
    base_cfg["models"] = [{"name": "ridge", "params": {"alpha": 1.0, "off_weight": 1.0, "off_thr_w": 10.0}}]
    base_cfg["quality"]["day_gate"] = False
    base_cfg["quality"]["min_days"] = 1
    base_cfg["preprocess"]["min_overlap"] = 0.1
    base_cfg["pooled"]["pbus_mode"] = "auto"
    # Auto must not instantiate/fit a candidate model; this deliberately names
    # an unconfigured selector to guard against regression to candidate training.
    base_cfg["pooled"]["pbus_auto_selector_model"] = "transformer"

    scans = {r.user_key: r for r in scan_root(data_root / "trains", "train") if r.ok}
    assert len(scans) == 2
    user_cfgs = {
        uk: {"target_col": ("p1" if uk.endswith("0001") else "p1+p2"),
             "target_semantic": "device_x_active_power",
             "on_thr_w": 10.0, "split_ratios": [0.6, 0.2, 0.2],
             "split_strategy": "auto", "pbus_mode": ("raw" if uk.endswith("0001") else "scaled"),
             "post_min_on": "auto",
             "post_fill_short_off": "auto", "decision_thr_w": "auto", "branch_scale": 1.0}
        for uk in scans
    }
    out_root = tmp_path / "outputs"
    res = run_pooled_train(sorted(scans.keys()), scans, user_cfgs, base_cfg,
                           out_root, target_col="p1", loo=False)
    assert res.status == "OK", res.message
    assert (Path(res.output_dir) / "meta.json").exists()
    pooled_meta = __import__("json").loads((Path(res.output_dir) / "meta.json").read_text(encoding="utf-8"))
    version = __import__("json").loads((Path(res.output_dir) / "version.json").read_text(encoding="utf-8"))
    assert pooled_meta["provenance"] == version and version["model_version"] == "V1"
    assert version["stage"] == "train" and version["models"] == ["ridge"] and version["git"]["commit"]
    assert pooled_meta["target_semantic"] == "device_x_active_power"
    assert len(pooled_meta["config_sha256"]) == 64
    assert pooled_meta["training_config_snapshot"]["models"] == base_cfg["models"]
    assert pooled_meta["selected_model_by_validation"] in {"ridge", "transformer"}
    assert "eligible_models" in pooled_meta["model_selection_decision"]
    assert pooled_meta["model_selection_decision"]["selection_source"] == "training_validation_policy_days_only"
    assert set(pooled_meta["state_power_fusion_by_model"]) == set(pooled_meta["models"])
    assert (Path(res.output_dir) / "metrics_power_fusion_by_user.csv").exists()
    assert set(pooled_meta["train_sample_count_by_user"]) == set(pooled_meta["train_users"])
    assert set(pooled_meta["target_col_by_user"].values()) == {"p1", "p1+p2"}
    assert set(pooled_meta["target_component_count_by_user"].values()) == {1, 2}
    assert "target_component_count" in pooled_meta["feature_names"]
    assert pooled_meta["pbus_mode_requested"] == "auto"
    assert pooled_meta["pbus_mode_selected"] in {"raw", "scaled"}
    assert pooled_meta["pbus_mode_auto_validation"]["candidate_training"] is False
    assert pooled_meta["pbus_mode_auto_validation"]["selected"] == "raw"
    assert pooled_meta["pbus_mode_auto_validation"]["fallback_mode"] == "raw"
    assert set(pooled_meta["split_strategy_effective_by_train_user"].values()) == {"auto"}
    assert pooled_meta["postprocess_validation_calibration_by_model"]["ridge"]["selection_split"] == "separate_training_validation_day_blocks"
    assert (Path(res.output_dir) / "models" / "ridge.pkl").exists()
    assert (Path(res.output_dir) / "metrics_by_user.csv").exists()
    assert (Path(res.output_dir) / "metrics_postprocessed_by_user.csv").exists()
    assert (Path(res.output_dir) / "metrics_postprocessed_by_split.csv").exists()

    # LOUO safety: each held user is test-only; calibration records only the
    # remaining training user's validation data.
    loo_root = tmp_path / "loo_outputs"
    loo_res = run_pooled_train(sorted(scans.keys()), scans, user_cfgs, base_cfg,
                               loo_root, target_col="p1", loo=True)
    assert loo_res.status == "OK", loo_res.message
    loo_version = __import__("json").loads((Path(loo_res.output_dir) / "version.json").read_text())
    assert loo_version["model_version"] == "V1" and loo_version["stage"] == "loo"
    assert (Path(loo_res.output_dir) / "louo_postprocessed_summary.csv").exists()
    assert (Path(loo_res.output_dir) / "louo_postprocessed_summary.json").exists()
    assert (Path(loo_res.output_dir) / "louo_deployed_state_summary.csv").exists()
    assert (Path(loo_res.output_dir) / "louo_state_head_summary.csv").exists()
    assert (Path(loo_res.output_dir) / "louo_state_head_postprocessed_summary.csv").exists()
    for held in scans:
        fold = Path(loo_res.output_dir) / f"loo_hold_{held}"
        fold_meta = __import__("json").loads((fold / "meta.json").read_text(encoding="utf-8"))
        assert fold_meta["provenance"] == loo_version
        assert __import__("json").loads((fold / "version.json").read_text()) == loo_version
        assert fold_meta["test_users"] == [held]
        calibrated_users = fold_meta["postprocess_validation_calibration_by_model"]["ridge"]["calibrated_users"]
        assert held not in calibrated_users
        assert set(calibrated_users).issubset(set(fold_meta["train_users"]))
        assert fold_meta["pbus_mode_auto_validation"]["requested"] == "auto"
        assert fold_meta["pbus_mode_auto_validation"]["candidate_training"] is False
        assert fold_meta["pbus_mode_auto_validation"]["selected"] == "raw"

    infer_scans = {r.user_key: r for r in scan_root(data_root / "infers", "infer") if r.ok}
    assert uk_new in infer_scans
    res2 = run_pooled_infer(uk_new, infer_scans[uk_new],
                            {"target_col": "p1", "target_semantic": "device_x_active_power",
                             "on_thr_w": 10.0, "decision_thr_w": 999.0,
                             "post_min_on": 96, "post_fill_short_off": 0,
                             "branch_scale": 1.0},
                            base_cfg, out_root, target_col="p1")
    assert res2.status == "OK", res2.message
    assert (Path(res2.output_dir) / "predictions" / "inference_result.csv").exists()
    infer_meta = __import__("json").loads((Path(res2.output_dir) / "meta.json").read_text(encoding="utf-8"))
    infer_version = __import__("json").loads((Path(res2.output_dir) / "version.json").read_text())
    assert infer_version["training_provenance"] == version and infer_version["models"] == ["ridge"]
    assert infer_meta["provenance"] == infer_version
    assert infer_meta["target_component_count"] == 1
    assert infer_meta["target_col_spec"] == "p1"
    pooled_choice = pooled_meta["postprocess_validation_calibration_by_model"]["ridge"]
    assert infer_meta["decision_thr_w"] == pytest.approx(pooled_choice["decision_thr_w"])
    assert infer_meta["post_min_on"] == pooled_choice["post_min_on"]
    assert infer_meta["post_fill_short_off"] == pooled_choice["post_fill_short_off"]

    # A saved relative policy resolves against the *new* user's configured on
    # threshold, not the training median reference value or held-out labels.
    import json
    pooled_choice.update({"threshold_mode": "on_thr_ratio", "decision_thr_ratio": 1.5})
    pooled_meta.pop("provenance")  # legacy model without source version metadata
    (Path(res.output_dir) / "meta.json").write_text(json.dumps(pooled_meta), encoding="utf-8")
    relative_result = run_pooled_infer(
        uk_new, infer_scans[uk_new],
        {"target_col": "p1", "target_semantic": "device_x_active_power", "on_thr_w": 20.0,
         "_provenance": {"on_thr_w": "user-key"}, "branch_scale": 1.0},
        base_cfg, out_root, universal_dir=res.output_dir, target_col="p1")
    assert relative_result.status == "OK", relative_result.message
    relative_meta = json.loads((Path(relative_result.output_dir) / "meta.json").read_text())
    assert relative_meta["provenance"]["training_provenance"] is None
    assert relative_meta["decision_thr_w"] == pytest.approx(30.0)
    assert relative_meta["threshold_resolution"]["decision_thr_w_source"] == "pooled_on_thr_ratio"
    assert relative_meta["deployment_state_path"] == "power"


def test_apply_pt_ct():
    idx = pd.date_range("2026-01-01", periods=2, freq="15min")
    bus = pd.DataFrame({"ua": [220.0, 220.0], "ia": [10.0, 20.0],
                        "pa": [2200.0, 4400.0], "pfa": [0.9, 0.9]}, index=idx)
    out = apply_pt_ct(bus, pt_ratio=2.0, ct_ratio=3.0)
    assert out["ua"].tolist() == [440.0, 440.0]
    assert out["ia"].tolist() == [30.0, 60.0]
    assert out["pa"].tolist() == pytest.approx([13.2, 26.4])  # pt*ct/1000=0.006 转 kW
    assert out["pfa"].tolist() == [0.9, 0.9]  # pf 不动
    # 默认 1.0 仅功率 W->kW /1000
    assert apply_pt_ct(bus)["pa"].tolist() == pytest.approx([2.2, 4.4])


def test_pt_ct_config_defaults():
    from nilm.pooled_runtime.common.contracts import CONFIG_RULES
    from nilm.pooled_runtime.pipeline.user_config import resolve_user_config
    assert CONFIG_RULES["pt_ratio"]["default"] == 1.0
    assert CONFIG_RULES["ct_ratio"]["default"] == 1.0
    cfg = {"_default": {"on_thr_w": 10.0}, "800080270001_4200000000001": {"target_col": "p1"}}
    merged = resolve_user_config("800080270001_4200000000001", cfg)
    assert merged["pt_ratio"] == 1.0 and merged["ct_ratio"] == 1.0
    cfg2 = {"800080270001_4200000000001": {"target_col": "p1", "pt_ratio": 2.0, "ct_ratio": 3.0}}
    merged2 = resolve_user_config("800080270001_4200000000001", cfg2)
    assert merged2["pt_ratio"] == 2.0 and merged2["ct_ratio"] == 3.0


def test_apply_branch_scale():
    idx = pd.date_range("2026-01-01", periods=2, freq="15min")
    br = pd.DataFrame({"p2": [500.0, 1000.0], "p1": [200.0, 300.0]}, index=idx)
    out = apply_branch_scale(br, scale=0.001)
    assert out["p2"].tolist() == [0.5, 1.0]
    assert out["p1"].tolist() == [0.2, 0.3]
    # 默认 1.0 不变（kW 直通）
    assert apply_branch_scale(br)["p2"].tolist() == [500.0, 1000.0]


def test_branch_scale_config_defaults():
    from nilm.pooled_runtime.common.contracts import CONFIG_RULES
    from nilm.pooled_runtime.pipeline.user_config import resolve_user_config
    assert CONFIG_RULES["branch_scale"]["default"] == 1.0
    cfg = {"_default": {"on_thr_w": 10.0}, "800080270001_4200000000001": {"target_col": "p1"}}
    merged = resolve_user_config("800080270001_4200000000001", cfg)
    assert merged["branch_scale"] == 1.0
    cfg2 = {"800080270001_4200000000001": {"target_col": "p1", "branch_scale": 0.001}}
    merged2 = resolve_user_config("800080270001_4200000000001", cfg2)
    assert merged2["branch_scale"] == 0.001


def test_quality_before_ptct():
    """质量在二次侧打分：二次 100V 通过、一次 10000V 超 BOUNDS 1000V 失败。"""
    from nilm.data_io.validator import daily_quality_table
    idx = pd.date_range("2026-01-01", periods=96, freq="15min")
    bus_sec = pd.DataFrame({"ua": [100.0] * 96, "ia": [5.0] * 96,
                            "pa": [500.0] * 96, "pfa": [0.95] * 96}, index=idx)
    br = pd.DataFrame({"p2": [500.0] * 96}, index=idx)
    q_sec = daily_quality_table(bus_sec, br, 96, 70, False)
    assert int(q_sec["qualified"].sum()) == 1
    bus_pri = apply_pt_ct(bus_sec, pt_ratio=100.0, ct_ratio=120.0)
    q_pri = daily_quality_table(bus_pri, br, 96, 70, False)
    assert int(q_pri["qualified"].sum()) == 0


def test_pooled_runtime_has_private_module_namespace():
    """Pooled implementation must not import mutable single-user modules."""
    import inspect
    from nilm.pipeline import pooled_task
    from nilm.pooled_runtime import preprocess
    from nilm.preprocess import features as single_features
    from nilm.pooled_runtime.preprocess import features as pooled_features

    assert inspect.getfile(single_features) != inspect.getfile(pooled_features)
    assert pooled_task.build_features is pooled_features.build_features
    assert pooled_task.build_features is not single_features.build_features
    assert pooled_task.build_features.__module__.startswith("nilm.pooled_runtime.")


def test_split_logic_matches_single_user_implementation():
    """Keep private pooled splits behavior aligned with current single-user splits."""
    from nilm.preprocess.splits import initial_split as single_initial_split
    from nilm.pooled_runtime.preprocess.splits import initial_split as pooled_initial_split

    index = pd.date_range("2026-01-01", periods=28 * 96, freq="15min")
    day_no = (index.normalize() - index.normalize()[0]).days.to_numpy()
    target = pd.Series(np.where(day_no % 4 < 2, 75.0, 0.0), index=index)
    ratios = [0.6, 0.2, 0.2]
    strategies = ("time", "stratified_day", "stratified", "global_stratified",
                  "stratified_by_state", "auto")
    for strategy in strategies:
        expected = single_initial_split(index, ratios, strategy, target=target, on_thr_w=20.0)
        actual = pooled_initial_split(index, ratios, strategy, target=target, on_thr_w=20.0)
        for split in expected:
            assert np.array_equal(expected[split].to_numpy(), actual[split].to_numpy()), strategy
