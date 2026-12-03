"""Independent generalized model: leakage, contracts, CLI and outputs."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from general_nilm_v2.config import resolve_user_config
from general_nilm_v2.data import load_user
from general_nilm_v2.model import causal_features, fit_weak_label, weak_probability
from general_nilm_v2.pipeline import (daily_energy, events, load_bundle, monthly_energy, new_output,
                                      predict_frame, state_metrics, train_bundle)
from general_nilm_v2.__main__ import main


FORBIDDEN = ("on_thr_w", "post_min_on", "post_fill_short_off", "decision_thr_w", "pbus_mode", "split_strategy")
USERS = [f"80008027000{i}_420000000000{i}" for i in range(1, 4)]


@pytest.fixture
def example(tmp_path):
    root = tmp_path / "data"
    user_cfg = {"_default": {"target_semantic": "CAC_P", "pt_ratio": 1, "ct_ratio": 1, "branch_scale": 1}}
    fmap = {k: {"ch": 1, "column": k, "multiplier": 1.0} for k in ("pa", "pb", "pc")}
    for i, user in enumerate(USERS):
        device, meter = user.split("_")
        folder = root / "trains" / user
        folder.mkdir(parents=True)
        ts = pd.date_range("2026-01-01", periods=8 * 288, freq="5min")
        on = (ts.hour >= 8) & (ts.hour < 18)
        rng = np.random.default_rng(i)
        target = np.where(on, 10.0 + i, 0.05)
        bus = target + 2 + rng.normal(0, .05, len(ts))
        bus_frame = pd.DataFrame({"event_time": ts, "pa": bus * 1000, "pb": 0., "pc": 0.})
        bus_frame.to_csv(folder / f"e241_{device}_{meter}-Ch1-260101-260108.csv", index=False)
        bt = pd.date_range("2026-01-01", periods=8 * 96, freq="15min")
        on15 = (bt.hour >= 8) & (bt.hour < 18)
        power = np.where(on15, 10.0 + i, 0.05)
        pd.DataFrame({"time": bt, "p1": power * .6, "p2": power * .4}).to_csv(
            folder / f"{meter}-260101-260108.csv", index=False)
        user_cfg[user] = {"target_col": "p1+p2", **{k: "legacy value" for k in FORBIDDEN}}
    cp = tmp_path / "users.json"; cp.write_text(json.dumps(user_cfg))
    fp = tmp_path / "mapping.yaml"; fp.write_text(yaml.safe_dump({"bus_field_map": fmap, "pooled": {"split_strategy": "ignored"}}))
    return root, user_cfg, fmap, cp, fp


def test_isolation_forbidden_fields_and_imports():
    user = USERS[0]
    cfg = {"_default": {"pt_ratio": 2}, user: {"target_col": "p1", **dict.fromkeys(FORBIDDEN, "bad")}}
    a = resolve_user_config(cfg, user, {"pa": {"ch": 1, "column": "x"}})
    cfg[user].update(dict.fromkeys(FORBIDDEN, {"invalid": "value"}))
    b = resolve_user_config(cfg, user, {"pa": {"ch": 1, "column": "x"}})
    assert a == b
    assert not set(a).intersection(FORBIDDEN)
    for file in Path("general_nilm_v2").glob("*.py"):
        tree = ast.parse(file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("nilm")
            elif isinstance(node, ast.Import):
                assert all(not alias.name.startswith("nilm") for alias in node.names)


def test_features_are_causal_and_gaps_reset_context(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]
    frame = load_user(root / "trains" / user, resolve_user_config(cfg, user, fmap), training=True)
    x, scale, valid = causal_features(frame, 10.)
    changed = frame.copy()
    changed.loc[changed.index[300]:, "bus_kw"] *= 1000
    xx, ss, _ = causal_features(changed, 10.)
    assert np.allclose(x[:300], xx[:300])
    assert np.allclose(scale[:301], ss[:301])  # scale uses only prior data
    frame.loc[frame.index[5], "bus_kw"] = np.nan
    x, _, valid = causal_features(frame, 10.)
    assert not valid[5] and x[6, 2] == 0  # delta resets after missing bin


def test_weak_labels_fit_only_on_passed_training_samples():
    label = fit_weak_label(np.r_[np.zeros(300), np.ones(300) * 20])
    assert label["usable"]
    p = weak_probability([0, 20], label)
    assert p[0] < .25 and p[1] > .75
    assert not fit_weak_label(np.ones(100))["usable"]


def test_energy_missing_and_event_boundaries():
    idx = pd.date_range("2026-01-01", periods=5, freq="15min")
    df = pd.DataFrame({"interval_start": idx, "target_kw": [1., 2., np.nan, 2., 0.],
                       "target_kwh": [.25, .5, np.nan, .5, 0.],
                       "state": pd.array([0, 1, None, 1, 0], dtype="Int64")})
    ev = events(df)
    assert len(ev) == 2
    assert bool(ev.iloc[0].start_observed) and not bool(ev.iloc[0].stop_observed)
    assert not bool(ev.iloc[1].start_observed) and bool(ev.iloc[1].stop_observed)
    d = daily_energy(df).iloc[0]; month = monthly_energy(df).iloc[0]
    assert d.target_kwh == pytest.approx(1.25) and d.covered_intervals == 4 and d.coverage == pytest.approx(4/96)
    assert month.target_kwh == pytest.approx(1.25) and month.coverage == pytest.approx(4/(96*31))
    assert state_metrics(df, None)["status"] == "independent_state_truth_not_supplied"


def test_end_to_end_loo_and_infer_no_labels(example, tmp_path, capsys):
    root, cfg, fmap, cp, fp = example
    output = tmp_path / "v2_results"
    opts = ["--data-root", str(root), "--user-config", str(cp), "--field-map-config", str(fp),
            "--output-root", str(output), "--users", *USERS]
    assert main(["--stage", "loo", *opts]) == 0
    out = Path(json.loads(capsys.readouterr().out)["output_dir"])
    summary = json.loads((out / "loo_summary.json").read_text())
    assert len(summary) == 3
    for user in USERS:
        fold = out / ("loo_hold_" + user)
        meta = json.loads((fold / "meta.json").read_text())
        assert user not in meta["training_users"]
        assert user not in meta["weak_labels_training_only"]
        assert meta["target_semantic"] == "CAC_P"
        assert (fold / "events.csv").exists() and (fold / "monthly_energy.csv").exists()
        assert json.loads((fold / "metrics.json").read_text())["state"]["status"] == "independent_state_truth_not_supplied"
    held = USERS[0]
    fold = out / ("loo_hold_" + held)
    # Inference falls back to trains directory but must not open any branch CSV.
    branch = next((root / "trains" / held).glob("420*.csv"))
    branch.write_text("this,branch,is,not,valid\n")
    assert main(["--stage", "infer", "--data-root", str(root), "--user-config", str(cp),
                 "--field-map-config", str(fp), "--output-root", str(output),
                 "--user-key", held, "--model-dir", str(fold)]) == 0
    infer = Path(json.loads(capsys.readouterr().out)["output_dir"])
    inf = pd.read_csv(infer / "predictions.csv")
    test = pd.read_csv(fold / "predictions.csv")
    assert np.allclose(inf.target_kw, test.target_kw, equal_nan=True)
    assert np.allclose(inf.state_probability, test.state_probability, equal_nan=True)


def test_never_write_into_existing_user_output_tmp():
    with pytest.raises(ValueError):
        new_output(Path("output_tmp") / "v2", "test")


def test_train_validation_and_held_out_label_isolation(example):
    root, cfg, fmap, *_ = example
    configs = {u: resolve_user_config(cfg, u, fmap) for u in USERS}
    frames = {u: load_user(root / "trains" / u, configs[u], training=True) for u in USERS}
    train = USERS[1:]
    model, meta = train_bundle({u: frames[u] for u in train}, {u: configs[u] for u in train}, semantic="CAC_P")
    original = predict_frame(frames[USERS[0]], model, meta)
    held_changed = frames[USERS[0]].copy(); held_changed["target_kw"] = 999999
    changed = predict_frame(held_changed, model, meta)
    assert np.allclose(original.target_kw, changed.target_kw, equal_nan=True)
    assert USERS[0] not in meta["training_users"] and USERS[0] not in meta["split_days_by_user"]
    # Training weak mixture must not use validation targets.
    modified = {u: frames[u].copy() for u in train}
    for u in train:
        val_days = meta["split_days_by_user"][u]["validation_days"]
        modified[u].loc[modified[u].index.strftime("%Y-%m-%d").isin(val_days), "target_kw"] = 8888.
    m2, meta2 = train_bundle(modified, {u: configs[u] for u in train}, semantic="CAC_P")
    assert meta["weak_labels_training_only"] == meta2["weak_labels_training_only"]
    for k in ("mean", "std", "state_weights", "base", "on", "off"):
        assert np.allclose(model[k], m2[k])
    # Threshold may change due to validation, but held-out targets never select it.


def test_forbidden_configuration_changes_do_not_change_model(example):
    root, cfg, fmap, *_ = example
    def run(conf):
        configs = {u: resolve_user_config(conf, u, fmap) for u in USERS}
        frames = {u: load_user(root / "trains" / u, configs[u], training=True) for u in USERS}
        model, meta = train_bundle(frames, configs, semantic="CAC_P")
        return model, meta, predict_frame(frames[USERS[0]], model, meta)
    m1, meta1, pred1 = run(cfg)
    changed = json.loads(json.dumps(cfg))
    for i, user in enumerate(USERS):
        for k in FORBIDDEN:
            if i == 0:
                changed[user].pop(k, None)
            else:
                changed[user][k] = [None, {"invalid": ["x"]}, -1e100, "bad"]
    m2, meta2, pred2 = run(changed)
    assert meta1 == meta2
    for k in m1:
        assert np.array_equal(m1[k], m2[k])
    pd.testing.assert_frame_equal(pred1, pred2)


def test_csv_multiplier_time_window_and_missing_values(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; config = resolve_user_config(cfg, user, fmap)
    config.update({"pt_ratio": 2., "ct_ratio": 3., "branch_scale": 4.,
                   "train": {"include": [["2026-01-02", "2026-01-03"]], "exclude": [["2026-01-03", "2026-01-03"]]}})
    f = load_user(root / "trains" / user, config, training=True)
    assert f.index.min() == pd.Timestamp("2026-01-02") and f.index.max() == pd.Timestamp("2026-01-02 23:45")
    assert f.loc["2026-01-02 08:00", "target_kw"] == pytest.approx(40.)
    assert 71 < f.loc["2026-01-02 08:00", "bus_kw"] < 73
    # One missing raw sample invalidates an entire 15-minute bin by default.
    path = next((root / "trains" / user).glob("e241*.csv"))
    raw = pd.read_csv(path); raw.loc[raw.event_time == "2026-01-02 08:05:00", "pa"] = -2147483648; raw.to_csv(path, index=False)
    f = load_user(root / "trains" / user, config, training=True)
    assert np.isnan(f.loc["2026-01-02 08:00", "bus_kw"])


def test_scale_resets_on_gap_and_other_requires_opt_in(example):
    root, cfg, fmap, *_ = example
    frame = load_user(root / "trains" / USERS[0], resolve_user_config(cfg, USERS[0], fmap), training=True)
    frame.iloc[50, frame.columns.get_loc("bus_kw")] = np.nan
    _, scales, _ = causal_features(frame, 123.)
    assert scales[51] == 123. and scales[66] == 123. and scales[67] != 123.
    configs = {u: resolve_user_config(cfg, u, fmap) for u in USERS[1:]}
    frames = {u: load_user(root / "trains" / u, configs[u], training=True) for u in USERS[1:]}
    model, meta = train_bundle(frames, configs, semantic="CAC_P")
    assert "other_kwh" not in predict_frame(frame, model, meta)
    assert "other_kwh" in predict_frame(frame, model, meta, bus_includes_target=True)


def test_independent_state_truth_and_events(tmp_path):
    t = pd.date_range("2026-01-01", periods=5, freq="15min")
    frame = pd.DataFrame({"interval_start": t, "state": pd.array([0, 1, 1, 0, 0], dtype="Int64")})
    p = tmp_path / "truth.csv"
    pd.DataFrame({"interval_start": t, "state": [0, 1, 1, 0, 0]}).to_csv(p, index=False)
    metric = state_metrics(frame, p)
    assert metric["f1"] == 1 and metric["start_events"]["tp"] == 1 and metric["stop_events"]["tp"] == 1
    assert metric["event_tolerance_minutes"] == 15


def test_packaged_user_config_has_seven_targets_and_transformers():
    config = json.loads(Path("configs/general_nilm_v2_users.json").read_text())
    users = {
        "800080270768_4206918577333": ("p2", 80),
        "800080270782_4206793990955": ("p2", 80),
        "800080270789_4206680982373": ("p1+p2", 160),
        "800080270802_4206647876376": ("p1+p2", 160),
        "800080270804_4206692584183": ("p1+p2+p3+p4", 100),
        "800080270870_4200008003791": ("p1", 40),
        "800080270875_4206699976725": ("p1", 160),
    }
    for user, (target, ct) in users.items():
        assert config[user]["target_col"] == target and config[user]["ct_ratio"] == ct
        assert config[user]["pt_ratio"] == 100 and config[user]["target_semantic"] == "CAC_P"


def test_train_cli_then_bus_only_infer(example, tmp_path, capsys):
    root, _, _, cp, fp = example
    outroot = tmp_path / "out"
    common = ["--data-root", str(root), "--user-config", str(cp), "--field-map-config", str(fp), "--output-root", str(outroot)]
    assert main(["--stage", "train", *common, "--users", *USERS]) == 0
    trained = Path(json.loads(capsys.readouterr().out)["output_dir"])
    model, meta = load_bundle(trained)
    assert meta["training_users"] == sorted(USERS) and (trained / "_DONE").exists()
    assert all(not set(v).intersection(FORBIDDEN) for v in meta["training_user_config"].values())
    assert main(["--stage", "infer", *common, "--user-key", USERS[0], "--model-dir", str(trained)]) == 0
    inferred = Path(json.loads(capsys.readouterr().out)["output_dir"])
    assert (inferred / "_DONE").exists() and (inferred / "daily_energy.csv").exists()


def test_state_unavailable_for_constant_target(example):
    root, cfg, fmap, *_ = example
    configs = {u: resolve_user_config(cfg, u, fmap) for u in USERS}
    frames = {u: load_user(root / "trains" / u, configs[u], training=True) for u in USERS}
    for frame in frames.values():
        frame["target_kw"] = 2.0
    model, meta = train_bundle(frames, configs, semantic="CAC_P")
    assert not meta["state_available"]
    pred = predict_frame(frames[USERS[0]], model, meta)
    assert pred.state.isna().all() and pred.state_probability.isna().all()
    assert pred.target_kw.notna().any() and (pred.quality == "state_unavailable").any()


def test_missing_ib_is_optional_and_disclosed(example):
    root, cfg, fmap, *_ = example
    fmap = dict(fmap)
    fmap.update({"ia": {"ch": 1, "column": "ia"},
                 "ib": {"ch": 1, "column": "load_iden_data37"},
                 "ic": {"ch": 1, "column": "ic"}})
    user = USERS[0]
    path = next((root / "trains" / user).glob("e241*.csv"))
    raw = pd.read_csv(path); raw["ia"] = 3.; raw["ic"] = 5.
    raw.loc[1, "ia"] = np.nan
    raw.to_csv(path, index=False)
    config = resolve_user_config(cfg, user, fmap)
    with pytest.warns(UserWarning, match="ib.*load_iden_data37"):
        frame = load_user(root / "trains" / user, config, training=True)
    assert frame.bus_kw.notna().all() and "ib" not in frame.columns
    assert frame.attrs["data_quality"]["power_fields"] == ["pa", "pb", "pc"]
    assert frame.optional_count_ib.eq(0).all() and frame.optional_count_ia.iloc[0] == 2
    x, _, _ = causal_features(frame, 10.)
    assert x[0, 9] == pytest.approx(4.)  # mean of available ia and ic; never fabricate ib
    configs = {u: resolve_user_config(cfg, u, fmap) for u in USERS[1:]}
    frames = {}
    for u in USERS[1:]:
        with pytest.warns(UserWarning):
            frames[u] = load_user(root / "trains" / u, configs[u], training=True)
    model, meta = train_bundle(frames, configs, semantic="CAC_P")
    result = predict_frame(frame, model, meta)
    assert result.optional_fields_missing.iloc[0] == "ia|ib"
    assert result.optional_fields_missing.iloc[1] == "ib"
    assert result.optional_features_quality.eq("incomplete_optional_fields").all()
    assert result.target_kw.notna().all()


def test_missing_power_fails_or_uses_real_total_only(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; config = resolve_user_config(cfg, user, fmap)
    path = next((root / "trains" / user).glob("e241*.csv"))
    raw = pd.read_csv(path)
    raw.drop(columns=["pb"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"power requires.*pb.*column pb"):
        load_user(root / "trains" / user, config, training=True)
    raw["ptotal"] = raw["pa"] + raw["pb"] + raw["pc"]
    raw.drop(columns=["pb"]).to_csv(path, index=False)
    config["bus_field_map"] = {**fmap, "ptotal": {"ch": 1, "column": "ptotal"}}
    with pytest.warns(UserWarning, match="pb"):
        result = load_user(root / "trains" / user, config, training=True)
    assert result.attrs["data_quality"]["power_fields"] == ["ptotal"]
    assert result.bus_kw.notna().all() and result.optional_count_pb.eq(0).all()


def test_missing_optional_across_train_loo_and_infer(example, tmp_path, capsys):
    root, _, fmap, cp, fp = example
    mapping = {**fmap, "ib": {"ch": 1, "column": "load_iden_data37", "multiplier": 0.001}}
    fp.write_text(yaml.safe_dump({"bus_field_map": mapping}))
    common = ["--data-root", str(root), "--user-config", str(cp), "--field-map-config", str(fp),
              "--output-root", str(tmp_path / "results")]
    with pytest.warns(UserWarning, match="ib"):
        assert main(["--stage", "loo", *common, "--users", *USERS]) == 0
    out = Path(json.loads(capsys.readouterr().out)["output_dir"])
    fold = out / ("loo_hold_" + USERS[0]); meta = json.loads((fold / "meta.json").read_text())
    assert all(v["missing_mapped_fields"] == ["ib (channel 1, column load_iden_data37)"]
               for v in meta["training_data_quality"].values())
    assert json.loads((fold / "evaluation_context.json").read_text())["data_quality"]["missing_mapped_fields"]
    with pytest.warns(UserWarning, match="ib"):
        assert main(["--stage", "infer", *common, "--user-key", USERS[0], "--model-dir", str(fold)]) == 0
    infer = Path(json.loads(capsys.readouterr().out)["output_dir"])
    prediction = pd.read_csv(infer / "predictions.csv")
    assert prediction.optional_fields_missing.eq("ib").all()
    assert prediction.target_kw.notna().all()
    assert json.loads((infer / "meta.json").read_text())["data_quality"]["missing_mapped_fields"]


@pytest.mark.parametrize("field", ["ia", "ib", "ic", "ua", "ub", "uc", "pfa", "pfb", "pfc"])
def test_each_optional_mapped_field_is_safe_when_missing(example, field):
    root, cfg, fmap, *_ = example
    user = USERS[0]
    mapping = {**fmap, field: {"ch": 1, "column": "missing_" + field}}
    with pytest.warns(UserWarning, match=field):
        frame = load_user(root / "trains" / user, resolve_user_config(cfg, user, mapping), training=True)
    assert frame.bus_kw.notna().all()
    assert frame["optional_count_" + field].eq(0).all()
    assert field not in frame.columns


@pytest.mark.parametrize("field", ["pa", "pb", "pc"])
def test_each_missing_required_phase_fails_safely(example, field):
    root, cfg, fmap, *_ = example
    user = USERS[0]
    config = resolve_user_config(cfg, user, fmap)
    path = next((root / "trains" / user).glob("e241*.csv"))
    raw = pd.read_csv(path).drop(columns=[field]); raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match=field):
        load_user(root / "trains" / user, config, training=True)


def test_phase_aggregation_uses_only_complete_simultaneous_samples(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; path = next((root / "trains" / user).glob("e241*.csv"))
    raw = pd.read_csv(path)
    raw.loc[:2, "pa"] = [1000, 100000, 3000]
    raw.loc[:2, "pb"] = [2000, np.nan, np.nan]
    raw.loc[:2, "pc"] = [3000, 300000, 3000]
    raw.to_csv(path, index=False)
    frame = load_user(root / "trains" / user, resolve_user_config(cfg, user, fmap), training=True, min_bus_samples=1)
    assert frame.bus_kw.iloc[0] == pytest.approx(6.0)
    assert frame.valid_bus_samples.iloc[0] == 1
    frame_strict = load_user(root / "trains" / user, resolve_user_config(cfg, user, fmap), training=True, min_bus_samples=3)
    assert np.isnan(frame_strict.bus_kw.iloc[0])


def test_partial_files_disclose_missing_power_and_target(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; folder = root / "trains" / user
    bp = next(folder.glob("e241*.csv")); original = pd.read_csv(bp)
    half = len(original) // 2
    original.iloc[:half].to_csv(bp, index=False)
    second = bp.with_name(bp.stem + "-1.csv")
    original.iloc[half:].drop(columns=["pb"]).to_csv(second, index=False)
    brp = next(folder.glob("420*.csv")); br = pd.read_csv(brp); half = len(br) // 2
    br.iloc[:half].to_csv(brp, index=False)
    br.iloc[half:].drop(columns=["p2"]).to_csv(brp.with_name(brp.stem + "-1.csv"), index=False)
    with pytest.warns(UserWarning) as warnings:
        frame = load_user(folder, resolve_user_config(cfg, user, fmap), training=True)
    assert any("bus files" in str(w.message) and "pb" in str(w.message) for w in warnings)
    assert any("branch files" in str(w.message) and "p2" in str(w.message) for w in warnings)
    assert frame.bus_kw.iloc[:96].notna().all() and frame.bus_kw.iloc[-96:].isna().all()
    assert frame.target_kw.iloc[:96].notna().all() and frame.target_kw.iloc[-96:].isna().all()
    assert second.name in frame.attrs["data_quality"]["bus_missing_by_file"]


def test_target_columns_casefold_across_files_and_duplicates_rejected(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; folder = root / "trains" / user
    brp = next(folder.glob("420*.csv")); br = pd.read_csv(brp); half = len(br) // 2
    br.iloc[:half].to_csv(brp, index=False)
    br.iloc[half:].rename(columns={"p1": "P1", "p2": "P2"}).to_csv(brp.with_name(brp.stem + "-1.csv"), index=False)
    frame = load_user(folder, resolve_user_config(cfg, user, fmap), training=True)
    assert frame.target_kw.notna().all()
    brp.write_text("time,p1,P1,p2\n2026-01-01,1,2,3\n")
    with pytest.raises(ValueError, match="ambiguous branch power columns"):
        load_user(folder, resolve_user_config(cfg, user, fmap), training=True)
    brp.write_text("time,p1,p1,p2\n2026-01-01,1,2,3\n")
    with pytest.raises(ValueError, match="duplicate CSV columns"):
        load_user(folder, resolve_user_config(cfg, user, fmap), training=True)


def test_inspect_reports_all_missing_headers_without_training(example, tmp_path, capsys):
    root, cfg, fmap, cp, fp = example
    mapping = {**fmap, "ib": {"ch": 1, "column": "load_iden_data37"},
               "uc": {"ch": 9, "column": "missing_uc"}}
    fp.write_text(yaml.safe_dump({"bus_field_map": mapping}))
    # Missing a required power and one target are all reported in one pass.
    user = USERS[0]; folder = root / "trains" / user
    bus = next(folder.glob("e241*.csv")); raw = pd.read_csv(bus).drop(columns=["pb"]); raw.to_csv(bus, index=False)
    branch = next(folder.glob("420*.csv")); br = pd.read_csv(branch).drop(columns=["p2"]); br.to_csv(branch, index=False)
    code = main(["--stage", "inspect", "--data-root", str(root), "--user-config", str(cp),
                 "--field-map-config", str(fp), "--users", *USERS])
    assert code == 1
    payload = json.loads(capsys.readouterr().out); assert len(payload["users"]) == 3
    result = next(r for r in payload["users"] if r["user_key"] == user)
    assert result["bus_fields"]["ib"]["status"] == "absent"
    assert result["bus_fields"]["uc"]["status"] == "absent"
    assert result["bus_fields"]["pb"]["status"] == "absent"
    assert result["target_fields"]["p2"]["status"] == "absent" and len(result["errors"]) == 2
    assert not (tmp_path / "outputs").exists()
    # Inference inspection never reads branch headers, even malformed files.
    branch_for_infer = next((root / "trains" / USERS[1]).glob("420*.csv"))
    branch_for_infer.write_bytes(b"\xff\xfeinvalid header")
    code = main(["--stage", "inspect", "--inspect-scope", "infer", "--data-root", str(root),
                 "--user-config", str(cp), "--field-map-config", str(fp), "--user-key", USERS[1]])
    result = json.loads(capsys.readouterr().out)["users"][0]
    assert code == 0 and not result["branch_files"] and "target_fields" not in result


def test_invalid_user_field_mapping_is_reported(example):
    root, cfg, fmap, *_ = example
    for invalid in ({"pa": {}}, {"pa": {"ch": 1, "column": "x", "multiplier": float("nan")}},
                    {"pa": {"ch": 1, "column": "x", "multiplier": 0}}, {"pa": None}):
        with pytest.raises(ValueError, match="bus_field_map.pa"):
            resolve_user_config(cfg, USERS[0], invalid)


def test_numeric_and_temporal_absence_fail_with_actionable_error(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; folder = root / "trains" / user; config = resolve_user_config(cfg, user, fmap)
    branch = next(folder.glob("420*.csv")); raw = pd.read_csv(branch)
    raw["p2"] = "invalid"; raw.to_csv(branch, index=False)
    with pytest.raises(ValueError, match="no nonnegative target values aligned"):
        load_user(folder, config, training=True)
    bus = next(folder.glob("e241*.csv")); raw = pd.read_csv(bus); raw["pa"] = "not numeric"; raw.to_csv(bus, index=False)
    with pytest.raises(ValueError, match="no complete 15-minute bins"):
        load_user(folder, config, training=True)


def test_inspect_partial_multifile_missing_and_duplicate_headers(example, capsys):
    root, cfg, fmap, cp, fp = example
    user = USERS[0]; folder = root / "trains" / user
    bus = next(folder.glob("e241*.csv")); raw = pd.read_csv(bus)
    raw.iloc[:100].to_csv(bus, index=False)
    raw.iloc[100:200].drop(columns=["pb"]).to_csv(bus.with_name(bus.stem + "-1.csv"), index=False)
    code = main(["--stage", "inspect", "--data-root", str(root), "--user-config", str(cp),
                 "--field-map-config", str(fp), "--user-key", user])
    report = json.loads(capsys.readouterr().out)["users"][0]
    assert code == 0 and report["status"] == "warning" and report["bus_fields"]["pb"]["status"] == "partial"
    bus.write_text("event_time,pa,pa,pb,pc\n2026-01-01,1,2,3,4\n")
    code = main(["--stage", "inspect", "--data-root", str(root), "--user-config", str(cp),
                 "--field-map-config", str(fp), "--user-key", user])
    report = json.loads(capsys.readouterr().out)["users"][0]
    assert code == 1 and any("duplicate CSV columns" in e for e in report["errors"])


def test_overlap_keeps_first_filename_order_with_warning(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; folder = root / "trains" / user
    bus = next(folder.glob("e241*.csv")); raw = pd.read_csv(bus)
    raw.loc[:2, "pa"] = 50000
    raw.iloc[:3].to_csv(bus.with_name(bus.stem + "-1.csv"), index=False)
    with pytest.warns(UserWarning, match="overlapping timestamps"):
        frame = load_user(folder, resolve_user_config(cfg, user, fmap), training=True)
    assert frame.bus_kw.iloc[0] == pytest.approx(50.)  # "-1.csv" sorts before ".csv"


def test_sentinels_in_mixed_string_columns_are_not_valid_power(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; folder = root / "trains" / user
    bus = next(folder.glob("e241*.csv")); raw = pd.read_csv(bus, dtype=str)
    raw.loc[0, "pa"] = "-2147483648"; raw.loc[1, "pa"] = "bad"; raw.to_csv(bus, index=False)
    branch = next(folder.glob("420*.csv")); br = pd.read_csv(branch, dtype=str)
    br.loc[0, "p2"] = "2147483647"; br.loc[1, "p2"] = "bad"; br.to_csv(branch, index=False)
    frame = load_user(folder, resolve_user_config(cfg, user, fmap), training=True, min_bus_samples=1)
    assert frame.bus_kw.iloc[0] < 10.  # only the third legitimate 5-minute sample
    assert frame.target_kw.iloc[:2].isna().all()


def test_total_power_missing_falls_back_to_configured_complete_phases(example):
    root, cfg, fmap, *_ = example
    mapping = {**fmap, "ptotal": {"ch": 2, "column": "total"}}
    with pytest.warns(UserWarning, match="ptotal.*using configured pa/pb/pc"):
        frame = load_user(root / "trains" / USERS[0], resolve_user_config(cfg, USERS[0], mapping), training=True)
    assert frame.bus_kw.notna().all()
    assert frame.attrs["data_quality"]["power_fields"] == ["pa", "pb", "pc"]


def test_required_time_headers_are_reported_for_each_file(example, capsys):
    root, cfg, fmap, cp, fp = example
    folder = root / "trains" / USERS[0]
    bus = next(folder.glob("e241*.csv")); raw = pd.read_csv(bus); raw.rename(columns={"event_time": "wrong"}).to_csv(bus, index=False)
    branch = next(folder.glob("420*.csv")); raw = pd.read_csv(branch); raw.rename(columns={"time": "wrong"}).to_csv(branch, index=False)
    code = main(["--stage", "inspect", "--data-root", str(root), "--user-config", str(cp),
                 "--field-map-config", str(fp), "--user-key", USERS[0]])
    report = json.loads(capsys.readouterr().out)["users"][0]
    assert code == 1 and any("missing event_time" in s for s in report["errors"])
    assert any("missing time" in s for s in report["errors"])
    with pytest.raises(ValueError, match="missing event_time"):
        load_user(folder, resolve_user_config(cfg, USERS[0], fmap), training=True)


def test_off_grid_samples_are_binned_not_shifted(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; folder = root / "trains" / user
    path = next(folder.glob("e241*.csv"))
    raw = pd.read_csv(path)
    raw["event_time"] = pd.to_datetime(raw.event_time) + pd.Timedelta(minutes=2, seconds=30)
    raw.to_csv(path, index=False)
    with pytest.warns(UserWarning, match="off the exact 5-minute grid"):
        frame = load_user(folder, resolve_user_config(cfg, user, fmap), training=True)
    assert frame.bus_kw.notna().all() and frame.target_kw.notna().all()
    assert frame.valid_bus_samples.eq(3).all()
    report = frame.attrs["data_quality"]
    assert report["bus_off_grid_timestamps"] == len(raw)
    assert report["bus_time_aggregation"] == "containing_5min_slots_then_15min_left_closed"
    assert str(frame.index[0]) == "2026-01-01 00:00:00"


def test_slot_boundaries_and_multiple_samples_do_not_fabricate_coverage(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; folder = root / "trains" / user
    path = next(folder.glob("e241*.csv"))
    times = ["2026-01-01 00:04:59", "2026-01-01 00:05:00", "2026-01-01 00:09:59",
             "2026-01-01 00:10:00", "2026-01-01 00:15:00", "2026-01-01 00:16:00", "2026-01-01 00:17:00"]
    raw = pd.DataFrame({"event_time": times, "pa": [1000, 2000, 4000, 5000, 7000, 8000, 9000],
                        "pb": 0., "pc": 0.})
    raw.to_csv(path, index=False)
    with pytest.warns(UserWarning):
        frame = load_user(folder, resolve_user_config(cfg, user, fmap), training=False, min_bus_samples=3)
    assert frame.bus_kw.iloc[0] == pytest.approx(3.)  # (1 + mean(2,4) + 5) / 3
    assert frame.valid_bus_samples.tolist() == [3, 1]
    assert np.isnan(frame.bus_kw.iloc[1])  # three measurements in one slot, not three slots
    with pytest.warns(UserWarning):
        frame = load_user(folder, resolve_user_config(cfg, user, fmap), training=False, min_bus_samples=1)
    assert frame.bus_kw.iloc[1] == pytest.approx(8.)


def test_jittered_loo_end_to_end_and_legacy_bundle_rejected(example, tmp_path, capsys):
    root, _, _, cp, fp = example
    for user in USERS:
        path = next((root / "trains" / user).glob("e241*.csv"))
        raw = pd.read_csv(path)
        raw["event_time"] = pd.to_datetime(raw.event_time) + pd.Timedelta(minutes=1, seconds=17)
        raw.to_csv(path, index=False)
    common = ["--data-root", str(root), "--user-config", str(cp), "--field-map-config", str(fp),
              "--output-root", str(tmp_path / "result")]
    with pytest.warns(UserWarning, match="off the exact 5-minute grid"):
        assert main(["--stage", "loo", *common, "--users", *USERS]) == 0
    out = Path(json.loads(capsys.readouterr().out)["output_dir"])
    fold = out / ("loo_hold_" + USERS[0]); model, meta = load_bundle(fold)
    assert meta["bus_time_aggregation"] == "containing_5min_slots_then_15min_left_closed"
    assert all(v["bus_off_grid_timestamps"] > 0 for v in meta["training_data_quality"].values())
    assert pd.read_csv(fold / "predictions.csv").valid_bus_5min_slots.eq(3).all()
    # Existing models without an explicit aggregation policy cannot silently
    # change preprocessing on reload.
    del meta["bus_time_aggregation"]
    (fold / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="older or unknown bus time aggregation policy"):
        load_bundle(fold)


def test_mixed_timestamp_formats_not_silently_dropped(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; folder = root / "trains" / user; path = next(folder.glob("e241*.csv"))
    raw = pd.read_csv(path, dtype={"event_time": str})
    raw.loc[1, "event_time"] = "2026-01-01 00:05:00.500"
    raw.loc[2, "event_time"] = "2026/01/01 00:10:00"
    raw.to_csv(path, index=False)
    with pytest.warns(UserWarning, match="off the exact 5-minute grid"):
        frame = load_user(folder, resolve_user_config(cfg, user, fmap), training=True)
    assert frame.valid_bus_samples.iloc[0] == 3
    assert frame.bus_kw.iloc[0] > 0 and frame.target_kw.iloc[0] > 0


def test_timezones_rejected_rather_than_silently_shifted(example):
    root, cfg, fmap, *_ = example
    user = USERS[0]; folder = root / "trains" / user; path = next(folder.glob("e241*.csv"))
    raw = pd.read_csv(path, dtype={"event_time": str})
    raw["event_time"] = raw["event_time"] + "+00:00"
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match="timezone-aware or mixed-timezone"):
        load_user(folder, resolve_user_config(cfg, user, fmap), training=True)
