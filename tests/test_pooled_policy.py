"""Pooled policy calibration and deployment invariants."""
import numpy as np
import pandas as pd
import pytest

from nilm.pipeline.pooled_task import (
    _postprocessed_eval, _select_deployment_state_path, _adjust_regression_state_weights,
    _select_relative_power_policy, run_pooled_train,
)
from nilm.pooled_runtime.models.baselines import RidgeDisaggregator
from nilm.pooled_runtime.pipeline.pooled_policy import policy_threshold, postprocess_contiguous


def test_contiguous_processing_never_bridges_gaps_or_users():
    idx = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 00:15", "2026-01-02 00:00"])
    # Without segmentation the middle gap would be filled.
    assert postprocess_contiguous([10, 0, 10], idx, 5, 1, 1).tolist() == [True, False, True]
    # The isolated final on point must not be joined to an earlier run.
    assert postprocess_contiguous([10, 10, 10], idx, 5, 2, 0).tolist() == [True, True, False]
    with pytest.raises(ValueError):
        postprocess_contiguous([1], idx, 0, 1, 0)


def test_relative_policy_is_selected_on_training_users_and_resolves_per_user():
    users = np.array(["a"] * 4 + ["b"] * 4)
    idx = pd.DatetimeIndex(list(pd.date_range("2026-01-01", periods=4, freq="15min")) * 2)
    y = np.array([0, 0, 10, 10, 0, 0, 100, 100])
    pred = y.copy()
    thresholds = {"a": 10.0, "b": 100.0}
    baseline = {"threshold_mode": "absolute", "decision_thr_w": 50.0,
                "post_min_on": 1, "post_fill_short_off": 0}
    chosen, report = _select_relative_power_policy(y, pred, users, idx, thresholds, baseline)
    assert chosen["threshold_mode"] == "on_thr_ratio"
    assert policy_threshold(chosen, 100.0) == pytest.approx(10 * policy_threshold(chosen, 10.0))
    assert report["eligible_users"] == ["a", "b"]
    assert max(x["macro"]["f1"] for x in report["candidate_scores"].values()) == 1.0
    assert _postprocessed_eval(y, pred, users, idx, thresholds, chosen,
                               chosen["post_min_on"], chosen["post_fill_short_off"])["macro"]["f1"] == 1.0


def test_relative_policy_falls_back_if_single_class_or_one_user():
    users = np.array(["a", "a", "b", "b"])
    idx = pd.DatetimeIndex(list(pd.date_range("2026-01-01", periods=2, freq="15min")) * 2)
    policy = {"threshold_mode": "absolute", "decision_thr_w": 30.0,
              "post_min_on": 1, "post_fill_short_off": 3}
    chosen, report = _select_relative_power_policy(np.array([0, 1, 0, 0]), [0, 1, 0, 0],
                                                    users, idx, {"a": 1, "b": 1}, policy)
    assert chosen == policy
    assert report["eligible_users"] == ["a"]
    assert report["source"] == "absolute_fallback_insufficient_two_class_policy_users"


def test_state_path_is_global_and_guards_worst_user():
    def ev(a, b):
        return {"macro": {"f1": (a + b) / 2}, "per_user": {"a": {"f1": a, "tp": 1, "fn": 0, "fp": 0, "tn": 1}, "b": {"f1": b, "tp": 1, "fn": 0, "fp": 0, "tn": 1}}}
    path, info = _select_deployment_state_path(ev(.75, .75), ev(.9, .85))
    assert path == "state_head" and info["validation_users"] == ["a", "b"]
    path, _ = _select_deployment_state_path(ev(.8, .8), ev(1, .6))
    assert path == "power"  # high average must not sacrifice worst user
    assert _select_deployment_state_path(ev(.8, .8), None)[0] == "power"


def test_regression_state_weights_reweight_without_changing_user_mass():
    users = np.array(["a", "a", "a", "b", "b"])
    states = np.array([True, False, False, True, False])
    weights = np.array([1., 1., 1., 1.5, 1.5])
    up_on = _adjust_regression_state_weights(weights, users, states, on_weight=3.)
    up_off = _adjust_regression_state_weights(weights, users, states, off_weight=2.)
    for user in ("a", "b"):
        m = users == user
        assert up_on[m].sum() == pytest.approx(weights[m].sum())
        assert up_off[m].sum() == pytest.approx(weights[m].sum())
        assert up_on[m & states].sum() > weights[m & states].sum()
        assert up_off[m & ~states].sum() > weights[m & ~states].sum()
    assert np.allclose(_adjust_regression_state_weights(weights, users, states), weights)
    with pytest.raises(ValueError):
        _adjust_regression_state_weights(weights, users, states, on_weight=0.)


def test_ridge_weighting_uses_physical_state_labels_not_normalized_power():
    x = np.zeros((4, 1))
    y = np.array([[0.0], [0.0], [0.5], [0.5]])
    state = np.array([False, False, True, True])
    model = RidgeDisaggregator(alpha=1, off_weight=3, off_thr_w=10)
    model.fit(x, y, state_target=state, sample_weight=np.ones(4))
    assert model.predict(x)[0, 0] == pytest.approx(0.125)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=[1])


def test_loo_rejects_auto_threshold_before_loading_any_labels(tmp_path):
    result = run_pooled_train(["u1", "u2"], {}, {"u1": {"on_thr_w": "auto"}, "u2": {}},
                              {}, tmp_path, loo=True)
    assert result.status == "FAILED"
    assert "u1" in result.message and "on_thr_w" in result.message
    assert not list(tmp_path.iterdir())


def test_transformer_state_path_training_and_inference_agree(tmp_path, monkeypatch):
    import json
    import nilm.pipeline.pooled_task as task
    from nilm.pooled_runtime.models.base import BaseModel

    class FakeStateModel(BaseModel):
        def fit(self, X, y, **kwargs):
            self.fit_kwargs = kwargs

        def predict(self, X, index=None):
            return np.full((len(X), 1), .3)

        def predict_state_probability(self, X, index=None):
            return np.where(X[:, 0] > .1, .9, .1)

        def set_state_gate_threshold(self, value):
            self.threshold = value

        def save(self, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake")

    model = FakeStateModel()
    seen_policy_predictions = []
    original_policy_selection = task._select_relative_power_policy
    def capture_policy(y, pred, *args, **kwargs):
        seen_policy_predictions.append(np.array(pred, copy=True))
        return original_policy_selection(y, pred, *args, **kwargs)
    monkeypatch.setattr(task, "_select_relative_power_policy", capture_policy)
    monkeypatch.setattr(task.MODEL_REGISTRY, "create", lambda *a, **k: model)
    monkeypatch.setattr(task.BaseModel, "load", lambda *a: model)
    idx = pd.date_range("2026-01-01", periods=96 * 12, freq="15min")
    on = (idx.hour >= 8) & (idx.hour < 18)
    feat = pd.DataFrame({"pbus": np.where(on, .3, .05), "other": np.ones(len(idx))}, index=idx)
    target = pd.Series(np.where(on, 100., 0.), index=idx)
    bus = pd.DataFrame({"pa": feat.pbus * 100, "pb": 0., "pc": 0.}, index=idx)
    def user(key):
        return {"user_key": key, "feat": feat, "y_phys": target, "y_norm": target / 100,
                "index": idx, "cap": 100., "on_thr_w": 50., "feature_names": ["pbus", "other"],
                "bus_al": bus, "target_cols": ["p1"], "target_component_count": 1}
    users = ["800080270001_4200000000001", "800080270002_4200000000002", "800080270003_4200000000003"]
    pre = {key: user(key) for key in users}
    cfg = {"pooled": {"val_ratio": .5, "split_strategy": "time", "pbus_mode": "raw",
                      "relative_threshold_ratios": [1.0],
                      "transformer_regression_on_weight": 2.0},
           "models": [{"name": "transformer", "params": {"user_balanced": True, "state_head_enabled": True}}],
           "metrics": ["mae", "f1"], "preprocess": {}}
    task._train_one_fold(pre, users[:2], users[2:], cfg, tmp_path, "fold")
    meta = json.loads((tmp_path / "fold" / "meta.json").read_text())
    assert meta["state_gate_calibration_by_model"]["transformer"]["deployment_state_path"] == "state_head"
    state_cal = meta["state_gate_calibration_by_model"]["transformer"]
    assert state_cal["source"] == "training_calibration_days_joint_temporal_blocks"
    assert set(state_cal["calibration_users"]) <= set(users[:2])
    assert "postprocess_policy_validation" not in state_cal
    weights = meta["training_weight_summary_by_model"]["transformer"]
    assert set(weights) == set(users[:2])
    for item in weights.values():
        assert item["regression_on_weight_total"] / item["regression_off_weight_total"] == pytest.approx(2 * item["n_on"] / item["n_off"])
    assert len(model.fit_kwargs["sample_weight"]) == sum(v["n_on"] + v["n_off"] for v in weights.values())
    # Fusion improves overall MAE here but worsens the already underestimated
    # on/high-power band; the new band guard must reject it.
    assert meta["state_power_fusion_by_model"]["transformer"]["alpha"] == 0.0
    assert len(seen_policy_predictions) == 1
    assert set(np.round(np.unique(seen_policy_predictions[0]), 5)) == {30.}
    assert meta["postprocess_validation_calibration_by_model"]["transformer"]["relative_policy_selection"]["prediction_variant"] == "deployed_power_after_state_fusion"
    assert users[2] not in meta["state_gate_calibration_by_model"]["transformer"]["deployment_state_path_selection"]["validation_users"]
    rows = pd.read_csv(tmp_path / "fold" / "metrics_deployed_state_by_user.csv")
    held = rows[rows["split"] == "test"].iloc[0]
    monkeypatch.setattr(task, "_load_user_preprocessed", lambda *a, **k: pre[users[2]])
    result = task.run_pooled_infer(users[2], None, {"target_col": "p1", "on_thr_w": 50.},
                                   cfg, tmp_path / "inference", universal_dir=tmp_path / "fold")
    assert result.status == "OK", result.message
    result_meta = json.loads((__import__("pathlib").Path(result.output_dir) / "meta.json").read_text())
    inference_metrics = json.loads((__import__("pathlib").Path(result.output_dir) / "offline_postprocessed_metrics.json").read_text())
    assert result_meta["deployment_state_path"] == "state_head"
    assert inference_metrics["f1"] == pytest.approx(held["f1"])
    assert inference_metrics["tp"] == held["tp"]

    # Power-path decisions must be made *after* any state-probability fusion,
    # not from the unfused power or from the pseudo-probability.
    meta["state_gate_calibration_by_model"]["transformer"]["deployment_state_path"] = "power"
    meta["state_power_fusion_by_model"]["transformer"]["alpha"] = 1.0
    meta["postprocess_validation_calibration_by_model"]["transformer"].update({
        "threshold_mode": "absolute", "decision_thr_w": 20.0,
        "post_min_on": 1, "post_fill_short_off": 0})
    (tmp_path / "fold" / "meta.json").write_text(json.dumps(meta))
    power_result = task.run_pooled_infer(users[2], None, {"target_col": "p1", "on_thr_w": 50.},
                                         cfg, tmp_path / "inference", universal_dir=tmp_path / "fold")
    assert power_result.status == "OK", power_result.message
    power_meta = json.loads((__import__("pathlib").Path(power_result.output_dir) / "meta.json").read_text())
    output = pd.read_csv(__import__("pathlib").Path(power_result.output_dir) / "predictions" / "inference_result.csv")
    assert power_meta["deployment_state_path"] == "power"
    assert power_meta["state_power_fusion_alpha"] == 1.0
    assert (output["pred_state"].to_numpy() == (output["pred"].to_numpy() >= 20)).all()
    assert output["pred_state"].to_numpy().tolist() == on.tolist()
