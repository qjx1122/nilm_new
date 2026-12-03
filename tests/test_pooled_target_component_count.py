"""Target composition covariate tests for pooled universal training/inference."""

import pytest

from nilm.pipeline.pooled_task import (
    _macro_power_validation_metrics,
    _partition_validation_days,
    _postprocessed_eval,
    _select_model_by_validation,
    _select_macro_state_threshold,
    _target_component_count,
    _user_state_balanced_weights,
)
import numpy as np
import pandas as pd


@pytest.mark.parametrize(
    ("spec", "resolved", "expected"),
    [
        ("p1", ["p1"], 1),
        ("p1+p2", ["p1", "p2"], 2),
        ("p1+p2+p3+p4", ["p1", "p2", "p3", "p4"], 4),
        ("p1 + p2", None, 2),
        (None, None, 1),
    ],
)
def test_target_component_count(spec, resolved, expected):
    assert _target_component_count(spec, resolved) == expected


def test_resolved_columns_take_precedence_over_unparsed_override():
    assert _target_component_count("p1", ["p1", "p2"]) == 2


def test_duplicate_configured_components_are_rejected():
    with pytest.raises(ValueError):
        _target_component_count("p1+p1")


def test_validation_day_blocks_are_disjoint_chronological_and_complete():
    index = pd.date_range("2026-01-01", periods=9 * 4, freq="6h")
    users = np.asarray(["u1"] * len(index))
    validation = np.ones(len(index), dtype=bool)
    model, calibration, policy, info = _partition_validation_days(users, index, validation)
    assert not np.any(model & calibration)
    assert not np.any(model & policy)
    assert not np.any(calibration & policy)
    assert np.all(model | calibration | policy)
    assert info["u1"]["model_stop_days"] < info["u1"]["calibration_days"]
    assert info["u1"]["calibration_days"] < info["u1"]["policy_score_days"]


def test_short_validation_has_no_independent_policy_score_block():
    index = pd.date_range("2026-01-01", periods=2 * 4, freq="6h")
    users = np.asarray(["u1"] * len(index))
    model, calibration, policy, info = _partition_validation_days(
        users, index, np.ones(len(index), dtype=bool))
    assert model.any() and calibration.any()
    assert not policy.any()
    assert info["u1"]["policy_score_days"] == []


def test_user_state_weights_keep_equal_user_mass_and_normalized_scale():
    users = np.asarray(["large"] * 90 + ["small"] * 10)
    states = np.asarray([False] * 80 + [True] * 10 + [False] * 8 + [True] * 2)
    weights = _user_state_balanced_weights(users, states, power=0.5)
    assert weights.mean() == pytest.approx(1.0)
    assert weights[users == "large"].sum() == pytest.approx(50.0)
    assert weights[users == "small"].sum() == pytest.approx(50.0)
    # Rare on-state gains relative mass versus the unweighted 10:80 ratio,
    # while square-root balancing remains softer than full equalization.
    large_on = weights[(users == "large") & states].sum()
    large_off = weights[(users == "large") & ~states].sum()
    assert 10 / 80 < large_on / large_off < 1.0


def test_user_state_weight_power_zero_is_user_only_balance():
    users = np.asarray(["a"] * 4 + ["b"] * 2)
    states = np.asarray([False, False, False, True, False, True])
    weights = _user_state_balanced_weights(users, states, power=0.0)
    assert weights[users == "a"].sum() == pytest.approx(3.0)
    assert weights[users == "b"].sum() == pytest.approx(3.0)
    assert weights[users == "a"].max() == pytest.approx(weights[users == "a"].min())


def test_user_state_weight_power_must_be_bounded():
    with pytest.raises(ValueError):
        _user_state_balanced_weights(np.asarray(["a"]), np.asarray([True]), power=1.1)


def test_state_gate_threshold_is_selected_from_aligned_validation_only_inputs():
    users = np.asarray(["u1"] * 4 + ["u2"] * 4)
    truth = np.asarray([0, 0, 100, 100, 0, 0, 200, 200], dtype=float)
    probabilities = np.asarray([0.1, 0.2, 0.8, 0.9, 0.1, 0.3, 0.7, 0.9])
    threshold, info = _select_macro_state_threshold(
        truth, probabilities, users, {"u1": 50.0, "u2": 100.0})
    assert threshold == pytest.approx(0.5)
    assert info["macro_f1"] == pytest.approx(1.0)
    assert info["calibration_users"] == ["u1", "u2"]
    assert info["n_samples"] == 8


def test_state_gate_threshold_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        _select_macro_state_threshold(
            np.asarray([0, 1]), np.asarray([0.1]), np.asarray(["u"]), {"u": 0.5})


def test_postprocessed_eval_accepts_classifier_probability_scores():
    index = pd.date_range("2026-01-01", periods=8, freq="15min")
    truth = np.asarray([0, 0, 100, 100, 0, 0, 100, 100], dtype=float)
    probability = np.asarray([0.1, 0.2, 0.8, 0.9, 0.1, 0.2, 0.8, 0.9])
    result = _postprocessed_eval(
        truth, probability, np.asarray(["u"] * 8), index,
        {"u": 50.0}, decision_thr=0.5, min_on=1, fill_off=0)
    assert result["per_user"]["u"]["f1"] == pytest.approx(1.0)
    assert result["per_user"]["u"]["tp"] == 4
    assert result["per_user"]["u"]["fp"] == 0


def test_model_selection_applies_power_error_guardrail_before_event_f1():
    scores = {
        "ridge": {"macro_relative_mae": 0.10, "macro_sae": 0.2, "event_f1": 0.80},
        "transformer": {"macro_relative_mae": 0.125, "macro_sae": 0.1, "event_f1": 0.99},
    }
    chosen, info = _select_model_by_validation(scores, power_mae_tolerance=0.10)
    assert chosen == "ridge"
    assert info["eligible_models"] == ["ridge"]


def test_model_selection_uses_event_f1_only_within_power_tolerance():
    scores = {
        "ridge": {"macro_relative_mae": 0.10, "macro_sae": 0.2, "event_f1": 0.80},
        "transformer": {"macro_relative_mae": 0.105, "macro_sae": 0.3, "event_f1": 0.90},
    }
    chosen, _ = _select_model_by_validation(scores, power_mae_tolerance=0.10)
    assert chosen == "transformer"


def test_macro_power_validation_metrics_normalize_per_user_cap():
    result = _macro_power_validation_metrics(
        np.asarray([100.0, 100.0, 200.0, 200.0]),
        np.asarray([90.0, 90.0, 180.0, 180.0]),
        np.asarray(["a", "a", "b", "b"]), {"a": 100.0, "b": 400.0})
    assert result["macro_relative_mae"] == pytest.approx(0.075)
    assert result["macro_sae"] == pytest.approx(0.1)
