"""Target composition covariate tests for pooled universal training/inference."""

import pytest

from nilm.pipeline.pooled_task import _partition_validation_days, _target_component_count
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
