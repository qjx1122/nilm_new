import numpy as np
import pandas as pd
import pytest
from nilm.pooled_runtime.pipeline.state_objective import state_policy_rank
from nilm.pooled_runtime.pipeline.state_acceptance import evaluate_state_acceptance
from nilm.pipeline.pooled_task import _select_macro_state_threshold, _select_deployment_state_path


def test_shortfall_not_average_prioritizes_weak_users():
    assert state_policy_rank([.81, .81]) > state_policy_rank([1., .65])
    assert state_policy_rank([.9, .9]) > state_policy_rank([.81, .81])
    with pytest.raises(ValueError):
        state_policy_rank([np.nan])


def test_calibration_reaches_low_probability_range_and_ignores_single_class():
    threshold, info = _select_macro_state_threshold(
        [0, 1, 0, 1, 0, 0], [.01, .08, .01, .08, .9, .9],
        ['a', 'a', 'b', 'b', 'off', 'off'], {'a': 1, 'b': 1, 'off': 1})
    assert .01 < threshold <= .08
    assert info['macro_f1'] == 1
    assert _select_macro_state_threshold([0, 0], [.1, .8], ['a', 'a'], {'a': 1})[0] == .5


def test_shortfall_path_selection_can_trade_surplus_for_weak_user():
    def ev(a, b):
        return {'per_user': {u: {'f1': score, 'tp': 1, 'fn': 0, 'fp': 0, 'tn': 1}
                             for u, score in zip(['a', 'b'], [a, b])}}
    assert _select_deployment_state_path(ev(1., .65), ev(.81, .81))[0] == 'state_head'
    # Worst-user guard remains in force.
    assert _select_deployment_state_path(ev(.8, .8), ev(1., .6))[0] == 'power'


def test_acceptance_is_strict_complete_finite_and_test_only():
    rows = pd.DataFrame({'user_key': ['a', 'b'], 'split': ['test', 'test'], 'f1': [.81, .9]})
    assert evaluate_state_acceptance(rows, ['a', 'b'])['passed']
    for score in [.8, .79, np.nan, np.inf, 1.1]:
        bad = rows.copy(); bad.loc[1, 'f1'] = score
        assert not evaluate_state_acceptance(bad, ['a', 'b'])['passed']
    assert not evaluate_state_acceptance(rows, ['a', 'b', 'c'])['passed']
    assert not evaluate_state_acceptance(pd.concat([rows, rows]), ['a', 'b'])['passed']
    rows.loc[0, 'split'] = 'val'
    assert not evaluate_state_acceptance(rows, ['a', 'b'])['passed']
