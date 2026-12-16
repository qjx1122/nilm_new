"""New absolute acceptance boundaries; historical training/selection unchanged."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('reassess',ROOT/'scripts/reassess_v3_acceptance.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
POLICY=json.loads((ROOT/'configs/v3_acceptance.json').read_text())


@pytest.mark.parametrize('task,value,expected',[
    ('state',.85,True),('state',.849999,False),('state',1,True),('state',1.1,False),
    ('power',.30,True),('power',.300001,False),('power',0,True),('power',-1,False),
    ('state',float('nan'),False),('power',float('inf'),False)])
def test_boundaries(task,value,expected):
    assert module.passed(value,task,POLICY) is expected


def test_diagnostic_metrics_do_not_veto_new_acceptance():
    state=module.evaluate([dict(user_key='u',f1=.85,recall=.1,fpr=.8)],['u'],'state',POLICY)
    power=module.evaluate([dict(user_key='u',sae=.30,relative_mae=.9,r2=-10)],['u'],'power',POLICY)
    assert state['passed'] and power['passed']


def test_no_missing_duplicate_or_unexpected_users():
    for records in [[],[dict(user_key='u',f1=.9)]*2,[dict(user_key='v',f1=.9)]]:
        assert not module.evaluate(records,['u'],'state',POLICY)['passed']


def test_historical_flags_are_not_reused():
    result=module.evaluate([dict(user_key='u',sae=.2,passed=False)],['u'],'power',POLICY)
    assert result['passed']
    assert result['users']['u']['metrics']['historical_passed'] is False
    assert 'passed' not in result['users']['u']['metrics']
