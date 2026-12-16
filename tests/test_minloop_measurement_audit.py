"""Local-only zero-fit measurement audit tests."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('measurement_audit',Path(__file__).resolve().parents[1]/'scripts/audit_minloop_measurement.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_complete_missing_nonfinite_and_ratio():
    idx=pd.date_range('2026-07-01',periods=96,freq='15min')
    frame=pd.DataFrame({'bus':2.,'truth':1.},index=idx)
    before=frame.copy(deep=True)
    r=m.daily_table(frame,'u','scored')[0]
    assert r['complete'] and r['target_to_bus_ratio']==.5
    assert r['bus_energy_in_power_unit_hours']==48.
    pd.testing.assert_frame_equal(frame,before)
    assert not m.daily_table(frame.iloc[1:],'u','scored')[0]['complete']
    other=frame.copy();other.iloc[0,0]=np.nan
    assert not m.daily_table(other,'u','scored')[0]['complete']
    later=frame.copy();later.index+=pd.Timedelta(days=2)
    rows=m.daily_table(pd.concat([frame,later]),'u','scored')
    assert len(rows)==3 and rows[1]['rows']==0 and not rows[1]['complete']
    zero=frame*0
    assert m.daily_table(zero,'u','scored')[0]['target_to_bus_ratio'] is None


def test_duplicate_and_fixed_window():
    idx=pd.date_range('2026-07-01',periods=96,freq='15min')
    f=pd.DataFrame({'bus':2.,'truth':1.},index=idx)
    with pytest.raises(ValueError,match='duplicate'):
        m.daily_table(pd.concat([f,f]),'u','scored')
    w=m.window(f,idx[4])
    assert w.index.equals(idx[2:7])
    assert m.cadence(idx)==[{'seconds':900.,'count':95}]


def test_output_and_protocol_guards(tmp_path):
    root=tmp_path/'pm';root.mkdir()
    with pytest.raises(ValueError,match='fresh output'):
        m.audit(root,root/'audit')
    (root/'protocol.json').write_text('{}')
    (root/'protocol.sha256').write_text('wrong')
    with pytest.raises((ValueError,KeyError)):
        m.audit(root,tmp_path/'out')
    assert not (tmp_path/'out').exists()
