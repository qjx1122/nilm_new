"""Local tests for zero-fit physical gate diagnostics; no ML dependencies."""
import importlib.util
import json
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('physics_audit',Path(__file__).resolve().parents[1]/'scripts/diagnose_minloop_physics.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_identifies_violation_types_without_changing_rows():
    rows=[dict(timestamp='t1',truth='12',bus='10',cap='20'),
          dict(timestamp='t2',truth='-1',bus='-2',cap='20'),
          dict(timestamp='t3',truth='10.000001',bus='10',cap='20')]
    before=[dict(r) for r in rows]
    report,examples=module.summarize(rows)
    assert report['target_exceeds_bus']==2
    assert report['negative_target']==1 and report['negative_bus']==1
    assert report['violation_fraction']==pytest.approx(2/3)
    assert report['max_excess_over_cap']==pytest.approx(.1)
    assert len(examples)==2
    assert rows==before


def test_nonfinite_input_rejected():
    with pytest.raises(ValueError,match='invalid'):
        module.summarize([dict(timestamp='t',truth='nan',bus='1',cap='20')])


def test_frozen_root_and_counts_protected(tmp_path):
    import csv
    root=tmp_path/'experiment'
    folder=root/'prepared'
    folder.mkdir(parents=True)
    protocol=dict(schema='v3_power_minloop/1',held_groups=['g1'],site_groups={'held':'g1','train':'g2'})
    (root/'protocol.json').write_text(json.dumps(protocol))
    (root/'protocol.sha256').write_text(module.sha(root/'protocol.json'))
    rows=[dict(user_key='train',timestamp='t',split='train',truth=12,bus=10,cap=20),
          dict(user_key='held',timestamp='t',split='test',truth=3,bus=10,cap=20)]
    with (folder/'hold_g1.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    counts={'g1':{'train':dict(rows=1,target_exceeds_bus=1,negative_target=0,negative_bus=0),
                  'val':dict(rows=0,target_exceeds_bus=0,negative_target=0,negative_bus=0),
                  'test':dict(rows=1,target_exceeds_bus=0,negative_target=0,negative_bus=0)}}
    (folder/'physical_applicability.json').write_text(json.dumps(counts))
    manifest={p.name:module.sha(p) for p in folder.iterdir()}
    (folder/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='outside'):
        module.diagnose(root,root/'diagnostic')
    module.diagnose(root,tmp_path/'out')
    report=json.loads((tmp_path/'out/report.json').read_text())
    assert report['affected_users']==['train']  # group g1 is NOT the offending user
    assert report['additional_fits']==0
    assert report['count_recomputation_matches']
    (folder/'hold_g1.csv').write_text('tampered')
    with pytest.raises(ValueError,match='SHA'):
        module.diagnose(root,tmp_path/'out2')
