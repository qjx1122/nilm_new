"""Mode B local tests: no sandbox pass claim."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest


def test_no_v1_v2_runtime_imports():
    paths=list(Path('nilm/v3_runtime').rglob('*.py'))+[Path('scripts/run_v3_pooled.py'),Path('scripts/run_v3_group_oof.py')]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            modules=[node.module] if isinstance(node,ast.ImportFrom) else [x.name for x in node.names] if isinstance(node,ast.Import) else []
            for mod in modules:
                assert not mod or not mod.startswith('nilm.') or mod.startswith('nilm.v3_runtime'),(path,mod)


def test_data_hash_and_output_ownership(tmp_path):
    from nilm.v3_runtime.common.isolation import verify_data,claim_output
    root=tmp_path/'data';p=root/'trains'/'u'/'bus.csv';p.parent.mkdir(parents=True);p.write_text('x')
    manifest={'schema':'v3_data_snapshot/1','files':{'trains/u/bus.csv':hashlib.sha256(b'x').hexdigest()}}
    (root/'v3_data_manifest.json').write_text(json.dumps(manifest))
    verify_data(root);p.write_text('changed')
    with pytest.raises(ValueError,match='hash'):verify_data(root)
    output=tmp_path/'output';claim_output(output);claim_output(output)
    foreign=tmp_path/'foreign';foreign.mkdir();(foreign/'meta.json').write_text('{}')
    with pytest.raises(ValueError,match='ownership'):claim_output(foreign)


def test_adapter_finetuning_freezes_backbone_and_other_task(tmp_path):
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    from nilm.v3_runtime.models.base import BaseModel
    import pandas as pd
    rng=np.random.default_rng(42);X=rng.normal(size=(32,3));y=(X[:,0:1]*.2+1.)
    states=(X[:,0]>0).astype(float);index=pd.date_range('2026-01-01',periods=32,freq='15min')
    model=TransformerDisaggregator(d_model=8,nhead=2,num_layers=1,dim_feedforward=16,dropout=0.,
        window=4,epochs=1,batch_size=8,device='cpu',state_head_enabled=True,
        adapters_enabled=True,adapter_hidden=4,adapter_epochs=2,adapter_patience=1)
    model.fit(X,y,index=index,state_target=states,X_val=X[:8],y_val=y[:8],val_index=index[:8],state_target_val=states[:8])
    ledger=model.adapter_training_
    assert ledger['backbone_before']==ledger['backbone_after']
    assert all(t['other_task_unchanged'] for t in ledger['tasks'].values())
    before=model.predict(X,index=index);prob=model.predict_state_probability(X,index=index)
    path=tmp_path/'model.pkl';model.save(path);restored=BaseModel.load(path)
    np.testing.assert_allclose(restored.predict(X,index=index),before)
    np.testing.assert_allclose(restored.predict_state_probability(X,index=index),prob)


def test_v3_rejects_v1_pickle(tmp_path):
    # Create harmless V1 object as a negative fixture, never load a real foreign bundle.
    from nilm.pooled_runtime.models.baselines import RidgeDisaggregator
    from nilm.v3_runtime.models.base import BaseModel
    p=tmp_path/'v1.pkl';RidgeDisaggregator().save(p)
    with pytest.raises(ValueError,match='V1|foreign'):BaseModel.load(p)


def _baseline_text_digest(content):
    # Manifest is generated from LF Git blobs. Git for Windows may check out
    # CRLF; normalize only that pair, not whitespace, encoding or bare CR.
    return hashlib.sha256(content.replace(b'\r\n', b'\n')).hexdigest()


def test_baseline_digest_only_ignores_crlf():
    original=b'first\nsecond\n'
    assert _baseline_text_digest(original)==_baseline_text_digest(b'first\r\nsecond\r\n')
    for changed in [b'First\nsecond\n', b'first \nsecond\n', b'first\nsecond',
                    b'first\rsecond\r', b'\xef\xbb\xbffirst\nsecond\n']:
        assert _baseline_text_digest(original)!=_baseline_text_digest(changed)


def test_v1_baseline_files_unchanged():
    manifest=json.loads(Path('configs/v3_v1_baseline_manifest.json').read_text())
    for name,digest in manifest['files'].items():
        assert _baseline_text_digest(Path(name).read_bytes())==digest,name


def test_no_adapter_ablation_matches_pretraining_initialization():
    torch=pytest.importorskip('torch')
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    from nilm.v3_runtime.models.task_adapters import parameter_hash
    torch.manual_seed(42)
    a=TransformerDisaggregator(d_model=8,nhead=2,num_layers=1,window=4,state_head_enabled=True,
                               adapters_enabled=True)._build_net(3,1)
    torch.manual_seed(42)
    b=TransformerDisaggregator(d_model=8,nhead=2,num_layers=1,window=4,state_head_enabled=True,
                               adapters_enabled=False)._build_net(3,1)
    assert parameter_hash(a,('proj.','pos','enc.','head.','state_head.'))==parameter_hash(b,('proj.','pos','enc.','head.','state_head.'))
    a.adapters_active=False;a.eval();b.eval()
    x=torch.zeros(2,4,3)
    with torch.no_grad():
        pa,sa=a(x);pb,sb=b(x)
    torch.testing.assert_close(pa,pb);torch.testing.assert_close(sa,sb)
