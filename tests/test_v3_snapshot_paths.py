"""Filesystem-only regressions; no model training needed for path checks."""
import importlib.util
import os
from pathlib import Path
import pytest


def helper():
    spec=importlib.util.spec_from_file_location('snapshot_paths_only',Path('nilm/v3_runtime/models/snapshot_paths.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_windows_drive_unc_and_existing_extended_prefix():
    mod=helper()
    assert mod.extended_path_string(r'C:\cache\fold.pt',True)==r'\\?\C:\cache\fold.pt'
    assert mod.extended_path_string(r'\\server\share\fold.pt',True)==r'\\?\UNC\server\share\fold.pt'
    existing=r'\\?\C:\cache\fold.pt'
    assert mod.extended_path_string(existing,True)==existing
    assert mod.extended_path_string('/tmp/cache/fold.pt',False)=='/tmp/cache/fold.pt'


def test_preflight_creates_parent_and_does_not_leave_probe(tmp_path):
    mod=helper()
    path=mod.prepare_write(tmp_path/'new'/'snapshot.pt')
    assert path.parent.is_dir()
    assert not path.exists()
    assert not path.with_suffix('.probe').exists()
    path.write_bytes(b'keep')
    with pytest.raises(ValueError,match='already exists'):
        mod.prepare_write(path)
    assert path.read_bytes()==b'keep'


def test_preflight_does_not_delete_existing_probe(tmp_path):
    mod=helper()
    probe=tmp_path/'snapshot.probe'
    probe.write_bytes(b'keep')
    with pytest.raises(OSError,match='preflight'):
        mod.prepare_write(tmp_path/'snapshot.pt')
    assert probe.read_bytes()==b'keep'


@pytest.mark.skipif(os.name!='nt',reason='Windows filesystem regression')
def test_windows_long_path_write_read_before_training(tmp_path):
    mod=helper()
    root=tmp_path
    while len(str(root)) < 290:
        root=root/'nested_selection_path'
    path=mod.prepare_write(root/('a'*64+'.pt'))
    with path.open('xb') as stream:
        stream.write(b'snapshot path smoke test')
    with mod.io_path(path).open('rb') as stream:
        assert stream.read()==b'snapshot path smoke test'


def test_snapshot_key_path_binding_without_loading_model_dependencies():
    """Catch missing Path binding even when Torch/NumPy tests cannot run."""
    import ast
    source=Path('nilm/v3_runtime/models/pretraining_snapshot.py')
    tree=ast.parse(source.read_text(encoding='utf-8'))
    imports=[node for node in tree.body if isinstance(node,ast.ImportFrom)
             and node.module=='pathlib']
    namespace={'__file__':str(source.resolve())}
    for node in imports:
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='snapshot_key')
    assignment=next(node for node in function.body if isinstance(node,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=='root' for t in node.targets))
    exec(compile(ast.Module(body=[assignment],type_ignores=[]),str(source),'exec'),namespace)
    assert namespace['root']==source.resolve().parents[1]
