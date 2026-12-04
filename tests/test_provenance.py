"""All three isolated provenance implementations obey the same contract."""
import importlib
import subprocess
import pytest


MODULES = ("nilm.common.provenance", "nilm.pooled_runtime.common.provenance", "universal_load_model.provenance")


def git(root, *args):
    return subprocess.run(['git','-C',str(root),*args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.mark.parametrize('module', MODULES)
def test_git_provenance_clean_dirty_detached_and_no_repo(tmp_path, module):
    m=importlib.import_module(module)
    root=tmp_path/'repo'; root.mkdir()
    git(root, 'init', '-q')
    git(root, 'config','user.name','Test'); git(root,'config','user.email','test@example.invalid')
    (root/'x').write_text('tracked')
    git(root,'add','x'); git(root,'commit','-qm','initial')
    expected=git(root,'rev-parse','HEAD')
    clean=m.git_info(root)
    assert clean['status']=='ok' and clean['commit']==expected and clean['branch'] and clean['dirty'] is False
    (root/'untracked').write_text('new')
    assert m.git_info(root)['dirty'] is True
    (root/'untracked').unlink()
    (root/'x').write_text('modified')
    assert m.git_info(root)['dirty'] is True
    git(root,'checkout','--detach','-q')
    detached=m.git_info(root)
    assert detached['branch'] is None and detached['commit']==expected
    missing=m.git_info(tmp_path)
    assert missing['status']=='unavailable' and missing['commit'] is None and missing['dirty'] is None


@pytest.mark.parametrize('module', MODULES)
def test_git_missing_or_status_error_does_not_break_run(tmp_path, module, monkeypatch):
    m=importlib.import_module(module); root=tmp_path/'repo'; root.mkdir(); (root/'.git').mkdir()
    def no_git(*a, **k): raise FileNotFoundError('git')
    monkeypatch.setattr(m.subprocess, 'run', no_git)
    info=m.git_info(root)
    assert info['commit'] is None and info['status']=='unavailable' and info['dirty'] is None


@pytest.mark.parametrize('module', MODULES)
def test_git_partial_when_worktree_status_fails(tmp_path, module, monkeypatch):
    m=importlib.import_module(module); root=tmp_path/'repo'; root.mkdir(); (root/'.git').mkdir()
    def run(args, **kwargs):
        if 'rev-parse' in args:
            return subprocess.CompletedProcess(args, 0, stdout='a'*40+'\n', stderr='')
        if 'symbolic-ref' in args:
            return subprocess.CompletedProcess(args, 0, stdout='branch\n', stderr='')
        return subprocess.CompletedProcess(args, 128, stdout='', stderr='error')
    monkeypatch.setattr(m.subprocess, 'run', run)
    info=m.git_info(root)
    assert info['status']=='partial' and info['commit']=='a'*40
    assert info['dirty'] is None and info['reason']=='git_worktree_status_unavailable'
