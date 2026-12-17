"""No fitting: parameter forwarding, one snapshot, failure isolation and legacy routing."""
import json
from pathlib import Path

import pytest

from scripts import auto_run_steps2to5 as single
from scripts import run_batch_users as batch

KEYS = ["800080270712_4206880368269", "800080270733_4206673297219"]


def setup_args(tmp_path):
    cfg = tmp_path / "users.json"
    cfg.write_text(json.dumps({key: {} for key in KEYS}), encoding="utf-8")
    return cfg, ["--time-filter-config", str(cfg), "--output-root", str(tmp_path / "out"),
                 "--data-root", str(tmp_path / "data"), "--stage", "train"]


def test_forward_and_backup_once(tmp_path, monkeypatch):
    cfg, argv = setup_args(tmp_path)
    original = cfg.read_bytes()
    calls = []

    def fake_main(args):
        key = args[args.index("--user-key") + 1]
        calls.append(args)
        # Both configuration creation and final save reuse the original snapshot.
        for _ in range(2):
            data = json.loads(cfg.read_text())
            data[key]["visited"] = True
            backup = single._write_cfg_with_backup(cfg, data)
            assert backup.read_bytes() == original
        out = tmp_path / "out" / key / "train" / "new"
        out.mkdir(parents=True)
        (out / "_DONE").touch()
        return 0

    monkeypatch.setattr(single, "main", fake_main)
    flags = ["--on-thr", "auto", "--decision-thr", "on_thr", "--min-on", "2",
             "--fill-off", "auto", "--pbus-mode", "scaled", "--split-strategy", "time",
             "--save-config", "--force"]
    assert batch.main(argv + flags) == 0
    assert len(calls) == 2
    assert len(list(tmp_path.glob("*.bak.auto*"))) == 1
    for call in calls:
        for flag in flags[::1]:
            assert flag in call
    assert all(v["visited"] for v in json.loads(cfg.read_text()).values())
    assert single._batch_backup.get() is None


def test_failure_isolated_and_no_resume_not_force(tmp_path, monkeypatch):
    cfg, argv = setup_args(tmp_path)
    calls = []

    def fail(args):
        calls.append(args)
        assert "--no-resume" in args
        assert "--force" not in args
        raise RuntimeError("test failure")

    monkeypatch.setattr(single, "main", fail)
    assert batch.main(argv + ["--on-thr", "auto", "--no-resume"]) == 1
    assert len(calls) == 2
    assert len(list(tmp_path.glob("*.bak.auto*"))) == 1
    assert single._batch_backup.get() is None


def test_legacy_route(tmp_path, monkeypatch):
    _, argv = setup_args(tmp_path)
    calls = []
    monkeypatch.setattr(batch, "run_batch", lambda *a, **kw:
                        calls.append(kw) or {"summary": {}, "status_csv": "mock.csv"})
    assert batch.main(argv) == 0
    assert len(calls) == 1
    assert not list(tmp_path.glob("*.bak.auto*"))


@pytest.mark.parametrize("flag,value", [("--min-on", "97"), ("--fill-off", "-1"),
                                       ("--on-thr", "invalid"), ("--pbus-mode", "invalid")])
def test_invalid_arguments(tmp_path, flag, value):
    _, argv = setup_args(tmp_path)
    with pytest.raises(SystemExit):
        batch.main(argv + [flag, value])
    assert not list(tmp_path.glob("*.bak.auto*"))


def test_existing_done_cannot_hide_failed_forced_run(tmp_path, monkeypatch):
    _, argv = setup_args(tmp_path)
    for key in KEYS:
        old = tmp_path / "out" / key / "train" / "old"
        old.mkdir(parents=True)
        (old / "_DONE").touch()
    monkeypatch.setattr(single, "main", lambda args: 0)
    assert batch.main(argv + ["--save-config", "--force"]) == 1
