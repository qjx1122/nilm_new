"""Selection tests only: user tasks are mocked, never fitted."""
import json
from types import SimpleNamespace

import pytest

from nilm.pipeline import batch
from scripts import run_batch_users as cli
from scripts import auto_run_steps2to5 as single

A = "800080270712_4206880368269"
B = "800080270733_4206673297219"
EXTRA = "800080270734_4206814826241"


@pytest.mark.parametrize("stages", [("train",), ("infer",), ("train", "infer")])
def test_whitelist_excludes_data_and_reports_missing(tmp_path, monkeypatch, stages):
    config = tmp_path / "users.json"
    config.write_text(json.dumps({A: {}, B: {}}))
    base = tmp_path / "base.yaml"
    base.write_text("seed: 42\n")
    monkeypatch.setattr(batch, "scan_root", lambda root, mode: [
        SimpleNamespace(user_key=A, ok=True), SimpleNamespace(user_key=EXTRA, ok=True),
        SimpleNamespace(user_key="bad-dir", ok=False, status="INVALID_USER_DIR", message="bad")])
    called = []

    def task(key, scan, cfg, base, out):
        called.append(key)
        return SimpleNamespace(user_key=key, mode=current_mode[0], status="OK", message="", output_dir="")

    current_mode = [""]

    def train(*args):
        current_mode[0] = "train"
        return task(*args)

    def infer(*args):
        current_mode[0] = "infer"
        return task(*args)

    monkeypatch.setattr(batch, "run_user_train", train)
    monkeypatch.setattr(batch, "run_user_infer", infer)
    info = batch.run_batch(config, base, output_root=tmp_path / "out", stages=stages,
                           config_users_only=True, write_reports=False)
    assert called == [A] * len(stages)
    assert {(r.user_key, r.mode) for r in info["rows"]} == {(k, m) for k in (A, B) for m in stages}
    assert all(r.status == "DATA_MISSING_BUS" for r in info["rows"] if r.user_key == B)


def test_parameterized_selection_and_no_extra_config_insertion(tmp_path, monkeypatch):
    config = tmp_path / "users.json"
    config.write_text(json.dumps({B: {}, A: {}}))
    from nilm.data_io import discovery
    monkeypatch.setattr(discovery, "scan_root", lambda root, mode: [SimpleNamespace(user_key=EXTRA)])
    called = []

    def fake_single(argv):
        key = argv[argv.index("--user-key") + 1]
        called.append(key)
        return 1

    monkeypatch.setattr(single, "main", fake_single)
    assert cli.main(["--time-filter-config", str(config), "--output-root", str(tmp_path / "out"),
                     "--stage", "infer", "--on-thr", "auto", "--config-users-only"]) == 1
    assert called == [A, B]
    assert EXTRA not in json.loads(config.read_text())
    assert len(list(tmp_path.glob("*.bak.auto*"))) == 1


def test_non_config_user_rejected_before_backup(tmp_path, monkeypatch):
    config = tmp_path / "users.json"
    config.write_text(json.dumps({A: {}}))
    with pytest.raises(ValueError, match="不在指定配置文件"):
        cli.main(["--time-filter-config", str(config), "--stage", "train",
                  "--user-key", EXTRA, "--on-thr", "auto", "--config-users-only"])
    assert not list(tmp_path.glob("*.bak.auto*"))


def test_plain_cli_forwards_flag(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(cli, "run_batch", lambda *a, **kw:
                        called.append(kw) or {"summary": {}, "status_csv": "mock.csv"})
    assert cli.main(["--time-filter-config", "unused.json", "--config-users-only", "--stage", "infer"]) == 0
    assert called[0]["config_users_only"] is True


def test_empty_whitelist_does_not_fall_back_to_data(tmp_path, monkeypatch):
    config = tmp_path / "users.json"
    config.write_text('{"_default": {}}')
    from nilm.data_io import discovery
    monkeypatch.setattr(discovery, "scan_root", lambda root, mode: [SimpleNamespace(user_key=EXTRA)])
    monkeypatch.setattr(single, "main", lambda argv: pytest.fail("must not run any user"))
    assert cli.main(["--time-filter-config", str(config), "--output-root", str(tmp_path / "out"),
                     "--stage", "train", "--save-config", "--config-users-only"]) == 0
    assert not list(tmp_path.glob("*.bak.auto*"))
