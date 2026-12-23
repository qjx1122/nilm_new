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
    assert single._batch_child_options.get() == ()
    summaries = list((tmp_path / "out" / "batch").iterdir())
    assert len(summaries) == 1 and summaries[0].name.startswith("summary_")
    assert {p.name for p in summaries[0].iterdir()} == {
        "batch_status.csv", "batch_metrics.csv", "batch_daily_metrics.csv", "batch_data_periods.csv"}
    assert not list((tmp_path / "out").glob("parameterized_batch_*.csv"))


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
                        calls.append(kw) or {"summary": {"OK":1}, "status_csv": "mock.csv",
                            "rows": [type("Row", (), {"status": "OK"})()]})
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


def test_internal_handoff_suppresses_user_reports(tmp_path, monkeypatch):
    from nilm.pipeline.batch import BatchRow
    _, argv = setup_args(tmp_path)
    captured = []

    def fake_batch(*a, **kwargs):
        captured.append(kwargs)
        return {"summary": {"DATA_QUALITY_FAILED": 1}, "status_csv": "",
                "rows": [BatchRow("id", KEYS[0], "train", "DATA_QUALITY_FAILED", "bad quality")]}

    monkeypatch.setattr(batch, "run_batch", fake_batch)
    handoff = tmp_path / "handoff"
    assert batch.main(argv + ["--batch-result-dir", str(handoff)]) == 1
    assert captured[0]["write_reports"] is False
    records = json.loads(next(handoff.glob("*.json")).read_text())
    assert records[0]["status"] == "DATA_QUALITY_FAILED"
    assert not (tmp_path / "out" / "batch").exists()


def test_parameterized_handoff_exact_failure_status(tmp_path, monkeypatch):
    import csv
    _, argv = setup_args(tmp_path)

    def fake_single(args):
        key = args[args.index("--user-key") + 1]
        flag, handoff = single._batch_child_options.get()
        assert flag == "--batch-result-dir"
        (Path(handoff) / "train.json").write_text(json.dumps([
            dict(user_key=key, mode="train", status="DATA_QUALITY_FAILED", message="bad quality", output_dir="")]))
        return 0

    monkeypatch.setattr(single, "main", fake_single)
    assert batch.main(argv + ["--on-thr", "auto"]) == 1
    report = next((tmp_path / "out" / "batch").glob("summary_*/batch_status.csv"))
    with report.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 2
    assert all(r["status"] == "DATA_QUALITY_FAILED" for r in records)
    assert single._batch_child_options.get() == ()


def test_level_strategy_forwarded_to_all_users(tmp_path, monkeypatch):
    _, argv = setup_args(tmp_path)
    calls = []
    monkeypatch.setattr(single, "main", lambda args: calls.append(args) or 0)
    batch.main(argv + ["--split-strategy", "stratified_by_level", "--on-thr", "10"])
    assert len(calls) == 2
    assert all(call[call.index("--split-strategy") + 1] == "stratified_by_level" for call in calls)
    assert all(call[call.index("--on-thr") + 1] == "10.0" for call in calls)


def test_single_level_option_overlay_and_no_training_validation(tmp_path, monkeypatch):
    cfg, _ = setup_args(tmp_path)
    original = cfg.read_bytes()
    received = []
    def train(user, tf, *args, **kwargs):
        received.append(json.loads(Path(tf).read_text())[user])
    monkeypatch.setattr(single, "step2_train", train)
    monkeypatch.setattr(single, "step3_window_check", lambda *a, **kw: None)
    monkeypatch.setattr(single, "step_sync_decision_thr", lambda *a, **kw: None)
    monkeypatch.setattr(single, "step4_threshold", lambda *a, **kw: None)
    single.main(["--user-key", KEYS[0], "--time-filter-config", str(cfg),
                 "--output-root", str(tmp_path / "out"), "--stage", "train",
                 "--split-strategy", "stratified_by_level", "--on-thr", "10"])
    assert received[0]["split_strategy"] == "stratified_by_level"
    assert received[0]["on_thr_w"] == 10
    assert cfg.read_bytes() == original
    before = len(received)
    single.main(["--user-key", KEYS[0], "--time-filter-config", str(cfg),
                 "--output-root", str(tmp_path / "out"), "--stage", "train",
                 "--split-strategy", "stratified_by_level", "--on-thr", "auto"])
    assert len(received) == before + 1
    assert received[-1]["on_thr_w"] == "auto"
    assert cfg.read_bytes() == original


@pytest.mark.parametrize("name,field,value", [
    ("on_thr","on_thr_w",10.), ("decision_thr","decision_thr_w","auto"),
    ("min_on","post_min_on",0), ("fill_off","post_fill_short_off",0),
    ("pbus_mode","pbus_mode","auto"), ("split_strategy","split_strategy","stratified_by_level")])
def test_cli_per_field_override_preserves_other_config(tmp_path, name, field, value):
    import copy
    key=KEYS[0]
    entry=dict(on_thr_w=50.,decision_thr_w=60.,post_min_on=2,post_fill_short_off=3,
               pbus_mode='raw',split_strategy='time')
    cfg={key:entry}
    original=copy.deepcopy(cfg)
    effective=single.effective_training_options(cfg,key,**{name:value})
    assert effective[field] == value
    for other, configured in entry.items():
        if other != field:
            assert effective[other] == configured
    assert cfg == original
    path=tmp_path/'config.json'
    path.write_text(json.dumps(cfg))
    overlay=single.ensure_user_config(key,path,**{name:value})
    result=json.loads(overlay.read_text())[key]
    assert result[field] == value
    assert json.loads(path.read_text()) == original


def test_cli_override_before_validation_and_new_user_defaults(tmp_path):
    key=KEYS[0]
    cfg={key:{'on_thr_w':'invalid','split_strategy':'time'}}
    assert single.effective_training_options(cfg,key,on_thr=10)['on_thr_w'] == 10
    with pytest.raises(Exception):
        single.effective_training_options(cfg,key)
    cfg={'_default':dict(on_thr_w=50,decision_thr_w=60,post_min_on=0,post_fill_short_off=0,
                         pbus_mode='raw',split_strategy='time')}
    path=tmp_path/'config.json';path.write_text(json.dumps(cfg))
    result=single.ensure_user_config(key,path,decision_thr='auto')
    entry=json.loads(result.read_text())[key]
    assert entry['on_thr_w'] == 50 and entry['decision_thr_w'] == 'auto'
    assert entry['post_min_on'] == 0 and entry['post_fill_short_off'] == 0
    assert entry['split_strategy'] == 'time' and entry['pbus_mode'] == 'raw'
    empty=single.effective_training_options({},key)
    assert all(empty[field] == 'auto' for field in single.CLI_CONFIG_FIELDS.values())
