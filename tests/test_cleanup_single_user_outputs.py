"""Deletion tests only touch pytest tmp_path; never real model outputs."""
import json

import pytest

from scripts import cleanup_single_user_outputs as cleanup

A = "800080270712_4206880368269"
B = "800080270733_4206673297219"
C = "800080270734_4206814826241"


def make_run(root, user=A, stage="train", stamp="20260910_123456"):
    path = root / user / stage / stamp
    path.mkdir(parents=True)
    (path / "model.pkl").write_text("fixture")
    return path


def test_dry_run_by_default_then_execute_exact_second(tmp_path):
    out = tmp_path / "outputs"
    match = make_run(out)
    suffix = make_run(out, stamp="20260910_123456_1")
    keep = make_run(out, stamp="20260910_123457")
    infer = make_run(out, stage="infer")
    argv = ["--output-root", str(out), "--user-key", A, "--stage", "train", "--at", "20260910_123456"]
    assert cleanup.main(argv) == 0
    assert match.exists() and suffix.exists()
    assert cleanup.main(argv + ["--execute", "--yes"]) == 0
    assert not match.exists() and not suffix.exists()
    assert keep.exists() and infer.exists() and (out / A / "train").is_dir()


def test_batch_config_only_date_preserves_other_users_and_stages(tmp_path):
    out = tmp_path / "outputs"
    selected = [make_run(out, user) for user in (A, B)]
    extra = make_run(out, C)
    next_day = make_run(out, A, stamp="20260911_000000")
    config = tmp_path / "users.json"
    config.write_text(json.dumps({"_default": {}, B: {}, A: {}}))
    assert cleanup.main(["--output-root", str(out), "--config-users-only", "--time-filter-config", str(config),
                         "--at", "2026-09-10", "--execute", "--yes"]) == 0
    assert all(not path.exists() for path in selected)
    assert extra.exists() and next_day.exists()
    assert json.loads(config.read_text()) == {"_default": {}, B: {}, A: {}}


def test_data_users_by_stage_and_multiple_dates(tmp_path):
    out, data = tmp_path / "outputs", tmp_path / "data"
    (data / "trains" / A).mkdir(parents=True)
    (data / "infers" / B).mkdir(parents=True)
    train = make_run(out, A)
    infer = make_run(out, B, "infer", "20260911_123456")
    extra = make_run(out, C)
    assert cleanup.main(["--output-root", str(out), "--data-root", str(data), "--all-data-users",
                         "--at", "20260910", "2026-09-11", "--execute", "--yes"]) == 0
    assert not train.exists() and not infer.exists() and extra.exists()
    assert (data / "trains" / A).is_dir()


def test_only_timestamp_run_directories_not_batch_or_other_files(tmp_path):
    out = tmp_path / "outputs"
    keep = make_run(out, stamp="latest")
    batch = out / "batch" / "summary_20260910_123456"
    batch.mkdir(parents=True)
    file = keep.parent / "20260910_123456"
    file.write_text("not a run directory")
    assert cleanup.main(["--output-root", str(out), "--user-key", A, "--at", "2026-09-10", "--execute", "--yes"]) == 0
    assert keep.exists() and batch.exists() and file.is_file()


@pytest.mark.parametrize("extra", [["--execute"], ["--yes"]])
def test_requires_both_confirmations(tmp_path, extra):
    run = make_run(tmp_path)
    with pytest.raises(SystemExit):
        cleanup.main(["--output-root", str(tmp_path), "--user-key", A, "--at", "20260910"] + extra)
    assert run.exists()


@pytest.mark.parametrize("value", ["2026-02-30", "2026-9-1", "20260910_999999", "*", "2026"])
def test_invalid_time(value):
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        cleanup.parse_time(value)


def test_symlink_refused_before_any_deletion(tmp_path):
    out = tmp_path / "outputs"
    good = make_run(out)
    outside = tmp_path / "outside"
    outside.mkdir()
    link = out / A / "train" / "20260910_123457"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink unavailable")
    with pytest.raises(SystemExit):
        cleanup.main(["--output-root", str(out), "--user-key", A, "--at", "20260910", "--execute", "--yes"])
    assert good.exists() and outside.exists()


def test_unsafe_roots_and_invalid_user(tmp_path):
    with pytest.raises(ValueError):
        cleanup.validate_root(cleanup.ROOT, tmp_path / "data")
    with pytest.raises(ValueError):
        cleanup.validate_root(tmp_path / "data", tmp_path / "data")
    with pytest.raises(SystemExit):
        cleanup.main(["--output-root", str(tmp_path), "--user-key", "../x", "--at", "20260910"])


def test_empty_config_does_not_fall_back_to_all_data_users(tmp_path):
    run = make_run(tmp_path / "outputs")
    config = tmp_path / "users.json"
    config.write_text('{"_default": {}}')
    assert cleanup.main(["--output-root", str(tmp_path / "outputs"), "--config-users-only",
                         "--time-filter-config", str(config), "--at", "20260910", "--execute", "--yes"]) == 0
    assert run.exists()


def test_explicit_multiple_users_and_deduplicated_time_selection(tmp_path):
    out = tmp_path / "outputs"
    selected = [make_run(out, user) for user in (A, B)]
    extra = make_run(out, C)
    assert cleanup.main(["--output-root", str(out), "--user-key", A, B, A, "--stage", "train",
                         "--at", "2026-09-10", "20260910_123456", "--execute", "--yes"]) == 0
    assert all(not path.exists() for path in selected) and extra.exists()
