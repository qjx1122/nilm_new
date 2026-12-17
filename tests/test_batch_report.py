"""Read-only reporting fixtures: no training or model inference."""
import csv
import json

from nilm.pipeline.batch_report import write_batch_report


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def artifact(tmp_path):
    out = tmp_path / "run"
    dump(out / "meta.json", {"best_model": "ridge", "on_thr_w": 10,
         "decision_thr_w": 25, "post_min_on": 2, "post_fill_short_off": 3,
         "pbus_mode": "raw", "split_strategy": "auto",
         "split_decision": {"resolved_mode": "auto_blocks"}})
    (out / "metrics_by_split.csv").write_text(
        "model,split,f1,sae\nridge,train,0.95,0.1\nridge,test,0.8,0.2\nother,test,0.9,0.3\n")
    (out / "metrics_daily_chain.csv").write_text(
        "model,split,tp,fp,fn,tn\nridge,test,1,1,0,1\nridge,test,9,0,9,1\n")
    pred = out / "predictions"
    pred.mkdir()
    (pred / "train_predictions.csv").write_text(
        "timestamp,split,target\n2025-01-01 00:00:00,train,1\n"
        "2025-01-03 00:00:00,test,2\n2025-01-05 00:00:00,test,3\n")
    return out


def test_train_summary_models_periods_and_resolved_params(tmp_path):
    out = artifact(tmp_path)
    report = tmp_path / "report"
    write_batch_report(report, [dict(user_key="u", mode="train", status="OK", output_dir=str(out))])
    summary = rows(report / "batch_summary.csv")[0]
    assert summary["raw_f1"] == "0.8"
    assert summary["raw_sae"] == "0.2"
    assert abs(float(summary["chain_f1"]) - 20 / 30) < 1e-10
    assert summary["split_strategy"] == "auto_blocks"
    assert summary["decision_thr_w"] == "25"
    assert summary["test_start"] == "2025-01-03 00:00:00"
    assert summary["test_rows"] == "2"
    periods = rows(report / "batch_data_periods.csv")
    assert json.loads(periods[1]["dates_json"]) == ["2025-01-03", "2025-01-05"]
    assert len(rows(report / "batch_model_metrics.csv")) == 4


def test_failed_does_not_read_historical_metrics_and_skip_does(tmp_path):
    out = artifact(tmp_path)
    report = tmp_path / "report"
    write_batch_report(report, [dict(user_key="u", mode="train", status=status, output_dir=str(out))
                               for status in ("FAILED", "SKIPPED_RESUME")])
    failed, reused = rows(report / "batch_summary.csv")
    assert failed["raw_f1"] == ""
    assert failed["evaluation_status"] == "NOT_COMPLETED"
    assert reused["artifact_reused"] == "True"
    assert reused["raw_f1"] == "0.8"


def test_infer_without_labels_uses_linked_training_split(tmp_path):
    train = artifact(tmp_path)
    out = tmp_path / "infer"
    dump(out / "meta.json", {"model": "ridge", "train_dir": str(train), "on_thr_w": 10,
         "decision_thr_w": 22, "post_min_on": 1, "post_fill_short_off": 0, "pbus_mode": "raw"})
    (out / "predictions").mkdir()
    (out / "predictions" / "inference_result.csv").write_text(
        "timestamp,target\n2025-06-01 00:00:00,\n")
    report = tmp_path / "report"
    write_batch_report(report, [dict(user_key="u", mode="infer", status="OK", output_dir=str(out))])
    summary = rows(report / "batch_summary.csv")[0]
    assert summary["split_strategy"] == "auto_blocks"
    assert summary["decision_thr_w"] == "22"
    assert summary["raw_f1"] == ""
    assert summary["evaluation_status"] == "NO_METRICS_OR_LABELS"
    assert summary["infer_labeled_rows"] == "0"


def test_corrupt_artifact_isolated_and_empty_header(tmp_path):
    out = tmp_path / "bad"
    out.mkdir()
    (out / "meta.json").write_text("bad json")
    report = tmp_path / "report"
    write_batch_report(report, [dict(user_key="u", mode="train", status="OK", output_dir=str(out)),
                               dict(user_key="v", mode="train", status="FAILED")])
    summaries = rows(report / "batch_summary.csv")
    assert "JSONDecodeError" in summaries[0]["report_warning"]
    assert len(summaries) == 2
    write_batch_report(tmp_path / "empty", [])
    assert rows(tmp_path / "empty" / "batch_summary.csv") == []


def test_infer_export_states_fallback_excludes_invalid_days(tmp_path):
    out = tmp_path / "infer"
    dump(out / "meta.json", {"model": "ridge", "decision_thr_w": 20})
    dump(out / "excluded_days.json", {"excluded_days": ["2025-06-02"]})
    (out / "predictions").mkdir()
    (out / "predictions" / "inference_result.csv").write_text(
        "timestamp,target,target_state,pred_state\n"
        "2025-06-01 00:00:00,10,1,1\n2025-06-01 00:15:00,0,0,1\n"
        "2025-06-02 00:00:00,10,1,0\n2025-06-03 00:00:00,,,0\n")
    report = tmp_path / "report"
    write_batch_report(report, [dict(user_key="u", mode="infer", status="OK", output_dir=str(out))])
    summary = rows(report / "batch_summary.csv")[0]
    assert abs(float(summary["chain_f1"]) - 2 / 3) < 1e-10
    assert summary["infer_labeled_rows"] == "2"
    assert summary["raw_f1"] == ""
