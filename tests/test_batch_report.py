"""Four-file reporting fixtures; no training or inference."""
import csv
import json

from nilm.pipeline.batch_report import write_batch_report, create_summary_dir, PARAMS

FILES = {"batch_status.csv", "batch_metrics.csv", "batch_daily_metrics.csv", "batch_data_periods.csv"}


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
    (out / "metrics_daily.csv").write_text(
        "model,split,date,n_points,f1,sae\nridge,test,2025-01-03,96,0.8,0.2\n")
    (out / "metrics_daily_chain.csv").write_text(
        "model,split,date,tp,fp,fn,tn\nridge,test,2025-01-03,1,1,0,1\nridge,test,2025-01-05,9,0,9,1\n")
    pred = out / "predictions"
    pred.mkdir()
    (pred / "train_predictions.csv").write_text(
        "timestamp,split,target\n2025-01-01 00:00:00,train,1\n"
        "2025-01-03 00:00:00,test,2\n2025-01-05 00:00:00,test,3\n")
    return out


def test_four_files_train_daily_metrics_and_resolved_params(tmp_path):
    out = artifact(tmp_path)
    report = create_summary_dir(tmp_path / "outputs")
    write_batch_report(report, [dict(user_key="u", mode="train", status="OK", output_dir=str(out))])
    assert {p.name for p in report.iterdir()} == FILES
    metrics = rows(report / "batch_metrics.csv")
    assert len(metrics) == 4
    test = next(r for r in metrics if r["model"] == "ridge" and r["split"] == "test" and r["metric_scope"] == "raw_on_thr")
    assert test["f1"] == "0.8" and test["sae"] == "0.2"
    chain = next(r for r in metrics if r["metric_scope"] == "decision+runs")
    assert abs(float(chain["f1"]) - 20 / 30) < 1e-10
    daily = rows(report / "batch_daily_metrics.csv")
    assert len(daily) == 3
    assert {r["source"] for r in daily} == {"metrics_daily.csv", "metrics_daily_chain.csv"}
    assert {r["source"] for r in metrics} == {"metrics_by_split.csv", "metrics_daily_chain.csv"}
    for entry in metrics + daily:
        assert all(entry[p] != "" for p in PARAMS)
        assert entry["split_strategy"] == "auto_blocks"
        assert entry["decision_thr_w"] == "25"
    periods = rows(report / "batch_data_periods.csv")
    assert periods[1]["rows"] == "2"
    assert all(r["source"] == "predictions/train_predictions.csv" for r in periods)
    assert all((out / r["source"]).is_file() for r in periods)
    assert json.loads(periods[1]["dates_json"]) == ["2025-01-03", "2025-01-05"]


def test_all_statuses_failure_not_old_metrics_resume_explicit(tmp_path):
    out = artifact(tmp_path)
    report = tmp_path / "report"
    write_batch_report(report, [dict(user_key=key, mode="train", status=status, output_dir=str(out))
                               for key, status in (("failed", "FAILED"), ("skip", "SKIPPED_RESUME"))])
    failed, reused = rows(report / "batch_status.csv")
    assert failed["evaluation_status"] == "NOT_COMPLETED"
    assert reused["artifact_reused"] == "True"
    assert all(r["user_key"] == "skip" for r in rows(report / "batch_metrics.csv"))
    assert rows(report / "batch_data_periods.csv")[0]["start"] == ""
    assert rows(report / "batch_data_periods.csv")[0]["source"] == ""


def test_infer_metrics_daily_and_linked_train_parameters(tmp_path):
    train = artifact(tmp_path)
    out = tmp_path / "infer"
    dump(out / "meta.json", {"model": "ridge", "train_dir": str(train), "on_thr_w": 10,
         "decision_thr_w": 22, "post_min_on": 1, "post_fill_short_off": 0, "pbus_mode": "raw"})
    dump(out / "offline_metrics.json", {"f1": {"macro": .8}, "sae": {"macro": .2}})
    (out / "metrics_daily.csv").write_text("date,n_points,f1,sae\n2025-06-01,96,0.8,0.2\n")
    report = tmp_path / "report"
    write_batch_report(report, [dict(user_key="u", mode="infer", status="OK", output_dir=str(out))])
    for entry in rows(report / "batch_metrics.csv") + rows(report / "batch_daily_metrics.csv"):
        assert entry["model"] == "ridge" and entry["split"] == "infer"
        assert entry["split_strategy"] == "auto_blocks"
        assert entry["decision_thr_w"] == "22"
        assert entry["post_fill_short_off"] == "0"
        assert entry["param_source"] == "meta.json;../run/meta.json"
        assert entry["source"] in {"offline_metrics.json", "metrics_daily.csv"}


def test_corrupt_and_empty_always_four_files(tmp_path):
    out = tmp_path / "bad"
    out.mkdir()
    (out / "meta.json").write_text("bad json")
    report = tmp_path / "report"
    write_batch_report(report, [dict(user_key="u", mode="train", status="OK", output_dir=str(out)),
                               dict(user_key="v", mode="train", status="FAILED")])
    summaries = rows(report / "batch_status.csv")
    assert "JSONDecodeError" in summaries[0]["report_warning"]
    assert len(summaries) == 2
    empty = tmp_path / "empty"
    write_batch_report(empty, [])
    assert {p.name for p in empty.iterdir()} == FILES
    for path in empty.iterdir():
        assert rows(path) == []


def test_unlabeled_infer_and_state_fallback_excludes_days(tmp_path):
    out = tmp_path / "infer"
    dump(out / "meta.json", {"model": "ridge", "decision_thr_w": 20})
    dump(out / "excluded_days.json", {"excluded_days": ["2025-06-02"]})
    (out / "predictions").mkdir()
    prediction = out / "predictions" / "inference_result.csv"
    prediction.write_text("timestamp,target,target_state,pred_state\n2025-06-01 00:00:00,,,0\n")
    report = tmp_path / "report"
    status = dict(user_key="u", mode="infer", status="OK", output_dir=str(out))
    write_batch_report(report, [status])
    assert rows(report / "batch_metrics.csv") == []
    assert rows(report / "batch_daily_metrics.csv") == []
    assert rows(report / "batch_status.csv")[0]["evaluation_status"] == "NO_METRICS_OR_LABELS"
    prediction.write_text(
        "timestamp,target,target_state,pred_state\n"
        "2025-06-01 00:00:00,10,1,1\n2025-06-01 00:15:00,0,0,1\n"
        "2025-06-02 00:00:00,10,1,0\n2025-06-03 00:00:00,,,0\n")
    write_batch_report(report, [status])
    assert abs(float(rows(report / "batch_metrics.csv")[0]["f1"]) - 2 / 3) < 1e-10
    assert rows(report / "batch_metrics.csv")[0]["source"] == "predictions/inference_result.csv"
    assert rows(report / "batch_data_periods.csv")[0]["labeled_rows"] == "2"
    assert rows(report / "batch_data_periods.csv")[0]["source"] == "predictions/inference_result.csv"


def test_summary_directory_same_second_no_overwrite(tmp_path, monkeypatch):
    from datetime import datetime
    from nilm.pipeline import batch_report

    class FixedDateTime:
        @staticmethod
        def now():
            return datetime(2026, 9, 10, 12, 34, 56)

    monkeypatch.setattr(batch_report, "datetime", FixedDateTime)
    first = create_summary_dir(tmp_path)
    second = create_summary_dir(tmp_path)
    assert first.name == "summary_20260910_123456"
    assert second.name == "summary_20260910_123457"


def test_both_metric_exports_have_compact_columns(tmp_path):
    out = artifact(tmp_path)
    report = tmp_path / "report"
    write_batch_report(report, [dict(user_key="u", mode="train", status="OK", output_dir=str(out))])
    daily = rows(report / "batch_daily_metrics.csv")
    overall = rows(report / "batch_metrics.csv")
    for entry in daily + overall:
        assert entry["param_source"] == "meta.json"
        assert all(entry[p] != "" for p in PARAMS)
        for param in PARAMS:
            for suffix in ("_requested", "_configured", "_source"):
                assert param + suffix not in entry


def test_param_source_windows_posix_missing_and_distinct_names():
    from nilm.pipeline.batch_report import _compact_metric_row, _relative_source
    original = {"output_dir": r"C:\outputs\user\infer\run", "f1": .9, "on_thr_w": 10,
                "on_thr_w_requested": "auto",
                "on_thr_w_source": r"C:\outputs\user\infer\run\meta.json",
                "split_strategy_source": r"C:\outputs\user\train\old\meta.json",
                "source": r"C:\outputs\user\infer\run\predictions\inference_result.csv"}
    compact = _compact_metric_row(original)
    assert compact["param_source"] == "meta.json;../../train/old/meta.json"
    assert compact["source"] == "predictions/inference_result.csv"
    assert compact["f1"] == .9 and compact["on_thr_w"] == 10
    assert "on_thr_w_requested" in original
    assert _compact_metric_row({})["param_source"] == ""
    assert _relative_source("/a/run/meta.json", "/a/run") == "meta.json"
    assert _relative_source("outputs/u/run/predictions/x.csv", "outputs/u/run") == "predictions/x.csv"
    assert _relative_source(r"D:\other\meta.json", r"C:\outputs\run") == ""


def test_empty_metric_headers_follow_compact_schema(tmp_path):
    write_batch_report(tmp_path, [])
    for name in ("batch_metrics.csv", "batch_daily_metrics.csv"):
        with (tmp_path / name).open(encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f))
        assert header.count("param_source") == 1
        assert header.count("source") == 1
        assert all(param in header for param in PARAMS)
        for param in PARAMS:
            assert all(param + suffix not in header for suffix in ("_requested", "_configured", "_source"))


def test_empty_periods_source_header(tmp_path):
    write_batch_report(tmp_path, [])
    with (tmp_path / "batch_data_periods.csv").open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    assert header.count("source") == 1


def test_chain_never_copies_ungated_regression_when_predictions_missing(tmp_path):
    out = artifact(tmp_path)
    # Omit optional raw daily counts: current overall artifact contract has the
    # same split scope as chain states and no excluded inference dates.
    (out/'metrics_daily.csv').unlink()
    (out/'metrics_by_split.csv').write_text(
        'model,split,mae,rmse,r2,sae,mape\n'
        'ridge,train,10,20,.3,.4,.5\nridge,test,1,2,.9,.1,.2\nother,test,5,6,.7,.8,.9\n')
    (out/'meta.json').write_text(json.dumps({'best_model':'ridge','split_strategy':'stratified_by_level'}))
    report = tmp_path/'report'
    write_batch_report(report,[dict(user_key='u',mode='train',status='OK',output_dir=str(out))])
    chain = next(r for r in rows(report/'batch_metrics.csv') if r['metric_scope']=='decision+runs')
    assert all(chain[k] == '' for k in ('mae','rmse','r2','sae','mape'))
    assert chain['regression_source'] == ''
    assert chain['source'] == 'metrics_daily_chain.csv'
    assert chain['regression_scope'] == 'final_state_hard_gated_power'
    assert abs(float(chain['f1']) - 20/30) < 1e-10


def power_artifact(tmp_path, mode='train'):
    out = tmp_path/'run'
    dump(out/'meta.json',{'best_model':'ridge','model':'ridge','split_strategy':'stratified_by_level'})
    (out/'predictions').mkdir()
    if mode == 'train':
        name='train_predictions.csv'
        columns='timestamp,split,target,target_state,pred_ridge,pred_state_ridge,pred_other,pred_state_other\n'
    else:
        name='inference_result.csv'
        columns='timestamp,split,target,target_state,pred,pred_state,unused,unused_state\n'
    (out/'predictions'/name).write_text(columns+
        '2026-01-01 00:00:00,'+('test' if mode=='train' else 'infer')+',0,0,1,1,50,1\n'+
        '2026-01-02 00:00:00,'+('test' if mode=='train' else 'infer')+',2,1,1,1,50,1\n')
    return out


def test_chain_power_fallback_matches_registered_metrics_no_daily_average(tmp_path):
    import numpy as np
    from nilm.evaluation.metrics import evaluate_all
    out=power_artifact(tmp_path)
    report=tmp_path/'report'
    write_batch_report(report,[dict(user_key='u',mode='train',status='OK',output_dir=str(out))])
    chain=next(r for r in rows(report/'batch_metrics.csv') if r['model']=='ridge')
    names=['mae','rmse','r2','sae','mape']
    expected=evaluate_all(np.array([[0.],[2.]]),np.array([[1.],[1.]]),names)
    for k in names:
        assert abs(float(chain[k])-expected[k]['macro']) < 1e-10
    assert float(chain['sae']) == 0  # daily SAE would not average to zero
    assert chain['regression_source']=='predictions/train_predictions.csv'
    assert float(next(r for r in rows(report/'batch_metrics.csv') if r['model']=='other')['mae'])==49


def test_infer_fallback_excludes_unlabeled_nonfinite_and_excluded_days(tmp_path):
    out=power_artifact(tmp_path,'infer')
    dump(out/'excluded_days.json',{'excluded_days':['2026-01-02']})
    with (out/'predictions/inference_result.csv').open('a') as f:
        f.write('2026-01-03,infer,,,2,0,,\n2026-01-04,infer,nan,,2,1,,\n')
    report=tmp_path/'report'
    write_batch_report(report,[dict(user_key='u',mode='infer',status='OK',output_dir=str(out))])
    chain=rows(report/'batch_metrics.csv')[0]
    assert float(chain['mae'])==1 and float(chain['rmse'])==1
    assert float(chain['r2'])==0
    assert chain['regression_source']=='predictions/inference_result.csv'


def test_mismatched_scope_does_not_copy_raw_or_use_wrong_prediction_days(tmp_path):
    out=power_artifact(tmp_path)
    (out/'metrics_by_split.csv').write_text('model,split,mae,rmse,r2,sae,mape\nridge,test,99,99,99,99,99\n')
    (out/'metrics_daily.csv').write_text('model,split,date,n_points\nridge,test,2026-01-01,2\n')
    (out/'metrics_daily_chain.csv').write_text('model,split,date,tp,fp,fn,tn\nridge,test,2026-02-01,1,1,0,0\n')
    report=tmp_path/'report'
    write_batch_report(report,[dict(user_key='u',mode='train',status='OK',output_dir=str(out))])
    chain=next(r for r in rows(report/'batch_metrics.csv') if r['metric_scope']=='decision+runs')
    assert all(chain[k]=='' for k in ('mae','rmse','r2','sae','mape'))
    assert 'sample-scope mismatch' in rows(report/'batch_status.csv')[0]['report_warning']


def test_raw_metrics_are_ignored_all_gated_values_recomputed(tmp_path):
    out=power_artifact(tmp_path)
    (out/'metrics_by_split.csv').write_text('model,split,mae,rmse,r2,sae,mape\nridge,test,1.00001,,nan,,\n')
    report=tmp_path/'report'
    write_batch_report(report,[dict(user_key='u',mode='train',status='OK',output_dir=str(out))])
    chain=next(r for r in rows(report/'batch_metrics.csv') if r['metric_scope']=='decision+runs' and r['model']=='ridge')
    assert float(chain['mae'])==1.
    assert float(chain['rmse'])==1 and float(chain['sae'])==0
    assert chain['regression_source']=='predictions/train_predictions.csv'


def test_final_states_gate_power_not_truth_or_rethresholded_power(tmp_path):
    import numpy as np
    from nilm.evaluation.metrics import evaluate_all
    out = power_artifact(tmp_path)
    (out/'predictions/train_predictions.csv').write_text(
        'timestamp,split,target,target_state,pred_ridge,pred_state_ridge,pred_other,pred_state_other\n'
        '2026-01-01 00:00:00,test,0,0,100,0,1,1\n'
        '2026-01-01 00:15:00,test,5,1,100,0,1,1\n'
        '2026-01-01 00:30:00,test,10,1,3,1,1,1\n'
        '2026-01-01 00:45:00,test,0,0,2,1,1,1\n'
        '2026-01-02 00:00:00,train,7,1,100,0,2,1\n')
    (out/'metrics_by_split.csv').write_text(
        'model,split,mae,rmse,r2,sae,mape,f1\nridge,test,99,99,99,99,99,.99\n')
    report=tmp_path/'report'
    write_batch_report(report,[dict(user_key='u',mode='train',status='OK',output_dir=str(out))])
    metrics=rows(report/'batch_metrics.csv')
    raw=next(r for r in metrics if r['metric_scope']=='raw_on_thr')
    chain=next(r for r in metrics if r['metric_scope']=='decision+runs' and r['model']=='ridge' and r['split']=='test')
    assert raw['mae']=='99' and raw['f1']=='.99'
    expected=evaluate_all(np.array([[0.],[5.],[10.],[0.]]), np.array([[0.],[0.],[3.],[2.]]),
                          ['mae','rmse','r2','sae','mape'])
    for k,value in expected.items():
        assert abs(float(chain[k])-value['macro']) < 1e-10
    assert float(chain['f1'])==.5
    train=next(r for r in metrics if r['metric_scope']=='decision+runs' and r['model']=='ridge' and r['split']=='train')
    assert float(train['mae'])==7  # truth is NOT gated; cannot hide false negatives
    assert chain['regression_scope']=='final_state_hard_gated_power'
    assert chain['regression_source']=='predictions/train_predictions.csv'


def test_infer_final_off_zeroes_power_and_does_not_clip_final_on(tmp_path):
    import numpy as np
    from nilm.evaluation.metrics import evaluate_all
    out=power_artifact(tmp_path,'infer')
    (out/'predictions/inference_result.csv').write_text(
        'timestamp,target,target_state,pred,pred_state\n'
        '2026-01-01 00:00:00,4,1,99,0\n'
        '2026-01-01 00:15:00,0,0,-2,1\n')
    report=tmp_path/'report'
    write_batch_report(report,[dict(user_key='u',mode='infer',status='OK',output_dir=str(out))])
    chain=rows(report/'batch_metrics.csv')[0]
    expected=evaluate_all(np.array([[4.],[0.]]),np.array([[0.],[-2.]]),['mae','rmse','r2','sae','mape'])
    for k,value in expected.items():
        assert abs(float(chain[k])-value['macro']) < 1e-10
    assert chain['regression_source']=='predictions/inference_result.csv'


def test_missing_final_states_never_reuses_available_raw_metrics(tmp_path):
    out=power_artifact(tmp_path)
    (out/'metrics_by_split.csv').write_text('model,split,mae,rmse,r2,sae,mape\nridge,test,1,1,1,1,1\n')
    (out/'metrics_daily_chain.csv').write_text('model,split,date,tp,fp,fn,tn\nridge,test,2026-01-01,1,1,0,0\n')
    (out/'predictions/train_predictions.csv').write_text(
        'timestamp,split,target,target_state,pred_ridge\n2026-01-01,test,0,0,1\n')
    report=tmp_path/'report'
    write_batch_report(report,[dict(user_key='u',mode='train',status='OK',output_dir=str(out))])
    chain=next(r for r in rows(report/'batch_metrics.csv') if r['metric_scope']=='decision+runs')
    assert all(chain[k]=='' for k in ['mae','rmse','r2','sae','mape'])
    assert 'gated regression unavailable' in rows(report/'batch_status.csv')[0]['report_warning']
