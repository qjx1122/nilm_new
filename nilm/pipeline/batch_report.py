"""Read-only single-user batch reporting. Never selects models or searches old runs."""
from __future__ import annotations

import csv
import json
import math
import ntpath
import posixpath
from datetime import datetime, timedelta
from pathlib import Path

PARAMS = ("on_thr_w", "decision_thr_w", "post_min_on", "post_fill_short_off",
          "pbus_mode", "split_strategy")
METRICS = ("mae", "rmse", "r2", "sae", "mape", "f1", "accuracy", "precision", "recall")


REGRESSION_METRICS = ("mae", "rmse", "r2", "sae", "mape")


def _finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _day_scope(entries, group, model, mode):
    """Date/count signature, not a mean of daily metric values."""
    signature = {}
    for entry in entries:
        if (entry.get("model") or model, entry.get("split") or mode) != group:
            continue
        day = entry.get("date")
        count = _finite(entry.get("n_points"))
        if count is None and all(_finite(entry.get(k)) is not None for k in ("tp", "fp", "fn", "tn")):
            count = sum(float(entry[k]) for k in ("tp", "fp", "fn", "tn"))
        if not day or count is None or day in signature:
            return None
        signature[day] = count
    return signature or None


def _power_stats(path, groups, model, mode, excluded):
    """Stream same-split labeled final-state samples, using exported raw power.

    Welford target variance avoids cancellation in R2. Export rounding may cause
    small differences from in-memory metrics. Never thresholds or gates power.
    """
    stats = {}
    if not path.is_file() or not groups:
        return stats
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for entry in csv.DictReader(stream):
            if entry.get("timestamp", "")[:10] in excluded:
                continue
            truth, actual = _finite(entry.get("target")), _finite(entry.get("target_state"))
            if truth is None or actual is None:
                continue
            split = entry.get("split") or mode
            for name, group_split in groups:
                if split != group_split or (mode == "infer" and name != model):
                    continue
                power = _finite(entry.get("pred" if mode == "infer" else "pred_" + name))
                state = _finite(entry.get("pred_state" if mode == "infer" else "pred_state_" + name))
                if power is None or state is None:
                    continue
                acc = stats.setdefault((name, split), dict(n=0, mean=0., m2=0., ae=0., se=0.,
                                                         target=0., pred=0., ape=0., dates={},
                                                         counts=dict.fromkeys(("tp", "fp", "fn", "tn"), 0)))
                acc["n"] += 1
                day = entry.get("timestamp", "")[:10]
                acc["dates"][day] = acc["dates"].get(day, 0) + 1
                bucket = ("tp" if actual >= .5 else "fp") if state >= .5 else ("fn" if actual >= .5 else "tn")
                acc["counts"][bucket] += 1
                delta = truth - acc["mean"]
                acc["mean"] += delta / acc["n"]
                acc["m2"] += delta * (truth - acc["mean"])
                err = power - truth
                acc["ae"] += abs(err)
                acc["se"] += err * err
                acc["target"] += truth
                acc["pred"] += power
                acc["ape"] += abs(err) / (abs(truth) + 1e-3)
    return stats


def _regression_values(acc):
    n = acc["n"]
    return dict(mae=acc["ae"] / n, rmse=math.sqrt(acc["se"] / n),
                r2=1. - acc["se"] / acc["m2"] if acc["m2"] > 1e-9 else 0.,
                sae=abs(acc["pred"] - acc["target"]) / (abs(acc["target"]) + 1e-9),
                mape=acc["ape"] / n)


def _json(path):
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _csv(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write(path, rows, required):
    fields = list(dict.fromkeys(list(required) + [k for row in rows for k in row]))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _relative_source(source, output_dir):
    """Express project-relative/absolute provenance against the row's run dir.

    Windows paths are handled lexically even on POSIX (and vice versa).
    Cross-drive Windows paths have no relative representation, so remain blank.
    """
    if not source or not output_dir:
        return ""
    source, output_dir = str(source), str(output_dir)
    flavor = ntpath if (ntpath.splitdrive(source)[0] or ntpath.splitdrive(output_dir)[0]
                        or "\\" in source or "\\" in output_dir) else posixpath
    try:
        return flavor.relpath(source, output_dir).replace("\\", "/")
    except ValueError:
        return ""


def _compact_metric_row(row):
    """Compact parameter provenance for both overall and daily metric exports."""
    row = dict(row)
    sources = []
    for param in PARAMS:
        row.pop(param + "_requested", None)
        row.pop(param + "_configured", None)
        source = row.pop(param + "_source", "")
        if source:
            relative = _relative_source(source, row.get("output_dir"))
            if relative and relative not in sources:
                sources.append(relative)
    # Keep distinct source paths: inference can inherit split information from
    # a different training directory even when both files are named meta.json.
    row["param_source"] = ";".join(sources)
    row["source"] = _relative_source(row.get("source"), row.get("output_dir"))
    if row.get("regression_source"):
        row["regression_source"] = ";".join(_relative_source(part, row.get("output_dir"))
                                              for part in row["regression_source"].split(";"))
    return row


def create_summary_dir(output_root):
    """Reserve one second-resolution directory without overwriting another run."""
    root = Path(output_root) / "batch"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().replace(microsecond=0)
    while True:
        path = root / ("summary_" + stamp.strftime("%Y%m%d_%H%M%S"))
        try:
            path.mkdir()
            return path
        except FileExistsError:
            stamp += timedelta(seconds=1)


def write_batch_report(directory, statuses, config=None):
    """Four files: statuses, overall metrics, daily metrics and data coverage.

    Only exact output_dir from this invocation is read. Failed rows never acquire
    historical metrics. SKIPPED_RESUME explicitly reports the reused artifact.
    Missing labels/metrics remain blank, not zero. CSV BOM supports Excel.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    summaries, metrics, daily_metrics, ranges = [], [], [], []
    for item in statuses:
        row = dict(item)
        key, mode = row.get("user_key", ""), row.get("mode", "")
        row.setdefault("user_id", key.rsplit("_", 1)[-1])
        common = {k: row.get(k, "") for k in ("user_id", "user_key", "mode", "status", "output_dir")}
        notes = []
        range_start = len(ranges)
        row["evaluation_status"] = "REPORT_INCOMPLETE"
        try:
            cfg = {}
            if config:
                from nilm.pipeline.user_config import resolve_user_config
                try:
                    cfg = resolve_user_config(key, config)
                except Exception as exc:
                    notes.append(f"configuration: {exc}")
            row["configured_periods"] = json.dumps(cfg.get(mode, {}), ensure_ascii=False)
            for param in PARAMS:
                row[param + "_requested"] = cfg.get(param, "")
            out = Path(row["output_dir"]) if row.get("output_dir") else None
            if row.get("status") not in {"OK", "SKIPPED_RESUME"} or out is None:
                row["evaluation_status"] = "NOT_COMPLETED"
                continue
            row["artifact_reused"] = row.get("status") == "SKIPPED_RESUME"
            meta = _json(out / "meta.json")
            model = meta.get("best_model") if mode == "train" else meta.get("model")
            row["model"] = model or ""
            train_meta = meta
            if mode == "infer":
                train_dir = meta.get("train_dir")
                train_meta = _json(Path(train_dir) / "meta.json") if train_dir else {}
                row["training_artifact"] = train_dir or ""
            for param in PARAMS:
                source = train_meta if mode == "infer" and param == "split_strategy" else meta
                row[param] = (source.get("split_decision", {}).get("resolved_mode", source.get(param, ""))
                              if param == "split_strategy" else source.get(param, ""))
                row[param + "_configured"] = source.get(param + "_configured", "")
                if param == "split_strategy":
                    row[param + "_configured"] = source.get("split_strategy", "")
                row[param + "_source"] = (str(Path(meta["train_dir"]) / "meta.json")
                                           if source is train_meta and mode == "infer" and meta.get("train_dir")
                                           else str(out / "meta.json"))
            # Preserve model-specific parameter maps rather than claiming all models share a threshold.
            for name in ("model_decision_thr_w", "model_postprocess_params", "split_decision"):
                row[name] = json.dumps(train_meta.get(name, {}), ensure_ascii=False)
            detail = []
            if mode == "train":
                for entry in _csv(out / "metrics_by_split.csv"):
                    detail.append({**common, "metric_scope": "raw_on_thr", **entry,
                                   "source": str(out / "metrics_by_split.csv")})
                if not detail:
                    for name, values in _json(out / "metrics.json").items():
                        detail.append({**common, "model": name, "split": "test", "metric_scope": "raw_on_thr", "source": str(out / "metrics.json"),
                                       **{k: v.get("macro", "") for k, v in values.items() if isinstance(v, dict)}})
            else:
                values = _json(out / "offline_metrics.json")
                if values:
                    detail.append({**common, "model": model, "split": "infer", "metric_scope": "raw_on_thr", "source": str(out / "offline_metrics.json"),
                                   **{k: v.get("macro", "") for k, v in values.items() if isinstance(v, dict)}})
            for entry in detail:
                if entry.get("model") == model and entry.get("split") == ("test" if mode == "train" else "infer"):
                    for name in METRICS:
                        row["raw_" + name] = entry.get(name, "")
            params = {name: row.get(name, "") for param in PARAMS
                      for name in (param, param + "_requested", param + "_configured", param + "_source")}
            params["training_artifact"] = row.get("training_artifact", "")
            for entry in detail:
                metrics.append({**params, **entry})
            for filename, scope in (("metrics_daily.csv", "raw_on_thr"),
                                    ("metrics_daily_chain.csv", "decision+runs")):
                for entry in _csv(out / filename):
                    daily_metrics.append({**common, **params, "model": model or "",
                                          "split": mode, "metric_scope": scope,
                                          **entry, "source": str(out / filename)})
            row["evaluation_status"] = "AVAILABLE" if detail else "NO_METRICS_OR_LABELS"
            # Aggregate confusion counts, never average daily F1/SAE/R2.
            groups = {}
            chain_source = str(out / "metrics_daily_chain.csv")
            for entry in _csv(out / "metrics_daily_chain.csv"):
                if not all(entry.get(k) not in (None, "") for k in ("tp", "fp", "fn", "tn")):
                    continue
                group = (entry.get("model") or model, entry.get("split") or mode)
                sums = groups.setdefault(group, dict.fromkeys(("tp", "fp", "fn", "tn"), 0.))
                for name in sums:
                    sums[name] += float(entry[name])
            # Some historical metric lists omit counts; exported final states are
            # sufficient for an exact confusion matrix (no rounded-power thresholding).
            if not groups:
                prediction_path = out / "predictions" / ("train_predictions.csv" if mode == "train" else "inference_result.csv")
                chain_source = str(prediction_path)
                excluded_days = set(_json(out / "excluded_days.json").get("excluded_days", []))
                if prediction_path.is_file():
                    with prediction_path.open(encoding="utf-8-sig", newline="") as f:
                        for entry in csv.DictReader(f):
                            truth_state = entry.get("target_state", "")
                            if truth_state.lower() in ("", "nan", "none") or entry.get("timestamp", "")[:10] in excluded_days:
                                continue
                            actual = float(truth_state) >= .5
                            states = ({model: entry.get("pred_state", "")} if mode == "infer" else
                                      {k[len("pred_state_"):]: v for k, v in entry.items() if k.startswith("pred_state_")})
                            for name, value in states.items():
                                if value.lower() in ("", "nan", "none"):
                                    continue
                                predicted = float(value) >= .5
                                sums = groups.setdefault((name, entry.get("split") or mode),
                                                         dict.fromkeys(("tp", "fp", "fn", "tn"), 0.))
                                bucket = ("tp" if actual else "fp") if predicted else ("fn" if actual else "tn")
                                sums[bucket] += 1
            if groups:
                row["evaluation_status"] = "AVAILABLE"
            # Regression does not change under decision/runs (states only).
            # Match ONLY this run/model/split. Prefer full-precision overall
            # artifacts; daily signatures guard against inconsistent scopes.
            raw_daily = _csv(out / "metrics_daily.csv")
            chain_daily = _csv(out / "metrics_daily_chain.csv")
            excluded = set(_json(out / "excluded_days.json").get("excluded_days", []))
            regression, regression_sources, needs_power = {}, {}, set()
            for group in groups:
                matches = [e for e in detail if (e.get("model"), e.get("split")) == group]
                raw_scope = _day_scope(raw_daily, group, model, mode)
                chain_scope = _day_scope(chain_daily, group, model, mode)
                same_scope = (raw_scope == chain_scope if raw_scope and chain_scope else not excluded)
                values, sources = {}, []
                if len(matches) == 1 and same_scope:
                    values = {k: matches[0][k] for k in REGRESSION_METRICS
                              if _finite(matches[0].get(k)) is not None}
                    if values:
                        sources.append(matches[0]["source"])
                elif matches and not same_scope:
                    notes.append(f"regression scope mismatch: {group}; trying predictions")
                regression[group], regression_sources[group] = values, sources
                if len(values) < len(REGRESSION_METRICS):
                    needs_power.add(group)
            power_path = out / "predictions" / ("train_predictions.csv" if mode == "train" else "inference_result.csv")
            power_stats = _power_stats(power_path, needs_power, model, mode, excluded)
            for group in needs_power:
                acc = power_stats.get(group)
                expected_days = _day_scope(chain_daily, group, model, mode)
                if (acc and acc["counts"] == groups[group]
                        and (expected_days is None or acc["dates"] == expected_days)):
                    calculated = _regression_values(acc)
                    for metric in REGRESSION_METRICS:
                        regression[group].setdefault(metric, calculated[metric])
                    regression_sources[group].append(str(power_path))
                else:
                    notes.append(f"regression unavailable or sample-count mismatch: {group}")
            for (name, split), counts in groups.items():
                tp, fp, fn, tn = [counts[k] for k in ("tp", "fp", "fn", "tn")]
                precision = tp / (tp + fp) if tp + fp else (1. if not fn else 0.)
                recall = tp / (tp + fn) if tp + fn else 1.
                chain = {**common, "model": name, "split": split, "metric_scope": "decision+runs", "source": chain_source,
                         **counts, "precision": precision, "recall": recall,
                         "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.,
                         "accuracy": (tp + tn) / (tp + fp + fn + tn) if tp + fp + fn + tn else ""}
                chain.update(regression[(name, split)])
                chain["regression_source"] = ";".join(regression_sources[(name, split)])
                chain["regression_scope"] = "raw_power_no_state_gating"
                metrics.append({**params, **chain})
                if name == model and split == ("test" if mode == "train" else "infer"):
                    row.update({"chain_" + k: chain[k] for k in ("f1", "precision", "recall", "accuracy")})
            prediction = out / "predictions" / ("train_predictions.csv" if mode == "train" else "inference_result.csv")
            coverage = {}
            excluded = set(_json(out / "excluded_days.json").get("excluded_days", []))
            # Stream predictions: no feature/model arrays are loaded or rewritten.
            if prediction.is_file():
                with prediction.open(encoding="utf-8-sig", newline="") as f:
                    for entry in csv.DictReader(f):
                        stamp = entry.get("timestamp", "")
                        if not stamp:
                            continue
                        split = entry.get("split") or mode
                        cov = coverage.setdefault(split, {"start": stamp, "end": stamp, "rows": 0, "days": set(), "labeled_rows": 0})
                        cov["start"], cov["end"] = min(cov["start"], stamp), max(cov["end"], stamp)
                        cov["rows"] += 1
                        cov["days"].add(stamp[:10])
                        if entry.get("target", "").lower() not in ("", "nan", "none") and stamp[:10] not in excluded:
                            cov["labeled_rows"] += 1
            for split, cov in coverage.items():
                ranges.append({**common, "split": split, **{k: v for k, v in cov.items() if k != "days"},
                               "dates_json": json.dumps(sorted(cov["days"])), "source": str(prediction)})
                for name in ("start", "end", "rows", "labeled_rows"):
                    row[split + "_" + name] = cov[name]
            if not meta:
                notes.append("meta.json missing")
        except Exception as exc:
            notes.append(f"{type(exc).__name__}: {exc}")
        finally:
            # Include configured periods even if the task failed before prediction export.
            if len(ranges) == range_start:
                ranges.append({**common, "split": mode, "start": "", "end": "", "rows": "",
                               "labeled_rows": "", "dates_json": "", "source": ""})
            for coverage_row in ranges[range_start:]:
                coverage_row["configured_periods"] = row.get("configured_periods", "")
                coverage_row["source"] = _relative_source(coverage_row.get("source"), coverage_row.get("output_dir"))
            row["report_warning"] = "; ".join(notes)
            summaries.append(row)
    status_fields = ["user_id", "user_key", "mode", "status", "message", "output_dir", "finished_at",
                     "orchestration_status", "orchestration_message", "artifact_reused",
                     "model", "evaluation_status", "report_warning"]
    _write(directory / "batch_status.csv",
           [{key: row.get(key, "") for key in status_fields} for row in summaries], status_fields)
    _write(directory / "batch_metrics.csv", [_compact_metric_row(row) for row in metrics],
           ["user_key", "mode", "status", "output_dir", "model", "split", "metric_scope", *PARAMS, "source", "regression_source", "regression_scope", "param_source", *METRICS])
    _write(directory / "batch_daily_metrics.csv", [_compact_metric_row(row) for row in daily_metrics],
           ["user_key", "mode", "status", "output_dir", "model", "split", "date", "metric_scope", *PARAMS, "source", "param_source", *METRICS])
    _write(directory / "batch_data_periods.csv", ranges,
           ["user_key", "mode", "status", "output_dir", "split", "start", "end", "rows", "labeled_rows", "dates_json", "configured_periods", "source"])
    return str(directory / "batch_status.csv")
