"""Isolated training, inference, event and energy evaluation."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from . import __version__
from .config import resolve_user_config
from .data import BUS_TIME_AGGREGATION, load_user
from .model import FEATURES, causal_features, fit_joint, fit_weak_label, weak_probability, predict_joint


def _write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def new_output(root: str | Path, prefix: str) -> Path:
    root = Path(root).resolve()
    forbidden = (Path(__file__).resolve().parents[1] / "output_tmp").resolve()
    if root == forbidden or forbidden in root.parents:
        raise ValueError("output_tmp is reserved for existing results; choose another output root")
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix + "_", dir=root))


def _split(frame: pd.DataFrame):
    """Chronological day blocks based only on observed bus timestamps."""
    days = pd.DatetimeIndex(frame.index[frame.bus_kw.notna()]).normalize().unique().sort_values()
    if len(days) < 4:
        raise ValueError("each training user needs at least four valid bus days")
    ntrain = min(len(days) - 1, max(2, int(len(days) * .7)))
    dates = frame.index.normalize()
    return np.asarray(dates.isin(days[:ntrain])), np.asarray(dates.isin(days[ntrain:])), {
        "train_days": [str(v.date()) for v in days[:ntrain]],
        "validation_days": [str(v.date()) for v in days[ntrain:]],
    }


def _f1(truth, pred):
    t, p = np.asarray(truth, dtype=bool), np.asarray(pred, dtype=bool)
    tp = int(np.sum(t & p)); fp = int(np.sum(~t & p)); fn = int(np.sum(t & ~p)); tn = int(np.sum(~t & ~p))
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    return {"f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.,
            "precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _calibrate(model, validations):
    """Global state threshold from training users' validation days and train-only weak labels."""
    if not model["state_available"]:
        return .5, {"source": "state_unavailable", "eligible_users": []}
    eligible = []
    for user, x, scale, y, label in validations:
        _, prob = predict_joint(model, x, scale)
        weak = weak_probability(y, label)
        valid = np.isfinite(weak) & (np.abs(weak - .5) >= .25)
        truth = weak[valid] >= .5
        if valid.sum() >= 16 and truth.any() and (~truth).any():
            eligible.append((user, truth, prob[valid]))
    if len(eligible) < 2:
        return .5, {"source": "fallback_insufficient_two_class_validation_users",
                    "eligible_users": [e[0] for e in eligible]}
    scores = []
    for threshold in np.arange(.2, .801, .05):
        macro = np.mean([_f1(y, prob >= threshold)["f1"] for _, y, prob in eligible])
        scores.append((float(macro), -abs(float(threshold) - .5), float(threshold)))
    selected = max(scores)
    return selected[2], {"source": "training_users_validation_weak_labels_only",
                         "eligible_users": [e[0] for e in eligible], "validation_macro_f1_weak": selected[0]}


def train_bundle(frames: dict[str, pd.DataFrame], configs: dict[str, dict], *, semantic: str) -> tuple[dict, dict]:
    if len(frames) < 2:
        raise ValueError("at least two training users are required")
    if not semantic or not str(semantic).strip():
        raise ValueError("an explicitly confirmed shared target_semantic is required")
    masks = {}; scales = []
    for user, frame in frames.items():
        claimed = configs[user].get("target_semantic")
        if claimed and str(claimed).strip() != str(semantic).strip():
            raise ValueError(f"{user}: target_semantic mismatch")
        train, val, days = _split(frame)
        masks[user] = (train, val, days)
        p = frame.bus_kw.to_numpy(dtype=float)[train]
        p = np.abs(p[np.isfinite(p)])
        if len(p):
            scales.append(float(np.quantile(p, .95)))
    positive_scales = [s for s in scales if np.isfinite(s) and s > 1e-9]
    if not positive_scales:
        raise ValueError("no usable training-user bus scale")
    global_scale = float(np.median(positive_scales))
    xs, ys, ss, us, ws = [], [], [], [], []
    validations, labels = [], {}
    for user, frame in frames.items():
        train, val, _ = masks[user]
        x, scale, valid_bus = causal_features(frame, global_scale)
        target = frame.target_kw.to_numpy(dtype=float)
        valid_target = np.isfinite(target) & (target >= 0)
        tr = train & valid_bus & valid_target
        va = val & valid_bus & valid_target
        label = fit_weak_label(target[tr])
        labels[user] = label
        if tr.any():
            xs.append(x[tr]); ys.append(target[tr]); ss.append(scale[tr]); us.extend([user] * int(tr.sum()))
            ws.append(weak_probability(target[tr], label))
        if va.any():
            validations.append((user, x[va], scale[va], target[va], label))
    if not xs:
        raise ValueError("no valid supervised training rows")
    model = fit_joint(np.vstack(xs), np.concatenate(ss), np.concatenate(ys), np.asarray(us), np.concatenate(ws))
    threshold, threshold_info = _calibrate(model, validations)
    meta = {"schema": "general_nilm_v2/0.1", "version": __version__, "target_semantic": semantic,
            "training_users": sorted(frames), "training_user_config": {u: configs[u] for u in sorted(frames)},
            "training_data_quality": {u: frames[u].attrs.get("data_quality", {}) for u in sorted(frames)},
            "feature_names": FEATURES,
            "global_scale_kw": global_scale, "state_probability_threshold": threshold,
            "threshold_calibration": threshold_info, "state_available": bool(model["state_available"]),
            "weak_labels_training_only": labels, "split_days_by_user": {u: m[2] for u, m in masks.items()},
            "prediction": "causal_interval_end", "interval_minutes": 15,
            "bus_time_aggregation": BUS_TIME_AGGREGATION,
            "training_weighting": "equal_user", "energy_unit": "kWh",
            "identifiability": {"usable_weak_label_users": sum(bool(v.get("usable")) for v in labels.values()),
                                "total_training_users": len(labels),
                                "warning": ("weak_state_labels_not_identifiable" if not model["state_available"] else
                                            "limited_weak_label_support" if sum(bool(v.get("usable")) for v in labels.values()) < 2 else
                                            "weak_labels_are_not_independent_ground_truth")}}
    return model, meta


def save_bundle(out: Path, model: dict, meta: dict):
    np.savez_compressed(out / "model.npz", **{k: v for k, v in model.items() if k != "state_available"})
    _write_json(out / "meta.json", meta)
    (out / "_MODEL_READY").write_text("ok\n", encoding="utf-8")


def load_bundle(path: str | Path):
    path = Path(path)
    if not (path / "_MODEL_READY").is_file():
        raise ValueError("model bundle is incomplete")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if meta.get("schema") != "general_nilm_v2/0.1" or meta.get("feature_names") != FEATURES:
        raise ValueError("unsupported model bundle or feature schema")
    if meta.get("bus_time_aggregation") != BUS_TIME_AGGREGATION:
        raise ValueError("model uses an older or unknown bus time aggregation policy; retrain with this version")
    with np.load(path / "model.npz", allow_pickle=False) as arrays:
        model = {k: arrays[k].copy() for k in arrays.files}
    model["state_available"] = bool(meta["state_available"])
    return model, meta


def predict_frame(frame, model, meta, *, bus_includes_target=False):
    x, scale, valid = causal_features(frame, meta["global_scale_kw"])
    power, prob = predict_joint(model, x, scale)
    power[~valid] = np.nan; prob[~valid] = np.nan
    state = pd.array([int(p >= meta["state_probability_threshold"]) if np.isfinite(p) else None for p in prob], dtype="Int64")
    v = pd.Series(valid)
    contiguous = v & v.shift(1, fill_value=False) & (frame.index.to_series().diff() == pd.Timedelta(minutes=15)).to_numpy()
    segments = (~contiguous).cumsum()
    prior_valid = v.groupby(segments).cumsum().to_numpy() - valid.astype(int)
    result = pd.DataFrame({"interval_start": frame.index, "interval_end": frame.index + pd.Timedelta(minutes=15),
                           "bus_kw": frame.bus_kw.to_numpy(), "target_kw": power,
                           "target_kwh": power * .25, "state_probability": prob, "state": state,
                           "quality": np.where(~valid, "incomplete_bus", np.where(~np.isfinite(prob), "state_unavailable",
                                               np.where(prior_valid < 16, "cold_start",
                                               np.where(np.abs(prob - meta["state_probability_threshold"]) < .1,
                                                        "state_ambiguous", "ok"))))})
    if "valid_bus_samples" in frame:
        result["valid_bus_5min_slots"] = frame["valid_bus_samples"].to_numpy()
    # Preserve the original model feature schema while disclosing which mapped
    # optional measurements are absent or incomplete in each interval.
    data_quality = frame.attrs.get("data_quality", {})
    optional_fields = data_quality.get("optional_fields", [])
    minimum = int(data_quality.get("min_bus_samples", 3))
    missing = [[] for _ in range(len(frame))]
    for field in optional_fields:
        key = "optional_count_" + field
        counts = frame[key].to_numpy() if key in frame else np.zeros(len(frame))
        for index in np.flatnonzero(~np.isfinite(counts) | (counts < minimum)):
            missing[index].append(field)
    result["optional_fields_missing"] = ["|".join(fields) for fields in missing]
    result["optional_features_quality"] = ["incomplete_optional_fields" if fields else "ok" for fields in missing]
    if bus_includes_target:
        result["other_kwh"] = (result.bus_kw - result.target_kw) * .25
        result["other_quality"] = np.where(result.other_kwh.isna(), "incomplete_bus",
                                           np.where(result.other_kwh < 0, "negative_residual_check", "ok"))
    return result


def events(result: pd.DataFrame) -> pd.DataFrame:
    rows = []
    state = result["state"].to_numpy(dtype=float, na_value=np.nan)
    ts = pd.DatetimeIndex(result["interval_start"])
    n = len(state); i = 0
    while i < n:
        if not np.isfinite(state[i]) or state[i] != 1:
            i += 1; continue
        start = i; i += 1
        while i < n and state[i] == 1 and ts[i] - ts[i - 1] == pd.Timedelta(minutes=15):
            i += 1
        end = i - 1
        start_seen = start > 0 and state[start - 1] == 0 and ts[start] - ts[start - 1] == pd.Timedelta(minutes=15)
        stop_seen = i < n and state[i] == 0 and ts[i] - ts[end] == pd.Timedelta(minutes=15)
        rows.append({"observed_segment_start": ts[start], "observed_segment_end": ts[end] + pd.Timedelta(minutes=15),
                     "start_observed": bool(start_seen), "stop_observed": bool(stop_seen),
                     "observed_duration_minutes": int((end - start + 1) * 15)})
    return pd.DataFrame(rows, columns=["observed_segment_start", "observed_segment_end", "start_observed", "stop_observed", "observed_duration_minutes"])


def daily_energy(result):
    result = result.copy()
    result["day"] = pd.DatetimeIndex(result.interval_start).normalize()
    grp = result.groupby("day")
    out = grp.agg(covered_intervals=("target_kw", lambda s: int(s.notna().sum())),
                  observed_intervals=("target_kw", "size"), target_kwh=("target_kwh", lambda s: s.sum(min_count=1)))
    out["expected_intervals_per_day"] = 96
    out["coverage"] = out.covered_intervals / 96.
    if "other_kwh" in result:
        out["other_kwh"] = grp["other_kwh"].sum(min_count=1)
    return out.reset_index()


def monthly_energy(result):
    df = result.copy()
    index = pd.DatetimeIndex(df.interval_start)
    df["month"] = index.to_period("M").astype(str)
    grp = df.groupby("month")
    out = grp.agg(covered_intervals=("target_kw", lambda s: int(s.notna().sum())),
                  observed_intervals=("target_kw", "size"),
                  target_kwh=("target_kwh", lambda s: s.sum(min_count=1)))
    out["expected_intervals_per_month"] = [pd.Period(x, freq="M").days_in_month * 96 for x in out.index]
    out["coverage"] = out.covered_intervals / out.expected_intervals_per_month
    if "other_kwh" in df:
        out["other_kwh"] = grp["other_kwh"].sum(min_count=1)
    return out.reset_index()


def _event_score(actual, predicted, tolerance=pd.Timedelta(minutes=15)):
    actual = sorted(pd.Timestamp(t) for t in actual)
    predicted = sorted(pd.Timestamp(t) for t in predicted)
    used = set(); tp = 0
    for t in predicted:
        candidates = [(abs(t - v), j) for j, v in enumerate(actual) if j not in used and abs(t - v) <= tolerance]
        if candidates:
            _, best = min(candidates); used.add(best); tp += 1
    fp, fn = len(predicted) - tp, len(actual) - tp
    return {"tp": tp, "fp": fp, "fn": fn,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def power_metrics(frame, result):
    actual = frame.target_kw.to_numpy(dtype=float)
    pred = result.target_kw.to_numpy(dtype=float)
    valid = np.isfinite(actual) & np.isfinite(pred) & (actual >= 0)
    if not valid.any():
        return {"status": "no_valid_target_samples", "n": 0}
    yy, pp = actual[valid], pred[valid]
    total_y = float(yy.sum() * .25); total_p = float(pp.sum() * .25)
    return {"status": "ok", "n": int(valid.sum()), "mae_kw": float(np.mean(np.abs(yy - pp))),
            "rmse_kw": float(np.sqrt(np.mean((yy - pp) ** 2))),
            "target_kwh": total_y, "predicted_kwh": total_p,
            "sae": abs(total_p - total_y) / total_y if total_y > 1e-12 else None}


def state_metrics(result, truth_path):
    if truth_path is None:
        return {"status": "independent_state_truth_not_supplied"}
    truth = pd.read_csv(truth_path)
    if not {"interval_start", "state"}.issubset(truth.columns):
        raise ValueError("state truth CSV requires interval_start and state columns")
    truth["interval_start"] = pd.to_datetime(truth["interval_start"], errors="raise")
    if truth.interval_start.duplicated().any() or not truth.state.dropna().isin([0, 1]).all():
        raise ValueError("truth intervals must be unique and state values 0/1/null")
    aligned = result.merge(truth[["interval_start", "state"]], on="interval_start", how="left", suffixes=("_pred", "_true"))
    good = aligned.state_pred.notna() & aligned.state_true.notna()
    if not good.any():
        return {"status": "no_aligned_state_truth"}
    # Restrict event scoring to independently labelled intervals; missing truth
    # breaks segments and cannot create or remove scored boundary events.
    pred_state = aligned.state_pred.where(good)
    true_state = aligned.state_true.where(good)
    pred_ev = events(pd.DataFrame({"interval_start": aligned.interval_start, "state": pred_state}))
    true_ev = events(pd.DataFrame({"interval_start": aligned.interval_start, "state": true_state}))
    start = _event_score(true_ev.loc[true_ev.start_observed, "observed_segment_start"],
                         pred_ev.loc[pred_ev.start_observed, "observed_segment_start"])
    stop = _event_score(true_ev.loc[true_ev.stop_observed, "observed_segment_end"],
                        pred_ev.loc[pred_ev.stop_observed, "observed_segment_end"])
    return {"status": "ok", "n": int(good.sum()), **_f1(aligned.loc[good, "state_true"], aligned.loc[good, "state_pred"]),
            "event_tolerance_minutes": 15, "start_events": start, "stop_events": stop}


def write_prediction(out, frame, model, meta, *, bus_includes_target=False, truth_path=None):
    result = predict_frame(frame, model, meta, bus_includes_target=bus_includes_target)
    result.to_csv(out / "predictions.csv", index=False)
    ev = events(result); ev.to_csv(out / "events.csv", index=False)
    energy = daily_energy(result); energy.to_csv(out / "daily_energy.csv", index=False)
    monthly_energy(result).to_csv(out / "monthly_energy.csv", index=False)
    metrics = {"state": state_metrics(result, truth_path)}
    if "target_kw" in frame:
        metrics["power"] = power_metrics(frame, result)
    _write_json(out / "metrics.json", metrics)
    return metrics
