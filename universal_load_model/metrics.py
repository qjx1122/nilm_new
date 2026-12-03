"""Transparent power/energy and independently labelled state evaluation."""
from __future__ import annotations
import numpy as np
import pandas as pd


def _classification(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp = int((y&p).sum()); fp = int((~y&p).sum()); fn = int((y&~p).sum()); tn = int((~y&~p).sum())
    precision = tp/(tp+fp) if tp+fp else None
    recall = tp/(tp+fn) if tp+fn else None
    f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    return {"n": len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def events(df, column="state"):
    state = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    times = pd.DatetimeIndex(df.interval_start)
    rows = []; i = 0
    while i < len(state):
        if not np.isfinite(state[i]) or state[i] != 1:
            i += 1; continue
        start = i; i += 1
        while i < len(state) and state[i] == 1 and times[i]-times[i-1] == pd.Timedelta(minutes=15):
            i += 1
        end = i-1
        rows.append({"observed_segment_start": times[start], "observed_segment_end": times[end]+pd.Timedelta(minutes=15),
                     "start_observed": bool(start > 0 and state[start-1] == 0 and times[start]-times[start-1] == pd.Timedelta(minutes=15)),
                     "stop_observed": bool(i < len(state) and state[i] == 0 and times[i]-times[end] == pd.Timedelta(minutes=15)),
                     "observed_duration_minutes": (end-start+1)*15})
    return pd.DataFrame(rows, columns=["observed_segment_start", "observed_segment_end", "start_observed", "stop_observed", "observed_duration_minutes"])


def _match(a, b):
    a = sorted(pd.Timestamp(v) for v in a); b = sorted(pd.Timestamp(v) for v in b)
    i=j=tp=0; errors=[]; tolerance=pd.Timedelta(minutes=15)
    while i < len(a) and j < len(b):
        if b[j] < a[i]-tolerance: j+=1
        elif a[i] < b[j]-tolerance: i+=1
        else:
            errors.append(abs((b[j]-a[i]).total_seconds())/60); i+=1; j+=1; tp+=1
    fp, fn = len(b)-tp, len(a)-tp
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "mean_abs_time_error_minutes": float(np.mean(errors)) if errors else None}


def evaluate(prediction, actual=None, state_truth=None, weak_truth=None):
    p = prediction.target_kw.to_numpy(dtype=float)
    n = len(p); valid_p = np.isfinite(p)
    result = {"coverage": {"intervals": n, "power_predicted": int(valid_p.sum()),
                           "power_fraction": float(valid_p.mean()) if n else 0.},
              "power": {"status": "not_available", "reason": "power_truth_not_supplied"},
              "state": {"status": "not_available", "reason": "independent_state_truth_not_supplied"},
              "state_weak_consistency": {"status": "not_available", "reason": "weak_reference_not_supplied"}}
    if actual is not None:
        y = np.asarray(actual, dtype=float); valid = np.isfinite(y) & (y >= 0) & valid_p
        if valid.any():
            err = p[valid]-y[valid]; ey = float(y[valid].sum()*.25); ep = float(p[valid].sum()*.25)
            den = float(((y[valid]-y[valid].mean())**2).sum())
            result["power"] = {"status": "ok", "n": int(valid.sum()), "mae_kw": float(np.mean(abs(err))),
                               "rmse_kw": float(np.sqrt(np.mean(err**2))),
                               "r2": float(1-(err**2).sum()/den) if den > 1e-12 else None,
                               "actual_kwh_common": ey, "predicted_kwh_common": ep,
                               "sae": abs(ep-ey)/ey if ey > 1e-12 else None}
        else:
            result["power"] = {"status": "not_available", "reason": "no_common_valid_intervals"}
    states = pd.to_numeric(prediction.state, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if state_truth is not None:
        truth = np.asarray(state_truth, dtype=float); valid = np.isfinite(truth) & np.isfinite(states)
        if valid.any():
            tdf = pd.DataFrame({"interval_start": prediction.interval_start, "state": np.where(valid, truth, np.nan)})
            pdf = pd.DataFrame({"interval_start": prediction.interval_start, "state": np.where(valid, states, np.nan)})
            te, pe = events(tdf), events(pdf)
            result["state"] = {"status": "ok", "reference": "independent_truth", **_classification(truth[valid], states[valid]),
                "event_tolerance_minutes": 15,
                "start_events": _match(te.loc[te.start_observed, "observed_segment_start"], pe.loc[pe.start_observed, "observed_segment_start"]),
                "stop_events": _match(te.loc[te.stop_observed, "observed_segment_end"], pe.loc[pe.stop_observed, "observed_segment_end"])}
        else:
            result["state"] = {"status": "not_available", "reason": "no_aligned_independent_state_or_prediction"}
    if weak_truth is not None:
        weak = np.asarray(weak_truth, dtype=float); valid = np.isfinite(weak) & np.isfinite(states)
        if valid.any():
            result["state_weak_consistency"] = {"status": "ok", "reference": "training_user_weak_label_not_truth",
                                                **_classification(weak[valid], states[valid])}
    return result


def energy(prediction, actual=None, period="day"):
    index = pd.DatetimeIndex(prediction.interval_start)
    group = index.normalize().astype(str) if period == "day" else index.to_period("M").astype(str)
    y = np.asarray(actual, float) if actual is not None else np.full(len(index), np.nan)
    p = prediction.target_kw.to_numpy(dtype=float)
    df = pd.DataFrame({"period": group, "pred": p, "actual": y})
    rows = []
    for key, d in df.groupby("period", sort=True):
        expected = 96 if period == "day" else pd.Period(key, freq="M").days_in_month*96
        valid = np.isfinite(d.pred); common = valid & np.isfinite(d.actual) & (d.actual >= 0)
        row = {period: key, "expected_intervals": expected, "predicted_intervals": int(valid.sum()),
                     "coverage": int(valid.sum())/expected, "predicted_kwh": float(d.pred[valid].sum()*.25) if valid.any() else np.nan,
                     "common_intervals": int(common.sum()),
                     "actual_kwh_common": float(d.actual[common].sum()*.25) if common.any() else np.nan,
                     "predicted_kwh_common": float(d.pred[common].sum()*.25) if common.any() else np.nan}
        if "other_kwh" in prediction:
            values = prediction.loc[np.asarray(group == key), "other_kwh"]
            row["other_kwh"] = values.sum(min_count=1)
        rows.append(row)
    return pd.DataFrame(rows)
