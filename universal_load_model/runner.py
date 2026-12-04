"""One outer fold, frozen comparison and explicitly separated evaluation."""
from __future__ import annotations
import json
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import __version__
from .provenance import provenance
from .data import load_target, load_state
from .features import build, NAMES
from .metrics import evaluate, energy, events
from .models import Tabular, CausalTCN, LightweightTransformer, standardize_fit
from .weak import fit_label, apply_label


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def new_run(root, stage):
    root = Path(root).resolve(); protected = (Path(__file__).resolve().parents[1] / "output_tmp").resolve()
    if root == protected or protected in root.parents:
        raise ValueError("output_tmp is reserved for existing results")
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=stage+"_", dir=root))


def split_days(frame):
    days = frame.index[frame.bus_kw.notna()].normalize().unique().sort_values()
    if len(days) < 4:
        raise ValueError("each training user requires at least four valid bus days")
    n = min(len(days)-1, max(2, int(len(days)*.7)))
    dates = frame.index.normalize()
    return np.asarray(dates.isin(days[:n])), np.asarray(dates.isin(days[n:])), {
        "train": [str(x.date()) for x in days[:n]], "validation": [str(x.date()) for x in days[n:]]}


def _truth_path(root, user):
    if root is None:
        return None
    p = Path(root)/(user+".csv")
    if not p.is_file():
        raise ValueError(f"independent state truth missing: {p}")
    return p


def _predict(bundle, frame):
    x, scale, valid, segment = build(frame, bundle["global_scale_kw"])
    x = (x-bundle["mean"])/bundle["std"]
    power, probability = bundle["model"].predict(x, segment)
    power = np.maximum(power*scale, 0.)
    power[~valid] = np.nan; probability[~valid] = np.nan
    state = pd.array([int(p >= bundle["threshold"]) if np.isfinite(p) else None for p in probability], dtype="Int64")
    out = pd.DataFrame({"interval_start": frame.index, "interval_end": frame.index+pd.Timedelta(minutes=15),
                        "bus_kw": frame.bus_kw.to_numpy(), "valid_bus_5min_slots": frame.valid_slots.to_numpy(),
                        "target_kw": power, "target_kwh": power*.25, "state_probability": probability, "state": state,
                        "quality": np.where(~valid, "incomplete_bus", np.where(np.isfinite(probability), "ok", "state_unavailable"))})
    return out


def _score(truth, probability, threshold):
    y = np.asarray(truth, bool); p = np.asarray(probability) >= threshold
    tp=int((y&p).sum()); fp=int((~y&p).sum()); fn=int((y&~p).sum())
    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.


def _calibrate(model, records):
    if not model.state_available:
        return .5, {"source": "state_unavailable", "users": []}
    eligible = []
    for r in records:
        _, p = model.predict(r["x"], r["segment"])
        # Independent state labels preferred; remaining positions use train-fit weak labels.
        lab = np.where(np.isfinite(r["truth"]), r["truth"], r["weak"])
        mask = r["val_mask"] & np.isfinite(lab) & np.isfinite(p)
        if mask.sum() >= 16 and len(np.unique(lab[mask])) == 2:
            eligible.append((r["user"], lab[mask], p[mask]))
    if len(eligible) < 2:
        return .5, {"source": "fallback_insufficient_validation_users", "users": [x[0] for x in eligible]}
    choices = []
    for t in np.linspace(.2, .8, 13):
        score = float(np.mean([_score(y, p, t) for _, y, p in eligible]))
        choices.append((score, -abs(t-.5), float(t)))
    score, _, t = max(choices)
    return t, {"source": "training_users_validation_labels_only", "users": [x[0] for x in eligible],
               "macro_state_agreement": score,
               "note": "may include weak labels; not independent device F1"}


def train_all(frames, configs, train_dirs, models, *, semantic, state_root=None, seed=42, tcn_epochs=8, transformer_epochs=8, version=None):
    if len(frames) < 2:
        raise ValueError("at least two training users are required")
    if not semantic or not str(semantic).strip():
        raise ValueError("provide confirmed target semantic")
    split = {}; bus_scales=[]
    for u, frame in frames.items():
        claimed = configs[u].get("target_semantic")
        if claimed and claimed != semantic:
            raise ValueError(f"{u}: conflicting target semantic")
        tr, va, days = split_days(frame); split[u] = (tr, va, days)
        p = frame.bus_kw.to_numpy(float)[tr]; p = np.abs(p[np.isfinite(p)])
        if len(p) and np.quantile(p, .95)>1e-6:
            bus_scales.append(float(np.quantile(p, .95)))
    if len(bus_scales) != len(frames):
        raise ValueError("at least one training user lacks a positive training bus scale")
    global_scale = float(np.median(bus_scales)); recs=[]; train_x=[]; train_y=[]; train_s=[]; user_rows=[]
    for u, frame in frames.items():
        tr, va, days = split[u]
        actual = load_target(train_dirs[u], configs[u], frame.index).to_numpy(float)
        x, scale, valid, segments = build(frame, global_scale)
        train = tr & valid & np.isfinite(actual) & (actual >= 0)
        val = va & valid & np.isfinite(actual) & (actual >= 0)
        if not train.any():
            raise ValueError(f"{u}: no aligned target in training days")
        weak_model = fit_label(actual[train])
        weak = apply_label(actual, weak_model)
        truth_path = _truth_path(state_root, u)
        truth = load_state(truth_path, frame.index).to_numpy(float)
        combined = np.where(np.isfinite(truth), truth, weak)
        rec = {"user": u, "frame": frame, "actual": actual, "truth": truth, "weak": weak,
               "weak_model": weak_model, "x": x, "scale": scale, "segment": segments,
               "y": actual/scale, "state": combined, "train_mask": train, "val_mask": val,
               "train_days_mask": tr, "val_days_mask": va, "days": frame.index.normalize().to_numpy()}
        recs.append(rec); train_x.append(x[train]); train_y.append(rec["y"][train]); train_s.append(combined[train]); user_rows.extend([u]*int(train.sum()))
    all_x = np.vstack(train_x); users = np.asarray(user_rows)
    mean, std = standardize_fit(all_x, users)
    for r in recs:
        r["x"] = (r["x"]-mean)/std
    all_x = (all_x-mean)/std; all_y = np.concatenate(train_y); all_s = np.concatenate(train_s)
    if version is None:
        version = provenance("V2", __version__, "train", models)
    bundles = {}
    for name in models:
        print(f"  fitting {name}: users={len(frames)} samples={len(all_y)}", file=__import__('sys').stderr, flush=True)
        if name == "tcn":
            model = CausalTCN(all_x.shape[1], seed=seed, epochs=tcn_epochs).fit(recs)
        elif name == "transformer":
            model = LightweightTransformer(all_x.shape[1], seed=seed, epochs=transformer_epochs).fit(recs)
        elif name in ("linear", "tree"):
            model = Tabular(name, seed=seed).fit(all_x, all_y, all_s, users)
        else:
            raise ValueError(f"unknown model: {name}")
        threshold, calibration = _calibrate(model, recs)
        meta = {"provenance": version, "schema": "universal_load_model/1", "version": __version__, "model": name, "feature_names": NAMES,
                "training_users": sorted(frames), "target_semantic": semantic, "global_scale_kw": global_scale,
                "threshold": threshold, "threshold_calibration": calibration, "state_available": bool(model.state_available),
                "splits": {r["user"]: split[r["user"]][2] for r in recs},
                "sample_counts": {r["user"]: {"train": int(r["train_mask"].sum()), "validation": int(r["val_mask"].sum())} for r in recs},
                "weak_label_training_only": {r["user"]: r["weak_model"] for r in recs},
                "training_user_config": {u: configs[u] for u in sorted(frames)},
                "training_data_quality": {u: frames[u].attrs.get("quality", {}) for u in sorted(frames)},
                "state_probability": "uncalibrated; weak labels may not be device truth",
                "time_policy": "causal interval end; original timestamps binned to 15 minutes",
                "seed": seed, "tcn_epochs": tcn_epochs if name == "tcn" else None,
                "transformer_epochs": transformer_epochs if name == "transformer" else None,
                "transformer_architecture": ({"window_intervals": model.length, "width": model.width,
                                               "attention_heads": model.heads, "blocks": 1,
                                               "attention": "past_only_last_query_masked"}
                                              if name == "transformer" else None)}
        bundles[name] = {"model": model, "meta": meta, "global_scale_kw": global_scale,
                         "threshold": threshold, "mean": mean, "std": std}
    return bundles, recs


def save_model(folder, bundle):
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, folder/"model.joblib", compress=3)
    dump(folder/"model_meta.json", bundle["meta"])
    (folder/"_MODEL_READY").write_text("ok\n", encoding="utf-8")


def read_model(folder):
    folder = Path(folder)
    if not (folder/"_MODEL_READY").is_file():
        raise ValueError(f"{folder}: incomplete model")
    # joblib is pickle-based: only load bundles created by trusted sources.
    bundle = joblib.load(folder/"model.joblib")
    if bundle["meta"].get("schema") != "universal_load_model/1" or bundle["meta"].get("feature_names") != NAMES:
        raise ValueError("unsupported model schema")
    return bundle


def prepare_prediction(pred, *, other=False):
    pred = pred.copy()
    if other:
        pred["other_kwh"] = (pred.bus_kw-pred.target_kw)*.25
        pred["other_quality"] = np.where(pred.other_kwh.isna(), "incomplete_bus", np.where(pred.other_kwh < 0, "negative_residual_check", "ok"))
    return pred


def write_result(folder, pred, actual=None, truth=None, weak=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"predictions_15min.csv"
    if not path.exists():
        pred.to_csv(path, index=False)
    events(pred).to_csv(folder/"events.csv", index=False)
    energy(pred, actual, "day").to_csv(folder/"daily_energy.csv", index=False)
    energy(pred, actual, "month").to_csv(folder/"monthly_energy.csv", index=False)
    report = evaluate(pred, actual, truth, weak)
    dump(folder/"metrics.json", report)
    return report


def write_training(folder, bundle, records):
    for r in records:
        pred = _predict(bundle, r["frame"])
        for label, mask in (("train", r["train_days_mask"]), ("validation", r["val_days_mask"])):
            sub = pred.loc[mask].reset_index(drop=True)
            actual = r["actual"][mask]; truth = r["truth"][mask]; weak = r["weak"][mask]
            # Weak consistency is explicitly separate from independent state truth.
            truth_arg = truth if np.isfinite(truth).any() else None
            report = evaluate(sub, actual, truth_arg, weak)
            userdir = folder/"training_evaluation"/r["user"]
            userdir.mkdir(parents=True, exist_ok=True)
            dump(userdir/(label+"_metrics.json"), report)


def comparison(reports, user):
    rows=[]
    for name, report in reports.items():
        power, state = report["power"], report["state"]
        rows.append({"user_key": user, "model": name, "power_status": power["status"], "power_n": power.get("n"),
                     "mae_kw": power.get("mae_kw"), "rmse_kw": power.get("rmse_kw"), "sae": power.get("sae"),
                     "actual_kwh_common": power.get("actual_kwh_common"), "predicted_kwh_common": power.get("predicted_kwh_common"),
                     "state_status": state["status"], "state_f1_independent": state.get("f1"),
                     "state_f1_weak_consistency": report["state_weak_consistency"].get("f1"),
                     "coverage": report["coverage"]["power_fraction"]})
    return rows
