"""Label-only offline evaluation, invoked AFTER fixed predictions are computed."""
import numpy as np
import pandas as pd

from nilm.pooled_runtime.data_io.csv_source import CsvBranchLoader
from nilm.pooled_runtime.preprocess.clean import Cleaner
from nilm.pooled_runtime.preprocess.normalize import apply_branch_scale
from nilm.pooled_runtime.preprocess.target import resolve_target_cols, build_target
from nilm.pooled_runtime.evaluation.metrics import evaluate_all


def load_truth(scan, user_cfg, base_cfg, target_spec, index):
    """Never select prediction rows. Missing/bad labels disable scoring, not inference."""
    empty = pd.Series(np.nan, index=index, dtype=float)
    if scan is None or not scan.branch_files:
        return empty, np.zeros(len(index), bool), {"status": "no_labels"}
    try:
        raw, schema = CsvBranchLoader().load(scan.branch_files,
                            sentinels=base_cfg.get('data', {}).get('sentinel_values'))
        if schema['issues']:
            raise ValueError('; '.join(schema['issues']))
        cols = resolve_target_cols(target_spec, raw)
        original = build_target(raw, cols).reindex(index)
        pp = base_cfg.get('preprocess', {})
        clean = Cleaner(clip_negative=not pp.get('allow_negative_power', False),
                        max_gap_interp=int(pp.get('max_gap_interp', 2))).transform(raw[cols].copy())
        clean = apply_branch_scale(clean, float(user_cfg.get('branch_scale', 1.)))
        truth = build_target(clean, cols).reindex(index)
        observed = np.isfinite(original.to_numpy(float))
        return truth, observed, {"status": "labels_loaded", "target_cols": cols,
                                "branch_scale": float(user_cfg.get('branch_scale', 1.)),
                                "n_negative_original_on_prediction_grid": int((original<0).sum()),
                                "label_preprocess": "short-gap interpolation; configured negative clipping; branch_scale"}
    except Exception as exc:
        return empty, np.zeros(len(index), bool), {"status": "label_error", "error": str(exc)}


def score(truth, observed, pred, pred_state, on_thr, cap, label_info, power_metric_names=None):
    truth = np.asarray(truth, float).reshape(-1)
    pred = np.asarray(pred, float).reshape(-1)
    pred_state = np.asarray(pred_state, bool).reshape(-1)
    observed = np.asarray(observed, bool).reshape(-1)
    if not (len(truth)==len(pred)==len(pred_state)==len(observed)):
        raise ValueError('inference scoring arrays must be aligned')
    # Primary scoring excludes interpolated labels, but retains their provenance.
    finite = np.isfinite(truth)
    mask = observed & finite & np.isfinite(pred)
    n = int(mask.sum())
    coverage = dict(n_predictable=len(pred), n_observed_labels=int(observed.sum()),
        n_missing_original_labels=int((~observed).sum()), n_clean_labels=int(finite.sum()), n_interpolated_labels=int((finite & ~observed).sum()),
        n_missing_labels=int((~finite).sum()), n_invalid_power_predictions=int((~np.isfinite(pred)).sum()), n_scored=n,
        n_on=int((truth[mask]>=on_thr).sum()), n_off=int((truth[mask]<on_thr).sum()),
        scored_fraction=n/len(pred) if len(pred) else 0.,
        scoring_policy='finite_original_labels_only; negative clipping and branch_scale retained')
    report = dict(schema='v1_inference_evaluation/2', status='scored' if n else 'not_scored', label_info=label_info,
                  coverage=coverage, power=None, deployed_state=None,
                  power_threshold_diagnostics=None)
    if n:
        # Local import avoids importing the task orchestrator into this module.
        from nilm.pipeline.pooled_task import _binary_state_metrics
        y, p = truth[mask], pred[mask]
        names = ['mae','rmse','r2','sae'] + (['mape'] if 'mape' in (power_metric_names or []) else [])
        power = evaluate_all(y[:,None], p[:,None], names)
        report['power'] = {k:v['macro'] for k,v in power.items()}
        report['power']['relative_mae'] = report['power']['mae']/cap
        state = _binary_state_metrics(y, pred_state[mask], on_thr)
        state['fpr'] = state['fp']/(state['fp']+state['tn']) if state['fp']+state['tn'] else None
        state['n_scored'] = n
        report['deployed_state'] = state
        report['power_threshold_diagnostics'] = _binary_state_metrics(y, p>=on_thr, on_thr)
    return report, mask
