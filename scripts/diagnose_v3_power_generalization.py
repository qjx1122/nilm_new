#!/usr/bin/env python3
"""Read-only diagnostic of exported OFF baselines; no fitting, tuning or model loading.

Truth-conditioned strata explain errors only; they are not deployment inputs.
Energy is valid-point 15-minute integration, not missing-period reconstruction.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd


def describe(frame):
    y = frame.truth.to_numpy(float)
    p = frame.raw_power.to_numpy(float)
    cap = frame.cap.to_numpy(float)
    on = y >= frame.on_threshold.to_numpy(float)
    error = p-y
    if not np.isclose(error[on].sum()+error[~on].sum(), error.sum(), rtol=1e-10, atol=1e-7):
        raise ValueError('State-conditioned error decomposition mismatch')
    sst = float(((y-y.mean())**2).sum())
    return dict(n=len(y), on_fraction=float(on.mean()),
        true_mean_w=float(y.mean()), pred_mean_w=float(p.mean()),
        true_mean_cap=float((y/cap).mean()), pred_mean_cap=float((p/cap).mean()),
        bias_w=float(error.mean()), rmae=float((np.abs(error)/cap).mean()),
        sae=float(abs(error.sum())/max(abs(y.sum()), 1e-9)),
        r2=1-float((error**2).sum())/sst if sst else None,
        true_kwh=float(y.sum()*.00025), pred_kwh=float(p.sum()*.00025),
        off_error_kwh=float(error[~on].sum()*.00025),
        on_error_kwh=float(error[on].sum()*.00025),
        off_pred_share=float(p[~on].sum()/max(p.sum(), 1e-9)),
        on_true_mean_w=float(y[on].mean()) if on.any() else None,
        on_pred_mean_w=float(p[on].mean()) if on.any() else None,
        off_pred_mean_w=float(p[~on].mean()) if (~on).any() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows, bands, features, gaps = [], [], [], []
    with zipfile.ZipFile(args.archive) as archive:
        manifest = json.loads(archive.read('upload_manifest.json'))
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError('SHA mismatch: '+name)
        # Avoid copied final-fold duplicates; one entry per actual baseline fit.
        names = sorted(n for n in archive.namelist()
                       if '_selection/' in n and '/off/' in n
                       and n.endswith('/development_predictions.csv'))
        if not names:
            raise ValueError('No selection OFF evidence found')
        for name in names:
            root = name.rsplit('/', 1)[0]
            fit = root.split('_selection/', 1)[1].removesuffix('/off')
            frame = pd.read_csv(io.BytesIO(archive.read(name)))
            meta = json.loads(archive.read(root+'/meta.json'))
            features.append(dict(fit=fit, feature_names=meta['feature_names']))
            for model, data in frame.groupby('model'):
                train = data[data.split == 'train']
                # High-power cut computed from this fit's training users only.
                cut = float((train.truth/train.cap).quantile(.75))
                for (split, user), part in data.groupby(['split', 'user_key']):
                    if not np.isfinite(part[['truth','raw_power','cap','on_threshold']]).all().all() or (part.cap <= 0).any():
                        raise ValueError('Invalid pointwise evidence')
                    context = dict(fit=fit, model=model, split=split, user_key=user)
                    rows.append(dict(**context, **describe(part)))
                    normalized = part.truth/part.cap
                    on = part.truth >= part.on_threshold
                    for band, mask in [('truth_off', ~on), ('truth_on', on),
                                       ('above_train_q75', normalized >= cut)]:
                        if mask.any():
                            bands.append(dict(**context, band=band, train_q75_cap=cut,
                                              **describe(part[mask])))
            # Count short-history points per split/user using exported timestamps.
            for (split, user), part in frame[frame.model == 'transformer'].groupby(['split','user_key']):
                index = pd.DatetimeIndex(pd.to_datetime(part.timestamp)).sort_values()
                boundary = np.r_[True, (index[1:]-index[:-1]).to_numpy() != np.timedelta64(15, 'm')]
                starts = np.flatnonzero(boundary)
                lengths = np.diff(np.r_[starts, len(index)])
                gaps.append(dict(fit=fit, split=split, user_key=user, n=len(index),
                    segments=len(lengths), short_history_points=int(np.minimum(lengths, 95).sum()),
                    short_history_fraction=float(np.minimum(lengths,95).sum()/len(index))))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out/'baseline_power_decomposition.csv', index=False)
    pd.DataFrame(bands).to_csv(args.out/'baseline_power_bands.csv', index=False)
    pd.DataFrame(gaps).to_csv(args.out/'baseline_history_coverage.csv', index=False)
    summary = dict(archive=str(args.archive), manifest_sha_entries=len(manifest),
        baseline_fits=len(names), features=features,
        limitations=['No input-feature arrays in ZIP: feature distribution shift/identifiability not measured.',
                      'Exported power is clipped nonnegative: preclip negative tail unavailable.',
                      'Truth-conditioned bands are diagnostic only, never model selection or deployment inputs.',
                      'Validation exports retain model/calibration/policy partitions; do not merge as early-stop data.',
                      'Short-history count is computed within each export split/user; assumes timestamp order as trainer.',
                      'No causal attribution, model replay or deployment qualification.'])
    (args.out/'generalization_diagnostic.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k != 'features'}, indent=2))


if __name__ == '__main__':
    main()
