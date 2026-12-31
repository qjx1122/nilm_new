"""Bus-only feature 87 event discovery. No branch labels enter fitting."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nilm.analysis.feature87_detector import _candidates, _window, _multi_templates, detect
from nilm.analysis.feature87 import _kmeans
from nilm.common.contracts import parse_bus_filename
from nilm.data_io.csv_source import _read_ts, BUS_TIMESTAMP_COL


def load_bus_feature(files, channel=1, sentinels=None):
    parts = []
    for file in files:
        meta = parse_bus_filename(Path(file).name)
        if meta is None or meta.ch != channel:
            continue
        frame = _read_ts(file, BUS_TIMESTAMP_COL, sentinels)
        if 'load_iden_data87' in frame:
            parts.append(pd.to_numeric(frame['load_iden_data87'], errors='coerce'))
    if not parts:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]), name='feature87')
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()].replace([np.inf, -np.inf], np.nan).dropna().rename('feature87')


def load_config(path=None):
    default = Path(__file__).resolve().parents[2] / 'configs' / 'feature87_unsupervised.json'
    cfg = json.loads(default.read_text(encoding='utf-8'))
    if path:
        overrides = json.loads(Path(path).read_text(encoding='utf-8'))
        if set(overrides) - set(cfg):
            raise ValueError(f'Unknown feature87 parameters: {set(overrides)-set(cfg)}')
        cfg.update(overrides)
    if not (0 < cfg['train_fraction'] < 1 and 0 < cfg['magnitude_quantile'] < 1
            and 0 <= cfg['review_score'] <= cfg['min_score'] <= 1
            and 0 < cfg['partial_penalty'] <= 1
            and 0 < cfg['template_scale_min'] <= cfg['template_scale_max']):
        raise ValueError('Invalid feature87 fractions or scoring bounds')
    for key in ('sample_minutes', 'window_samples', 'cluster_count', 'cluster_initializations',
                'min_train_samples', 'window', 'min_history', 'max_templates',
                'min_template_samples', 'background_stride'):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not isinstance(cfg['cluster_seed'], int) or cfg['cluster_seed'] < 0:
        raise ValueError('cluster_seed must be a nonnegative integer')
    if cfg['magnitude_gate_mode'] not in ('quantile_mad', 'cluster_separation'):
        raise ValueError('Invalid magnitude_gate_mode')
    if cfg['cluster_threshold_position'] not in ('gap_midpoint', 'upper_min', 'center_midpoint'):
        raise ValueError('Invalid cluster_threshold_position')
    if cfg['cluster_gate_fallback'] not in ('quantile_mad', 'unavailable'):
        raise ValueError('Invalid cluster_gate_fallback')
    if (cfg['cluster_sparse_fallback'] not in ('provisional', 'unavailable')
            or not isinstance(cfg['cluster_provisional_min_samples'], int)
            or cfg['cluster_provisional_min_samples'] < 2):
        raise ValueError('Invalid provisional cluster settings')
    if (cfg['cluster_min_center_ratio'] <= 1 or cfg['cluster_min_gap'] < 0
            or cfg['cluster_min_robust_separation'] < 0 or cfg['cluster_separation_floor'] <= 0
            or not 0 <= cfg['cluster_min_fraction'] <= 1
            or not isinstance(cfg['cluster_min_samples'], int) or cfg['cluster_min_samples'] < 1
            or not isinstance(cfg['cluster_min_days'], int) or cfg['cluster_min_days'] < 1):
        raise ValueError('Invalid cluster separation limits')
    for key in ('k', 'scale_floor', 'mad_scale_factor', 'magnitude_mad_multiplier', 'magnitude_scale_floor',
                'merge_minutes', 'match_minutes', 'window_tolerance_seconds'):
        if cfg[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if cfg['window_samples'] < 2 or cfg['min_history'] > cfg['window'] or cfg['window_tolerance_seconds'] >= cfg['sample_minutes']*30:
        raise ValueError('Invalid history or window tolerance')
    return cfg


def _cluster_gate(s, cfg):
    """Evaluate the highest training cluster against its adjacent background."""
    x = s.abs().replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) < cfg['min_train_samples']:
        return dict(accepted=False, reason='insufficient_training_samples')
    if x.nunique() < 2:
        return dict(accepted=False, reason='insufficient_clusters')
    centers, labels = _kmeans(x.to_numpy(), k=cfg['cluster_count'], seed=cfg['cluster_seed'],
                              n_init=cfg['cluster_initializations'])
    if len(centers) < 2:
        return dict(accepted=False, reason='insufficient_clusters')
    low, high = x[labels == len(centers)-2], x[labels == len(centers)-1]
    if low.empty or high.empty:
        return dict(accepted=False, reason='empty_cluster')
    low_mad = float((low-low.median()).abs().median())
    high_mad = float((high-high.median()).abs().median())
    ratio = float(centers[-1] / max(centers[-2], cfg['cluster_separation_floor']))
    gap = float(high.min()-low.max())
    separation = float((high.median()-low.median()) / max(
        cfg['mad_scale_factor']*(low_mad+high_mad), cfg['cluster_separation_floor']))
    fraction = len(high)/len(x)
    days = int(high.index.normalize().nunique())
    checks = dict(center_ratio=ratio >= cfg['cluster_min_center_ratio'],
                  gap=gap >= cfg['cluster_min_gap'],
                  robust_separation=separation >= cfg['cluster_min_robust_separation'],
                  samples=len(high) >= cfg['cluster_min_samples'],
                  fraction=fraction >= cfg['cluster_min_fraction'], days=days >= cfg['cluster_min_days'])
    positions = dict(gap_midpoint=float((low.max()+high.min())/2),
                     upper_min=float(high.min()), center_midpoint=float((centers[-2]+centers[-1])/2))
    proposed = positions[cfg['cluster_threshold_position']]
    # A center midpoint can lie inside a cluster. Keep the gate in the observed gap.
    if not float(low.max()) < proposed <= float(high.min()):
        proposed = positions['gap_midpoint']
    return dict(accepted=all(checks.values()) and gap > 0, centers=centers.tolist(),
                center_ratio=ratio, gap=gap, low_mad=low_mad, high_mad=high_mad,
                robust_separation=separation, high_count=len(high), high_fraction=fraction,
                high_days=days, low_max=float(low.max()), high_min=float(high.min()),
                checks=checks, proposed_threshold=proposed)


def _provisional_gate(diagnostics, cfg):
    checks = diagnostics.get('checks', {})
    return (cfg['cluster_sparse_fallback'] == 'provisional' and bool(checks)
            and not checks.get('samples', True)
            and all(value for key, value in checks.items() if key != 'samples')
            and diagnostics.get('gap', 0) > 0
            and diagnostics.get('high_count', 0) >= cfg['cluster_provisional_min_samples'])


def fit_unsupervised_profile(s, config=None):
    cfg = load_config() if config is None else config
    params = {k: cfg[k] for k in ('sample_minutes', 'window_samples', 'mad_scale_factor', 'window', 'min_history', 'k', 'scale_floor',
                                  'merge_minutes', 'match_minutes', 'min_score')}
    scoring = {k: cfg[k] for k in ('review_score', 'partial_penalty', 'window_tolerance_seconds',
                                    'template_scale_min', 'template_scale_max')}
    # A fixed training quantile and robust background scale require no labels.
    x = s.abs().dropna()
    median = float(x.median()) if len(x) else None
    mad = float((x-median).abs().median()) if len(x) else None
    quantile = float(x.quantile(cfg['magnitude_quantile'])) if len(x) else None
    if len(x) < cfg['min_train_samples'] or x.nunique() < 2:
        threshold = None
    else:
        threshold = max(quantile, median + cfg['magnitude_mad_multiplier'] *
                        max(cfg['mad_scale_factor']*mad, cfg['magnitude_scale_floor']))
    cluster_diagnostics = None
    source = 'bus_quantile_mad'
    if cfg['magnitude_gate_mode'] == 'cluster_separation':
        cluster_diagnostics = _cluster_gate(s, cfg)
        if cluster_diagnostics['accepted']:
            threshold = cluster_diagnostics['proposed_threshold']
            source = 'bus_cluster_separation'
        elif _provisional_gate(cluster_diagnostics, cfg):
            threshold = cluster_diagnostics['proposed_threshold']
            source = 'bus_cluster_provisional'
            cluster_diagnostics['provisional'] = True
        elif cfg['cluster_gate_fallback'] == 'unavailable':
            threshold, source = None, 'cluster_separation_insufficient'
        else:
            source = 'cluster_fallback_quantile_mad'
    times, baseline, _ = _candidates(s, params, threshold)
    windows = {'up': [], 'down': []}
    background = []
    for t in times:
        a = _window(s, t, cfg['sample_minutes'], cfg['window_tolerance_seconds'], cfg['window_samples'])
        if a is None:
            continue
        a = a - float(baseline.loc[t])
        if threshold is not None and abs(s.loc[t]) >= threshold:
            direction = 'up' if s.loc[t] > baseline.loc[t] else 'down'
            windows[direction].append(a)
        else:
            background.append(a)
    for t in s.index[::cfg['background_stride']]:
        a = _window(s, t, cfg['sample_minutes'], cfg['window_tolerance_seconds'], cfg['window_samples'])
        if a is not None and pd.notna(baseline.loc[t]) and (threshold is None or abs(s.loc[t]) < threshold):
            background.append(a - float(baseline.loc[t]))
    templates = {d: np.median(v, axis=0).tolist() if v else None for d, v in windows.items()}
    multi = {d: _multi_templates(v, cfg['max_templates'], cfg['min_template_samples']) for d, v in windows.items()}
    sources = {d: 'bus_cluster' if v else 'unavailable' for d, v in windows.items()}
    # Reflect a bus prototype only when one direction has no observed windows.
    for d, other in ([('up', 'down'), ('down', 'up')] if cfg['reflect_missing_direction'] else []):
        if templates[d] is None and templates[other] is not None:
            templates[d] = (-np.asarray(templates[other])).tolist()
            multi[d] = [(-np.asarray(v)).tolist() for v in multi[other]]
            sources[d] = 'reflected_bus'
    return dict(version=4, mode='bus_unsupervised', params=params, scoring=scoring, config=cfg,
                magnitude_gate=dict(threshold=threshold, source=source, cluster_diagnostics=cluster_diagnostics,
                                    quality=('provisional' if source == 'bus_cluster_provisional' else
                                             'unavailable' if threshold is None else 'standard'),
                                    median=median, mad=mad, quantile=quantile, samples=len(x)),
                positive=templates, direction_templates=multi, template_sources=sources,
                background=np.median(background, axis=0).tolist() if background else None,
                direction_counts={d: len(v) for d, v in windows.items()},
                start=str(s.index.min()) if len(s) else None,
                end=str(s.index.max()) if len(s) else None)


def run_unsupervised(output_dir, files, channel=1, sentinels=None, training=False, profile_path=None, config_path=None):
    s = load_bus_feature(files, channel, sentinels)
    out = Path(output_dir) / 'feature87_unsupervised'
    out.mkdir(parents=True, exist_ok=True)
    if training:
        cfg = load_config(config_path)
        # Split by elapsed bus time only. Never use target-dependent split masks.
        cutoff = s.index.min() + (s.index.max()-s.index.min()) * cfg['train_fraction'] if len(s) else None
        train = s[s.index < cutoff] if cutoff is not None else s
        profile = fit_unsupervised_profile(train, cfg)
        profile['train_cutoff'] = str(cutoff)
    elif profile_path and Path(profile_path).exists():
        profile = json.loads(Path(profile_path).read_text(encoding='utf-8'))
        if profile.get('mode') != 'bus_unsupervised':
            raise ValueError('Expected bus_unsupervised profile')
    else:
        (out / 'detector_status.txt').write_text('Missing bus-only profile', encoding='utf-8')
        return []
    (out / 'detector_profile.json').write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding='utf-8')
    accepted, events = detect(s, profile)
    events['gate_quality'] = profile.get('magnitude_gate', {}).get('quality', 'standard')
    events.to_csv(out / 'detected_events.csv', index=False, encoding='utf-8-sig')
    s.to_csv(out / 'aligned.csv', encoding='utf-8-sig')
    if len(s):
        cfg = profile.get('config') or load_config()
        centers, labels = _kmeans(s.abs().to_numpy(), k=cfg['cluster_count'], seed=cfg['cluster_seed'],
                                  n_init=cfg['cluster_initializations'])
        pd.DataFrame({'magnitude': s.abs(), 'cluster_abs': labels}).groupby('cluster_abs').agg(
            count=('magnitude', 'size'), center=('magnitude', 'mean'),
            minimum=('magnitude', 'min'), maximum=('magnitude', 'max')).to_csv(
                out / 'cluster_summary_abs.csv', encoding='utf-8-sig')
    days = pd.DataFrame({'has_candidate': s.notna()}, index=s.index).groupby(s.index.date).size()
    accepted_set = set(t.date() for t in accepted)
    pd.DataFrame({'date': days.index, 'sample_count': days.to_numpy(),
                  'has_candidate': [d in accepted_set for d in days.index]}).to_csv(
                      out / 'daily_events.csv', index=False, encoding='utf-8-sig')
    return accepted
