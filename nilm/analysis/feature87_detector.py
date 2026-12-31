"""Causal MAD candidates and offline-trained template matching for feature 87."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _candidates(s, params, magnitude_threshold=None):
    w = params['window']
    past = s.rolling(pd.Timedelta(minutes=params.get('sample_minutes', 5)*w), closed='left',
                     min_periods=params['min_history'])
    baseline = past.median()
    mad = past.apply(lambda a: np.median(np.abs(a - np.median(a))), raw=True)
    threshold = baseline - params['k'] * np.maximum(params.get('mad_scale_factor', 1.4826) * mad, params['scale_floor'])
    deviation = s - baseline
    mad_hits = deviation.abs() > (baseline - threshold)
    magnitude_hits = (s.abs() >= magnitude_threshold) if magnitude_threshold is not None else False
    hits = s.index[(mad_hits | magnitude_hits).fillna(False) & baseline.notna()]
    groups = []
    for t in hits:
        if (groups and t - groups[-1][-1] <= pd.Timedelta(minutes=params['merge_minutes'])
                and np.sign(deviation.loc[t]) == np.sign(deviation.loc[groups[-1][-1]])):
            groups[-1].append(t)
        else:
            groups.append([t])
    def representative(group):
        high = [t for t in group if magnitude_threshold is not None and abs(s.loc[t]) >= magnitude_threshold]
        return max(high or group, key=lambda t: abs(deviation.loc[t]))
    times = [representative(g) for g in groups]
    return times, baseline, threshold


def _window(s, t, sample_minutes=5, tolerance_seconds=60, samples=3):
    # Native timestamps can drift by seconds. Allow bounded cadence jitter.
    idx = pd.date_range(end=t, periods=samples, freq=f'{sample_minutes}min')
    positions = s.index.get_indexer(idx, method='nearest', tolerance=pd.Timedelta(seconds=tolerance_seconds))
    if (positions < 0).any() or len(set(positions)) != len(positions):
        return None
    if (s.index[positions] > t).any():
        return None
    a = s.iloc[positions].to_numpy(dtype=float)
    return a if np.isfinite(a).all() else None


def _partial_window(s, t, sample_minutes=5, tolerance_seconds=60, samples=3):
    idx = pd.date_range(end=t, periods=samples, freq=f'{sample_minutes}min')
    positions = s.index.get_indexer(idx, method='nearest', tolerance=pd.Timedelta(seconds=tolerance_seconds))
    a = np.full(samples, np.nan)
    for i, p in enumerate(positions):
        if p >= 0 and s.index[p] <= t:
            a[i] = s.iloc[p]
    return a if np.isfinite(a[-1]) and np.isfinite(a).sum() >= 2 else None


def _multi_templates(windows, max_templates=3, min_samples=3):
    if not windows:
        return []
    ordered = sorted(windows, key=lambda a: abs(a[-1]))
    groups = np.array_split(np.asarray(ordered), min(max_templates, max(1, len(ordered)//min_samples)))
    return [np.median(g, axis=0).tolist() for g in groups]


def _template_score(a, baseline, templates, bg, partial=False, scoring=None):
    scoring = scoring or {}
    centered = a - baseline
    mask = np.isfinite(centered)
    scores = []
    for template in templates:
        target = np.asarray(template, dtype=float)
        if not np.isfinite(target).all():
            continue
        db = float(np.mean(np.abs(centered[mask] - np.asarray(bg)[mask])))
        # Compare both the observed amplitude and a bounded amplitude-adjusted shape.
        scale = np.clip(abs(centered[-1]) / max(abs(target[-1]), 1.),
                        scoring.get('template_scale_min', .65), scoring.get('template_scale_max', 1.35))
        dp = min(float(np.mean(np.abs(centered[mask] - target[mask]))),
                 float(np.mean(np.abs(centered[mask] - scale * target[mask]))))
        scores.append(db / (dp + db + 1e-9))
    if not scores:
        return None
    return max(scores) * (scoring.get('partial_penalty', .9) if partial else 1.)


def _fit_magnitude_gate(s):
    """Learn the upper-cluster boundary from the highest separated adjacent pair."""
    from nilm.analysis.feature87 import _kmeans
    x = s.abs().replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(np.unique(x)) < 2:
        return dict(threshold=None, centers=[], source='insufficient_clusters')
    centers, labels = _kmeans(x)
    counts = np.bincount(labels, minlength=len(centers)).tolist()
    # K-means always partitions noise too. Require a distinct upper cluster.
    split = next((i for i in range(len(centers)-1, 0, -1)
                  if centers[i] >= 3 * max(float(centers[i-1]), 1.)), None)
    threshold = float((centers[split-1] + centers[split]) / 2) if split is not None else None
    return dict(threshold=threshold, centers=centers.tolist(), counts=counts,
                high_cluster_from=split,
                source='high_cluster' if split is not None else 'insufficient_separation')


def _reference_gate(s, references, gate, params):
    """Try a less separated boundary only with supporting training references."""
    if gate['threshold'] is not None or not references or len(gate['centers']) < 2:
        return gate
    from nilm.analysis.feature87 import _match
    centers = gate['centers']
    if centers[-1] < 1.5 * max(centers[-2], 1.):
        return gate
    proposed = float((centers[-2] + centers[-1]) / 2)
    times, _, _ = _candidates(s, params, proposed)
    high = [t for t in times if abs(s.loc[t]) >= proposed]
    matched = len(_match(high, references, params['match_minutes']))
    precision = matched / len(high) if high else 0.
    result = dict(gate, proposed_threshold=proposed, reference_matches=matched,
                  proposed_events=len(high), training_precision=precision)
    if matched >= 3 and precision >= .5:
        result.update(threshold=proposed, high_cluster_from=len(centers)-1,
                      source='reference_supported_fallback')
    return result


def fit_profile(s, references):
    params = dict(window=24, min_history=6, k=6., scale_floor=1.,
                  merge_minutes=10, match_minutes=15, min_score=.6)
    refs = list(references)
    gate = _reference_gate(s, refs, _fit_magnitude_gate(s), params)
    times, baseline, _ = _candidates(s, params, gate['threshold'])
    positive = {'up': [], 'down': []}
    background = []
    for t in times:
        if gate['threshold'] is None or abs(s.loc[t]) < gate['threshold']:
            continue
        a = _window(s, t)
        if a is None or not refs:
            continue
        a = a - float(baseline.loc[t])
        if min(abs((t-r).total_seconds()) for r in refs) <= params['match_minutes']*60:
            direction = 'up' if s.loc[t] > baseline.loc[t] else 'down'
            positive[direction].append(a)
        else:
            background.append(a)
    # Include ordinary background when no unmatched anomalous events exist.
    # Sampling is deterministic and excludes windows near reference starts.
    if refs:
        for t in s.index[::6]:
            if min(abs((t-r).total_seconds()) for r in refs) > 30*60:
                a = _window(s, t)
                if a is not None:
                    # Center ordinary windows on their own historical baseline.
                    if pd.notna(baseline.loc[t]):
                        background.append(a - float(baseline.loc[t]))
    templates = {d: np.median(v, axis=0).tolist() if v else None for d, v in positive.items()}
    sources = {d: 'observed' if v is not None else 'unavailable' for d, v in templates.items()}
    if templates['up'] is None and templates['down'] is not None:
        templates['up'] = (-np.asarray(templates['down'])).tolist()
        sources['up'] = 'reflected_down'
    multi = {d: _multi_templates(v) for d, v in positive.items()}
    if not multi['up'] and templates['up'] is not None:
        multi['up'] = [(-np.asarray(v)).tolist() for v in multi['down']]
    return dict(version=4, params=params, magnitude_gate=gate, positive=templates,
                direction_templates=multi,
                template_sources=sources,
                background=np.median(background, axis=0).tolist() if background else None,
                positive_count=sum(map(len, positive.values())),
                direction_counts={d: len(v) for d, v in positive.items()}, background_count=len(background),
                start=str(s.index.min()) if len(s) else None,
                end=str(s.index.max()) if len(s) else None)


def detect(s, profile, magnitude_trigger=True):
    params = profile['params']
    scoring = profile.get('scoring', {})
    supported = profile.get('version') in (3, 4)
    gate = profile.get('magnitude_gate', {}) if supported else {}
    magnitude_threshold = gate.get('threshold')
    times, baseline, threshold = _candidates(s, params, magnitude_threshold if magnitude_trigger else None)
    rows, accepted = [], []
    for t in times:
        a = _window(s, t, params.get('sample_minutes', 5), scoring.get('window_tolerance_seconds', 60), params.get('window_samples', 3))
        partial = False
        if a is None:
            a = _partial_window(s, t, params.get('sample_minutes', 5), scoring.get('window_tolerance_seconds', 60), params.get('window_samples', 3))
            partial = a is not None
        direction = 'up' if s.loc[t] > baseline.loc[t] else 'down'
        templates = profile.get('positive') if supported else None
        pos = templates.get(direction) if isinstance(templates, dict) else None
        bg = profile.get('background') if supported else None
        score = None
        passes_gate = magnitude_threshold is not None and abs(s.loc[t]) >= magnitude_threshold
        mad_hit = bool(s.loc[t] < threshold.loc[t] or s.loc[t] > 2*baseline.loc[t]-threshold.loc[t])
        trigger = 'both' if passes_gate and mad_hit else ('magnitude' if passes_gate else 'mad')
        if passes_gate and a is not None and pos is not None and bg is not None:
            alternatives = profile.get('direction_templates', {}).get(direction) or [pos]
            score = _template_score(a, float(baseline.loc[t]), alternatives, bg, partial, scoring)
        if magnitude_threshold is None:
            status, reason = 'unknown', 'magnitude_gate_unavailable'
        elif not passes_gate:
            status, reason = 'rejected', 'below_magnitude_gate'
        elif score is None:
            status, reason = 'unknown', 'template_or_window_missing'
        else:
            if score >= params['min_score']:
                status, reason = 'candidate', 'template_match'
            elif score >= scoring.get('review_score', .55):
                status, reason = 'unknown', 'borderline_template'
            else:
                status, reason = 'rejected', 'template_mismatch'
        if status == 'candidate':
            accepted.append(t)
        rows.append(dict(event_id=len(rows)+1, event_time=t, feature_name='load_iden_data87',
                         feature_value=float(s.loc[t]),
                         baseline=float(baseline.loc[t]), dynamic_threshold=float(threshold.loc[t]),
                         upper_threshold=float(2*baseline.loc[t]-threshold.loc[t]), direction=direction,
                         template_source=profile.get('template_sources', {}).get(direction, 'unavailable'),
                         magnitude_threshold=magnitude_threshold, decision_reason=reason,
                         trigger_source=trigger,
                         event_amplitude=float(s.loc[t]-baseline.loc[t]),
                         template_score=score, confidence=score, status=status,
                         data_quality_flag=('partial_window' if partial else 'complete' if a is not None else 'window_missing'),
                         model_version=profile['version']))
    return accepted, pd.DataFrame(rows, columns=['event_id','event_time','feature_name',
        'feature_value','baseline','dynamic_threshold','upper_threshold','direction','template_source','event_amplitude','template_score',
        'confidence','status','data_quality_flag','model_version','magnitude_threshold','decision_reason','trigger_source'])


def run_detector(output_dir, references, train_index=None, profile_path=None):
    out = Path(output_dir) / 'feature87'
    frame = pd.read_csv(out / 'aligned.csv', index_col=0, parse_dates=True)
    s = frame['feature87'].sort_index()
    if train_index is not None:
        allowed = pd.DatetimeIndex(train_index)
        train = s[s.index.floor('15min').isin(allowed)]
        refs = [t for t in references if t in allowed]
        profile = fit_profile(train, refs)
    elif profile_path is not None and Path(profile_path).exists():
        profile = json.loads(Path(profile_path).read_text(encoding='utf-8'))
    else:
        (out / 'detector_status.txt').write_text('缺少训练画像，启动事件待确认', encoding='utf-8')
        pd.DataFrame(columns=['date','assessable']).to_csv(out / 'daily_quality.csv', index=False)
        return []
    (out / 'detector_profile.json').write_text(json.dumps(profile, ensure_ascii=False, indent=2),
                                                encoding='utf-8')
    accepted, events = detect(s, profile)
    events.to_csv(out / 'detected_events.csv', index=False, encoding='utf-8-sig')
    _, _, threshold = _candidates(s, profile['params'])
    templates = profile.get('positive')
    ready = (profile.get('version') in (3, 4) and profile.get('magnitude_gate', {}).get('threshold') is not None
             and isinstance(templates, dict)
             and all(templates.get(d) is not None for d in ('up', 'down'))
             and profile.get('background') is not None)
    quality = pd.DataFrame({'assessable': threshold.notna() & ready}, index=s.index)
    quality.groupby(quality.index.date).agg(assessable=('assessable','any')).rename_axis(
        'date').to_csv(out / 'daily_quality.csv', encoding='utf-8-sig')
    from nilm.analysis.feature87 import _match
    metrics = []
    for minutes in (5, 10, 15, 20):
        matches = _match(accepted, references, minutes)
        tp = len(matches)
        fp, fn = len(accepted)-tp, len(references)-tp
        metrics.append(dict(window_minutes=minutes, tp=tp if references else None,
            fp=fp if references else None, fn=fn if references else None,
            precision=tp/len(accepted) if references and accepted else None,
            recall=tp/len(references) if references else None,
            f1=2*tp/(2*tp+fp+fn) if references and 2*tp+fp+fn else None,
            false_events_per_day=fp/(len(s)/288) if references and len(s) else None,
            median_delay_minutes=float(np.median([m[2] for m in matches])) if matches else None,
            p90_delay_minutes=float(np.percentile([m[2] for m in matches], 90)) if matches else None))
    pd.DataFrame(metrics).to_csv(out / 'detector_metrics.csv', index=False, encoding='utf-8-sig')
    return accepted
