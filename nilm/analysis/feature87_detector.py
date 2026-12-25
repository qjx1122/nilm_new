"""Causal MAD candidates and offline-trained template matching for feature 87."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _candidates(s, params):
    w = params['window']
    past = s.rolling(pd.Timedelta(minutes=5*w), closed='left',
                     min_periods=params['min_history'])
    baseline = past.median()
    mad = past.apply(lambda a: np.median(np.abs(a - np.median(a))), raw=True)
    threshold = baseline - params['k'] * np.maximum(1.4826 * mad, params['scale_floor'])
    hits = s.index[(s < threshold).fillna(False)]
    groups = []
    for t in hits:
        if groups and t - groups[-1][-1] <= pd.Timedelta(minutes=params['merge_minutes']):
            groups[-1].append(t)
        else:
            groups.append([t])
    times = [min(g, key=lambda t: s.loc[t]) for g in groups]
    return times, baseline, threshold


def _window(s, t):
    # Trailing samples only. Reject gaps instead of interpolating transients.
    idx = pd.date_range(end=t, periods=3, freq='5min')
    a = s.reindex(idx).to_numpy(dtype=float)
    return a if np.isfinite(a).all() else None


def fit_profile(s, references):
    params = dict(window=24, min_history=6, k=6., scale_floor=1.,
                  merge_minutes=10, match_minutes=15, min_score=.6)
    times, _, _ = _candidates(s, params)
    refs = list(references)
    positive, background = [], []
    for t in times:
        a = _window(s, t)
        if a is None or not refs:
            continue
        if min(abs((t-r).total_seconds()) for r in refs) <= 15*60:
            positive.append(a)
        else:
            background.append(a)
    # Include ordinary background when no unmatched anomalous events exist.
    # Sampling is deterministic and excludes windows near reference starts.
    if refs:
        for t in s.index[::6]:
            if min(abs((t-r).total_seconds()) for r in refs) > 30*60:
                a = _window(s, t)
                if a is not None:
                    background.append(a)
    return dict(version=1, params=params,
                positive=np.median(positive, axis=0).tolist() if positive else None,
                background=np.median(background, axis=0).tolist() if background else None,
                positive_count=len(positive), background_count=len(background),
                start=str(s.index.min()) if len(s) else None,
                end=str(s.index.max()) if len(s) else None)


def detect(s, profile):
    params = profile['params']
    times, baseline, threshold = _candidates(s, params)
    rows, accepted = [], []
    for t in times:
        a = _window(s, t)
        pos, bg = profile.get('positive'), profile.get('background')
        score = None
        if a is not None and pos is not None and bg is not None:
            dp = float(np.mean(np.abs(a - np.asarray(pos))))
            db = float(np.mean(np.abs(a - np.asarray(bg))))
            score = db / (dp + db + 1e-9)
        status = 'unknown' if score is None else ('candidate' if score >= params['min_score'] else 'rejected')
        if status == 'candidate':
            accepted.append(t)
        rows.append(dict(event_id=len(rows)+1, event_time=t, feature_name='load_iden_data87',
                         feature_value=float(s.loc[t]),
                         baseline=float(baseline.loc[t]), dynamic_threshold=float(threshold.loc[t]),
                         event_amplitude=float(s.loc[t]-baseline.loc[t]),
                         template_score=score, confidence=score, status=status,
                         data_quality_flag='complete' if a is not None else 'window_missing',
                         model_version=profile['version']))
    return accepted, pd.DataFrame(rows, columns=['event_id','event_time','feature_name',
        'feature_value','baseline','dynamic_threshold','event_amplitude','template_score',
        'confidence','status','data_quality_flag','model_version'])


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
    ready = profile.get('positive') is not None and profile.get('background') is not None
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
