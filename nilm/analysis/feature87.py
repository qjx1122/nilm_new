"""Offline feature-87 clustering and exploratory start-event matching."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nilm.common.contracts import parse_bus_filename
from nilm.data_io.csv_source import _read_ts, BUS_TIMESTAMP_COL


def _kmeans(x, k=3, seed=42, n_init=20):
    """One-dimensional k-means++ with deterministic restarts."""
    k = min(k, len(np.unique(x)))
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = [float(rng.choice(x))]
        while len(centers) < k:
            d = ((x[:, None] - np.asarray(centers)) ** 2).min(axis=1)
            centers.append(float(rng.choice(x, p=d / d.sum())))
        centers = np.asarray(centers)
        for _ in range(300):
            labels = np.abs(x[:, None] - centers).argmin(axis=1)
            updated = np.array([x[labels == i].mean() if (labels == i).any() else c
                                for i, c in enumerate(centers)])
            if np.allclose(updated, centers, rtol=0, atol=1e-8):
                centers = updated
                break
            centers = updated
        loss = np.square(x[:, None] - centers).min(axis=1).sum()
        if best is None or loss < best[0]:
            best = (loss, np.sort(centers))
    centers = best[1]
    return centers, np.abs(x[:, None] - centers).argmin(axis=1)


def _references(target, threshold):
    if target is None or threshold is None:
        return []
    s = target.replace([np.inf, -np.inf], np.nan).sort_index()
    on = s > threshold
    consecutive = s.index.to_series().diff().eq(pd.Timedelta(minutes=15))
    valid = s.notna() & s.shift(1).notna() & consecutive
    return list(s.index[valid & on & ~on.shift(1, fill_value=False)])


def _match(candidates, references, minutes):
    """One-to-one nearest-time matching, shortest distances first."""
    pairs = sorted((abs((e - s).total_seconds()), i, j)
                   for i, e in enumerate(candidates) for j, s in enumerate(references)
                   if abs((e - s).total_seconds()) <= minutes * 60)
    used_e, used_s, matches = set(), set(), []
    for _, i, j in pairs:
        if i not in used_e and j not in used_s:
            used_e.add(i)
            used_s.add(j)
            matches.append((i, j, (candidates[i] - references[j]).total_seconds() / 60))
    return matches


def analyze_feature87(files, target, on_threshold, output_dir, channel=1,
                      sentinels=None, index=None, extreme_threshold=-100):
    """Use native bus timestamps. Events are exploratory candidates, not confirmed starts.

    The fixed threshold is the document's exploratory comparison rule. Clusters
    describe the raw distribution. Adjacent extreme samples <=5 min apart form
    one event, represented by the minimum. No target labels are needed to detect.
    """
    pieces = []
    for file in files:
        meta = parse_bus_filename(Path(file).name)
        if meta is None or meta.ch != channel:
            continue
        frame = _read_ts(file, BUS_TIMESTAMP_COL, sentinels)
        if 'load_iden_data87' in frame:
            pieces.append(pd.to_numeric(frame['load_iden_data87'], errors='coerce'))
    out = Path(output_dir) / 'feature87'
    out.mkdir(parents=True, exist_ok=True)
    feature = pd.concat(pieces).sort_index() if pieces else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    feature = feature[~feature.index.duplicated(keep='first')].replace([np.inf, -np.inf], np.nan)
    if index is not None and len(index):
        # index is the canonical 15-minute bus grid; retain native samples in its bins.
        feature = feature[feature.index.floor('15min').isin(index)]
    data = feature.dropna().rename('feature87').to_frame()
    centers = []
    if len(data):
        centers, labels = _kmeans(data.feature87.to_numpy())
        data['cluster'] = labels
        abs_centers, abs_labels = _kmeans(data.feature87.abs().to_numpy())
        data['cluster_abs'] = abs_labels
    else:
        abs_centers = []
        data['cluster'] = pd.Series(dtype=int)
        data['cluster_abs'] = pd.Series(dtype=int)
    data.index.name = 'timestamp'
    data['extreme_candidate'] = data.feature87.abs() > abs(extreme_threshold)
    data.to_csv(out / 'aligned.csv', encoding='utf-8-sig')
    data.groupby('cluster').agg(count=('feature87', 'size'), center=('feature87', 'mean'),
        minimum=('feature87', 'min'), maximum=('feature87', 'max')).to_csv(
            out / 'cluster_summary.csv', encoding='utf-8-sig')
    data.assign(magnitude=data.feature87.abs()).groupby('cluster_abs').agg(
        count=('magnitude', 'size'), center=('magnitude', 'mean'),
        minimum=('magnitude', 'min'), maximum=('magnitude', 'max')).to_csv(
            out / 'cluster_summary_abs.csv', encoding='utf-8-sig')
    extremes = data[data.extreme_candidate]
    groups = ((extremes.index.to_series().diff() > pd.Timedelta(minutes=5)) |
              (np.sign(extremes.feature87).diff() != 0)).cumsum()
    candidates = sorted(g.feature87.abs().idxmax() for _, g in extremes.groupby(groups.to_numpy()))
    refs = _references(target, on_threshold)
    # Restrict reference labels to the same analysis period when supplied.
    if index is not None:
        allowed = set(index)
        refs = [t for t in refs if t in allowed]
    metrics = []
    for window in (5, 10, 15, 20):
        matches = _match(candidates, refs, window)
        tp = len(matches)
        metrics.append(dict(window_minutes=window, candidates=len(candidates),
            references=len(refs) if target is not None else None, tp=tp if target is not None else None,
            fp=len(candidates)-tp if target is not None else None,
            fn=len(refs)-tp if target is not None else None,
            precision=tp/len(candidates) if candidates and target is not None else None,
            recall=tp/len(refs) if refs else None,
            median_delay_minutes=float(np.median([m[2] for m in matches])) if matches else None,
            p90_delay_minutes=float(np.percentile([m[2] for m in matches], 90)) if matches else None))
    pd.DataFrame(metrics).to_csv(out / 'matching_metrics.csv', index=False, encoding='utf-8-sig')
    matched = dict((i, (refs[j], dt)) for i, j, dt in _match(candidates, refs, 15))
    pd.DataFrame([dict(event_time=t, feature_value=data.loc[t, 'feature87'],
        reference_time=matched[i][0] if i in matched else None,
        delay_minutes=matched[i][1] if i in matched else None)
        for i, t in enumerate(candidates)],
        columns=['event_time','feature_value','reference_time','delay_minutes']).to_csv(
            out / 'events.csv', index=False, encoding='utf-8-sig')
    (out / 'summary.json').write_text(json.dumps(dict(k=len(centers), centers=list(map(float, centers)),
        absolute_centers=list(map(float, abs_centers)),
        seed=42, n_init=20, extreme_threshold=extreme_threshold, match_minutes=15,
        target_threshold=on_threshold, event_merge_gap_minutes=5,
        feature='load_iden_data87', channel=channel, samples=len(data),
        note='候选事件仅表示特征异常；目标归属需独立验证'), ensure_ascii=False, indent=2), encoding='utf-8')
    return candidates


def add_comparison_events(output_dir, candidates):
    """Append daily candidate times to existing bus comparisons without changing other fields."""
    path = Path(output_dir) / 'bus_baselines' / 'comparisons.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        rows, fields = list(reader), list(reader.fieldnames or [])
    for name in ('是否发生启动事件', '事件发生时刻'):
        if name not in fields:
            fields.append(name)
    by_day = {}
    for t in candidates:
        by_day.setdefault(str(t.date()), []).append(t.strftime('%H:%M'))
    quality_path = Path(output_dir) / 'feature87' / 'daily_quality.csv'
    assessable = None
    if quality_path.exists():
        q = pd.read_csv(quality_path)
        assessable = set(q.loc[q.assessable == True, 'date'].astype(str))
    for row in rows:
        times = by_day.get(row['日期'], [])
        row['是否发生启动事件'] = (int(bool(times)) if times or assessable is None
                                     or row['日期'] in assessable else '')
        row['事件发生时刻'] = '，'.join(times)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
