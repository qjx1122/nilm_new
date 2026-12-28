"""Reproducible synthetic checks; no private CSVs, training, or model loading."""
import json
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import permutations

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from nilm.analysis.feature87 import _references, _match
from nilm.analysis.feature87_detector import _candidates, _window, run_detector


def main():
    params = dict(window=24, min_history=6, k=6., scale_floor=1., merge_minutes=10)
    idx = pd.date_range('2026-03-02', periods=100, freq='5min')
    s = pd.Series(np.tile([-2., 2.], 50), index=idx, name='feature87')
    s.iloc[30] = -150.
    times, baseline, threshold = _candidates(s, params)
    assert times == [idx[30]]
    # Greedy nearest-distance matching is not maximum-cardinality matching.
    origin = idx[0]
    candidates = [origin+pd.Timedelta(minutes=m) for m in (0,10)]
    refs = [origin+pd.Timedelta(minutes=m) for m in (6,15)]
    greedy = len(_match(candidates, refs, 10))
    optimum = max(sum(abs((candidates[i]-refs[j]).total_seconds()) <= 600
                      for i,j in enumerate(order)) for order in permutations(range(2)))
    assert greedy == 1 and optimum == 2
    # Equality differs from the main evaluator's >= on-state convention.
    ti = pd.date_range(origin, periods=3, freq='15min')
    reference = _references(pd.Series([0.,10.,11.],index=ti),10.)
    assert reference == [ti[2]]
    # Rolling baseline is causal; minimum-based merged event timestamps are retrospective.
    event = pd.Series(0.,index=idx)
    event.iloc[20:22] = [-100.,-120.]
    prefix = _candidates(event.iloc[:21],params)[0]
    full = _candidates(event,params)[0]
    assert prefix == [idx[20]] and full == [idx[21]]
    # Exact 5-minute template indexing rejects otherwise usable jittered sampling.
    jitter = idx + pd.to_timedelta(np.arange(len(idx))%2,unit='s')
    jittered = pd.Series(s.to_numpy(),index=jitter)
    assert _window(jittered,jitter[30]) is None
    # An all-negative labeled period cannot be distinguished from unavailable labels.
    with TemporaryDirectory() as tmp:
        out = Path(tmp)/'feature87';out.mkdir()
        s.to_csv(out/'aligned.csv')
        accepted = run_detector(tmp,[idx[30]],train_index=idx.floor('15min').unique())
        assert accepted == [idx[30]]
        run_detector(tmp,[],profile_path=out/'detector_profile.json')
        metrics = pd.read_csv(out/'detector_metrics.csv')
        assert metrics.fp.isna().all()
        empty_refs_fp_missing = bool(metrics.fp.isna().all())
        # min_history=6 permits baseline availability; docs floor 1/6 differs from code 1.
    flat = pd.Series(0.,index=idx)
    _,_,flat_threshold = _candidates(flat,params)
    assert flat_threshold.iloc[30] == -6.
    sources = ['nilm/analysis/feature87.py','nilm/analysis/feature87_detector.py',
               'nilm/pipeline/user_task.py','nilm/preprocess/features.py','docs/FEATURE87_DETECTOR.md']
    result = dict(source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
        synthetic_only=True,
        probes=dict(greedy_matching=dict(actual_tp=greedy,maximum_possible_tp=optimum,window_minutes=10),
        reference_equality=dict(actual_reference=str(reference[0]),main_ge_reference=str(ti[1])),
        merged_event_retrospection=dict(prefix_time=str(prefix[0]),full_time=str(full[0]),
                                       final_emission_time_not_recorded=True),
        timestamp_jitter=dict(template_window_available=False,jitter_seconds=1),
        labeled_zero_start_period=dict(accepted_events=1,reported_fp_missing=empty_refs_fp_missing),
        threshold_floor=dict(flat_baseline=0.,code_threshold=-6.,docs_implied_threshold=-1.)))
    (Path(__file__).parent/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Six synthetic audit probes passed; wrote audit.json. No user-data performance measured.')


if __name__ == '__main__':
    main()
