"""Generate file-schema evidence from synthetic inputs in temporary directories."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from nilm.analysis.feature87 import analyze_feature87, _references, add_comparison_events
from nilm.analysis.feature87_detector import run_detector


def describe(folder):
    result = {}
    for file in sorted(folder.iterdir()):
        if file.suffix == '.csv':
            frame = pd.read_csv(file)
            result[file.name] = dict(columns=list(frame.columns), rows=len(frame))
        elif file.suffix == '.json':
            result[file.name] = dict(keys=list(json.loads(file.read_text(encoding='utf-8'))))
        else:
            result[file.name] = dict(text=file.read_text(encoding='utf-8'))
    return result


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        idx = pd.date_range('2026-03-02', periods=120, freq='5min')
        values = np.tile([-2., 2.], 60)
        values[[30,60,90]] = -150
        file = root/'e241_123_456-Ch1-260302-260302.csv'
        pd.DataFrame({'event_time':idx,'load_iden_data87':values}).to_csv(file,index=False)
        ti = pd.date_range(idx[0],periods=40,freq='15min')
        target = pd.Series(0.,index=ti)
        target.iloc[[10,20]] = 5.
        refs = _references(target,1.)
        train = root/'train'
        analyze_feature87([file],target,1.,train,index=ti)
        accepted = run_detector(train,refs,train_index=ti)
        schema = describe(train/'feature87')
        expected = {'aligned.csv','cluster_summary.csv','events.csv','matching_metrics.csv',
                    'summary.json','detector_profile.json','detected_events.csv',
                    'daily_quality.csv','detector_metrics.csv'}
        assert set(schema) == expected
        profile = json.loads((train/'feature87/detector_profile.json').read_text())
        assert profile['params']['scale_floor'] == 1.
        assert len(profile['positive']) == len(profile['background']) == 3
        comparison = train/'bus_baselines';comparison.mkdir()
        pd.DataFrame({'日期':['2026-03-02']}).to_csv(comparison/'comparisons.csv',index=False)
        add_comparison_events(train,accepted)
        comp_cols = list(pd.read_csv(comparison/'comparisons.csv').columns)
        infer = root/'infer'
        analyze_feature87([file],None,1.,infer,index=ti)
        run_detector(infer,[],profile_path=train/'feature87/detector_profile.json')
        infer_metrics = pd.read_csv(infer/'feature87/detector_metrics.csv')
        assert infer_metrics.tp.isna().all()
        missing = root/'missing'
        analyze_feature87([file],target,1.,missing,index=ti)
        run_detector(missing,refs)
        missing_schema = describe(missing/'feature87')
        assert 'detector_status.txt' in missing_schema
        assert 'detected_events.csv' not in missing_schema
        result = dict(synthetic_only=True, training_files=schema,
                      missing_profile_files=missing_schema,
                      appended_comparison_columns=comp_cols,
                      profile_params=profile['params'],
                      inference_no_labels_all_detection_tp_empty=True)
        dest=Path(__file__).parent/'file_contracts.json'
        dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Synthetic train/infer/missing-profile file contracts verified; wrote file_contracts.json')


if __name__ == '__main__':
    main()
