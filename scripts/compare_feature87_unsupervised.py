"""Run isolated bus-only experiments with one or more JSON parameter overrides."""
import argparse
from pathlib import Path

import pandas as pd

from nilm.analysis.feature87_unsupervised import run_unsupervised


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--config', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--channel', type=int, default=1)
    args = parser.parse_args()
    files = sorted(args.data_dir.glob('*.csv'))
    rows = []
    for i, config in enumerate(args.config or [None]):
        out = args.output / f'run_{i:03d}'
        if out.exists():
            raise FileExistsError(f'Experiment directory already exists: {out}')
        run_unsupervised(out, files, channel=args.channel, training=True, config_path=config)
        folder = out / 'feature87_unsupervised'
        events = pd.read_csv(folder / 'detected_events.csv')
        import json
        profile = json.loads((folder / 'detector_profile.json').read_text(encoding='utf-8'))
        rows.append(dict(run=i, config=str(config or 'default'),
                         threshold=profile['magnitude_gate']['threshold'],
                         train_cutoff=profile['train_cutoff'],
                         candidates=int(events.status.eq('candidate').sum()),
                         rejected=int(events.status.eq('rejected').sum()),
                         unknown=int(events.status.eq('unknown').sum()),
                         mean_score=events.template_score.mean()))
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / 'comparison.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
