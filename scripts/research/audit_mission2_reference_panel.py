"""Read-only Mission2 input/profile audit; never fits or scores a detector.

Run with the thesis Python environment from the repository root. Full raw
pickles must be deserialized, but values are restricted to 2000 before any
statistics. Annotation coverage is limited to training/calibration. Assessment
labels never select the reference panel, which comes from the official paper.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve prior audits; specify a new output file')
    historical = ROOT / 'docs/research/tables/cross-mission-2026-11-18/integrity.json'
    expected = json.loads(historical.read_text())['raw']
    actual = {}
    for name, digest in expected.items():
        if not name.startswith('data/ESA-Mission2/'):
            continue
        path = ROOT / name
        before = path.stat()
        found = sha(path)
        assert found == digest, name
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), name
        actual[name] = found
    print(f'Historical raw fingerprints matched: {len(actual)}', flush=True)
    rawroot = ROOT / 'data/ESA-Mission2'
    metadata = pd.read_csv(rawroot / 'channels.csv').fillna('')
    annotations = pd.read_csv(rawroot / 'labels.csv').merge(
        pd.read_csv(rawroot / 'anomaly_types.csv'), on='ID', validate='many_to_one')
    for col in ('StartTime', 'EndTime'):
        annotations[col] = pd.to_datetime(annotations[col], utc=True)
    # Independent datetime implementation of the earlier standard-library audit.
    original_path = ROOT / 'docs/research/tables/mission2-research-2026-12-18/reference-panel-audit.json'
    original = json.loads(original_path.read_text())
    old_inputs = json.loads((ROOT / 'results_longrun/cross_mission_transfer_20261120_v2/input-selection.json').read_text())
    panels = {
        'official_lightweight': [f'channel_{i}' for i in range(18, 29)],
        'full_targets': metadata.loc[metadata.Target.eq('YES'), 'Channel'].tolist(),
        'old_transfer_base': [f'channel_{i}' for i in (59, 76, 81, 77, 85, 73, 84, 86)],
        'november_expanded': old_inputs['panels']['2']['expanded'],
    }
    splits = {'training_2000': ('2000-01-01', '2001-01-01'),
              'calibration_2001_jan_sep': ('2001-01-01', '2001-10-01')}
    verified = []
    # Accept the original split label, with the interval bound explicitly fixed.
    for row in original['coverage']:
        bounds = splits['training_2000' if row['split'] == 'training_2000' else 'calibration_2001_jan_sep']
        start, end = [pd.Timestamp(t, tz='UTC') for t in bounds]
        mask = (annotations.StartTime.lt(end) & annotations.EndTime.ge(start)
                & annotations.Channel.isin(panels[row['panel']])
                & annotations.Category.eq(row['category']))
        ids = sorted(set(annotations.loc[mask, 'ID']), key=lambda x: int(x.split('_')[1]))
        assert ids == row['ids'], (row['split'], row['panel'], row['category'])
        assert len(ids) == row['unique_ids'] and len(panels[row['panel']]) == row['channels']
        verified.append(dict(split=row['split'], panel=row['panel'], category=row['category'],
                             unique_ids=len(ids), ids=ids))
    profiles = []
    lo, hi = pd.Timestamp('2000-01-01', tz='UTC'), pd.Timestamp('2001-01-01', tz='UTC')
    for channel in panels['full_targets']:
        path = rawroot / 'channels' / f'{channel}.zip'
        before = path.stat()
        raw = pd.read_pickle(path)
        assert raw.shape[1] == 1, channel
        times = pd.to_datetime(raw.index, utc=True)
        keep = (times >= lo) & (times < hi)
        x = raw.iloc[:, 0].to_numpy()[keep].astype(np.float64)
        t = times[keep].as_unit('ns').asi8
        assert len(t) and np.all(np.diff(t) > 0), channel
        finite = np.isfinite(x)
        values = x[finite]
        spacing = np.diff(t) / 1e9
        q = np.quantile(values, [0, .01, .25, .5, .75, .99, 1])
        row = dict(channel=channel, raw_training_rows=len(t), finite_rows=int(finite.sum()),
                   official_reference=channel in panels['official_lightweight'],
                   first=str(times[keep][0]), last=str(times[keep][-1]),
                   median_spacing_seconds=float(np.median(spacing)),
                   p95_spacing_seconds=float(np.quantile(spacing, .95)),
                   max_spacing_seconds=float(spacing.max()),
                   quantiles=dict(zip(('min','p01','p25','median','p75','p99','max'), map(float, q))),
                   iqr=float(q[4]-q[2]), std=float(values.std()),
                   unchanged_adjacent_fraction=float(np.mean(np.diff(x)[finite[1:] & finite[:-1]] == 0)))
        group = metadata.loc[metadata.Channel.eq(channel)].iloc[0]
        row.update(group=str(group.Group), subsystem=str(group.Subsystem), physical_unit=str(group['Physical Unit']))
        profiles.append(row)
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), channel
        print(f'{channel}: {len(t)} training samples, median cadence {row["median_spacing_seconds"]} s', flush=True)
        del raw, x, values, t, times
    result = dict(passed=True, task='Mission2 reference and training-profile audit',
                  no_detector_fitted=True, no_assessment_statistics=True,
                  profile_scope='All finite raw training-2000 samples, including annotated events; descriptive only',
                  reference_basis='Official ESA-ADB lightweight panel 18–28, not optimized from local labels',
                  historical_receipt_sha256=sha(historical),
                  earlier_coverage_audit_sha256=sha(original_path),
                  source_sha256=sha(Path(__file__)), raw_sha256=actual,
                  independently_verified_coverage=verified, profiles=profiles)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
