"""Read-only full-cell assessment preparation audit, gated on all 18 selections.

Uses pandas forward reindexing rather than the runner's searchsorted resampler.
Does not create assessment inputs, change model selections, or fit parameters.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results_longrun/pca_transfer_20261205_v1'
SPLITS = {
    'm1_assessment': (1, '2007-01-01', '2014-01-01'),
    'm2_assessment': (2, '2001-10-01', '2003-07-01'),
}
SOURCE = [f'channel_{n}' for n in (40, 41, 42, 43, 44, 45, 46, 47, 33, 49, 14, 21, 29)]
TARGET = [f'channel_{n}' for n in (59, 76, 81, 77, 85, 73, 84, 86, 87, 90, 58, 89, 91)]


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_receipt(folder, name):
    receipt = read(folder / name)
    for file, expected in receipt['files'].items():
        assert sha(folder / file) == expected, str(folder / file)
    return receipt


def check_joint_selection():
    """Never read an assessment value until this inventory/hash gate passes."""
    plan = read(RUN / 'frozen/protocol.json')
    jobs = [dict(name=f'{method}_s{seed}_{arm}', method=method, seed=seed, arm=arm,
                 panel='expanded' if method == 'expanded_short_no_roll' else 'base')
            for method in ('short_no_roll', 'pretrain_finetune', 'expanded_short_no_roll')
            for seed in (42, 43, 44) for arm in ('control', 'pca')]
    assert plan['jobs'] == jobs
    joint = read(RUN / 'selection_complete.json')
    assert joint['selection_mission'] == 1
    assert [r['job'] for r in joint['selections']] == jobs
    for record in joint['selections']:
        folder = RUN / 'runs' / record['job']['name']
        assert sha(folder / 'trained.json') == record['trained_sha256']
        assert sha(folder / 'model.pt') == record['model_sha256']
        assert read(folder / 'frozen_rule.json') == record['rule']
    for name, expected in plan['source_sha256'].items():
        assert sha(ROOT / name) == expected, ('live source', name)
        assert sha(RUN / 'frozen/source' / name) == expected, ('archived source', name)
    assert sha(Path(plan['installed_service'])) == plan['service_sha256']
    assert sha(RUN / 'inputs.json') == plan['inputs_sha256']
    assert sha(RUN / 'preparation.json') == plan['preparation_sha256']
    inputs = read(RUN / 'inputs.json')
    assert list(inputs['mapping']) == SOURCE
    assert list(inputs['mapping'].values()) == TARGET
    for name, expected in inputs['raw'].items():
        assert sha(ROOT / name) == expected, ('raw input', name)
    for panel in ('base', 'expanded'):
        name = f'projections/{panel}.npz'
        assert sha(RUN / name) == read(RUN / 'preparation.json')['files'][name]
    return joint


def expected_values(series, query, start, end):
    series = series.copy()
    series.index = pd.to_datetime(series.index, utc=True).tz_localize(None)
    series = series[(series.index >= start) & (series.index < end)]
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError('Nonunique or nonmonotone raw timestamps')
    values = series.reindex(query, method='ffill', tolerance=pd.Timedelta(seconds=600))
    result = values.to_numpy(dtype=np.float32)
    result[~np.isfinite(result)] = np.nan
    return result


def self_checks():
    start = pd.Timestamp('2000-01-01')
    end = start + pd.Timedelta(seconds=1000)
    # A previous-split reading cannot fill the first point; age600 is valid,
    # age601 is stale, and an observed NaN must not be silently forward-filled.
    seconds = [-1, 10, 800, 900, 1000]
    series = pd.Series([99., 2., np.nan, np.inf, 123.],
                       index=start + pd.to_timedelta(seconds, unit='s'))
    query = start + pd.to_timedelta([0, 9, 10, 610, 611, 800, 850, 900, 999], unit='s')
    actual = expected_values(series, query, start, end)
    wanted = np.array([np.nan, np.nan, 2., 2., np.nan, np.nan, np.nan, np.nan, np.nan], np.float32)
    np.testing.assert_allclose(actual, wanted, atol=0, rtol=0, equal_nan=True)
    # Excluding an end-boundary reading prevents cross-split leakage even when
    # the caller asks for a timestamp beyond the normal assessment grid.
    np.testing.assert_allclose(expected_values(series, pd.DatetimeIndex([end]), start, end),
                               [np.nan], atol=0, rtol=0, equal_nan=True)
    return ['split boundaries and no future fill', 'exact600s age boundary',
            'observed nonfinite values remain unavailable']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=SPLITS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test-only', action='store_true')
    args = parser.parse_args()
    tests = self_checks()
    if args.self_test_only:
        print('PASSED', len(tests), 'assessment resampling self-check groups')
        return
    if not args.split or args.output is None:
        parser.error('--split and --output are required')
    joint = check_joint_selection()
    folder = RUN / 'prepared' / args.split
    receipt = check_receipt(folder, 'complete.json')
    meta = read(folder / 'metadata.json')
    mission, start_text, end_text = SPLITS[args.split]
    names = SOURCE if mission == 1 else TARGET
    assert meta['key'] == args.split and meta['mission'] == mission
    assert meta['bounds'] == [start_text, end_text] and meta['features'] == names
    assert meta['cadence_seconds'] == 30 and meta['max_age_seconds'] == 600
    start, end = pd.Timestamp(start_text), pd.Timestamp(end_text)
    query = pd.date_range(start, end, inclusive='left', freq='30s')
    times = np.load(folder / 'times.npy', mmap_mode='r')
    values = np.load(folder / 'values.npy', mmap_mode='r')
    bad = np.load(folder / 'excluded_columns.npy', mmap_mode='r')
    annotations = np.load(folder / 'all_annotations.npy', mmap_mode='r')
    assert values.dtype == np.float32 and bad.dtype == np.bool_ and annotations.dtype == np.bool_
    assert times.dtype == np.int64 and values.shape == bad.shape == (len(query), 13)
    assert annotations.shape == (len(query),) and not annotations.any()
    assert meta['rows'] == len(query)
    np.testing.assert_array_equal(times, query.asi8)
    records = []
    for column, channel in enumerate(names):
        series = pd.read_pickle(ROOT / f'data/ESA-Mission{mission}/channels/{channel}.zip').iloc[:, 0]
        expected = expected_values(series, query, start, end)
        np.testing.assert_allclose(values[:, column], expected, atol=0, rtol=0, equal_nan=True)
        unavailable = ~np.isfinite(expected)
        np.testing.assert_array_equal(bad[:, column], unavailable)
        available = int((~unavailable).sum())
        assert meta['availability'][column] == dict(channel=channel, available_rows=available)
        records.append(dict(channel=channel, checked_rows=len(query), available_rows=available))
        print(args.split, channel, len(query), 'values and availability flags verified', flush=True)
        del series, expected, unavailable
    # Verify inputs were not modified by the audit or another writer.
    check_receipt(folder, 'complete.json')
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), passed=True,
        split=args.split, mission=mission, bounds=[start_text, end_text], rows=len(query),
        channels=len(names), checked_cells=len(query)*len(names), records=records,
        files=receipt['files'], preparation_receipt_sha256=sha(folder / 'complete.json'),
        protocol_sha256=sha(RUN / 'frozen/protocol.json'),
        joint_selection_sha256=sha(RUN / 'selection_complete.json'),
        joint_selection_count=len(joint['selections']), verifier_sha256=sha(Path(__file__)),
        self_checks=tests, scope='Every prepared assessment value, availability flag and timestamp; no input creation or fitting')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('PASSED', args.split, result['checked_cells'], 'cells', flush=True)


if __name__ == '__main__':
    main()
