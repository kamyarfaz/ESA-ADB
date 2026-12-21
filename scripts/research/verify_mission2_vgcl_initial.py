"""Independent full raw replay of the external VGCL initial preparation.

Reconstructs the official benchmark's annotation-restoring resampling for the
11 author input channels. This intentionally does NOT substitute the native
study's 600-second causal preparation. No assessment values or fitting.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def replay_channel(series, labels, grid):
    """Integer-bin reconstruction independent of the CSV preparation script."""
    series = series.copy()
    series.index = pd.to_datetime(series.index, utc=True)
    if not series.index.is_monotonic_increasing or not series.index.is_unique:
        raise ValueError('Raw channel timestamps must be sorted and unique')
    # Keep one predecessor for ZOH and the previous bin for short-event restore.
    lower = grid[0] - pd.Timedelta(seconds=18)
    i0 = max(0, series.index.searchsorted(lower, side='left') - 1)
    i1 = series.index.searchsorted(grid[-1], side='right')
    series = series.iloc[i0:i1]
    values = series.to_numpy()
    flags = np.zeros(len(series), dtype=np.uint8)
    for row in labels.itertuples():
        lo = series.index.searchsorted(row.StartTime, side='left')
        hi = series.index.searchsorted(row.EndTime, side='right')
        flags[lo:hi] = {'Anomaly': 1, 'Rare Event': 2}[row.Category]
    positions = series.index.get_indexer(grid, method='pad')
    if (positions < 0).any():
        raise ValueError('Unexpected missing predecessor in the initial interval')
    expected = values[positions].copy()
    expected_flags = flags[positions].copy()
    bins = series.index.as_unit('ns').asi8 // (18 * 10**9)
    unique, first, counts = np.unique(bins, return_index=True, return_counts=True)
    last = first + counts - 1
    annotated_positions = np.flatnonzero(flags)
    latest_annotated = np.full(len(unique), -1, dtype=np.int64)
    if len(annotated_positions):
        bin_indices = np.searchsorted(unique, bins[annotated_positions])
        np.maximum.at(latest_annotated, bin_indices, annotated_positions)
    restore = (counts > 1) & (flags[last] == 0) & (latest_annotated >= first)
    targets = (unique[restore] + 1) * (18 * 10**9)
    destination = grid.get_indexer(pd.to_datetime(targets, utc=True))
    in_range = destination >= 0
    expected[destination[in_range]] = values[latest_annotated[restore][in_range]]
    expected_flags[destination[in_range]] = flags[latest_annotated[restore][in_range]]
    return expected.astype(np.float32), expected_flags, int(in_range.sum())


def verify(folder):
    manifest = json.loads((folder / 'preparation.json').read_text())
    assert manifest['passed'] and manifest['initial_rows'] == 537600
    assert manifest['channels'] == [f'channel_{i}' for i in range(18, 29)]
    assert sha(ROOT / manifest['csv']['path']) == manifest['csv']['sha256']
    for record in manifest['artifacts'].values():
        assert sha(folder / record['name']) == record['sha256']
    q = pd.date_range(end='2001-10-01', periods=537600, freq='18s', tz='UTC')
    np.testing.assert_array_equal(np.load(folder / 'timestamps.npy'), q.as_unit('ns').asi8)
    rawroot = ROOT / 'data/ESA-Mission2'
    raw_hashes = {str(rawroot / name): sha(rawroot / name) for name in ('labels.csv','anomaly_types.csv')}
    labels = pd.read_csv(rawroot / 'labels.csv').merge(pd.read_csv(rawroot / 'anomaly_types.csv'),
                                                     on='ID', how='left', validate='many_to_one')
    for col in ('StartTime', 'EndTime'):
        labels[col] = pd.to_datetime(labels[col], utc=True)
    labels = labels[(labels.EndTime >= q[0] - pd.Timedelta(seconds=18)) & (labels.StartTime <= q[-1])]
    stored = np.load(folder / 'values.npy', mmap_mode='r')
    stored_flags = np.load(folder / 'flags.npy', mmap_mode='r')
    rows = []
    independently_replayed = []
    independently_replayed_flags = []
    for i, channel in enumerate(manifest['channels']):
        path = rawroot / 'channels' / f'{channel}.zip'
        raw_hashes[str(path)] = sha(path)
        series = pd.read_pickle(path)[channel]
        expected, flags, restores = replay_channel(series, labels[labels.Channel == channel], q)
        np.testing.assert_array_equal(expected, stored[:, i], err_msg=channel + ' raw values')
        np.testing.assert_array_equal(flags, stored_flags[:, i], err_msg=channel + ' raw labels')
        independently_replayed.append(expected)
        independently_replayed_flags.append(flags)
        rows.append(dict(channel=channel, raw_value_cells=len(q), label_cells=len(q),
                         restored_short_event_bins=restores))
        print('raw replay passed', channel, flush=True)
        del series
    x = np.column_stack(independently_replayed)
    clean = ~np.any(np.column_stack(independently_replayed_flags) != 0, axis=1)
    boundary = q[0] + (q[-1] - q[0]) * .8
    train_mask = clean & (q < boundary)
    val_mask = clean & (q >= boundary)
    np.testing.assert_array_equal(np.load(folder / 'training.npy'), train_mask)
    np.testing.assert_array_equal(np.load(folder / 'validation.npy'), val_mask)
    for name, mask in [('train', train_mask), ('validation', val_mask)]:
        segments, begin = [], None
        for i, ok in enumerate(np.r_[mask, False]):
            if ok and begin is None: begin = i
            if not ok and begin is not None:
                segments.append([begin, i]); begin = None
        assert segments == manifest[name + '_segments']
        assert sum(max(0, b-a-259) for a,b in segments) == manifest[name + '_windows']
    # High-precision independent statistics check; tolerance fixed in source
    # before the real replay, relative to each channel's scale, not its units.
    train = x[train_mask].astype(np.float64)
    mu, sigma = train.mean(axis=0), train.std(axis=0)
    sigma[sigma == 0] = 1
    saved_mu, saved_sigma = np.load(folder / 'mean.npy'), np.load(folder / 'std.npy')
    mean_scaled_error = np.abs(saved_mu - mu) / sigma
    std_relative_error = np.abs(saved_sigma - sigma) / sigma
    assert np.all(mean_scaled_error <= 5e-6), mean_scaled_error
    assert np.all(std_relative_error <= 5e-6), std_relative_error
    return dict(passed=True, channels=rows, raw_hashes=raw_hashes,
                total_raw_value_cells=int(stored.size), total_label_cells=int(stored_flags.size),
                max_mean_error_in_std_units=float(mean_scaled_error.max()),
                max_std_relative_error=float(std_relative_error.max()), statistics_tolerance=5e-6,
                train_rows=int(train_mask.sum()), validation_rows=int(val_mask.sum()),
                train_windows=manifest['train_windows'], validation_windows=manifest['validation_windows'],
                normalization_reference='independent_float64_statistics_of_raw_replayed_training_rows')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError('Retain prior audit attempts')
    receipt = {'started_utc': datetime.now(timezone.utc).isoformat(), 'real_fits': 0,
               'assessment_values_prepared_or_scored': False}
    try:
        receipt.update(verify(args.prepared))
    except Exception as exc:
        receipt.update(passed=False, error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
        receipt['source_sha256'] = sha(__file__)
        receipt['preparation_receipt_sha256'] = sha(args.prepared / 'preparation.json')
        args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('passed','total_raw_value_cells','train_windows','validation_windows')}))


if __name__ == '__main__':
    main()
