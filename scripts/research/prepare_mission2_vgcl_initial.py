"""Prepare only the external recipe's initial 16-week train/validation slice.

No assessment CSV, model, optimizer or detector is loaded. Preserves the
author's inclusive train endpoint and removal of every nonzero panel label.
Does not constitute a training launch or frozen experiment.
"""
import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = [f'channel_{i}' for i in range(18, 29)]
INITIAL_ROWS = 7680 * 70
TRAIN_CSV = ROOT / 'data/preprocessed/multivariate/ESA-Mission2-semi-supervised/21_months.train.csv'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def clean_segments(mask):
    transitions = np.diff(np.r_[False, mask, False].astype(np.int8))
    return [[int(a), int(b)] for a, b in zip(np.flatnonzero(transitions == 1),
                                            np.flatnonzero(transitions == -1))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {'started_utc': datetime.now(timezone.utc).isoformat(), 'real_fits': 0,
               'assessment_csv_read': False, 'training_launch_authorized_by_this_receipt': False}
    try:
        receipt['csv'] = {'path': str(TRAIN_CSV.relative_to(ROOT)), 'sha256': sha256(TRAIN_CSV),
                          'bytes': TRAIN_CSV.stat().st_size}
        names = ['timestamp'] + CHANNELS + [f'is_anomaly_{c}' for c in CHANNELS]
        dtypes = {c: np.float32 for c in CHANNELS}
        dtypes.update({f'is_anomaly_{c}': np.uint8 for c in CHANNELS})
        tail, retained, total = deque(), 0, 0
        for chunk in pd.read_csv(TRAIN_CSV, usecols=names, dtype=dtypes, chunksize=100000):
            tail.append(chunk); retained += len(chunk); total += len(chunk)
            while len(tail) > 1 and retained - len(tail[0]) >= INITIAL_ROWS:
                retained -= len(tail.popleft())
        frame = pd.concat(tail).iloc[-INITIAL_ROWS:].copy()
        if len(frame) != INITIAL_ROWS:
            raise ValueError('Insufficient initial training rows')
        times = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, utc=True)).as_unit('ns').asi8
        if not np.all(np.diff(times) == 18 * 10**9):
            raise ValueError('Initial period is not a continuous 18-second grid')
        if times[-1] != pd.Timestamp('2001-10-01', tz='UTC').value:
            raise ValueError('Unexpected author initial-training endpoint')
        values = frame[CHANNELS].to_numpy(dtype=np.float32)
        flags = frame[[f'is_anomaly_{c}' for c in CHANNELS]].to_numpy(dtype=np.uint8)
        if not np.isfinite(values).all() or not np.isin(flags, [0, 1, 2]).all():
            raise ValueError('Unexpected training values or labels')
        clean = ~(flags > 0).any(axis=1)
        # Match get_split_timestamp's timestamp arithmetic, not float ns math.
        start, end = pd.Timestamp(times[0]), pd.Timestamp(times[-1])
        boundary = (start + (end - start) * .8).value
        training = clean & (times < boundary)
        validation = clean & (times >= boundary)
        # Match source concatenation order and float32 reduction arithmetic.
        segments = clean_segments(training)
        train_data = np.concatenate([values[a:b] for a, b in segments], axis=0)
        mean = np.mean(train_data, axis=0)
        std = np.std(train_data, axis=0)
        std[std == 0] = 1
        files = {}
        for name, array in dict(timestamps=times, values=values, flags=flags,
                                training=training, validation=validation, mean=mean, std=std).items():
            path = args.output / f'{name}.npy'
            np.save(path, array, allow_pickle=False)
            files[name] = {'name': path.name, 'sha256': sha256(path), 'shape': list(array.shape)}
        receipt.update(passed=True, status='prepared_not_independently_verified', channels=CHANNELS,
                       original_train_csv_rows=total, initial_rows=len(frame),
                       start_utc=pd.Timestamp(times[0], tz='UTC').isoformat(),
                       end_utc=pd.Timestamp(times[-1], tz='UTC').isoformat(),
                       split_utc=pd.Timestamp(boundary, tz='UTC').isoformat(),
                       train_rows=int(training.sum()), validation_rows=int(validation.sum()),
                       excluded_nonzero_panel_label_rows=int((~clean).sum()),
                       train_segments=segments, validation_segments=clean_segments(validation),
                       train_windows=sum(max(0, b-a-259) for a,b in segments),
                       validation_windows=sum(max(0, b-a-259) for a,b in clean_segments(validation)),
                       artifacts=files)
        if sha256(TRAIN_CSV) != receipt['csv']['sha256']:
            raise ValueError('Training CSV changed during preparation')
    except Exception as exc:
        receipt.update(passed=False, error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
        receipt['source_sha256'] = sha256(__file__)
        (args.output / 'preparation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('passed','initial_rows','train_windows','validation_windows')}))


if __name__ == '__main__':
    main()
