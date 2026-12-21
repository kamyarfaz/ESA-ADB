"""Execute the pinned author's initial-data loader with a data-only container.

No neural model, Torch import, cached pickle or assessment CSV. The original
loader reads the actual training CSV and performs its own preparation. Only
the constructor's tensor storage is replaced by NumPy storage; the loader body
and float32 arithmetic remain unchanged. Preserve numerical audit failure.
"""
import argparse
import ast
from datetime import datetime, timezone
import gc
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from time import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'docs/research/tables/mission2-vgcl-2026-12-21/source-manifest.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


class StoredArray:
    def __init__(self, value): self.value = value
    def numpy(self): return self.value


class DataOnly:
    INDEX_FILENAME = 'datasets.csv'
    def __init__(self, segments, mean, std, config):
        self.data_segments = segments
        self.mean = StoredArray(mean)
        self.std = StoredArray(std)


def author_prepare():
    manifest = json.loads(MANIFEST.read_text())
    functions = {}
    namespace = dict(pd=pd, np=np, Path=Path, logging=logging, gc=gc, time=time,
                     PREPROCESSED_DATA_FOLDER=ROOT / 'data/preprocessed',
                     ExperimentConfig=lambda: None)
    for relative, qualified in [('src/dataset.py', 'get_split_timestamp'),
                                ('src/esaadb_dataset.py', 'ESAADBDataset.from_config')]:
        record = manifest['files'][relative]; path = ROOT / record['path']
        assert sha(path) == record['sha256']
        nodes = ast.parse(path.read_text()).body
        for name in qualified.split('.'):
            found = [n for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name]
            assert len(found) == 1
            node = found[0]; nodes = node.body
        node.decorator_list = []
        module = ast.Module(body=ast.parse('from __future__ import annotations').body + [node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    channels = [f'channel_{i}' for i in range(18, 29)]
    config = SimpleNamespace(collection='ESA-Mission2', dataset='21_months',
                             validation_split_ratio=.2, input_channels=channels, target_channels=channels,
                             last_16_weeks=True, batches_per_exp=7680, test_batch_size=70,
                             hyperparameter_search_split=False)
    return namespace['from_config'](DataOnly, ROOT / 'data/preprocessed', config, include_test=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prepared', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError('Retain previous attempts')
    receipt = dict(started_utc=datetime.now(timezone.utc).isoformat(), real_fits=0,
                   assessment_csv_read=False, numeric_tolerance_failure_superseded=False)
    try:
        initial = json.loads((args.prepared / 'preparation.json').read_text())
        assert sha(ROOT / initial['csv']['path']) == initial['csv']['sha256']
        train, val, test, metrics = author_prepare()
        assert test is None and metrics is None
        values = np.load(args.prepared / 'values.npy', mmap_mode='r')
        for name, dataset in [('train', train), ('validation', val)]:
            expected = initial[name + '_segments']
            assert len(dataset.data_segments) == len(expected)
            for segment, (a, b) in zip(dataset.data_segments, expected):
                np.testing.assert_array_equal(segment, values[a:b])
            np.testing.assert_array_equal(dataset.mean.numpy(), np.load(args.prepared / 'mean.npy'))
            np.testing.assert_array_equal(dataset.std.numpy(), np.load(args.prepared / 'std.npy'))
        receipt.update(passed=True, train_segments=len(train.data_segments), validation_segments=len(val.data_segments),
                       loader_float32_mean_std_bitwise_match=True,
                       claim='Author-loader parity only; independent high-precision tolerance remains failed')
    except Exception as exc:
        receipt.update(passed=False, error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
        receipt['source_sha256'] = sha(__file__)
        args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__': main()
