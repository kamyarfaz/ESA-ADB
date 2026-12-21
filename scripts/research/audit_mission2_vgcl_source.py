"""Synthetic execution audit of explicitly reviewed, hash-pinned methods.

Only allowlisted function bodies are loaded from external source, without module
imports, constructors, training routines or entrypoints. This is NOT a general
sandbox. License remains in the external snapshot. No telemetry/checkpoints,
network, model forward calls, optimizers or experiment launches are used here.
"""
import argparse
import ast
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from sklearn.preprocessing import MinMaxScaler

from mission2_vgcl_adapter import Recipe, stream_plan, alarm_ready_indices

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'docs/research/tables/mission2-vgcl-2026-12-21/source-manifest.json'
ALLOWLIST = {
    ('src/dataset.py', 'get_split_timestamp'),
    ('src/dataset.py', 'TelemanomDataset.retrain_batch_idxs'),
    ('src/telemanom_model.py', 'TelemanomModel.aggregate_predictions'),
    ('src/detector.py', 'Detector.compute_errors_telemanom'),
    ('src/detector.py', 'Detector.rolling_window_thresholding'),
    ('src/dataset_manager.py', 'DatasetManager.extend_dataset'),
    ('src/metrics/MetricsEvaluator.py', 'MetricsEvaluator.scale_scores'),
    ('src/general_utils.py', 'get_cache_path'),
}


def load_reviewed_method(relative, qualified):
    if (relative, qualified) not in ALLOWLIST:
        raise ValueError('Function not approved for this synthetic audit')
    manifest = json.loads(MANIFEST.read_text())
    entry = manifest['files'][relative]
    path = ROOT / entry['path']
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != entry['sha256']:
        raise ValueError('External source fingerprint mismatch')
    nodes = ast.parse(content).body
    for name in qualified.split('.'):
        candidates = [x for x in nodes if isinstance(x, (ast.ClassDef, ast.FunctionDef))
                      and x.name == name]
        if len(candidates) != 1:
            raise ValueError('Source method not unique')
        node = candidates[0]
        nodes = node.body
    if not isinstance(node, ast.FunctionDef):
        raise ValueError('Expected function')
    node.decorator_list = []  # unwrap @staticmethod; body stays unchanged
    module = ast.Module(body=ast.parse('from __future__ import annotations').body + [node],
                        type_ignores=[])
    namespace = dict(np=np, pd=pd, logging=logging, hashlib=hashlib, json=json,
                     MinMaxScaler=MinMaxScaler, maximum_filter1d=maximum_filter1d,
                     tqdm=lambda x, **kwargs: x)
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace[node.name]


def run_checks():
    checks = []
    def passed(name, evidence):
        checks.append(dict(check=name, passed=True, evidence=evidence))

    manifest = json.loads(MANIFEST.read_text())
    for entry in manifest['files'].values():
        assert hashlib.sha256((ROOT / entry['path']).read_bytes()).hexdigest() == entry['sha256']
    passed('source_fingerprints', {'files': len(manifest['files']), 'commit': manifest['commit']})

    split = load_reviewed_method('src/dataset.py', 'get_split_timestamp')
    index = pd.DatetimeIndex(['2001-01-01', '2001-01-02', '2001-01-11'])
    assert split(index, .2) == pd.Timestamp('2001-01-09')
    passed('initial_split_uses_elapsed_time_not_row_count', {'split': str(split(index, .2))})

    update = load_reviewed_method('src/dataset.py', 'TelemanomDataset.retrain_batch_idxs')
    recipe = Recipe()
    for rows in (259, 260, 1000, 537859, 538000, 1100000):
        dummy = SimpleNamespace(indices=range(max(0, rows - 259)),
                                config=SimpleNamespace(test_batch_size=70))
        actual = update(dummy, 7680)
        expected = {b['batch'] for b in stream_plan(rows) if b['update_after_batch']}
        assert actual == expected, (rows, actual, expected)
    passed('stream_update_index_parity', {'row_counts_checked': 6, 'first_update_batch': 7679})

    aggregate = load_reviewed_method('src/telemanom_model.py', 'TelemanomModel.aggregate_predictions')
    forecast = np.arange(70 * 10 * 2).reshape(70, 10, 2).astype(float)
    actual = aggregate(SimpleNamespace(config=SimpleNamespace(prediction_window_size=10)), forecast)
    np.testing.assert_array_equal(actual, forecast[:, 0])
    passed('default_aggregation_uses_first_forecast_horizon', {'batch': 70, 'horizons': 10})

    config = SimpleNamespace(batch_size=70, window_size=250, dynamic_thresholding=False,
                             rolling_smoothing_span=30, rolling_smoothing_percentile=.019,
                             rolling_window_size=5000, rolling_window_stride=70,
                             rolling_calc_percentile=.99, rolling_threshold_mean=1.3,
                             rolling_threshold_std=8.5, rolling_buffer=200)
    detector = SimpleNamespace(config=config)
    smooth = load_reviewed_method('src/detector.py', 'Detector.compute_errors_telemanom')
    rolling = load_reviewed_method('src/detector.py', 'Detector.rolling_window_thresholding')
    y = np.zeros((2000, 1)); changed = y.copy(); changed[300] = 100
    base = smooth(detector, y, y)
    altered = smooth(detector, changed, y)
    assert base[0, 0] == 0 and altered[0, 0] > 0
    passed('warmup_error_uses_later_residuals', {'changed_score_index': 300, 'affected_index': 0})

    errors = np.ones((2000, 1)); later = errors.copy(); later[530:550] = 50
    _, t1 = rolling(detector, errors); _, t2 = rolling(detector, later)
    assert t1[0, 0] != t2[0, 0]
    passed('warmup_threshold_uses_future_block', {'changed_score_indices': [530, 549], 'affected_index': 0})

    pulse = np.zeros((2000, 1)); pulse[900] = 1
    alerts, _ = rolling(detector, pulse)
    on = np.flatnonzero(alerts[:, 0])
    np.testing.assert_array_equal(on, np.arange(800, 1001))
    passed('buffer_is_100_samples_each_direction', {'first': int(on[0]), 'last': int(on[-1]),
                                                  'backdating_seconds': 100 * 18})

    # Change every input beyond the adapter's conservative bound: finalized
    # prefix flags must remain invariant. This checks execution, not usefulness.
    rng = np.random.default_rng(42)
    raw = rng.exponential(size=(2000, 2))
    pred, thresholds = rolling(detector, smooth(detector, raw, np.zeros_like(raw)))
    readiness = alarm_ready_indices(2000)
    for i in (0, 249, 499, 600, 1200, 1600):
        perturbed = raw.copy(); perturbed[readiness[i] + 1:] += 1000
        p2, _ = rolling(detector, smooth(detector, perturbed, np.zeros_like(raw)))
        np.testing.assert_array_equal(p2[:i+1], pred[:i+1])
    passed('alarm_dependency_bound_prefix_invariance', {'positions': [0, 249, 499, 600, 1200, 1600],
           'warmup_score0_ready_index': int(readiness[0]), 'steady_max_lookahead_samples': 169})

    try:
        rolling(detector, np.ones((500, 1)))
    except IndexError:
        passed('short_detector_array_fails', {'score_rows': 500, 'exception': 'IndexError'})
    else:
        raise AssertionError('Expected author short-array failure')

    scale = load_reviewed_method('src/metrics/MetricsEvaluator.py', 'MetricsEvaluator.scale_scores')
    result = scale(np.ones((20, 2)))
    assert not result.any()
    passed('author_minmax_turns_constant_positive_binary_channel_off', {'input': 1, 'output': 0})

    extend = load_reviewed_method('src/dataset_manager.py', 'DatasetManager.extend_dataset')
    def dataset(segments=None):
        return SimpleNamespace(data_segments=[] if segments is None else segments,
                               indices=[], anomalies=[], sample_len=5, mean=0, std=1)
    manager = SimpleNamespace(test=SimpleNamespace(
        std=SimpleNamespace(numpy=lambda: np.ones(1)),
        mean=SimpleNamespace(numpy=lambda: np.zeros(1))),
        tmp_dataset=dataset(), val=dataset(), replay_buffer=dataset([np.zeros((5, 1))]))
    flags = np.zeros(1000); flags[:100] = 1
    extend(manager, [np.arange(1000).reshape(-1, 1).astype(float)], [flags], .2)
    train_rows = np.concatenate(manager.tmp_dataset.data_segments)[:, 0]
    val_rows = np.concatenate(manager.val.data_segments)[:, 0]
    assert len(train_rows) == 800 and len(val_rows) == 100
    assert train_rows[0] == 100 and val_rows[0] == 900
    passed('replay_split_counts_clean_rows_against_original_length',
           {'raw_rows': 1000, 'flagged_rows': 100, 'train_rows': 800, 'validation_rows': 100,
            'validation_first_raw_row': 900, 'raw_80_percent_boundary': 800})

    cache = load_reviewed_method('src/general_utils.py', 'get_cache_path')
    cfg = SimpleNamespace(collection='ESA-Mission2', dataset='21_months', input_channels=['channel_18'],
                          target_channels=['channel_18'], window_size=250, prediction_window_size=10,
                          validation_split_ratio=.2, model='telemanom', last_16_weeks=True)
    first = cache(Path('not-created'), cfg)
    cfg.last_16_weeks = False
    second = cache(Path('not-created'), cfg)
    assert first == second
    passed('author_cache_key_omits_last_16_weeks', {'same_key_after_flag_change': True})
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Retain previous attempts; choose a fresh receipt path')
    result = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                  audit_kind='synthetic_source_execution_only', real_fits=0,
                  real_model_forward_calls=0, assessment_data_read=False)
    try:
        result['checks'] = run_checks()
        result['passed'] = True
    except Exception as exc:
        result.update(passed=False, error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        result['audit_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        result['source_manifest_sha256'] = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'passed': True, 'checks': len(result['checks']), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
