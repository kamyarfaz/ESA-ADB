"""Read-only incremental PCA calibration audit, separate from the frozen runner.

Replays every grid and both levels of selection for completed fits only. Uses
the reference-parity-tested corrected evaluator, with independent interval-list
postprocessing from the earlier audit. Does not fit models, load assessment
values, or perform GPU inference. Inference spots and final assessment replay
remain separate requirements; this receipt is not a full-study verification.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from esa_thesis.evaluation.esa import EventEvaluator

RUN = ROOT / 'results_longrun/pca_transfer_20261205_v1'
HELPER = ROOT / 'scripts/research/verify_context_expansion_20261113.py'
spec = importlib.util.spec_from_file_location('pca_independent_intervals', HELPER)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
QUANTILES = [90, 95, 97.5, 98, 99, 99.5, 99.75, 99.9, 99.95, 99.99, 100]


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text())


def receipt(folder, name):
    saved = read(folder / name)
    for file, expected in saved['files'].items():
        assert sha(folder / file) == expected, (folder, file)
    return saved


def replay(values, evaluator):
    rows = []
    for threshold in np.unique(np.percentile(values, QUANTILES)):
        for gap in (0, 16, 64):
            for duration in (1, 8, 32):
                pred = h.process(values > threshold, gap, duration)
                metric = evaluator.score(pred)
                rows.append(dict(threshold=float(threshold), merge_gap=gap, min_dur=duration,
                    val_esa_f05=metric['EW_F_0.50'], val_event_f05=metric['EW_F_0.50'],
                    val_event_precision=metric['EW_precision'], val_event_recall=metric['EW_recall'],
                    val_pred_anomaly_rate=float(pred.mean()), val_saturated=bool(pred.mean() > .8),
                    **{'val_' + k: v for k, v in metric.items()}))
    eligible = [r for r in rows if r['val_nominal_false_alarm_rate'] <= .01]
    assert eligible, 'No eligible source calibration rule'
    best = min(eligible, key=lambda r: (-r['val_esa_f05'], r['val_false_positive_seconds'],
                     -r['threshold'], r['merge_gap'], r['min_dur'])).copy()
    best.update(selection_name='anomaly_only_f05_nominal_time_fpr_lte_0.01',
                selection_type='calibration_only', selection_scope='system_all_channels')
    return pd.DataFrame(rows), best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = read(RUN / 'frozen/protocol.json')
    for name, expected in plan['source_sha256'].items():
        assert sha(ROOT / name) == expected, ('live source', name)
        assert sha(RUN / 'frozen/source' / name) == expected, ('archived source', name)
    assert sha(Path(plan['installed_service'])) == plan['service_sha256']
    for file, key in [('preparation.json', 'preparation_sha256'), ('inputs.json', 'inputs_sha256')]:
        assert sha(RUN / file) == plan[key]
    for file, expected in plan['checks'].items():
        assert sha(RUN / file) == expected
    prepared = receipt(RUN, 'preparation.json')
    for name, expected in read(RUN / 'inputs.json')['raw'].items():
        assert sha(ROOT / name) == expected, ('raw input', name)
    times = np.load(RUN / 'prepared/m1_calibration/times.npy')
    expected_times = pd.date_range('2006-01-01', '2007-01-01', inclusive='left', freq='30s').asi8
    assert np.array_equal(times, expected_times)
    labels = pd.read_csv(ROOT / 'data/ESA-Mission1/labels.csv').merge(
        pd.read_csv(ROOT / 'data/ESA-Mission1/anomaly_types.csv'), on='ID', validate='many_to_one')
    evaluator = EventEvaluator(times, labels, ('Anomaly',))
    reports = []
    for job in plan['jobs']:
        folder = RUN / 'runs' / job['name']
        if not (folder / 'trained.json').exists():
            continue
        trained = receipt(folder, 'trained.json')
        identity = dict(job=job, projection_sha256=sha(RUN / 'projections' / (job['panel'] + '.npz')),
                        protocol_sha256=sha(RUN / 'frozen/protocol.json'))
        assert trained['identity'] == identity
        terminal = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        assert terminal['identity'] == identity
        assert terminal['epoch'] == 41 and terminal['batch'] == 0
        history = pd.read_csv(folder / 'history.csv')
        assert history.epoch.tolist() == list(range(1, 41)) and np.isfinite(history.loss).all()
        assert len(terminal['history']) == 40
        for recorded, actual in zip(terminal['history'], history.itertuples()):
            assert recorded['epoch'] == actual.epoch
            h.equal(recorded['loss'], actual.loss)
            for name, expected in recorded.get('candidate_files', {}).items():
                assert sha(folder / name) == expected, (job['name'], name)
        epochs = [25, 30, 35, 40] if job['method'] == 'pretrain_finetune' else list(range(5, 41, 5))
        assert sorted(p.name for p in folder.glob('epoch_*_grid.csv')) == [f'epoch_{ep:02d}_grid.csv' for ep in epochs]
        candidates = []
        candidate_hashes = {}
        for epoch in epochs:
            stem = f'epoch_{epoch:02d}'
            values = np.load(folder / (stem + '_score.npy'))
            assert values.dtype == np.float32 and values.shape == times.shape and np.isfinite(values).all()
            grid, rule = replay(values, evaluator)
            pd.testing.assert_frame_equal(grid, pd.read_csv(folder / (stem + '_grid.csv')),
                                          check_dtype=False, rtol=1e-11, atol=1e-9)
            h.equal(rule['val_esa_f05'], history.set_index('epoch').loc[epoch, 'calibration_f05'])
            checkpoint = torch.load(folder / (stem + '.pt'), map_location='cpu', weights_only=False)
            assert checkpoint['identity'] == identity
            expected_width = (4 if job['panel'] == 'base' else 5) if job['arm'] == 'pca' else (10 if job['panel'] == 'base' else 13)
            assert checkpoint['width'] == expected_width
            assert all(torch.isfinite(v).all() for v in checkpoint['model_state_dict'].values())
            if epoch == 40:
                for name, value in checkpoint['model_state_dict'].items():
                    assert torch.equal(value, terminal['model'][name])
            candidates.append(dict(epoch=epoch, grid_rows=len(grid), rule=rule))
            for suffix in ('.pt', '_score.npy', '_grid.csv'):
                candidate_hashes[stem + suffix] = sha(folder / (stem + suffix))
            print(job['name'], stem, len(grid), 'calibration rows verified', flush=True)
        chosen = max(candidates, key=lambda r: r['rule']['val_esa_f05'])
        frozen = read(folder / 'frozen_rule.json')
        assert frozen == terminal['best'] and chosen['epoch'] == frozen['epoch']
        for key, value in chosen['rule'].items():
            h.equal(value, frozen['rule'][key], key)
        stem = f'epoch_{chosen["epoch"]:02d}'
        for source, dest in [(stem + '.pt', 'model.pt'), (stem + '_score.npy', 'calibration_score.npy'),
                             (stem + '_grid.csv', 'calibration_candidates.csv')]:
            assert sha(folder / source) == sha(folder / dest)
        selected_score = np.load(folder / 'calibration_score.npy')
        rule = chosen['rule']
        pred = h.process(selected_score > rule['threshold'], rule['merge_gap'], rule['min_dur'])
        reports.append(dict(job=job, trained_sha256=sha(folder / 'trained.json'), candidates=candidates,
            selected_epoch=chosen['epoch'], selected_ids=h.event_ids(evaluator, pred),
            candidate_sha256=candidate_hashes))
    assert reports, 'No completed fit is available to verify'
    if not (RUN / 'selection_complete.json').exists():
        assert not any((RUN / 'prepared' / split).exists() for split in ('m1_assessment', 'm2_assessment'))
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), passed=True,
        scope='Completed-fit source calibration only; not inference or full-study verification',
        completed_fits=len(reports), grids=sum(len(r['candidates']) for r in reports),
        candidate_rows=sum(c['grid_rows'] for r in reports for c in r['candidates']),
        protocol_sha256=sha(RUN / 'frozen/protocol.json'), verifier_sha256=sha(Path(__file__)),
        helper_sha256=sha(HELPER), prepared_files=len(prepared['files']), reports=reports,
        limitations=['Corrected reference-parity-tested event evaluator reused',
                     'Independent postprocessing, grid/selection replay, and event-ID enumeration',
                     'No checkpoint inference spots or assessment replay in this audit',
                     'Live training left untouched; no model fitting performed'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('PASSED', len(reports), 'fits;', result['grids'], 'grids;', result['candidate_rows'], 'rows', flush=True)


if __name__ == '__main__':
    main()
