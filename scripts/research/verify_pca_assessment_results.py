"""Replay both assessments after independent preparation and inference checks.

No selection, tuning, fitting, or publication. Uses the corrected parity-tested
event evaluator, independent interval postprocessing, and separate ID enumeration.
"""
import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from verify_pca_assessment_preparation import (
    ROOT, RUN, SOURCE, TARGET, SPLITS, sha, read, check_receipt, check_joint_selection)

sys.path.insert(0, str(ROOT))
from esa_thesis.evaluation.esa import EventEvaluator

HELPER = ROOT / 'scripts/research/verify_context_expansion_20261113.py'
spec = importlib.util.spec_from_file_location('independent_pca_result_intervals', HELPER)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


def self_checks():
    np.testing.assert_array_equal(h.process(np.array([1, 0, 1, 0, 0]), 1, 3), [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(h.process(np.array([1, 0, 1, 0, 0]), 0, 2), [0, 0, 0, 0, 0])
    times = pd.date_range('2000-01-01', periods=8, freq='30s').asi8
    labels = pd.DataFrame([
        dict(ID='a', Channel='channel_40', Category='Anomaly',
             StartTime=pd.Timestamp(times[2]), EndTime=pd.Timestamp(times[2])),
        dict(ID='b', Channel='channel_41', Category='Anomaly',
             StartTime=pd.Timestamp(times[6]), EndTime=pd.Timestamp(times[6]))])
    ev = EventEvaluator(times, labels, ('Anomaly',))
    prediction = np.zeros(8, np.int8)
    prediction[2] = 1
    assert h.event_ids(ev, prediction) == dict(detected=['a'], missed=['b'])
    assert ev.score(prediction)['TPe'] == 1 and ev.score(prediction)['FNe'] == 1
    labels.loc[1, 'Category'] = 'Out-of-scope (neutral)'
    local = EventEvaluator(times, labels, ('Anomaly',))
    assert h.event_ids(local, prediction) == dict(detected=['a'], missed=[])
    return ['merge-before-duration postprocessing boundaries',
            'detected/missed IDs and true/missed counts', 'out-of-scope event neutrality']


def evidence(paths, kind, protocol, selection_sha):
    result = {}
    for path in paths:
        item = read(path)
        assert item['passed'] and item['protocol_sha256'] == protocol
        assert item['joint_selection_sha256'] == selection_sha
        key = item['split']
        assert key in SPLITS and key not in result
        if kind == 'preparation':
            assert item['files'] == check_receipt(RUN / 'prepared' / key, 'complete.json')['files']
        else:
            assert item['completed_models'] == 18
            assert all(row['passed'] and all(spot['passed'] for spot in row['spots'])
                       for row in item['reports'])
            names = [row['job']['name'] for row in item['reports']]
            assert len(set(names)) == 18
        result[key] = (item, sha(path))
    assert set(result) == set(SPLITS)
    return result


def check_audit_chain(calibration_sha, preparation, inference):
    for split in SPLITS:
        assert inference[split][0]['calibration_audit_sha256'] == calibration_sha
        assert inference[split][0]['preparation_audit_sha256'] == preparation[split][1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration-audit', type=Path)
    parser.add_argument('--preparation-audits', type=Path, nargs=2)
    parser.add_argument('--inference-audits', type=Path, nargs=2)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test-only', action='store_true')
    args = parser.parse_args()
    checks = self_checks()
    if args.self_test_only:
        print('PASSED', len(checks), 'assessment replay self-check groups')
        return
    if any(v is None for v in (args.calibration_audit, args.preparation_audits, args.inference_audits, args.output)):
        parser.error('All audit inputs and --output are required')
    joint = check_joint_selection()
    protocol = sha(RUN / 'frozen/protocol.json')
    selection_sha = sha(RUN / 'selection_complete.json')
    cal = read(args.calibration_audit)
    assert cal['passed'] and cal['completed_fits'] == 18 and cal['protocol_sha256'] == protocol
    assert [r['job'] for r in cal['reports']] == [r['job'] for r in joint['selections']]
    prep = evidence(args.preparation_audits, 'preparation', protocol, selection_sha)
    inference = evidence(args.inference_audits, 'inference', protocol, selection_sha)
    check_audit_chain(sha(args.calibration_audit), prep, inference)
    completion = check_receipt(RUN, 'computation_complete.json')
    assert completion['metric_rows'] == 864
    rows, reports = [], []
    for split, (mission, start, end) in SPLITS.items():
        prepared = RUN / 'prepared' / split
        times = np.load(prepared / 'times.npy')
        expected_times = pd.date_range(start, end, inclusive='left', freq='30s').asi8
        np.testing.assert_array_equal(times, expected_times)
        bad = np.load(prepared / 'excluded_columns.npy', mmap_mode='r')
        years = pd.DatetimeIndex(times).year
        periods = [(str(year), years == year) for year in sorted(set(years))]
        periods.append(('pooled', np.ones(len(times), dtype=bool)))
        names = SOURCE if mission == 1 else TARGET
        data = ROOT / f'data/ESA-Mission{mission}'
        labels = pd.read_csv(data / 'labels.csv').merge(pd.read_csv(data / 'anomaly_types.csv'),
                                                       on='ID', validate='many_to_one')
        evaluators = {}
        for period, keep in periods:
            for definition, categories in [('anomaly_only', ('Anomaly',)),
                                          ('anomaly_and_rare', ('Anomaly', 'Rare Event'))]:
                for scope in ('system_all_channels', 'fixed_base_channels'):
                    local = labels.copy()
                    if scope == 'fixed_base_channels':
                        local.loc[~local.Channel.isin(names[:8]), 'Category'] = 'Out-of-scope (neutral)'
                    evaluators[(period, definition, scope)] = EventEvaluator(times[keep], local, categories)
        spots = {r['job']['name']: r for r in inference[split][0]['reports']}
        assert set(spots) == {r['job']['name'] for r in joint['selections']}
        for selected, verified_cal in zip(joint['selections'], cal['reports']):
            job = selected['job']
            parent = RUN / 'runs' / job['name']
            folder = parent / split
            receipt = check_receipt(folder, 'assessed.json')
            assert sha(folder / 'assessed.json') == spots[job['name']]['assessed_receipt_sha256']
            assert selected['trained_sha256'] == verified_cal['trained_sha256']
            assert selected['model_sha256'] == spots[job['name']]['checkpoint_sha256']
            assert receipt['files']['score.npy'] == spots[job['name']]['assessment_score_sha256']
            assert selected['rule']['epoch'] == verified_cal['selected_epoch']
            expected_rule = next(c['rule'] for c in verified_cal['candidates']
                                 if c['epoch'] == verified_cal['selected_epoch'])
            assert set(selected['rule']['rule']) == set(expected_rule)
            for key, value in expected_rule.items():
                h.equal(value, selected['rule']['rule'][key], (job['name'], key))
            stem = f"epoch_{verified_cal['selected_epoch']:02d}"
            assert selected['model_sha256'] == verified_cal['candidate_sha256'][stem + '.pt']
            score = np.load(folder / 'score.npy', mmap_mode='r')
            pred = np.load(folder / 'prediction.npy', mmap_mode='r')
            assert score.dtype == np.float32 and score.shape == times.shape and np.isfinite(score).all()
            assert pred.shape == times.shape and np.isin(pred, [0, 1]).all()
            rule = selected['rule']['rule']
            replay = h.process(score > rule['threshold'], int(rule['merge_gap']), int(rule['min_dur']))
            np.testing.assert_array_equal(pred, replay)
            output, ids = [], {}
            for period, keep in periods:
                for definition in ('anomaly_only', 'anomaly_and_rare'):
                    for scope in ('system_all_channels', 'fixed_base_channels'):
                        ev = evaluators[(period, definition, scope)]
                        output.append(dict(**job, mission=mission, period=period,
                            event_definition=definition, scope=scope, **ev.score(replay[keep])))
                        ids[f'{period}/{definition}/{scope}'] = h.event_ids(ev, replay[keep])
            assert ids == read(folder / 'event_ids.json'), (job['name'], split, 'event IDs')
            pd.testing.assert_frame_equal(pd.DataFrame(output), pd.read_csv(folder / 'metrics.csv'),
                                          check_dtype=False, rtol=1e-11, atol=1e-9)
            width = 10 if job['panel'] == 'base' else 13
            assert read(folder / 'coverage.json') == dict(total_rows=len(times),
                unavailable_rows=int(bad[:, :width].any(axis=1).sum()), score_sources=names[:width],
                event_denominator_restricted_to_inputs=False)
            rows.extend(output)
            reports.append(dict(job=job, split=split, rows=len(output),
                assessed_receipt_sha256=sha(folder / 'assessed.json'), predictions_equal=True,
                metrics_equal=True, event_ids_equal=True, coverage_equal=True))
            print(job['name'], split, len(output), 'metrics and event-ID sets verified', flush=True)
        del evaluators, bad, times
    assert len(rows) == 864 and len(reports) == 36
    order = ['name', 'mission', 'period', 'event_definition', 'scope']
    expected = pd.DataFrame(rows).sort_values(order).reset_index(drop=True)
    actual = pd.read_csv(RUN / 'metrics.csv').sort_values(order).reset_index(drop=True)
    assert not actual.duplicated(order).any()
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, rtol=1e-11, atol=1e-9)
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), passed=True,
        protocol_sha256=protocol, joint_selection_sha256=selection_sha,
        calibration_audit_sha256=sha(args.calibration_audit),
        preparation_audit_sha256={k: v[1] for k, v in prep.items()},
        inference_audit_sha256={k: v[1] for k, v in inference.items()},
        metric_rows=864, assessed_runs=36, metrics_sha256=sha(RUN / 'metrics.csv'),
        self_checks=checks, reports=reports, verifier_sha256=sha(Path(__file__)), helper_sha256=sha(HELPER),
        limitations=['Corrected reference-parity-tested EventEvaluator reused',
                     'Independent postprocessing and detected/missed ID enumeration',
                     'Checkpoint inference verified at deterministic spots, not every scoring window',
                     'Verification does not establish robust generalization on a reused benchmark'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('PASSED all 864 metrics, predictions, event-ID sets and coverage records', flush=True)


if __name__ == '__main__':
    main()
