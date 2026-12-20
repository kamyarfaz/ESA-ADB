"""Gated assessment of the frozen Mission2 models; never fits or calibrates.

Separate implementation record; the original frozen runner/source is unchanged.
Stages: freeze, prepare, score, report. Independent preparation verification is
required between prepare and score. Every stage uses the original worker lock.
"""
import argparse
import fcntl
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# The standalone auditor installs ROOT once. Inserting it here as well exposes
# duplicate local distribution metadata to the unchanged runtime freeze guard.
from verify_mission2_native_calibration_v2 import joint_gate
from esa_thesis.mission2_features import observation_features, group_window_features
from esa_thesis.mission2_native import combine_scores, predict
from esa_thesis.mission2_native_preparation import sha, write_json, REFERENCE
from esa_thesis.mission2_native_runner import verify_freeze, checked_json, runtime
from esa_thesis.evaluation.esa import EventEvaluator

RUN = ROOT / 'results_longrun/mission2_native_20261218_v1'
START, END = '2001-10-01', '2003-07-01'
SOURCES = ('scripts/research/mission2_native_assessment.py',
           'scripts/research/verify_mission2_native_assessment.py',
           'scripts/research/test_mission2_native_assessment.py',
           'scripts/research/verify_mission2_native_calibration.py',
           'scripts/research/verify_mission2_native_calibration_v2.py',
           'scripts/research/test_mission2_native_calibration_verifier_v2.py',
           'scripts/research/esa-mission2-native-assessment.service')


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def calibration_gate(run, audit_path):
    frozen, joint = joint_gate(run)
    audit = read(audit_path)
    assert audit['passed'] is True and audit['collections'] == 14 and audit['group_components'] == 112
    assert audit['freeze_sha256'] == sha(run / 'freeze.json')
    assert audit['joint_selection_sha256'] == sha(run / 'joint-selections.json')
    assert audit['preparation_audit_sha256'] == sha(run / 'preparation-verification.json')
    assert audit['verifier_sha256'] == sha(ROOT / 'scripts/research/verify_mission2_native_calibration_v2.py')
    assert audit['numerical_sensitivity_diagnostic_sha256'] == sha(run / 'calibration-normalization-diagnostic-20261219.json')
    assert audit['assessment_accessed'] is False and audit['new_fits'] == 0
    return frozen, joint


def freeze(run, calibration_audit, tests):
    target = run / 'assessment-freeze.json'
    if target.exists():
        raise FileExistsError('Retain the assessment implementation freeze')
    verify_freeze(full=True)
    calibration_gate(run, calibration_audit)
    test_record = read(tests)
    assert test_record['passed'] is True
    source = {name: sha(ROOT / name) for name in SOURCES}
    assert test_record['source'] == source
    snapshot = run / 'assessment-frozen-source'
    if snapshot.exists():
        raise FileExistsError('Retain the assessment source snapshot')
    snapshot.mkdir()
    for name in SOURCES:
        copy = snapshot / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes((ROOT / name).read_bytes())
        assert sha(copy) == source[name]
    (snapshot / 'tests.json').write_bytes(tests.read_bytes())
    (snapshot / 'calibration-audit.json').write_bytes(calibration_audit.read_bytes())
    for name in ('calibration-verification-failure01.json', 'calibration-normalization-diagnostic-20261219.json'):
        (snapshot / name).write_bytes((run / name).read_bytes())
    write_json(snapshot / 'manifest.json', dict(source=source, tests_sha256=sha(tests),
        calibration_audit_sha256=sha(calibration_audit)))
    write_json(target, dict(created_at=now(), source=source, runtime=runtime(),
        source_snapshot_sha256=sha(snapshot / 'manifest.json'),
        calibration_audit=str(calibration_audit.resolve()), calibration_audit_sha256=sha(calibration_audit),
        tests=str(tests.resolve()), tests_sha256=sha(tests),
        original_freeze_sha256=sha(run / 'freeze.json'),
        retained_diagnostics={name: sha(run / name) for name in
            ('calibration-verification-failure01.json', 'calibration-normalization-diagnostic-20261219.json')},
        joint_selection_sha256=sha(run / 'joint-selections.json'),
        start=START, end_exclusive=END, step_ns=18_000_000_000,
        max_age_ns=600_000_000_000, window=64, new_fits=0,
        expected_metric_records=280))


def gate(run, full=False):
    record = read(run / 'assessment-freeze.json')
    verify_freeze(full=full)
    assert record['original_freeze_sha256'] == sha(run / 'freeze.json')
    assert record['joint_selection_sha256'] == sha(run / 'joint-selections.json')
    assert json.loads(json.dumps(runtime())) == record['runtime']
    for name, digest in record['source'].items():
        assert sha(ROOT / name) == digest, name
        assert sha(run / 'assessment-frozen-source' / name) == digest, name
    assert sha(run / 'assessment-frozen-source/manifest.json') == record['source_snapshot_sha256']
    for name, digest in record['retained_diagnostics'].items():
        assert sha(run / name) == digest and sha(run / 'assessment-frozen-source' / name) == digest
    assert sha(record['tests']) == record['tests_sha256']
    assert sha(record['calibration_audit']) == record['calibration_audit_sha256']
    calibration_gate(run, Path(record['calibration_audit']))
    assert (record['start'], record['end_exclusive'], record['window']) == (START, END, 64)
    assert record['step_ns'] == 18_000_000_000 and record['max_age_ns'] == 600_000_000_000
    return record


def prepare(run):
    record = gate(run, full=True)  # Before opening any assessment observation.
    folder = run / 'assessment-prepared'
    if folder.exists():
        raise FileExistsError('Retain previous preparation attempts; do not overwrite')
    folder.mkdir()
    old = run / 'prepared'
    prep = read(old / 'preparation.json')
    grid = pd.date_range(START, END, freq='18s', inclusive='left', tz='UTC').asi8
    np.save(folder / 'times.npy', grid)
    for channel in [c for channels in prep['groups'].values() for c in channels]:
        raw_path = ROOT / 'data/ESA-Mission2/channels' / (channel + '.zip')
        before = raw_path.stat()
        raw = pd.read_pickle(raw_path)
        dates = pd.to_datetime(raw.index, utc=True)
        mask = (dates >= pd.Timestamp(START, tz='UTC')) & (dates < pd.Timestamp(END, tz='UTC'))
        arrays = observation_features(dates[mask].as_unit('ns').asi8,
            raw.iloc[:, 0].to_numpy(dtype=float)[mask], grid,
            bin_width_ns=record['step_ns'], max_age_ns=record['max_age_ns'])
        child = folder / channel
        child.mkdir()
        for key, value in arrays.items():
            np.save(child / (key + '.npy'), value)
        after = raw_path.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        print('assessment prepared', channel, flush=True)
        del raw, dates, arrays
    groups = []
    normalization = {}
    for group, channels in prep['groups'].items():
        norm_path = old / f'group_{group}_normalization.json'
        norm = read(norm_path)
        assert norm['channels'] == channels
        normalization[group] = sha(norm_path)
        x = np.column_stack([np.load(folder / ch / 'value.npy') for ch in channels])
        ages = np.column_stack([np.load(folder / ch / 'age_seconds.npy') for ch in channels])
        counts = np.column_stack([np.load(folder / ch / 'raw_count.npy') for ch in channels])
        features, valid = group_window_features(x, ages, counts,
            np.array(norm['location']), np.array(norm['scale']), np.array(norm['constant']), 64)
        np.save(folder / f'group_{group}_features.npy', features)
        np.save(folder / f'group_{group}_valid.npy', valid)
        groups.append(dict(group=group, rows=len(grid), available=int(valid.sum())))
        print('assessment features', group, int(valid.sum()), flush=True)
        del x, ages, counts, features, valid
    files = {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
    write_json(folder / 'preparation.json', dict(created_at=now(), files=files,
        groups=prep['groups'], panels=prep['panels'], normalization=normalization, records=groups,
        assessment_freeze_sha256=sha(run / 'assessment-freeze.json'),
        original_preparation_sha256=sha(old / 'preparation.json'),
        start=START, end_exclusive=END, new_fits=0, labels_used=False))


def preparation_gate(run):
    prep = checked_json(run / 'assessment-prepared/preparation.json')
    assert prep['assessment_freeze_sha256'] == sha(run / 'assessment-freeze.json')
    audit = read(run / 'assessment-preparation-verification.json')
    assert audit['passed'] is True and audit['new_fits'] == 0
    assert audit['preparation_sha256'] == sha(run / 'assessment-prepared/preparation.json')
    assert audit['verifier_sha256'] == sha(ROOT / SOURCES[1])
    assert len(audit['records']) == 13
    return prep


def complete(folder, names, **extra):
    write_json(folder / 'complete.json', dict(created_at=now(),
        files={str(n): sha(folder / n) for n in names}, **extra))


def preserve_unfinished(folder):
    files = [p for p in folder.iterdir() if p.is_file()]
    if files:
        archive = folder / ('incomplete_' + str(time.time_ns()))
        archive.mkdir()
        for path in files:
            path.rename(archive / path.name)


def score(run):
    gate(run, full=True)
    prep = preparation_gate(run)
    frozen = read(run / 'freeze.json')
    for job in frozen['jobs']:
        folder = run / 'assessment-scores' / job['name']
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / 'complete.json').exists():
            receipt = checked_json(folder / 'complete.json')
            assert receipt['selection_sha256'] == sha(run / 'runs' / job['name'] / 'selected.json')
            assert receipt['preparation_sha256'] == sha(run / 'assessment-prepared/preparation.json')
            continue
        preserve_unfinished(folder)
        group_scores, artifacts = [], []
        for group in prep['panels'][job['panel']]:
            child = folder / f'group_{group}'
            child.mkdir(exist_ok=True)
            model_path = run / 'runs' / job['name'] / f'group_{group}/model.pkl'
            if (child / 'complete.json').exists():
                receipt = checked_json(child / 'complete.json')
                assert receipt['model_sha256'] == sha(model_path)
                assert receipt['preparation_sha256'] == sha(run / 'assessment-prepared/preparation.json')
            else:
                preserve_unfinished(child)
                with model_path.open('rb') as handle:
                    model = pickle.load(handle)
                values = np.load(run / 'assessment-prepared' / f'group_{group}_features.npy', mmap_mode='r')
                tic = time.monotonic()
                scores = model.score(values)
                np.save(child / 'scores.npy', scores)
                complete(child, ['scores.npy'], model_sha256=sha(model_path), score_seconds=time.monotonic()-tic,
                    preparation_sha256=sha(run / 'assessment-prepared/preparation.json'))
                print('assessment scored', job['name'], group, flush=True)
                del values, scores, model
            group_scores.append(np.load(child / 'scores.npy'))
            artifacts.extend([f'group_{group}/scores.npy', f'group_{group}/complete.json'])
        scores, coverage = combine_scores(group_scores)
        selected = read(run / 'runs' / job['name'] / 'selected.json')
        prediction = predict(scores, selected['threshold'], selected['persistence'])
        for name, value in [('scores', scores), ('coverage', coverage), ('prediction', prediction)]:
            np.save(folder / (name + '.npy'), value)
        complete(folder, artifacts + ['scores.npy', 'coverage.npy', 'prediction.npy'], job=job,
            selection_sha256=sha(run / 'runs' / job['name'] / 'selected.json'),
            preparation_sha256=sha(run / 'assessment-prepared/preparation.json'))
        print('assessment collection complete', job['name'], flush=True)


def scoped_annotations(labels, scope):
    result = labels.copy()
    if scope == 'reference':
        result.loc[~result.Channel.isin(REFERENCE), 'Category'] = 'Out of scope'
    elif scope != 'whole_system':
        raise ValueError('Unknown scope')
    return result


def record_metrics(times, pred, coverage, labels, categories):
    evaluator = EventEvaluator(times, labels, categories)
    metric = evaluator.score(pred)
    starts, ends, closed = evaluator.prediction_intervals(pred)
    detected = sorted(name for name, intervals in evaluator.by_id.items()
        if any(evaluator._overlaps(starts, ends, closed, lo, hi).any() for lo, hi in intervals))
    ids = dict(detected=detected, missed=sorted(set(evaluator.by_id)-set(detected)))
    spans = np.diff(times).astype(np.float64) / 1e9
    metric.update(period_seconds=float(spans.sum()), score_coverage_fraction=float(np.mean(coverage > 0)),
        score_coverage_seconds=float(spans[coverage[:-1] > 0].sum()),
        alarm_seconds=float((ends-starts).sum()/1e9))
    assert metric['TPe'] == len(ids['detected']) and metric['FNe'] == len(ids['missed'])
    return metric, ids


def report(run):
    gate(run, full=True)
    preparation_gate(run)
    folder = run / 'assessment-report'
    if folder.exists():
        raise FileExistsError('Retain all report attempts')
    # Check every score receipt before opening assessment annotations.
    jobs = read(run / 'freeze.json')['jobs']
    for job in jobs:
        checked_json(run / 'assessment-scores' / job['name'] / 'complete.json')
    folder.mkdir()
    data = ROOT / 'data/ESA-Mission2'
    labels = pd.read_csv(data / 'labels.csv').merge(pd.read_csv(data / 'anomaly_types.csv'), on='ID', validate='many_to_one')
    for key in ('StartTime', 'EndTime'):
        labels[key] = pd.to_datetime(labels[key], utc=True)
    metrics, identities, files = [], [], []
    for job in jobs:
        selected = read(run / 'runs' / job['name'] / 'selected.json')
        for split in ('calibration', 'assessment'):
            time_path = run / ('prepared/calibration/times.npy' if split == 'calibration' else 'assessment-prepared/times.npy')
            times = np.load(time_path)
            scores_path = run / ('runs' if split == 'calibration' else 'assessment-scores') / job['name']
            prefix = 'calibration_' if split == 'calibration' else ''
            scores = np.load(scores_path / (prefix + 'scores.npy'))
            coverage = np.load(scores_path / (prefix + 'coverage.npy'))
            pred = predict(scores, selected['threshold'], selected['persistence'])
            pred_file = job['name'] + '_' + split + '_prediction.npy'
            np.save(folder / pred_file, pred)
            files.append(pred_file)
            periods = [('pooled', np.ones(len(times), bool))]
            if split == 'assessment':
                years = pd.to_datetime(times, utc=True).year
                periods += [(str(y), np.asarray(years == y)) for y in (2001, 2002, 2003)]
            for period, mask in periods:
                for scope in ('whole_system', 'reference'):
                    scoped = scoped_annotations(labels, scope)
                    for definition, categories in [('anomaly_only', ('Anomaly',)), ('all_events', ('Anomaly', 'Rare Event'))]:
                        key = dict(job=job['name'], panel=job['panel'], method=job['method'], seed=job['seed'],
                            split=split, period=period, scope=scope, event_definition=definition)
                        metric, ids = record_metrics(times[mask], pred[mask], coverage[mask], scoped, categories)
                        metrics.append(dict(**key, threshold=selected['threshold'], persistence=selected['persistence'], **metric))
                        identities.append(dict(**key, **ids))
    assert len(metrics) == len(identities) == 280
    write_json(folder / 'metrics.json', metrics)
    write_json(folder / 'event-ids.json', identities)
    score_receipts = {job['name']: sha(run / 'assessment-scores' / job['name'] / 'complete.json') for job in jobs}
    complete(folder, files + ['metrics.json', 'event-ids.json'],
        status='not_yet_independently_verified', score_receipts=score_receipts,
        assessment_freeze_sha256=sha(run / 'assessment-freeze.json'), new_fits=0, metric_records=280)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', 'prepare', 'score', 'report'])
    parser.add_argument('--calibration-audit', type=Path)
    parser.add_argument('--tests', type=Path)
    args = parser.parse_args()
    with (RUN / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.stage == 'freeze':
                freeze(RUN, args.calibration_audit, args.tests)
            else:
                globals()[args.stage](RUN)
        except Exception as exc:
            with (RUN / 'assessment-failures.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(time=now(), stage=args.stage, type=type(exc).__name__, message=str(exc)))+'\n')
            raise


if __name__ == '__main__':
    main()
