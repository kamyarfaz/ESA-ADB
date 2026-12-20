"""Independent full preparation/prediction/metric replay; inference spot checks.

No fitting or tuning. Raw alignment uses pandas; numeric features use direct
windows. Event metrics below do not call the production EventEvaluator.
"""
import argparse
import fcntl
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

import mission2_native_assessment as stage
from verify_mission2_native_calibration_v2 import prediction, replay_scores, assert_record

ROOT, RUN = stage.ROOT, stage.RUN
sha, read = stage.sha, stage.read


def raw_replay(raw, grid, end):
    raw = raw.copy()
    raw.index = pd.to_datetime(raw.index, utc=True)
    q = pd.to_datetime(grid, utc=True)
    raw = raw.loc[(raw.index >= q[0]) & (raw.index < pd.Timestamp(end, tz='UTC'))]
    finite = raw[np.isfinite(raw)]
    value = finite.reindex(q, method='ffill', tolerance=pd.Timedelta(seconds=600)).to_numpy(dtype=float)
    last = pd.Series(finite.index, index=finite.index).reindex(q, method='ffill')
    age = (q-last.array).total_seconds().to_numpy()
    age[np.isnan(age)] = np.inf
    step = 18_000_000_000
    indices = (raw.index.as_unit('ns').asi8-grid[0]+step-1)//step
    finite_indices = (finite.index.as_unit('ns').asi8-grid[0]+step-1)//step
    return dict(value=value, age_seconds=age, available=np.isfinite(value),
        raw_count=np.bincount(indices[indices < len(q)], minlength=len(q)),
        finite_count=np.bincount(finite_indices[finite_indices < len(q)], minlength=len(q)))


def feature_replay(x, age, count, norm, actual, actual_valid):
    loc, scale, constant = [np.array(norm[k]) for k in ('location', 'scale', 'constant')]
    valid = pd.Series(np.isfinite(x).all(axis=1)).rolling(64, min_periods=64).sum().eq(64).to_numpy()
    np.testing.assert_array_equal(actual_valid, valid)
    assert actual.shape == (len(x), x.shape[1]*8)
    assert np.isnan(actual[~valid]).all()
    z = (x-loc)/scale
    maximum = 0.
    for first in range(63, len(x), 8192):
        last = min(len(x), first+8192)
        windows = np.lib.stride_tricks.sliding_window_view(z[first-63:last], 64, axis=0)
        expected = np.stack((z[first:last], z[first:last]-z[first-63:last-63],
            windows.mean(axis=2), windows.std(axis=2), z[first:last]-np.median(z[first:last], axis=1)[:, None],
            np.log1p(age[first:last]), np.log1p(count[first:last]),
            constant & (x[first:last] != loc)), axis=2).reshape(last-first, -1)
        keep = valid[first:last]
        if keep.any():
            np.testing.assert_allclose(actual[first:last][keep], expected[keep], rtol=2e-5, atol=2e-5)
            maximum = max(maximum, float(np.max(np.abs(actual[first:last][keep]-expected[keep]))))
    return maximum


def preparation(run, output):
    assert not output.exists(), 'Preserve prior verification receipts'
    stage.gate(run, full=True)
    folder = run / 'assessment-prepared'
    manifest = stage.checked_json(folder / 'preparation.json')
    old = read(run / 'prepared/preparation.json')
    assert manifest['assessment_freeze_sha256'] == sha(run / 'assessment-freeze.json')
    assert manifest['original_preparation_sha256'] == sha(run / 'prepared/preparation.json')
    assert manifest['groups'] == old['groups'] and manifest['panels'] == old['panels']
    assert manifest['labels_used'] is False and manifest['new_fits'] == 0
    assert manifest['start'] == '2001-10-01' and manifest['end_exclusive'] == '2003-07-01'
    grid = pd.date_range('2001-10-01', '2003-07-01', freq='18s', inclusive='left', tz='UTC').asi8
    np.testing.assert_array_equal(np.load(folder / 'times.npy'), grid)
    for channels in manifest['groups'].values():
        for ch in channels:
            raw = pd.read_pickle(ROOT / 'data/ESA-Mission2/channels' / (ch+'.zip')).iloc[:, 0]
            arrays = raw_replay(raw, grid, '2003-07-01')
            for name, value in arrays.items():
                np.testing.assert_array_equal(np.load(folder / ch / (name+'.npy'), mmap_mode='r'), value,
                    err_msg=ch+'/'+name)
            print('assessment independent raw replay', ch, flush=True)
            del raw, arrays
    records = []
    for group, channels in manifest['groups'].items():
        norm_path = run / 'prepared' / f'group_{group}_normalization.json'
        assert manifest['normalization'][group] == sha(norm_path)
        norm = read(norm_path)
        assert norm['channels'] == channels
        x = np.column_stack([np.load(folder / ch / 'value.npy') for ch in channels])
        age = np.column_stack([np.load(folder / ch / 'age_seconds.npy') for ch in channels])
        count = np.column_stack([np.load(folder / ch / 'raw_count.npy') for ch in channels])
        actual = np.load(folder / f'group_{group}_features.npy', mmap_mode='r')
        valid = np.load(folder / f'group_{group}_valid.npy')
        maximum = feature_replay(x, age, count, norm, actual, valid)
        records.append(dict(group=group, rows=len(x), channels=channels,
            feature_entries=int(actual.size), max_feature_absolute_error=maximum, available=int(valid.sum())))
        print('assessment independent full feature replay', group, flush=True)
        del x, age, count, actual, valid
    assert len(records) == 13
    stage.write_json(output, dict(passed=True, time=stage.now(), records=records,
        raw_value_cells=len(grid)*47, feature_entries=sum(r['feature_entries'] for r in records),
        preparation_sha256=sha(folder / 'preparation.json'), verifier_sha256=sha(__file__),
        assessment_freeze_sha256=sha(run / 'assessment-freeze.json'), new_fits=0, labels_used=False))


def union(intervals):
    result = []
    for left, right in sorted(intervals):
        if result and left <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], right))
        else:
            result.append((left, right))
    return result


def independent_metrics(times, pred, coverage, annotations, categories, scope):
    """Unique-ID, neutral annotation and duration penalties from interval lists."""
    assert len(times) == len(pred) == len(coverage) and len(times) >= 2
    assert np.isin(pred, [0, 1]).all() and (np.diff(times) > 0).all()
    start, end = int(times[0]), int(times[-1])
    all_intervals, by_id = [], {}
    reference = {f'channel_{n}' for n in range(18, 29)}
    assert scope in ('whole_system', 'reference')
    for row in annotations.itertuples():
        a, b = pd.Timestamp(row.StartTime).value, pd.Timestamp(row.EndTime).value
        if b < start or a > end:
            continue
        a, b = max(a, start), min(b, end)
        all_intervals.append((a, b))
        if row.Category in categories and (scope == 'whole_system' or row.Channel in reference):
            by_id.setdefault(str(row.ID), []).append((a, b))
    all_intervals = union(all_intervals)
    by_id = {key: union(value) for key, value in by_id.items()}
    change = np.diff(np.r_[False, np.asarray(pred, bool), False].astype(np.int8))
    begins, ends = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    alarms = [(int(times[a]), int(times[min(b, len(times)-1)]), b == len(times)) for a, b in zip(begins, ends)]
    detected, redundant, matched = [], 0, set()
    def hits(alarm, interval):
        a, b, closed = alarm
        lo, hi = interval
        return a <= hi and (b > lo or (b == lo and closed))
    for key, intervals in by_id.items():
        found = False
        for interval in intervals:
            hit = {i for i, alarm in enumerate(alarms) if hits(alarm, interval)}
            redundant += max(0, len(hit)-1)
            matched.update(hit)
            found |= bool(hit)
        if found:
            detected.append(key)
    touches = {i for i, alarm in enumerate(alarms) if any(hits(alarm, v) for v in all_intervals)}
    fp = len(set(range(len(alarms)))-matched-touches)
    nominal = end-start-sum(b-a for a, b in all_intervals)
    alarm_ns = sum(b-a for a, b, _ in alarms)
    overlap = sum(max(0, min(b, hi)-max(a, lo)) for a, b, _ in alarms for lo, hi in all_intervals)
    fp_ns = max(0, alarm_ns-overlap)
    tnr = 1-fp_ns/nominal if nominal else 1.
    tp, fn = len(detected), len(by_id)-len(detected)
    precision = tp/max(tp+fp, 1)*tnr
    recall = tp/max(tp+fn, 1)
    denominator = .25*precision+recall
    spans = np.diff(times).astype(float)/1e9
    result = dict(EW_precision=precision, EW_recall=recall, TPe=tp, FPe=fp, FNe=fn,
        num_true_events=len(by_id), num_pred_events=len(alarms), alarming_precision=tp/max(tp+redundant, 1),
        nominal_seconds=nominal/1e9, false_positive_seconds=fp_ns/1e9,
        nominal_false_alarm_rate=1-tnr, false_alarms_per_day=fp/((end-start)/1e9/86400),
        metric_version='esa-ew-id-duration-v1', period_seconds=(end-start)/1e9,
        score_coverage_fraction=float(np.mean(coverage > 0)), score_coverage_seconds=float(spans[coverage[:-1] > 0].sum()),
        alarm_seconds=alarm_ns/1e9)
    result['EW_F_0.50'] = 1.25*precision*recall/denominator if denominator else 0.
    return result, dict(detected=sorted(detected), missed=sorted(set(by_id)-set(detected)))


def results(run, output):
    assert not output.exists(), 'Preserve prior verification receipts'
    stage.gate(run, full=True)
    prep = stage.preparation_gate(run)
    folder = run / 'assessment-report'
    report = stage.checked_json(folder / 'complete.json')
    assert report['assessment_freeze_sha256'] == sha(run / 'assessment-freeze.json')
    metrics, identities = read(folder / 'metrics.json'), read(folder / 'event-ids.json')
    assert len(metrics) == len(identities) == report['metric_records'] == 280
    def key(row):
        return tuple(row[k] for k in ('job', 'split', 'period', 'scope', 'event_definition'))
    metric_map, id_map = {key(r): r for r in metrics}, {key(r): r for r in identities}
    assert len(metric_map) == len(id_map) == 280 and metric_map.keys() == id_map.keys()
    jobs = read(run / 'freeze.json')['jobs']
    labels = pd.read_csv(ROOT / 'data/ESA-Mission2/labels.csv').merge(
        pd.read_csv(ROOT / 'data/ESA-Mission2/anomaly_types.csv'), on='ID', validate='many_to_one')
    for name in ('StartTime', 'EndTime'):
        labels[name] = pd.to_datetime(labels[name], utc=True)
    count, components = 0, []
    for job in jobs:
        score_folder = run / 'assessment-scores' / job['name']
        record = stage.checked_json(score_folder / 'complete.json')
        assert report['score_receipts'][job['name']] == sha(score_folder / 'complete.json')
        assert record['selection_sha256'] == sha(run / 'runs' / job['name'] / 'selected.json')
        assert record['preparation_sha256'] == sha(run / 'assessment-prepared/preparation.json')
        for split in ('calibration', 'assessment'):
            times = np.load(run / ('prepared/calibration/times.npy' if split == 'calibration' else 'assessment-prepared/times.npy'))
            selected = read(run / 'runs' / job['name'] / 'selected.json')
            if split == 'assessment':
                spots = np.unique(np.r_[np.arange(65), np.linspace(0, len(times)-1, 33, dtype=int),
                    np.searchsorted(times, pd.date_range('2001-10-01', '2003-06-01', freq='MS', tz='UTC').asi8)])
                groups = []
                for group in prep['panels'][job['panel']]:
                    child = score_folder / f'group_{group}'
                    checked = stage.checked_json(child / 'complete.json')
                    model_path = run / 'runs' / job['name'] / f'group_{group}/model.pkl'
                    assert checked['model_sha256'] == sha(model_path)
                    assert checked['preparation_sha256'] == sha(run / 'assessment-prepared/preparation.json')
                    with model_path.open('rb') as handle:
                        model = pickle.load(handle)
                    x = np.load(run / 'assessment-prepared' / f'group_{group}_features.npy', mmap_mode='r')
                    actual = np.load(child / 'scores.npy', mmap_mode='r')
                    np.testing.assert_allclose(actual[spots], replay_scores(model, x[spots]), rtol=2e-5, atol=1e-6)
                    np.testing.assert_array_equal(np.isfinite(actual), np.load(run / 'assessment-prepared' / f'group_{group}_valid.npy'))
                    groups.append(actual)
                    components.append(dict(job=job['name'], group=group, inference_spots=len(spots)))
                matrix = np.asarray(groups)
                finite = np.isfinite(matrix)
                expected = np.where(finite, matrix, -np.inf).max(axis=0)
                expected[~finite.any(axis=0)] = np.nan
                scores, coverage = np.load(score_folder / 'scores.npy'), np.load(score_folder / 'coverage.npy')
                np.testing.assert_array_equal(scores, expected)
                np.testing.assert_array_equal(coverage, finite.sum(axis=0))
                del groups, matrix, finite, expected, model, x, actual
            else:
                source = run / 'runs' / job['name']
                scores = np.load(source / 'calibration_scores.npy')
                coverage = np.load(source / 'calibration_coverage.npy')
            pred = prediction(scores, selected['threshold'], selected['persistence'])
            np.testing.assert_array_equal(np.load(folder / (job['name']+'_'+split+'_prediction.npy')), pred)
            if split == 'assessment':
                np.testing.assert_array_equal(np.load(score_folder / 'prediction.npy'), pred)
            periods = [('pooled', np.ones(len(times), bool))]
            if split == 'assessment':
                years = pd.to_datetime(times, utc=True).year
                periods += [(str(y), np.asarray(years == y)) for y in (2001, 2002, 2003)]
            for period, mask in periods:
                for scope in ('whole_system', 'reference'):
                    for definition, categories in [('anomaly_only', ('Anomaly',)), ('all_events', ('Anomaly', 'Rare Event'))]:
                        metadata = dict(job=job['name'], panel=job['panel'], method=job['method'], seed=job['seed'],
                            split=split, period=period, scope=scope, event_definition=definition)
                        expected, ids = independent_metrics(times[mask], pred[mask], coverage[mask], labels, categories, scope)
                        assert_record(metric_map[key(metadata)], dict(**metadata, threshold=selected['threshold'], persistence=selected['persistence'], **expected))
                        assert id_map[key(metadata)] == dict(**metadata, **ids)
                        count += 1
            print('independently verified assessment', job['name'], flush=True)
    assert count == 280 and len(components) == 112
    stage.write_json(output, dict(passed=True, time=stage.now(), verifier_sha256=sha(__file__),
        report_receipt_sha256=sha(folder / 'complete.json'), assessment_freeze_sha256=sha(run / 'assessment-freeze.json'),
        preparation_audit_sha256=sha(run / 'assessment-preparation-verification.json'),
        metric_records=count, event_id_records=count, predictions_fully_replayed=True,
        inference='predetermined spots only; group aggregation checked at every timestamp', components=components, new_fits=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['preparation', 'results'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with (RUN / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        globals()[args.stage](RUN, args.output)
