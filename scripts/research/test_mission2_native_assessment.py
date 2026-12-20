"""Synthetic assessment checks; never read actual experiment observations."""
import copy
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

import mission2_native_assessment as stage
import verify_mission2_native_assessment as audit
from esa_thesis.mission2_features import observation_features, group_window_features
from esa_thesis.mission2_native import GroupDetector


class AssessmentTests(unittest.TestCase):
    def test_assessment_freeze_preserves_exact_source_and_rejects_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ('freeze.json', 'joint-selections.json', 'audit.json',
                         'calibration-verification-failure01.json', 'calibration-normalization-diagnostic-20261219.json'):
                (run/name).write_text('{}')
            sources = {name: stage.sha(stage.ROOT/name) for name in stage.SOURCES}
            stage.write_json(run/'tests.json', dict(passed=True, source=sources))
            with patch.object(stage, 'verify_freeze'), patch.object(stage, 'calibration_gate'), \
                 patch.object(stage, 'runtime', return_value={}):
                stage.freeze(run, run/'audit.json', run/'tests.json')
                record = stage.read(run/'assessment-freeze.json')
                self.assertEqual(record['source'], sources)
                for name, digest in sources.items():
                    self.assertEqual(stage.sha(run/'assessment-frozen-source'/name), digest)
                with self.assertRaises(FileExistsError):
                    stage.freeze(run, run/'audit.json', run/'tests.json')

    def test_preparation_refuses_before_raw_access_without_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            with patch.object(stage.pd, 'read_pickle', side_effect=AssertionError('raw opened')) as loader:
                with self.assertRaises(FileNotFoundError):
                    stage.prepare(run)
                loader.assert_not_called()
            self.assertFalse((run/'assessment-prepared').exists())
            with patch.object(stage, 'gate', return_value={}), \
                 patch.object(stage.pickle, 'load', side_effect=AssertionError('model opened')) as loader:
                with self.assertRaises(FileNotFoundError):
                    stage.score(run)
                loader.assert_not_called()

    def test_calibration_audit_hash_and_pass_status_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ('freeze.json', 'joint-selections.json', 'preparation-verification.json',
                         'calibration-normalization-diagnostic-20261219.json'):
                (run/name).write_text('{}')
            value = dict(passed=True, collections=14, group_components=112, assessment_accessed=False, new_fits=0,
                freeze_sha256=stage.sha(run/'freeze.json'), joint_selection_sha256=stage.sha(run/'joint-selections.json'),
                preparation_audit_sha256=stage.sha(run/'preparation-verification.json'),
                verifier_sha256=stage.sha(stage.ROOT/'scripts/research/verify_mission2_native_calibration_v2.py'),
                numerical_sensitivity_diagnostic_sha256=stage.sha(run/'calibration-normalization-diagnostic-20261219.json'))
            output = run/'audit.json'
            with patch.object(stage, 'joint_gate', return_value=({}, {})):
                stage.write_json(output, value)
                stage.calibration_gate(run, output)
                for key, wrong in [('passed', False), ('collections', 13), ('group_components', 111),
                                   ('new_fits', 1), ('assessment_accessed', True), ('freeze_sha256', 'wrong'),
                                   ('joint_selection_sha256', 'wrong'), ('verifier_sha256', 'wrong')]:
                    stage.write_json(output, dict(value, **{key: wrong}))
                    with self.assertRaises(AssertionError, msg=key):
                        stage.calibration_gate(run, output)

    def test_scoring_service_has_no_fit_or_restart_path(self):
        unit = (stage.ROOT/'scripts/research/esa-mission2-native-assessment.service').read_text()
        self.assertIn('ExecStart=/home/k_faz/miniforge3/envs/esa-thesis/bin/python scripts/research/mission2_native_assessment.py score\n', unit)
        self.assertIn('Restart=no\n', unit)
        self.assertIn('MemoryMax=12G\n', unit)
        self.assertIn('MemorySwapMax=0\n', unit)
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            self.assertIn('Environment='+name+'=2\n', unit)

    def test_imports_do_not_duplicate_local_distribution_inventory(self):
        names = [name for name, version in stage.runtime()['packages']]
        self.assertEqual(names.count('timeeval'), 1)

    def test_raw_alignment_no_history_borrow_staleness_and_nonfinite_observations(self):
        start = pd.Timestamp('2001-10-01', tz='UTC').value
        grid = start+np.arange(100, dtype=np.int64)*18_000_000_000
        offsets = np.array([-1, 0, 5, 18, 19, 800, 801, 1500], np.int64)*1_000_000_000
        values = np.array([999., 1., np.nan, 2., np.inf, 3., 4., 5.])
        raw = pd.Series(values, index=pd.to_datetime(start+offsets, utc=True))
        expected = audit.raw_replay(raw, grid, '2001-10-02')
        keep = offsets >= 0
        actual = observation_features(start+offsets[keep], values[keep], grid,
            bin_width_ns=18_000_000_000, max_age_ns=600_000_000_000)
        for name in actual:
            np.testing.assert_array_equal(actual[name], expected[name])
        self.assertEqual(expected['raw_count'][0], 1)
        self.assertTrue(np.isnan(expected['value'][40]))
        raw = raw.iloc[2:]
        self.assertTrue(np.isnan(audit.raw_replay(raw, grid, '2001-10-02')['value'][0]))

    def test_full_numeric_feature_replay_detects_corruption_and_boundary_errors(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(300, 3))*[1e-12, 2., 1.]
        x[:, 2] = 4.
        x[200:, 2] = 5.
        x[110, 0] = np.nan
        norm = dict(location=[0., 0., 4.], scale=[1e-12, 2., 4.], constant=[False, False, True])
        ages = rng.uniform(0, 599, x.shape)
        counts = rng.integers(0, 4, x.shape)
        feat, valid = group_window_features(x, ages, counts, *[np.array(norm[k]) for k in ('location', 'scale', 'constant')])
        audit.feature_replay(x, ages, counts, norm, feat, valid)
        self.assertFalse(valid[:63].any())
        changed = feat.copy(); changed[80, 3] += .2
        with self.assertRaises(AssertionError):
            audit.feature_replay(x, ages, counts, norm, changed, valid)
        changed = valid.copy(); changed[62] = True
        with self.assertRaises(AssertionError):
            audit.feature_replay(x, ages, counts, norm, feat, changed)

    def test_metrics_and_ids_independent_parity_scopes_neutrality_and_endpoints(self):
        times = pd.to_datetime(np.arange(51), unit='s', utc=True).asi8
        labels = pd.DataFrame(dict(ID=['a', 'a', 'a', 'r', 'gap', 'last', 'outside'],
            Channel=['channel_18', 'channel_19', 'channel_1', 'channel_18', 'channel_2', 'channel_28', 'channel_2'],
            StartTime=pd.to_datetime([3, 5, 11, 20, 33, 50, 41], unit='s', utc=True),
            EndTime=pd.to_datetime([5, 7, 13, 23, 36, 50, 43], unit='s', utc=True),
            Category=['Anomaly', 'Anomaly', 'Anomaly', 'Rare Event', 'Communication Gap', 'Anomaly', 'Anomaly']))
        for seed in range(24):
            rng = np.random.default_rng(seed)
            pred = (rng.random(len(times)) < .2).astype(np.uint8)
            if seed == 0: pred[:] = 0
            if seed == 1: pred[:] = 1
            if seed == 2: pred[:] = 0; pred[-1] = 1
            coverage = rng.integers(0, 4, len(times))
            for scope in ('whole_system', 'reference'):
                for categories in (('Anomaly',), ('Anomaly', 'Rare Event')):
                    actual, ids = stage.record_metrics(times, pred, coverage, stage.scoped_annotations(labels, scope), categories)
                    expected, wanted_ids = audit.independent_metrics(times, pred, coverage, labels, categories, scope)
                    audit.assert_record(actual, expected)
                    self.assertEqual(ids, wanted_ids)
        pred = np.zeros(51, np.uint8); pred[41] = 1
        metric, ids = audit.independent_metrics(times, pred, np.ones(51), labels, ('Anomaly',), 'reference')
        self.assertEqual(metric['FPe'], 0)
        self.assertEqual(metric['false_positive_seconds'], 0)
        self.assertNotIn('outside', ids['missed'])

    def test_global_persistence_and_annual_slicing_no_retune_or_reset(self):
        times = pd.date_range('2001-12-31T23:59:24', periods=7, freq='18s', tz='UTC').asi8
        scores = np.full(7, 4.)
        prediction = stage.predict(scores, 3., 3)
        np.testing.assert_array_equal(prediction, [0, 0, 1, 1, 1, 1, 1])
        keep = pd.to_datetime(times, utc=True).year == 2002
        self.assertEqual(prediction[keep][0], 1)
        np.testing.assert_array_equal(stage.predict(scores, None, 1), np.zeros(7))

    def test_assessment_scores_reuse_models_without_fit_and_resume_integrity(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(600, 16)).astype(np.float32); train[:, 7::8] = 0
        query = train[:140].copy(); query[:64] = np.nan; query[80, 7] = 1
        for method in ('robust', 'iforest', 'regime'):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp); model_folder = run/'runs/example/group_1'; model_folder.mkdir(parents=True)
                model = GroupDetector(method, None if method == 'robust' else 42).fit(train)
                model_path = model_folder/'model.pkl'
                model_path.write_bytes(pickle.dumps(model)); digest = stage.sha(model_path)
                stage.write_json(run/'runs/example/selected.json', dict(threshold=1., persistence=3))
                prep = run/'assessment-prepared'; prep.mkdir()
                stage.write_json(prep/'preparation.json', {})
                np.save(prep/'group_1_features.npy', query)
                stage.write_json(run/'freeze.json', dict(jobs=[dict(name='example', panel='reference', method=method, seed=42)]))
                with patch.object(stage, 'gate', return_value={}), \
                     patch.object(stage, 'preparation_gate', return_value=dict(panels=dict(reference=['1']))), \
                     patch.object(GroupDetector, 'fit', side_effect=AssertionError('assessment refit')):
                    stage.score(run)
                    score_path = run/'assessment-scores/example/scores.npy'
                    expected = audit.replay_scores(model, query)
                    np.testing.assert_allclose(np.load(score_path), expected, rtol=2e-5, atol=1e-6)
                    self.assertEqual(stage.sha(model_path), digest)
                    receipt_path = run/'assessment-scores/example/complete.json'
                    receipt_digest = stage.sha(receipt_path)
                    with patch.object(GroupDetector, 'score', side_effect=AssertionError('unneeded rescore')):
                        stage.score(run)
                    self.assertEqual(stage.sha(receipt_path), receipt_digest)
                    damaged = np.load(score_path); damaged[90] += 1
                    np.save(score_path, damaged)
                    with self.assertRaises(ValueError):
                        stage.score(run)

    def test_report_produces_all_280_records_and_preserves_every_seed(self):
        from verify_mission2_native_calibration_v2 import job_names
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            jobs = []
            for name in job_names():
                panel, method, seed = name.split('_')
                jobs.append(dict(name=name, panel=panel, method=method, seed=None if seed == 'det' else int(seed)))
            stage.write_json(run/'freeze.json', dict(jobs=jobs))
            stage.write_json(run/'assessment-freeze.json', {})
            cal = pd.date_range('2001-01-01', periods=20, freq='D', tz='UTC').asi8
            assessment = pd.date_range('2001-10-01', '2003-06-30', freq='7D', tz='UTC').asi8
            (run/'prepared/calibration').mkdir(parents=True)
            (run/'assessment-prepared').mkdir()
            np.save(run/'prepared/calibration/times.npy', cal)
            np.save(run/'assessment-prepared/times.npy', assessment)
            for job in jobs:
                source = run/'runs'/job['name']; source.mkdir(parents=True)
                target = run/'assessment-scores'/job['name']; target.mkdir(parents=True)
                stage.write_json(source/'selected.json', dict(threshold=1., persistence=3))
                for folder, prefix, times in [(source, 'calibration_', cal), (target, '', assessment)]:
                    np.save(folder/(prefix+'scores.npy'), np.tile([0., 2., 2., 2.], len(times)//4+1)[:len(times)])
                    np.save(folder/(prefix+'coverage.npy'), np.ones(len(times), dtype=int))
                stage.complete(target, ['scores.npy', 'coverage.npy'])
            labels = pd.DataFrame(dict(ID=['a', 'b', 'c'], Channel=['channel_18', 'channel_1', 'channel_18'],
                StartTime=pd.to_datetime(['2001-01-04', '2002-02-01', '2003-02-01'], utc=True),
                EndTime=pd.to_datetime(['2001-01-09', '2002-02-06', '2003-02-04'], utc=True)))
            types = pd.DataFrame(dict(ID=['a', 'b', 'c'], Category=['Anomaly', 'Anomaly', 'Rare Event']))
            def fake_csv(path):
                return labels.copy() if Path(path).name == 'labels.csv' else types.copy()
            with patch.object(stage, 'gate', return_value={}), patch.object(stage, 'preparation_gate', return_value={}), \
                 patch.object(stage.pd, 'read_csv', side_effect=fake_csv):
                stage.report(run)
                with self.assertRaises(FileExistsError):
                    stage.report(run)
            records = stage.read(run/'assessment-report/metrics.json')
            ids = stage.read(run/'assessment-report/event-ids.json')
            self.assertEqual(len(records), 280); self.assertEqual(len(ids), 280)
            self.assertEqual({r['job'] for r in records}, set(job_names()))
            merged = labels.merge(types, on='ID')
            for row, event_ids in zip(records, ids):
                times = cal if row['split'] == 'calibration' else assessment
                pred = np.load(run/'assessment-report'/(row['job']+'_'+row['split']+'_prediction.npy'))
                keep = np.ones(len(times), bool) if row['period'] == 'pooled' else pd.to_datetime(times, utc=True).year == int(row['period'])
                categories = ('Anomaly',) if row['event_definition'] == 'anomaly_only' else ('Anomaly', 'Rare Event')
                expected, wanted_ids = audit.independent_metrics(times[keep], pred[keep], np.ones(keep.sum()), merged, categories, row['scope'])
                for field, value in expected.items():
                    if isinstance(value, float): self.assertAlmostEqual(row[field], value, places=12)
                    else: self.assertEqual(row[field], value)
                self.assertEqual(event_ids['detected'], wanted_ids['detected'])
                self.assertEqual(event_ids['missed'], wanted_ids['missed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
