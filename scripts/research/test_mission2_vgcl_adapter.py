"""Synthetic contracts for a reproduction adapter; no data or model fitting."""
import unittest
import numpy as np
import pandas as pd
from mission2_vgcl_adapter import (Recipe, stream_plan, alarm_ready_indices,
                                 require_feedback_available, pad_author_predictions,
                                 corrected_views)
from verify_mission2_vgcl_initial import replay_channel
from prepare_mission2_vgcl_initial import clean_segments


class AdapterTests(unittest.TestCase):
    def test_batch_alignment_and_partial_tail(self):
        plan = stream_plan(1000)
        self.assertEqual(len(plan), 11)
        self.assertEqual(plan[0]['first_target_first'], 250)
        self.assertEqual(plan[0]['input_last'], 318)
        self.assertEqual(plan[0]['materialized_target_last'], 328)
        self.assertEqual(plan[-1]['replay_last'], 740)
        self.assertEqual(plan[-1]['first_target_last'], 990)
        self.assertEqual(plan[-1]['materialized_target_last'], 999)

    def test_update_occurs_after_forecasts_and_oldest_input_replay(self):
        plan = stream_plan(538000)
        update = [x for x in plan if x['update_after_batch']]
        self.assertEqual(len(update), 1)
        self.assertEqual(update[0]['batch'], 7679)
        self.assertEqual(update[0]['replay_last'], 537599)
        self.assertEqual(update[0]['first_target_last'], 537849)

    def test_no_windows_and_invalid_shapes(self):
        self.assertEqual(stream_plan(259), [])
        with self.assertRaises(ValueError): stream_plan(-1)
        with self.assertRaises(ValueError): Recipe(batch=0)
        with self.assertRaises(ValueError): Recipe(alarm_buffer=3)
        with self.assertRaises(ValueError): pad_author_predictions(np.zeros((1, 1)), 1000)

    def test_short_detector_refused_like_author_code(self):
        with self.assertRaises(ValueError): alarm_ready_indices(500)

    def test_warmup_and_steady_state_availability(self):
        ready = alarm_ready_indices(2000)
        self.assertEqual(ready[0], 559)
        self.assertEqual(ready[1200], 1329)
        self.assertEqual(ready[-1], 1999)
        self.assertTrue(np.all(ready >= np.arange(2000)))
        self.assertTrue(np.all(np.diff(ready) >= 0))
        self.assertLessEqual(int((ready[600:] - np.arange(600, 2000)).max()), 169)

    def test_feedback_delay_and_missing_label_receipts_fail_closed(self):
        rows = ['2001-10-01', '2001-10-02']
        self.assertTrue(require_feedback_available(rows, ['2001-10-03'] * 2, '2001-10-03'))
        with self.assertRaises(ValueError):
            require_feedback_available(rows, ['2001-10-03'] * 2, '2001-10-02')
        with self.assertRaises(ValueError):
            require_feedback_available(rows, [None, '2001-10-03'], '2001-10-04')
        with self.assertRaises(ValueError):
            require_feedback_available(rows, ['2001-09-01'] * 2, '2001-10-04')

    def test_padding_coverage_does_not_claim_forecast_for_unscored_rows(self):
        values = np.ones((741, 2), dtype=np.uint8)
        padded, coverage = pad_author_predictions(values, 1000)
        self.assertEqual(int(coverage.sum()), 741)
        self.assertFalse(coverage[249])
        self.assertTrue(coverage[250])
        self.assertTrue(coverage[990])
        self.assertFalse(coverage[991])
        np.testing.assert_array_equal(padded[coverage], values)

    def test_corrected_scopes_unique_ids_boundary_and_rare_neutrality(self):
        times = pd.date_range('2001-10-01', periods=11, freq='18s')
        labels = pd.DataFrame([
            ('boundary', times[0] - pd.Timedelta(seconds=10), times[1], 'Anomaly', 'channel_18'),
            ('shared', times[3], times[4], 'Anomaly', 'channel_18'),
            ('shared', times[3], times[4], 'Anomaly', 'channel_19'),
            ('outside', times[6], times[7], 'Anomaly', 'channel_80'),
            ('rare', times[8], times[9], 'Rare Event', 'channel_18')],
            columns=['ID', 'StartTime', 'EndTime', 'Category', 'Channel'])
        pred = np.zeros((11, 1), dtype=np.uint8)
        pred[[0, 3, 6, 8]] = 1
        views = corrected_views(times, pred, labels, ['channel_18'])
        whole = views[0]
        self.assertEqual(whole['detected_ids'], ['boundary', 'outside', 'shared'])
        self.assertEqual(whole['metrics']['TPe'], 3)
        self.assertEqual(whole['metrics']['FPe'], 0)
        self.assertEqual(views[1]['metrics']['TPe'], 4)
        self.assertEqual(views[2]['detected_ids'], ['boundary', 'shared'])
        self.assertEqual(views[2]['metrics']['FPe'], 1)

    def test_constant_positive_predictions_are_not_rescaled_to_zero(self):
        times = pd.date_range('2001-10-01', periods=11, freq='18s')
        labels = pd.DataFrame([('a', times[4], times[5], 'Anomaly', 'channel_18')],
                              columns=['ID', 'StartTime', 'EndTime', 'Category', 'Channel'])
        view = corrected_views(times, np.ones((11, 1)), labels, ['channel_18'])[0]
        self.assertEqual(view['detected_ids'], ['a'])
        self.assertGreater(view['metrics']['false_positive_seconds'], 0)

    def test_short_labeled_event_is_restored_to_next_grid_bin(self):
        q = pd.date_range('2001-01-01', periods=4, freq='18s', tz='UTC')
        t = q[0] + pd.to_timedelta([-1, 2, 4, 9, 20, 38, 55], unit='s')
        raw = pd.Series([1., 2., 99., 3., 4., 5., 6.], index=t)
        labels = pd.DataFrame([(t[2], t[2], 'Rare Event')],
                              columns=['StartTime', 'EndTime', 'Category'])
        values, flags, count = replay_channel(raw, labels, q)
        np.testing.assert_array_equal(values, [1, 99, 4, 5])
        np.testing.assert_array_equal(flags, [0, 2, 0, 0])
        self.assertEqual(count, 1)

    def test_labeled_last_raw_value_is_held_without_extra_restore(self):
        q = pd.date_range('2001-01-01', periods=4, freq='18s', tz='UTC')
        t = q[0] + pd.to_timedelta([-1, 3, 10, 20, 38], unit='s')
        raw = pd.Series([1., 2., 99., 4., 5.], index=t)
        labels = pd.DataFrame([(t[2], t[2], 'Anomaly')],
                              columns=['StartTime', 'EndTime', 'Category'])
        values, flags, count = replay_channel(raw, labels, q)
        np.testing.assert_array_equal(values, [1, 99, 4, 5])
        np.testing.assert_array_equal(flags, [0, 1, 0, 0])
        self.assertEqual(count, 0)

    def test_clean_windows_do_not_bridge_labeled_or_validation_gaps(self):
        mask = np.array([True, True, False, True, False, True, True])
        self.assertEqual(clean_segments(mask), [[0, 2], [3, 4], [5, 7]])
        self.assertEqual(clean_segments(np.zeros(4, bool)), [])
        self.assertEqual(clean_segments(np.ones(4, bool)), [[0, 4]])


if __name__ == '__main__':
    unittest.main()
