import unittest
import numpy as np
from esa_thesis.mission2_features import observation_features, training_location_scale


class CausalObservationTests(unittest.TestCase):
    def features(self, times, values, grid, width=2, age=2):
        return observation_features(np.array(times, dtype=np.int64)*10**9, values,
                                    np.array(grid, dtype=np.int64)*10**9,
                                    bin_width_ns=width*10**9, max_age_ns=age*10**9)

    def test_closed_right_bins_and_exact_age_limit(self):
        f = self.features([0,2,4], [10,20,40], [-1,0,2,3,4,6,7])
        np.testing.assert_equal(f['value'], [np.nan,10,20,20,40,40,np.nan])
        np.testing.assert_equal(f['raw_count'], [0,1,1,1,1,0,0])
        np.testing.assert_equal(f['age_seconds'], [np.inf,0,0,1,0,2,3])

    def test_nonfinite_samples_do_not_reset_finite_observation_age(self):
        f = self.features([0,1,2], [1,np.nan,np.inf], [0,1,2,3])
        np.testing.assert_equal(f['raw_count'], [1,2,2,1])
        np.testing.assert_equal(f['finite_count'], [1,1,0,0])
        np.testing.assert_equal(f['value'], [1,1,1,np.nan])

    def test_future_changes_cannot_affect_past(self):
        a = self.features([2,4,10], [2,4,10], [0,2,3,4])
        b = self.features([2,4,5,6], [2,4,999,-999], [0,2,3,4])
        for key in a:
            np.testing.assert_equal(a[key], b[key])
        self.assertTrue(np.isnan(a['value'][0]))

    def test_empty_observations(self):
        f = self.features([], [], [0,1,2])
        self.assertTrue(np.isnan(f['value']).all())
        self.assertTrue(np.isinf(f['age_seconds']).all())
        self.assertFalse(f['available'].any())
        self.assertEqual(int(f['raw_count'].sum()), 0)

    def test_random_irregular_stream_matches_independent_loop(self):
        rng = np.random.default_rng(42)
        times = np.cumsum(rng.integers(1,8,90))
        values = rng.normal(size=len(times)); values[::7] = np.nan
        grid = np.arange(0,500,3)
        f = self.features(times, values, grid, width=5, age=11)
        for i, now in enumerate(grid):
            in_bin = (times > now-5) & (times <= now)
            self.assertEqual(f['raw_count'][i], int(in_bin.sum()))
            self.assertEqual(f['finite_count'][i], int((in_bin & np.isfinite(values)).sum()))
            prior = [j for j,t in enumerate(times) if t <= now and np.isfinite(values[j])]
            age = now-times[prior[-1]] if prior else np.inf
            self.assertEqual(f['age_seconds'][i], age)
            self.assertEqual(f['available'][i], age <= 11)
            expected = values[prior[-1]] if age <= 11 else np.nan
            np.testing.assert_equal(f['value'][i], expected)

    def test_reject_ambiguous_time_order_or_invalid_inputs(self):
        for times in ([1,1], [2,1]):
            with self.assertRaises(ValueError):
                self.features(times, [1,2], [1,2])
        with self.assertRaises(ValueError):
            self.features([1], [], [1,2])
        with self.assertRaises(ValueError):
            self.features([1], [1], [2,1])
        with self.assertRaises(ValueError):
            self.features([1], [1], [1,2], width=0)


class TrainingScaleTests(unittest.TestCase):
    def test_invariant_to_change_of_units_including_tiny_nonconstant_values(self):
        x = np.arange(1000, dtype=float).reshape(-1,1) / 1000
        mask = np.ones(len(x), bool)
        m, s, c = training_location_scale(x, mask)
        m2, s2, c2 = training_location_scale(x*1e-12, mask)
        self.assertFalse(c.any()); self.assertFalse(c2.any())
        np.testing.assert_allclose((x-m)/s, (x*1e-12-m2)/s2, atol=1e-14)
        self.assertLess(float(s2[0]), 1e-8)

    def test_annotated_values_do_not_change_nominal_scaler(self):
        x = np.arange(200, dtype=float).reshape(-1,1)
        mask = np.arange(200) < 150
        a = training_location_scale(x, mask)
        x[~mask] = 1e15
        b = training_location_scale(x, mask)
        for u,v in zip(a,b):
            np.testing.assert_equal(u,v)
        with self.assertRaises(ValueError):
            training_location_scale(x, np.arange(200) < 20)

    def test_zero_iqr_nonconstant_and_constant_channels_remain_distinct(self):
        x = np.zeros((200,3)); x[-1,0] = 1e-12; x[:,2] = 3e-12
        m,s,c = training_location_scale(x, np.ones(len(x),bool))
        np.testing.assert_equal(c, [False,True,True])
        self.assertGreater(float(s[0]), 0)
        self.assertLess(float(s[0]), 1e-12)
        np.testing.assert_allclose(s[1:], [1.,3e-12])


if __name__ == '__main__':
    unittest.main()
