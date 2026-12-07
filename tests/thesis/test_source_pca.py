"""Source/target separation and geometric checks; synthetic data only."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from esa_thesis.source_pca import FrozenSourcePCA, fit_source_pca


class SourcePCATests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(16)
        u = rng.normal(size=300)
        self.x = np.column_stack((u, u + 0.01 * rng.normal(size=300), rng.normal(size=300)))
        self.args = dict(mission=1, features=('m1_a', 'm1_b', 'm1_c'),
                         target_features=('m2_x', 'm2_y', 'm2_z'),
                         timestamps=np.datetime64('2000-01-01') + np.arange(300) * np.timedelta64(30, 's'),
                         nominal=np.ones(300, dtype=bool))

    def test_exact_pca_matches_independent_library_and_roundtrip(self):
        fit = fit_source_pca(self.x, **self.args)
        z = fit.standardize(self.x, mission=1, features=self.args['features'])
        ref = PCA(n_components=.95, svd_solver='full', whiten=False).fit(z)
        np.testing.assert_allclose(fit.components.T @ fit.components,
                                   ref.components_.T @ ref.components_, atol=1e-12)
        np.testing.assert_allclose(fit.variance_ratio[:len(fit.components)], ref.explained_variance_ratio_)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'projection.npz'
            fit.save(path)
            loaded = FrozenSourcePCA.load(path)
            np.testing.assert_array_equal(
                fit.transform(self.x, mission=1, features=self.args['features']),
                loaded.transform(self.x, mission=2, features=self.args['target_features']))
            with self.assertRaises(FileExistsError): fit.save(path)

    def test_target_and_source_calibration_cannot_fit(self):
        with self.assertRaisesRegex(ValueError, 'Mission 1'):
            fit_source_pca(self.x, **dict(self.args, mission=2))
        times = self.args['timestamps'].copy(); times[-1] = np.datetime64('2006-01-01')
        with self.assertRaisesRegex(ValueError, 'training timestamps'):
            fit_source_pca(self.x, **dict(self.args, timestamps=times))
        with self.assertRaisesRegex(ValueError, 'training timestamps'):
            fit_source_pca(self.x, **dict(self.args, timestamps=times[::-1]))

    def test_excluded_rows_cannot_influence_any_fit_parameter(self):
        mask = self.args['nominal'].copy(); mask[-10:] = False
        before = fit_source_pca(self.x, **dict(self.args, nominal=mask))
        changed = self.x.copy(); changed[-10:] = 1e12
        after = fit_source_pca(changed, **dict(self.args, nominal=mask))
        for field in ('median', 'scale', 'center', 'components', 'variance_ratio'):
            np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            fit_source_pca(self.x, **dict(self.args, nominal=np.zeros(300, dtype=bool)))

    def test_target_does_not_refit_and_channel_order_is_enforced(self):
        fit = fit_source_pca(self.x, **self.args)
        target = self.x * 2 + 3
        expected = (np.clip((target - fit.median) / fit.scale, -fit.clip, fit.clip)
                    - fit.center) @ fit.components.T
        np.testing.assert_array_equal(expected, fit.transform(target, mission=2, features=self.args['target_features']))
        with self.assertRaisesRegex(ValueError, 'channel order'):
            fit.transform(target, mission=2, features=self.args['target_features'][::-1])
        with self.assertRaises(ValueError): fit.center[0] = 123

    def test_discarded_subspace_error_is_visible_in_original_coordinates(self):
        fit = fit_source_pca(self.x, **self.args)
        _, _, axes = np.linalg.svd(fit.components, full_matrices=True)
        discarded = axes[-1]
        self.assertLess(len(fit.components), self.x.shape[1])
        scaled = fit.center[None, :] + discarded[None, :]
        raw = scaled * fit.scale + fit.median
        latent = fit.transform(raw, mission=1, features=self.args['features'])
        np.testing.assert_allclose(latent, 0, atol=1e-12)
        residual = scaled - fit.inverse_standardized(latent)
        self.assertAlmostEqual(float(np.square(residual).sum()), 1)

    def test_missing_and_degenerate_inputs_are_explicit(self):
        missing = self.x.copy(); missing[0, 0] = np.nan
        fit = fit_source_pca(missing, **self.args)
        self.assertEqual(fit.n_fit_rows, 299)
        with self.assertRaisesRegex(ValueError, 'imputation'):
            fit.transform(missing, mission=1, features=self.args['features'])
        self.assertTrue(np.isfinite(fit.transform(missing, mission=1, features=self.args['features'], impute_missing=True)).all())
        with self.assertRaisesRegex(ValueError, 'No source training variance'):
            fit_source_pca(np.ones_like(self.x), **self.args)

    def test_full_rank_does_not_force_reduction(self):
        fit = fit_source_pca(self.x, **self.args, variance_fraction=1.0)
        self.assertEqual(len(fit.components), self.x.shape[1])
        z = fit.standardize(self.x, mission=1, features=self.args['features'])
        np.testing.assert_allclose(fit.inverse_standardized((z-fit.center) @ fit.components.T), z, atol=1e-12)

    def test_existing_transformer_accepts_component_sequences(self):
        import torch
        from esa_thesis.models import MultivariateAE
        torch.set_num_threads(2)
        fit = fit_source_pca(self.x, **self.args)
        latent = fit.transform(self.x[:256], mission=1, features=self.args['features'])
        inputs = torch.tensor(latent.T[None, :, :, None], dtype=torch.float32)
        model = MultivariateAE(len(fit.components)).eval()
        with torch.no_grad():
            output = model(inputs)
        self.assertEqual(output.shape, inputs.shape)
        reconstructed = fit.inverse_standardized(output[0, :, :, 0].numpy().T)
        self.assertEqual(reconstructed.shape, (256, 3))
        self.assertTrue(np.isfinite(reconstructed).all())


if __name__ == '__main__':
    unittest.main()
