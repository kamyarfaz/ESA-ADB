"""Source-only PCA primitives, not an experiment runner.

Fit once on complete nominal Mission 1 training rows, then transform either
mission in an explicitly declared channel order. The caller must independently
verify raw input hashes and construct the annotation/availability mask. This
module checks declared provenance; it cannot establish physical sensor identity.
"""
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Tuple

import numpy as np


TRAIN_START = np.datetime64('2000-01-01', 'ns')
TRAIN_END = np.datetime64('2006-01-01', 'ns')


def _features(values):
    result = tuple(values)
    if not result or any(not isinstance(x, str) or not x for x in result):
        raise ValueError('Feature names must be nonempty strings')
    if len(set(result)) != len(result):
        raise ValueError('Feature names must be unique')
    return result


@dataclass(frozen=True)
class FrozenSourcePCA:
    source_features: Tuple[str, ...]
    target_features: Tuple[str, ...]
    median: np.ndarray
    scale: np.ndarray
    center: np.ndarray
    components: np.ndarray
    variance_ratio: np.ndarray
    variance_fraction: float
    clip: float
    n_fit_rows: int

    def __post_init__(self):
        object.__setattr__(self, 'source_features', _features(self.source_features))
        object.__setattr__(self, 'target_features', _features(self.target_features))
        width = len(self.source_features)
        if len(self.target_features) != width:
            raise ValueError('Mapping must have one target input per source input')
        for name in ('median', 'scale', 'center', 'components', 'variance_ratio'):
            value = np.asarray(getattr(self, name), dtype=np.float64).copy()
            if not np.isfinite(value).all():
                raise ValueError('Nonfinite PCA state: ' + name)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if any(getattr(self, name).shape != (width,) for name in ('median', 'scale', 'center')):
            raise ValueError('Invalid scaler/center shape')
        if self.components.ndim != 2 or self.components.shape[1] != width:
            raise ValueError('Invalid PCA component shape')
        k = len(self.components)
        if not 1 <= k <= width or self.variance_ratio.shape != (width,):
            raise ValueError('Invalid component count or variance spectrum')
        if not np.all(self.scale > 0) or not (np.isfinite(self.clip) and self.clip > 0):
            raise ValueError('Scale and clip must be positive')
        if not 0 < self.variance_fraction <= 1 or self.n_fit_rows < max(100, width + 1):
            raise ValueError('Invalid fit size or retained variance fraction')
        if np.any(self.variance_ratio < 0) or not np.isclose(self.variance_ratio.sum(), 1):
            raise ValueError('Invalid explained variance ratios')
        if not np.allclose(self.components @ self.components.T, np.eye(k), atol=1e-10):
            raise ValueError('PCA rows are not orthonormal')

    def standardize(self, raw, *, mission, features, impute_missing=False):
        if mission not in (1, 2):
            raise ValueError('Mission must be 1 or 2')
        expected = self.source_features if mission == 1 else self.target_features
        if tuple(features) != expected:
            raise ValueError('Input channel order does not match the frozen mapping')
        x = np.asarray(raw, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(expected):
            raise ValueError('Input must be time by the declared channels')
        missing = ~np.isfinite(x)
        if missing.any() and not impute_missing:
            raise ValueError('Missing inputs require an explicit imputation policy')
        # No target median, IQR, mean, covariance or PCA is estimated here.
        z = (np.where(missing, self.median, x) - self.median) / self.scale
        return np.clip(z, -self.clip, self.clip)

    def transform(self, raw, *, mission, features, impute_missing=False):
        z = self.standardize(raw, mission=mission, features=features,
                             impute_missing=impute_missing)
        return (z - self.center) @ self.components.T

    def inverse_standardized(self, latent):
        """Reconstruct in scaled original-channel coordinates, not raw units.

        Comparing this with standardized observations retains errors in the
        discarded PCA subspace. Latent reconstruction error alone cannot do so.
        """
        latent = np.asarray(latent, dtype=np.float64)
        if latent.ndim != 2 or latent.shape[1] != len(self.components):
            raise ValueError('Latent input shape does not match the frozen PCA')
        if not np.isfinite(latent).all():
            raise ValueError('Nonfinite latent input')
        return latent @ self.components + self.center

    def save(self, path):
        """Create a new, pickle-free artifact; never overwrite a prior fit."""
        metadata = dict(version=1, source_features=self.source_features,
                        target_features=self.target_features,
                        variance_fraction=self.variance_fraction, clip=self.clip,
                        n_fit_rows=self.n_fit_rows, fit_mission=1,
                        fit_interval=['2000-01-01', '2006-01-01'])
        with Path(path).open('xb') as handle:
            np.savez_compressed(handle, metadata=json.dumps(metadata, sort_keys=True),
                                median=self.median, scale=self.scale, center=self.center,
                                components=self.components, variance_ratio=self.variance_ratio)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as artifact:
            meta = json.loads(str(artifact['metadata']))
            if (meta.pop('version') != 1 or meta.pop('fit_mission') != 1
                    or meta.pop('fit_interval') != ['2000-01-01', '2006-01-01']):
                raise ValueError('Unsupported PCA fit provenance')
            return cls(**meta, **{k: artifact[k] for k in
                                 ('median', 'scale', 'center', 'components', 'variance_ratio')})


def fit_source_pca(raw, *, mission, features, target_features, timestamps,
                   nominal, variance_fraction=0.95, clip=10.0):
    """Fit exact SVD without calibration/target samples or randomized PCA.

    ``nominal`` must exclude every annotation category and unavailable original
    observations. Missing rows are excluded even when declared nominal. No
    fallback to anomalous rows is allowed. A 95% rule may retain every input;
    this is reported honestly rather than forcing reduction after seeing data.
    """
    if mission != 1:
        raise ValueError('PCA fitting is restricted to Mission 1 training')
    features, target_features = _features(features), _features(target_features)
    if len(features) != len(target_features):
        raise ValueError('Source and target schema widths must match')
    if not 0 < variance_fraction <= 1 or not np.isfinite(clip) or clip <= 0:
        raise ValueError('Invalid variance fraction or clipping limit')
    x = np.asarray(raw, dtype=np.float64)
    times = np.asarray(timestamps)
    keep = np.asarray(nominal)
    if x.ndim != 2 or x.shape[1] != len(features):
        raise ValueError('Invalid source data shape')
    if times.shape != (len(x),) or not np.issubdtype(times.dtype, np.datetime64):
        raise ValueError('Explicit datetime64 timestamps required')
    if (np.isnat(times).any() or np.any(times < TRAIN_START) or np.any(times >= TRAIN_END)
            or np.any(times[1:] <= times[:-1])):
        raise ValueError('Only increasing Mission 1 training timestamps are permitted')
    if keep.dtype != np.bool_ or keep.shape != (len(x),):
        raise ValueError('Explicit boolean nominal mask required')
    nominal_x = x[keep & np.isfinite(x).all(axis=1)]
    if len(nominal_x) < max(100, len(features) + 1):
        raise ValueError('Insufficient complete nominal source training rows')
    median = np.median(nominal_x, axis=0)
    q25, q75 = np.percentile(nominal_x, [25, 75], axis=0)
    scale = q75 - q25
    scale[scale < 1e-8] = 1.0
    z = np.clip((nominal_x - median) / scale, -clip, clip)
    center = z.mean(axis=0)
    _, singular, axes = np.linalg.svd(z - center, full_matrices=False)
    variance = singular ** 2
    if variance.sum() <= 0:
        raise ValueError('No source training variance to represent')
    ratios = variance / variance.sum()
    k = min(len(features), int(np.searchsorted(np.cumsum(ratios), variance_fraction)) + 1)
    components = axes[:k].copy()
    # Fix the arbitrary SVD sign; serialize the actual basis for all inference.
    signs = np.sign(components[np.arange(k), np.argmax(np.abs(components), axis=1)])
    components *= signs[:, None]
    return FrozenSourcePCA(features, target_features, median, scale, center,
                           components, ratios, variance_fraction, clip, len(nominal_x))
