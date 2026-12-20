"""Causal raw-observation features for the Mission2 baseline investigation.

This module provides training-only normalization and causal features, not
detectors or thresholds. Times are
integer nanoseconds. Counts use (grid_time - bin_width, grid_time]; held values
and ages use only finite observations at or before the grid time. Missing values
stay missing rather than being filled from the future.
"""
import numpy as np


def training_location_scale(values, nominal):
    """Return float64 location/scale and exact-constant flags from nominal rows.

    Every positive IQR is preserved regardless of physical units. If the IQR
    vanishes but the channel is not constant, use its nominal standard deviation.
    For a constant channel, its absolute level (or 1 for zero) supplies a finite
    computational scale; callers must retain the separate constant/departure
    signal rather than interpret that arbitrary scale as measured variation.
    No fallback to annotated rows is allowed.
    """
    x, mask = np.asarray(values, dtype=np.float64), np.asarray(nominal)
    if x.ndim != 2 or mask.dtype != np.bool_ or mask.shape != (len(x),):
        raise ValueError('Need a 2D value matrix and an explicit boolean nominal mask')
    locations, scales, constants = [], [], []
    for column in x.T:
        v = column[mask & np.isfinite(column)]
        if len(v) < 100:
            raise ValueError('Need at least 100 finite nominal observations per channel')
        median = np.median(v)
        constant = bool(np.all(v == v[0]))
        q25, q75 = np.quantile(v, [.25, .75])
        scale = q75 - q25
        if scale == 0:
            scale = (abs(median) or 1.0) if constant else np.std(v)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Unrepresentable scale; do not silently flatten the channel')
        locations.append(median); scales.append(scale); constants.append(constant)
    return np.array(locations), np.array(scales), np.array(constants)


def observation_features(times_ns, values, grid_ns, *, bin_width_ns, max_age_ns):
    t, x, g = np.asarray(times_ns), np.asarray(values, dtype=float), np.asarray(grid_ns)
    for name, a in [('times', t), ('grid', g)]:
        if a.ndim != 1 or not np.issubdtype(a.dtype, np.signedinteger):
            raise ValueError(f'{name} must be a one-dimensional signed integer array')
        if len(a) > 1 and np.any(a[1:] <= a[:-1]):
            raise ValueError(f'{name} must be strictly increasing')
    if x.shape != t.shape:
        raise ValueError('Values and observation times must have identical shapes')
    if not isinstance(bin_width_ns, (int, np.integer)) or bin_width_ns <= 0:
        raise ValueError('bin_width_ns must be a positive integer')
    if not isinstance(max_age_ns, (int, np.integer)) or max_age_ns < 0:
        raise ValueError('max_age_ns must be a nonnegative integer')
    # Avoid unsigned subtraction and integer wrap at the left bin boundary.
    t, g = t.astype(np.int64), g.astype(np.int64)
    if len(g) and int(g.min()) - int(bin_width_ns) < np.iinfo(np.int64).min:
        raise ValueError('Grid minus bin width exceeds int64 range')
    finite = np.isfinite(x)
    tf, xf = t[finite], x[finite]
    raw_count = np.searchsorted(t, g, side='right') - np.searchsorted(t, g-bin_width_ns, side='right')
    finite_count = np.searchsorted(tf, g, side='right') - np.searchsorted(tf, g-bin_width_ns, side='right')
    previous = np.searchsorted(tf, g, side='right') - 1
    found = previous >= 0
    age = np.full(len(g), np.inf)
    available = found.copy()
    # Integer subtraction preserves exact differences before conversion to seconds.
    if found.any():
        delta = g[found] - tf[previous[found]]
        if (delta < 0).any():
            raise ValueError('Observation age exceeds int64 range')
        age[found] = delta / 1e9
        available[found] &= delta <= max_age_ns
    held = np.full(len(g), np.nan)
    held[available] = xf[previous[available]]
    return dict(value=held, age_seconds=age, available=available,
                raw_count=raw_count, finite_count=finite_count)


WINDOW_FEATURES = ('level', 'endpoint_change', 'window_mean', 'window_std',
                   'group_residual', 'log_age', 'log_raw_count', 'constant_departure')


def trailing_complete(mask, window):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1 or not isinstance(window, int) or window < 1:
        raise ValueError('Need a 1D mask and a positive integer window')
    out = np.zeros(len(mask), bool)
    if len(mask) >= window:
        cs = np.r_[0, np.cumsum(mask, dtype=np.int64)]
        out[window-1:] = cs[window:] - cs[:-window] == window
    return out


def group_window_features(values, ages, counts, location, scale, constant, window=64):
    """Eight features per channel, channel-major; complete within each group.

    Invalid rows are NaN, not zero scores. The first window-1 rows are invalid.
    Groups are independent, so a missing channel in one group does not suppress
    scoring by another group. No feature uses a later timestamp.
    """
    x = np.asarray(values, dtype=np.float64)
    ages, counts = np.asarray(ages), np.asarray(counts)
    if x.ndim != 2 or ages.shape != x.shape or counts.shape != x.shape:
        raise ValueError('Values, ages and counts must be aligned matrices')
    location, scale, constant = map(np.asarray, (location, scale, constant))
    if any(v.shape != (x.shape[1],) for v in (location, scale, constant)) or (scale <= 0).any():
        raise ValueError('Invalid channel normalization')
    finite = np.isfinite(x).all(axis=1)
    valid = trailing_complete(finite, window)
    z = (x-location)/scale
    n, c = x.shape
    features = np.full((n,c,len(WINDOW_FEATURES)), np.nan, np.float64)
    if n >= window:
        # Two-pass local-window variance avoids cancellation from either a long
        # cumulative history or E[z**2]-E[z]**2. Bound the temporary deviation
        # matrix rather than materializing every window for the whole mission.
        windows = np.lib.stride_tricks.sliding_window_view(z, window, axis=0)
        for first in range(0, len(windows), 4096):
            block = windows[first:first+4096]
            mean = np.mean(block, axis=2)
            centered = block-mean[:,:,None]
            variance = np.einsum('ijk,ijk->ij', centered, centered)/window
            rows = slice(first+window-1, first+window-1+len(block))
            features[rows,:,2] = mean
            features[rows,:,3] = np.sqrt(variance)
        features[window-1:,:,0] = z[window-1:]
        features[window-1:,:,1] = z[window-1:]-z[:n-window+1]
        # Cross-channel median is contemporaneous, not a future-time operation.
        features[window-1:,:,4] = z[window-1:]-np.median(z[window-1:],axis=1)[:,None]
        features[window-1:,:,5] = np.log1p(ages[window-1:])
        features[window-1:,:,6] = np.log1p(counts[window-1:])
        features[window-1:,:,7] = constant & (x[window-1:] != location)
    features[~valid] = np.nan
    result = features.reshape(n,-1).astype(np.float32)
    if not np.isfinite(result[valid]).all():
        raise ValueError('Nonfinite or unrepresentable feature in available window')
    return result, valid
