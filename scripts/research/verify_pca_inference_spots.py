"""CPU-only calibration inference spots, independent of the frozen score runner.

Uses the frozen model architecture, but independently reconstructs scaling,
projection, inverse projection, overlapping windows, and channel aggregation.
Only completed models from a successful calibration audit are eligible. This
does not prepare assessment data, fit parameters, or verify full score arrays.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from esa_thesis.models import MultivariateAE

RUN = ROOT / 'results_longrun/pca_transfer_20261205_v1'
WINDOW, STRIDE, BATCH = 256, 32, 32
# Fixed before examining spot results: float32 cross-device inference tolerance.
RTOL, ATOL = 5e-5, 1e-5


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text())


def starts_for(length):
    if length < WINDOW:
        raise ValueError('Split shorter than a scoring window')
    starts = list(range(0, length - WINDOW + 1, STRIDE))
    if starts[-1] != length - WINDOW:
        starts.append(length - WINDOW)
    return np.asarray(starts, dtype=np.int64)


def scale(raw, median, scale_values, clip):
    raw = np.asarray(raw, dtype=np.float64)
    filled = np.where(np.isfinite(raw), raw, median)
    return np.clip((filled - median) / scale_values, -clip, clip).astype(np.float32)


def encode(physical, center, components, arm):
    # Time-major matrix products, independent of the runner's channel-major einsum.
    return (physical - center) @ components.T if arm == 'pca' else physical


def decode(latent, center, components, arm):
    return latent @ components + center if arm == 'pca' else latent


def combine(errors, starts, point):
    covering = np.flatnonzero((starts <= point) & (point < starts + WINDOW))
    if not len(covering):
        raise ValueError('Uncovered timestamp')
    total = np.zeros(errors.shape[1], dtype=np.float32)
    for index in covering:
        total += errors[index]
    return float((total / np.float32(len(covering))).max()), covering


def self_checks():
    checks = []
    assert starts_for(263).tolist() == [0, 7]
    assert starts_for(320).tolist() == [0, 32, 64]
    try:
        starts_for(255)
    except ValueError:
        pass
    else:
        raise AssertionError('Short split accepted')
    checks.append('anchored final window, no duplicate anchor, short split rejection')
    errors = np.array([[10., 0.], [0., 10.]], dtype=np.float32)
    starts = np.array([0, 7])
    assert combine(errors, starts, 0)[0] == 10
    assert combine(errors, starts, 100)[0] == 5
    assert combine(errors, starts, 262)[0] == 10
    checks.append('overlap average precedes channel maximum; endpoint coverage')
    actual = scale([[np.nan, np.inf], [100., -100.]],
                   np.array([2., 4.]), np.array([2., 4.]), 10.)
    np.testing.assert_array_equal(actual, [[0., 0.], [10., -10.]])
    checks.append('source-median imputation and source scaling/clipping')
    physical = torch.tensor([[[2., 3.]]])
    center, components = torch.zeros(2), torch.tensor([[1., 0.]])
    reconstructed = decode(encode(physical, center, components, 'pca'),
                           center, components, 'pca')
    torch.testing.assert_close(reconstructed, torch.tensor([[[2., 0.]]]))
    assert float((reconstructed - physical).square().sum()) == 9.
    checks.append('inverse PCA retains physical discarded-subspace residual')
    assert encode(physical, center, components, 'control') is physical
    assert decode(physical, center, components, 'control') is physical
    checks.append('control coordinates remain physical')
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration-audit', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    checks = self_checks()
    if args.self_test_only:
        print('PASSED', len(checks), 'independent inference-audit self-check groups')
        return
    if args.calibration_audit is None or args.output is None:
        parser.error('--calibration-audit and --output are required for inference')
    audit = read(args.calibration_audit)
    assert audit['passed'] and audit['protocol_sha256'] == sha(RUN / 'frozen/protocol.json')
    plan = read(RUN / 'frozen/protocol.json')
    for name, expected in plan['source_sha256'].items():
        assert sha(ROOT / name) == expected, name
    preparation = read(RUN / 'preparation.json')
    assert sha(RUN / 'preparation.json') == plan['preparation_sha256']
    for name, expected in preparation['files'].items():
        if name.startswith('prepared/m1_calibration/') or name.startswith('projections/'):
            assert sha(RUN / name) == expected, name
    folder = RUN / 'prepared/m1_calibration'
    raw = np.load(folder / 'values.npy', mmap_mode='r')
    times = np.load(folder / 'times.npy', mmap_mode='r')
    assert len(raw) == len(times) == 1_051_200
    all_starts = starts_for(len(raw))
    reports = []
    for verified in audit['reports']:
        job = verified['job']
        assert job in plan['jobs']
        run = RUN / 'runs' / job['name']
        assert sha(run / 'trained.json') == verified['trained_sha256']
        checkpoint_path, score_path = run / 'model.pt', run / 'calibration_score.npy'
        stem = f"epoch_{verified['selected_epoch']:02d}"
        checkpoint_sha, score_sha = sha(checkpoint_path), sha(score_path)
        assert checkpoint_sha == verified['candidate_sha256'][stem + '.pt']
        assert score_sha == verified['candidate_sha256'][stem + '_score.npy']
        projection_path = RUN / 'projections' / (job['panel'] + '.npz')
        with np.load(projection_path, allow_pickle=False) as artifact:
            meta = json.loads(str(artifact['metadata']))
            median, scaling = artifact['median'].copy(), artifact['scale'].copy()
            center = torch.tensor(artifact['center'], dtype=torch.float32)
            components = torch.tensor(artifact['components'], dtype=torch.float32)
        assert meta['fit_mission'] == 1 and meta['fit_interval'] == ['2000-01-01', '2006-01-01']
        width = 10 if job['panel'] == 'base' else 13
        assert len(meta['source_features']) == width
        assert meta['source_features'] == read(folder / 'metadata.json')['features'][:width]
        points = {0, 31, 32, 255, 256, len(raw)//4, len(raw)//2,
                  3*len(raw)//4, len(raw)-257, len(raw)-33, len(raw)-1}
        # Add a missing-data timestamp without consulting labels or anomaly scores.
        missing = np.flatnonzero(~np.isfinite(raw[:, :width]).all(axis=1))
        if len(missing):
            points.add(int(missing[0]))
        points = sorted(points)
        selected_starts = sorted({int(s) for point in points for s in
                                 all_starts[(all_starts <= point) & (point < all_starts + WINDOW)]})
        selected_starts = np.asarray(selected_starts, dtype=np.int64)
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        assert saved['identity']['job'] == job
        assert saved['identity']['protocol_sha256'] == audit['protocol_sha256']
        assert saved['identity']['projection_sha256'] == sha(projection_path)
        expected_width = len(components) if job['arm'] == 'pca' else width
        assert saved['width'] == expected_width
        model = MultivariateAE(expected_width)
        model.load_state_dict(saved['model_state_dict'], strict=True)
        model.eval()
        errors = np.empty((len(selected_starts), width), dtype=np.float32)
        with torch.no_grad():
            for offset in range(0, len(selected_starts), BATCH):
                starts = selected_starts[offset:offset+BATCH]
                physical = torch.tensor(np.stack([
                    scale(raw[s:s+WINDOW, :width], median, scaling, meta['clip']) for s in starts]))
                latent = encode(physical, center, components, job['arm'])
                predicted = model(latent.transpose(1, 2).unsqueeze(-1).contiguous())
                predicted = predicted.squeeze(-1).transpose(1, 2)
                recovered = decode(predicted, center, components, job['arm'])
                errors[offset:offset+len(starts)] = (recovered - physical).square().mean(dim=1).numpy()
        assert np.isfinite(errors).all()
        stored = np.load(score_path, mmap_mode='r')
        spots = []
        for point in points:
            actual, covering = combine(errors, selected_starts, point)
            expected = float(stored[point])
            difference = abs(actual - expected)
            tolerance = ATOL + RTOL * abs(expected)
            spots.append(dict(index=point, timestamp_ns=int(times[point]),
                covering_starts=selected_starts[covering].tolist(), saved_gpu_score=expected,
                independent_cpu_score=actual, absolute_difference=difference,
                tolerance=tolerance, passed=difference <= tolerance))
        # Verification must not mutate source weights, projections or saved scores.
        assert sha(checkpoint_path) == checkpoint_sha and sha(score_path) == score_sha
        passed = all(spot['passed'] for spot in spots)
        reports.append(dict(job=job, checkpoint_sha256=checkpoint_sha,
            calibration_score_sha256=score_sha, projection_sha256=sha(projection_path),
            selected_epoch=verified['selected_epoch'], distinct_windows=len(selected_starts),
            missing_timestamp_included=bool(len(missing)), passed=passed, spots=spots))
        print(job['name'], 'PASS' if passed else 'FAIL', len(spots), 'spots;',
              'max absolute difference', max(s['absolute_difference'] for s in spots), flush=True)
        del model, saved
    passed = all(report['passed'] for report in reports)
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), passed=passed,
        scope='Selected completed models; Mission1 2006 calibration inference spots only',
        calibration_audit_sha256=sha(args.calibration_audit),
        protocol_sha256=audit['protocol_sha256'], verifier_sha256=sha(Path(__file__)),
        completed_models=len(reports), spot_count=sum(len(r['spots']) for r in reports),
        window_count=sum(r['distinct_windows'] for r in reports), rtol=RTOL, atol=ATOL,
        self_checks=checks, reports=reports,
        limitations=['Frozen model architecture reused; CPU inference compared with stored GPU scores',
                     'Independent scaling, projection/inverse, windows and aggregation',
                     'Only selected checkpoints and deterministic source-calibration spots checked',
                     'No assessment values, labels, fitting, parameter selection, or GPU use',
                     'Full assessment preparation, scores/prediction replay, metrics and IDs remain pending'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('PASSED' if passed else 'FAILED', len(reports), 'models;', result['spot_count'], 'spots')
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
