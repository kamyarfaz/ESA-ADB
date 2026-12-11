"""CPU assessment inference spots after joint freeze and full preparation audit."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from verify_pca_assessment_preparation import (
    ROOT, RUN, SOURCE, TARGET, SPLITS, read, sha, check_receipt, check_joint_selection)
from verify_pca_inference_spots import (
    WINDOW, BATCH, RTOL, ATOL, starts_for, scale, encode, decode, combine,
    self_checks, MultivariateAE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--calibration-audit', type=Path, required=True)
    parser.add_argument('--preparation-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    tests = self_checks()
    joint = check_joint_selection()
    protocol = sha(RUN / 'frozen/protocol.json')
    selection_sha = sha(RUN / 'selection_complete.json')
    cal = read(args.calibration_audit)
    prep = read(args.preparation_audit)
    assert cal['passed'] and cal['completed_fits'] == 18 and cal['protocol_sha256'] == protocol
    assert prep['passed'] and prep['split'] == args.split and prep['protocol_sha256'] == protocol
    assert prep['joint_selection_sha256'] == selection_sha
    folder = RUN / 'prepared' / args.split
    assert check_receipt(folder, 'complete.json')['files'] == prep['files']
    mission, start, end = SPLITS[args.split]
    names = SOURCE if mission == 1 else TARGET
    times = np.load(folder / 'times.npy', mmap_mode='r')
    np.testing.assert_array_equal(times, pd.date_range(start, end, inclusive='left', freq='30s').asi8)
    assert read(folder / 'metadata.json')['features'] == names
    raw = np.load(folder / 'values.npy', mmap_mode='r')
    assert raw.shape == (len(times), 13)
    all_starts = starts_for(len(raw))
    common_points = {0, 31, 32, 255, 256, len(raw)//4, len(raw)//2,
                     3*len(raw)//4, len(raw)-257, len(raw)-33, len(raw)-1}
    # Fixed year boundaries and midpoints; no labels or scores select these spots.
    years = pd.DatetimeIndex(times).year
    for year in sorted(set(years)):
        indices = np.flatnonzero(years == year)
        common_points.update([int(indices[0]), int(indices[len(indices)//2]), int(indices[-1])])
    assert [r['job'] for r in cal['reports']] == [r['job'] for r in joint['selections']]
    reports = []
    for selected, verified in zip(joint['selections'], cal['reports']):
        job = selected['job']
        parent = RUN / 'runs' / job['name']
        assessed = parent / args.split
        receipt = check_receipt(assessed, 'assessed.json')
        checkpoint_path, score_path = parent / 'model.pt', assessed / 'score.npy'
        checkpoint_sha, score_sha = sha(checkpoint_path), sha(score_path)
        stem = f"epoch_{verified['selected_epoch']:02d}"
        assert checkpoint_sha == selected['model_sha256'] == verified['candidate_sha256'][stem + '.pt']
        projection_path = RUN / 'projections' / (job['panel'] + '.npz')
        with np.load(projection_path, allow_pickle=False) as artifact:
            meta = json.loads(str(artifact['metadata']))
            median, scaling = artifact['median'].copy(), artifact['scale'].copy()
            center = torch.tensor(artifact['center'], dtype=torch.float32)
            components = torch.tensor(artifact['components'], dtype=torch.float32)
        width = 10 if job['panel'] == 'base' else 13
        assert meta['fit_mission'] == 1 and meta['fit_interval'] == ['2000-01-01', '2006-01-01']
        assert meta['source_features'] == SOURCE[:width] and meta['target_features'] == TARGET[:width]
        points = common_points.copy()
        missing = np.flatnonzero(~np.isfinite(raw[:, :width]).all(axis=1))
        if len(missing):
            points.add(int(missing[0]))
        points = sorted(points)
        starts = np.asarray(sorted({int(s) for p in points for s in
            all_starts[(all_starts <= p) & (p < all_starts + WINDOW)]}), dtype=np.int64)
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        assert saved['identity']['job'] == job and saved['identity']['protocol_sha256'] == protocol
        assert saved['identity']['projection_sha256'] == sha(projection_path)
        model_width = len(components) if job['arm'] == 'pca' else width
        assert saved['width'] == model_width
        model = MultivariateAE(model_width)
        model.load_state_dict(saved['model_state_dict'], strict=True)
        model.eval()
        errors = np.empty((len(starts), width), dtype=np.float32)
        with torch.no_grad():
            for offset in range(0, len(starts), BATCH):
                local_starts = starts[offset:offset+BATCH]
                physical = torch.tensor(np.stack([
                    scale(raw[s:s+WINDOW, :width], median, scaling, meta['clip']) for s in local_starts]))
                latent = encode(physical, center, components, job['arm'])
                predicted = model(latent.transpose(1, 2).unsqueeze(-1).contiguous())
                recovered = decode(predicted.squeeze(-1).transpose(1, 2), center, components, job['arm'])
                errors[offset:offset+len(local_starts)] = (recovered-physical).square().mean(dim=1).numpy()
        assert np.isfinite(errors).all()
        stored = np.load(score_path, mmap_mode='r')
        spots = []
        for point in points:
            actual, covering = combine(errors, starts, point)
            expected = float(stored[point])
            diff, tolerance = abs(actual-expected), ATOL+RTOL*abs(expected)
            spots.append(dict(index=point, timestamp_ns=int(times[point]),
                covering_starts=starts[covering].tolist(), saved_gpu_score=expected,
                independent_cpu_score=actual, absolute_difference=diff,
                tolerance=tolerance, passed=diff <= tolerance))
        assert sha(checkpoint_path) == checkpoint_sha and sha(score_path) == score_sha
        passed = all(spot['passed'] for spot in spots)
        reports.append(dict(job=job, checkpoint_sha256=checkpoint_sha,
            assessment_score_sha256=score_sha, assessed_receipt_sha256=sha(assessed / 'assessed.json'),
            selected_epoch=verified['selected_epoch'], distinct_windows=len(starts),
            missing_timestamp_included=bool(len(missing)), passed=passed, spots=spots))
        print(args.split, job['name'], 'PASS' if passed else 'FAIL', len(spots), 'spots', flush=True)
        del model, saved
    passed = all(r['passed'] for r in reports)
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), passed=passed,
        split=args.split, protocol_sha256=protocol, joint_selection_sha256=selection_sha,
        calibration_audit_sha256=sha(args.calibration_audit), preparation_audit_sha256=sha(args.preparation_audit),
        completed_models=len(reports), spot_count=sum(len(r['spots']) for r in reports),
        rtol=RTOL, atol=ATOL, self_checks=tests, reports=reports,
        verifier_sha256=sha(Path(__file__)), core_verifier_sha256=sha(ROOT / 'scripts/research/verify_pca_inference_spots.py'),
        limitations=['Frozen model architecture reused for CPU inference',
                     'Independent source scaling, projection/inverse, windows and aggregation',
                     'Deterministic timestamp spots; not full-window inference replay',
                     'No target fitting, normalization, threshold tuning or label-based spot selection'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('PASSED' if passed else 'FAILED', args.split, result['spot_count'], 'spots')
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
