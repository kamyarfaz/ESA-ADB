"""Post-hoc descriptive input diagnostic; no fitting or experiment mutation."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[2]
    run = root / 'results_longrun/pca_transfer_20261205_v1'
    prep = run / 'prepared/m2_assessment'
    complete = json.loads((prep / 'complete.json').read_text())
    inputs = {}
    for name in ['values.npy', 'metadata.json']:
        digest = sha256(prep / name)
        assert digest == complete['files'][name], name
        inputs[str((prep / name).relative_to(root))] = digest
    values = np.load(prep / 'values.npy', mmap_mode='r', allow_pickle=False)
    meta = json.loads((prep / 'metadata.json').read_text())
    panels = {}
    for panel in ['base', 'expanded']:
        path = run / 'projections' / (panel + '.npz')
        inputs[str(path.relative_to(root))] = sha256(path)
        rows = []
        with np.load(path, allow_pickle=False) as projection:
            config = json.loads(projection['metadata'].item())
            for i, (source, target) in enumerate(zip(config['source_features'], config['target_features'])):
                col = values[:, meta['features'].index(target)]
                finite = np.isfinite(col)
                z = (col[finite].astype(np.float64) - float(projection['median'][i])) / float(projection['scale'][i])
                rows.append(dict(source=source, target=target, finite_count=int(finite.sum()),
                                 unavailable_fraction=float(1 - finite.mean()),
                                 source_median=float(projection['median'][i]),
                                 source_iqr_scale=float(projection['scale'][i]),
                                 preclip_scaled_quantiles_p01_p50_p99=np.quantile(z, [0.01, 0.5, 0.99]).tolist(),
                                 clipped_low_fraction=float(np.mean(z < -config['clip'])),
                                 clipped_high_fraction=float(np.mean(z > config['clip']))))
        panels[panel] = rows
    receipt = root / 'docs/research/tables/pca-transfer-2026-12-05/compact-results-verification-20261212.json'
    inputs[str(receipt.relative_to(root))] = sha256(receipt)
    diagnostics = json.loads(receipt.read_text())['mission2_diagnostics']
    ratios = [r['score_min'] / r['source_threshold'] for r in diagnostics]
    output = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                  diagnostic='Post-hoc descriptive; all finite assessment readings, not nominal-only. No fitting, tuning, or causal ablation.',
                  formula='float64 z=(target_value-source_training_median)/source_training_IQR_scale; clipping at +/-10',
                  input_sha256=inputs, panels=panels,
                  model_count=len(diagnostics),
                  minimum_target_score_to_source_threshold_ratio_range=[min(ratios), max(ratios)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'models': len(diagnostics), 'minimum_score_threshold_ratio_range': [min(ratios), max(ratios)]}))


if __name__ == '__main__':
    main()
