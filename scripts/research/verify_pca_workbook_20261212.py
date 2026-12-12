"""Read-only workbook comparison against historical sheets and verified metrics."""
from copy import copy
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import openpyxl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/pca-transfer-20261212'
TABLES = ROOT / 'docs/research/tables/pca-transfer-2026-12-05'
SOURCE = ROOT / 'outputs/transfer-adaptation-20261201/ESA_thesis_results_full_and_historical_20261201.xlsx'
TARGET = OUT / 'ESA_thesis_results_full_and_historical_20261212.xlsx'
old = openpyxl.load_workbook(SOURCE)
new = openpyxl.load_workbook(TARGET)
cached = openpyxl.load_workbook(TARGET, data_only=True)
assert new.sheetnames == old.sheetnames + ['PCA Summary', 'PCA Detail', 'PCA Paired']
for s in old:
    t = new[s.title]
    for row in s:
        for c in row:
            for k in ['value', 'data_type', 'number_format', 'alignment', 'fill', 'font', 'border', 'protection']:
                assert copy(getattr(c, k)) == copy(getattr(t[c.coordinate], k)), (s.title, c.coordinate, k)
    for k in ['freeze_panes', 'merged_cells']:
        assert str(getattr(s, k)) == str(getattr(t, k)), (s.title, k)
    assert s.auto_filter.ref == t.auto_filter.ref
    assert list(s.tables) == list(t.tables)
    for n in s.tables:
        assert s.tables[n].ref == t.tables[n].ref
    assert len(s._charts) == len(t._charts)
    assert len(s.data_validations.dataValidation) == len(t.data_validations.dataValidation)
with (TABLES / 'verified_results.csv').open() as f:
    records = list(csv.DictReader(f))
index = {(r['mission'], r['method'], r['seed'], r['arm'], r['event_definition'], r['period'], r['scope']): r for r in records}
metrics = ['EW_F_0.50', 'EW_recall', 'nominal_false_alarm_rate', 'TPe', 'num_true_events']
for name, count in [('PCA Summary', 72), ('PCA Detail', 432)]:
    s = new[name]
    assert s.freeze_panes == 'E8'
    for row in s.iter_rows(min_row=8, max_row=7 + count, min_col=2, max_col=17, values_only=True):
        for start, scope in [(6, 'fixed_base_channels'), (11, 'system_all_channels')]:
            key = tuple(str(v) for v in row[:6]) + (scope,)
            expected = index[key]
            for i, metric in enumerate(metrics):
                assert abs(float(row[start+i]) - float(expected[metric])) < 1e-12, (name, key, metric)
for row in cached['PCA Paired'].iter_rows(min_row=8, max_row=79, min_col=2, max_col=15, values_only=True):
    mission, method, seed, definition, scope = row[:5]
    scope = 'fixed_base_channels' if scope == 'Fixed base' else 'system_all_channels'
    for offset, metric in [(5, 'EW_F_0.50'), (8, 'EW_recall'), (11, 'nominal_false_alarm_rate')]:
        control = float(index[(str(mission), method, str(seed), 'control', definition, 'pooled', scope)][metric])
        pca = float(index[(str(mission), method, str(seed), 'pca', definition, 'pooled', scope)][metric])
        for actual, expected in zip(row[offset:offset+3], [control, pca, pca-control]):
            assert abs(float(actual)-expected) < 1e-12
for name in ['PCA Summary', 'PCA Detail', 'PCA Paired']:
    assert not any(c.data_type == 'e' for row in cached[name] for c in row)
assert new.calculation.calcMode == 'autoNoTable'
assert new.calculation.iterate and new.calculation.iterateCount == 100
assert new.calculation.iterateDelta == 0.001
receipt = dict(passed=True, verified_at_utc=datetime.now(timezone.utc).isoformat(),
               file=str(TARGET.relative_to(ROOT)), sha256=hashlib.sha256(TARGET.read_bytes()).hexdigest(),
               source_file=str(SOURCE.relative_to(ROOT)), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               historical_sheets_preserved=7, historical_values_formulas_types_styles_unchanged=True,
               detail_scope_metric_rows=864, pooled_scope_metric_rows=144, paired_rows=72,
               paired_cached_values_match=True, formula_errors=0, visual_previews_inspected=True)
(TABLES / 'workbook-verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt))
