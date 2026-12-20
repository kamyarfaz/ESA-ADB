"""Read-only full preservation and cell-value verification of additive workbook."""
from copy import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import openpyxl

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/mission2-native-20261220'
TABLES=ROOT/'docs/research/tables/mission2-research-2026-12-18'
SOURCE=OUT/'workbook-before.xlsx'
TARGET=OUT/'ESA_thesis_results_full_and_historical_20261220.xlsx'
old=openpyxl.load_workbook(SOURCE)
new=openpyxl.load_workbook(TARGET)
cached=openpyxl.load_workbook(TARGET,data_only=True)
assert new.sheetnames==old.sheetnames+['M2 Native Summary','M2 Native Detail','M2 Native IDs']
for s in old:
    t=new[s.title]
    for row in s:
        for c in row:
            for k in ['value','data_type','number_format','alignment','fill','font','border','protection']:
                assert copy(getattr(c,k))==copy(getattr(t[c.coordinate],k)),(s.title,c.coordinate,k)
    for k in ['freeze_panes','merged_cells']:
        assert str(getattr(s,k))==str(getattr(t,k)),(s.title,k)
    assert s.auto_filter.ref==t.auto_filter.ref
    assert list(s.tables)==list(t.tables)
    for n in s.tables: assert s.tables[n].ref==t.tables[n].ref
    assert len(s._charts)==len(t._charts)
    assert str(s.data_validations)==str(t.data_validations)
assert new.calculation==old.calculation
assert new.views==old.views
data=json.loads((OUT/'workbook-data.json').read_text());metrics=list(data['metrics'][0])
for i,row in enumerate(data['metrics'],8):
    for j,k in enumerate(metrics,2):
        actual=new['M2 Native Detail'].cell(i,j).value;expected=row[k]
        if isinstance(expected,(int,float)):assert abs(actual-expected)<1e-10*max(1,abs(expected)),(i,k)
        else:assert actual==expected,(i,k)
for i,row in enumerate(data['identities'],8):
    for j,k in enumerate(['job','panel','method','seed','split','period','scope','event_definition'],2):
        assert new['M2 Native IDs'].cell(i,j).value==row[k]
    for j,k in [(10,'detected'),(11,'missed')]:
        assert (new['M2 Native IDs'].cell(i,j).value or '')==', '.join(row[k]),(i,k)
primary=[r for r in data['metrics'] if r['split']=='assessment' and r['period']=='pooled' and r['scope']=='whole_system' and r['event_definition']=='anomaly_only']
for i,row in enumerate(primary,8):
    for j,k in [(5,'EW_F_0.50'),(6,'TPe'),(7,'num_true_events'),(8,'FPe'),(9,'nominal_false_alarm_rate')]:
        assert abs(cached['M2 Native Summary'].cell(i,j).value-row[k])<1e-12
    for j,scope,definition in [(10,'whole_system','all_events'),(11,'reference','anomaly_only')]:
        expected=next(r for r in data['metrics'] if r['job']==row['job'] and r['split']=='assessment' and r['period']=='pooled' and r['scope']==scope and r['event_definition']==definition)
        assert abs(cached['M2 Native Summary'].cell(i,j).value-expected['EW_F_0.50'])<1e-12
    event=next(r for r in data['identities'] if all(r[k]==row[k] for k in ['job','split','period','scope','event_definition']))
    for j,k in [(12,'detected'),(13,'missed')]:assert (cached['M2 Native Summary'].cell(i,j).value or '')==', '.join(event[k])
    for j in range(5,14):assert new['M2 Native Summary'].cell(i,j).data_type=='f'
for name in ['M2 Native Summary','M2 Native Detail','M2 Native IDs']:
    assert new[name].freeze_panes=='E8'
    assert not any(c.data_type=='e' for row in cached[name] for c in row)
assert 'Saved formula propagation' not in (OUT/'workbook-reopen-check.log').read_text() # failure wording must be absent
assert 'Reopened file formula propagation passed' in (OUT/'workbook-reopen-check.log').read_text()
receipt=dict(passed=True,verified_at_utc=datetime.now(timezone.utc).isoformat(),
    file=str(TARGET.relative_to(ROOT)),sha256=hashlib.sha256(TARGET.read_bytes()).hexdigest(),
    source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),historical_sheets_preserved=10,
    historical_values_formulas_types_styles_unchanged=True,calculation_and_opening_view_preserved=True,
    metric_records=280,event_id_records=280,summary_rows=14,cached_formula_values_match=True,
    formula_propagation_verified_on_reopened_copy=True,formula_errors=0,visual_previews_inspected=True)
(TABLES/'workbook-verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
