"""Build compact, verified native-Mission2 result exports and academic report.

Read-only with respect to the frozen experiment. No selection, fitting or tuning.
Run with the bundled document Python, after the independent results audit passes.
"""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results_longrun/mission2_native_20261218_v1'
TABLES = ROOT / 'docs/research/tables/mission2-research-2026-12-18'
OUT = ROOT / 'outputs/mission2-native-20261220'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def key(row):
    return tuple(row[k] for k in ('job', 'split', 'period', 'scope', 'event_definition'))


def gate():
    audit = read(RUN / 'assessment-verification.json')
    assert audit['passed'] and audit['metric_records'] == audit['event_id_records'] == 280
    assert len(audit['components']) == 112 and audit['predictions_fully_replayed']
    assert sha(RUN / 'assessment-report/complete.json') == audit['report_receipt_sha256']
    assert sha(RUN / 'assessment-freeze.json') == audit['assessment_freeze_sha256']
    assert sha(RUN / 'assessment-preparation-verification.json') == audit['preparation_audit_sha256']
    assert sha(ROOT / 'scripts/research/verify_mission2_native_assessment.py') == audit['verifier_sha256']
    for freeze in ('freeze.json', 'assessment-freeze.json'):
        for p, h in read(RUN / freeze)['source'].items():
            assert sha(ROOT / p) == h, p
    receipt = read(RUN / 'assessment-report/complete.json')
    for p, h in receipt['files'].items():
        assert sha(RUN / 'assessment-report' / p) == h, p
    rows = read(RUN / 'assessment-report/metrics.json')
    ids = read(RUN / 'assessment-report/event-ids.json')
    assert len({key(r) for r in rows}) == len({key(r) for r in ids}) == 280
    index = {key(r): r for r in ids}
    for row in rows:
        item = index[key(row)]
        assert len(item['detected']) == row['TPe'] and len(item['missed']) == row['FNe']
    return rows, ids


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def md_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    rows, identities = gate()
    OUT.mkdir(exist_ok=True)
    idx = {key(r): r for r in rows}
    id_idx = {key(r): r for r in identities}
    jobs = read(RUN / 'freeze.json')['jobs']
    labels = pd.read_csv(ROOT / 'data/ESA-Mission2/labels.csv').merge(
        pd.read_csv(ROOT / 'data/ESA-Mission2/anomaly_types.csv'), on='ID', validate='many_to_one')
    for name in ('StartTime', 'EndTime'):
        labels[name] = pd.to_datetime(labels[name], utc=True)
    assessment = labels[(labels.EndTime >= pd.Timestamp('2001-10-01', tz='UTC')) &
                        (labels.StartTime <= pd.Timestamp('2003-06-30 23:59:42', tz='UTC'))]
    anomaly = assessment[assessment.Category == 'Anomaly']
    prep = read(RUN / 'prepared/preparation.json')
    full = {c for values in prep['groups'].values() for c in values}
    reference = {f'channel_{n}' for n in range(18, 29)}
    inventory = []
    for name, group in anomaly.groupby('ID', sort=True):
        channels = sorted(set(group.Channel), key=lambda x: int(x.split('_')[1]))
        inventory.append(dict(ID=name, annotated_channels=channels,
            reference_input_covered=bool(set(channels) & reference),
            full_input_covered=bool(set(channels) & full)))
    assert len(inventory) == 6
    assert {r['ID'] for r in inventory if r['reference_input_covered']} == {'id_631'}
    assert all(r['full_input_covered'] for r in inventory)
    joined = [dict(**row, detected_ids=json.dumps(id_idx[key(row)]['detected']),
                   missed_ids=json.dumps(id_idx[key(row)]['missed'])) for row in rows]
    csv_write(TABLES / 'verified_metrics_20261220.csv', rows)
    csv_write(TABLES / 'verified_event_ids_20261220.csv', [dict(**{k:v for k,v in r.items() if k not in ('detected','missed')},
        detected_ids=json.dumps(r['detected']), missed_ids=json.dumps(r['missed'])) for r in identities])
    csv_write(TABLES / 'verified_results_with_ids_20261220.csv', joined)
    for name in ('assessment-verification.json',):
        (TABLES / name).write_bytes((RUN / name).read_bytes())
    (TABLES / 'assessment-input-coverage-20261220.json').write_text(json.dumps(dict(
        time=datetime.now(timezone.utc).isoformat(), interpretation='Annotation input coverage, not detection or localization',
        inventory=inventory, reference_covered=1, full_covered=6,
        labels_sha256=sha(ROOT/'data/ESA-Mission2/labels.csv'),
        types_sha256=sha(ROOT/'data/ESA-Mission2/anomaly_types.csv')), indent=2)+'\n')
    primary, calibration, all_scope = [], [], []
    for job in jobs:
        name = job['name']; panel = 'Reference' if job['panel']=='reference' else 'Full'
        method = {'robust':'Robust','iforest':'Isolation Forest','regime':'PCA/K-means/LOF'}[job['method']]
        seed = 'det.' if job['seed'] is None else str(job['seed'])
        r = idx[(name,'assessment','pooled','whole_system','anomaly_only')]
        a = idx[(name,'assessment','pooled','whole_system','all_events')]
        primary.append([panel,method,seed,f"{r['EW_F_0.50']:.6f}",f"{r['TPe']}/6",str(r['FPe']),
                        f"{100*r['nominal_false_alarm_rate']:.6f}",f"{a['EW_F_0.50']:.6f}"])
        c = idx[(name,'calibration','pooled','whole_system','anomaly_only')]
        calibration.append([panel,method,seed,f"{c['EW_F_0.50']:.6f}",f"{c['TPe']}/5",str(c['FPe']),str(c['persistence'])])
        for scope in ('whole_system','reference'):
            for definition in ('anomaly_only','all_events'):
                z=idx[(name,'assessment','pooled',scope,definition)]
                all_scope.append([name,scope,definition,f"{z['EW_F_0.50']:.6f}",f"{z['TPe']}/{z['num_true_events']}",str(z['FPe'])])
    paragraphs = {
      'abstract': 'Fourteen target-trained Mission2 model collections were evaluated using settings fixed before assessment. Reference-panel Isolation Forest detected one of six systemwide anomaly IDs in each seed (corrected event F0.5 about 0.50). Every model missed id_631, the sole anomaly annotated on reference channels 18-28. Full-panel robust and regime models detected two IDs but generated 3410-3422 false-alarm events. These results establish a reproducible baseline, not a satisfactory Mission2 anomaly detector or robust generalization.',
      'design': 'Training used Mission2 data from 2000, calibration January-September 2001, and assessment October 2001-June 2003. The two fixed panels were the official 11-channel reference (18-28) and all 47 target channels in 13 metadata groups. The 14 collections comprise one deterministic robust model plus Isolation Forest and PCA/K-means/LOF seeds 42, 43, 44 for each panel; there are 112 group components. This is target-trained learning, not Mission1-to-Mission2 transfer and not an exact reproduction of an external implementation.',
      'preparation': 'Observations were causally aligned to an 18-second grid with a 600-second maximum age. Sixty-four-step windows provide eight features per channel, including levels, changes, local moments, group residuals and availability. Positive raw/feature IQRs were retained even for tiny units. True-anomaly and communication-gap training windows were excluded with a 600-second post-event margin; rare events remained benign training evidence. Training annotation use is explicit. Sampling was capped at 50,000 windows per group, with disjoint fitting and score-normalization rows; overlapping temporal windows still limit independence.',
      'selection': 'Calibration used corrected unique-ID anomaly-only event F0.5 under a 1% nominal-time false-alarm cap, with predeclared empirical quantiles, a no-alarm candidate and causal persistence 1, 3, 10. All 14 selections were jointly frozen before assessment. Thresholds, model parameters, channel panels and seeds were not changed after seeing assessment. The calibration cap is not a guarantee of assessment false-alarm rate. Annual figures slice continuous predictions without new selection or persistence resets.',
      'scope': 'Whole-system evaluation credits a predicted interval that overlaps an annotated event ID, regardless of which input channel generated the alarm; it does not establish localization or causation. Reference-input coverage includes only id_631 (1/6 anomalies), while all 47 targets cover 6/6. Reference models receive systemwide id_635 temporal-overlap credit even though its annotations are outside 18-28. All 14 models score 0 for the sole reference-scope anomaly. Score availability is 99.992816% of assessment grid timestamps for every model, which is not an anomaly-detection rate.',
      'events': 'The assessment contains six anomaly IDs: id_612, id_615, id_622, id_631, id_635, id_644. Reference robust and all Isolation Forest models detected id_635; reference regime seed 42 detected none and seeds 43/44 detected id_635. Full robust and all full regime models detected id_622 and id_635. No model detected id_612, id_615, id_631 or id_644. Whole-system combined evaluation contains 362 anomaly-or-rare-event IDs; reference-scope combined evaluation contains 350. High combined scores are dominated by rare-event detection and must not be interpreted as reliable anomaly detection.',
      'audit': 'The implementation passed 245 thesis tests. Full independent train/calibration preparation replay covered 26 group/split combinations, 144,158,400 raw values and 1,153,267,200 feature entries, with 52 saved sample plans. Assessment replay covered 47 channels, 13 groups, 143,932,800 raw values and 1,151,462,400 feature entries. Calibration execution verification covered 504 grid rows and 112 components. The final independent audit passed all 280 metric records and 280 detected/missed-ID records, full prediction and aggregation replay, and predetermined inference spots across 112 components. Inference spots are not full independent model-inference replay.',
      'failures': 'The first preparation attempt failed rolling-variance parity due to numerical cancellation; it was preserved and replaced before fitting/freezing, with unchanged test tolerances. The first calibration auditor failed the centroid-distance IQR check for full-panel group 27 in all three regime seeds. A near-constant channel 96 feature has scale about 1.33e-15, yielding standardized values around 1e14-1e15. Native library arithmetic reproduces the saved values, whereas more stable coordinate-difference arithmetic does not. A separate auditor reproduces the frozen norm/dot operation order at unchanged tolerances. This verifies execution, not numerical robustness; the original failure remains. A pre-assessment-freeze duplicate import-path metadata failure was also preserved and corrected before freeze without changing installed packages or the runtime guard. No real fit or scoring execution failure occurred.',
      'compute': 'The fit/calibration service ran 19 December 11:18:18–12:03:39 UTC (2,721.718 seconds including checks and calibration). Actual component fit calls plus serialization totaled 77.373 seconds. Assessment scoring ran 19 December 23:53:12 to 20 December 01:47:05 UTC (about 6,833 seconds), with 6,750.150 seconds summed component score-call time. Systemd recorded 12,167.499 CPU seconds, 4.6 GiB peak memory and 0 swap for scoring. Two CPU threads were used; no GPU or additional neural training was required. Waiting between stages is excluded from training/scoring compute.',
      'limits': 'These are reused benchmark periods with five calibration and six assessment anomalies, three stochastic seeds, anonymized channel metadata, annotation-assisted training and target-label calibration. There is no fresh external holdout. The study changes preparation, features, detector families, score aggregation and selection together, so it does not isolate a causal benefit of small-unit normalization. Full-panel numerical sensitivity and high false-alarm rates remain material limitations. Neither high combined-event scores nor successful verification establishes the thesis F0.5>=0.85 target, deployment readiness or robust generalization.',
      'next': 'A defensible next step is a separately declared training/calibration-only investigation of near-constant engineered-feature scaling and group score dominance, followed by a matched numerical-stability ablation. The existing frozen models/results must remain intact. Any new detector should compare against these baselines under a protocol fixed before assessment, label reused-assessment findings as exploratory, and seek genuinely new temporal or mission validation before a generalization claim. Prior fixed-mapping and PCA transfer failures do not prove every transfer method impossible; a shared channel-independent temporal representation remains a hypothesis, not a demonstrated solution.'
    }
    primary_headers=['Panel','Method','Seed','Anomaly F0.5','Detected','FP events','Nominal FPR (%)','All-event F0.5']
    cal_headers=['Panel','Method','Seed','Anomaly F0.5','Detected','FP events','Persistence']
    md=['# Mission2 native baseline: verified assessment results','', '20 December 2026','',
        '## Abstract','',paragraphs['abstract'],'','## Design and methods','',paragraphs['design'],'',paragraphs['preparation'],'',paragraphs['selection'],'',
        '## Primary assessment results','', 'Whole-system scope, October 2001-June 2003. Every model and seed is retained. Nominal FPR is a duration fraction expressed as percent.','',
        md_table(primary_headers,primary),'', '## Scope, input coverage and event identities','',paragraphs['scope'],'',paragraphs['events'],'',
        md_table(['ID','Annotated channels','Reference input coverage','Full input coverage'],[[r['ID'],', '.join(c.replace('channel_','') for c in r['annotated_channels']),str(r['reference_input_covered']),str(r['full_input_covered'])] for r in inventory]),'',
        '## Calibration results','',paragraphs['selection'],'',md_table(cal_headers,calibration),'',
        '## Both evaluation scopes and event definitions','',md_table(['Model','Scope','Definition','F0.5','Detected / IDs','FP events'],all_scope),'',
        '## Verification and retained failures','',paragraphs['audit'],'',paragraphs['failures'],'',
        '## Compute','',paragraphs['compute'],'','## Limitations and next research step','',paragraphs['limits'],'',paragraphs['next'],'',
        '## Reproducibility and references','',
        '- [Frozen protocol](mission2-native-baseline-protocol-2026-12-18.md) and [external evidence review](mission2-solution-research-2026-12-18.md).',
        '- [All 280 verified metrics](tables/mission2-research-2026-12-18/verified_metrics_20261220.csv), [all 280 ID records](tables/mission2-research-2026-12-18/verified_event_ids_20261220.csv), and [joined records](tables/mission2-research-2026-12-18/verified_results_with_ids_20261220.csv). Annual and calibration detail are retained.',
        '- [Independent assessment verification](tables/mission2-research-2026-12-18/assessment-verification.json) and [input-coverage inventory](tables/mission2-research-2026-12-18/assessment-input-coverage-20261220.json).',
        '- [Official ESA-ADB benchmark paper](https://data.mlr.press/assets/pdf/v03-23.pdf), including the Mission2 reference panel.',
        '- [Scikit-learn Euclidean-distance documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.euclidean_distances.html), explaining norm/dot numerical cancellation. The installed library was inspected directly during the retained diagnostic.',
        '', 'The historical report receipt remains marked unverified by design; the separate, later audit receipt establishes verification. Migration artifacts remain preserved; no destination-copy verification is claimed.','']
    report=ROOT/'docs/research/mission2-native-results-2026-12-20.md'
    report.write_text('\n'.join(md))
    payload=dict(metrics=rows,identities=identities,joined=joined,primary=primary,calibration=calibration,inventory=inventory,paragraphs=paragraphs,
                 source_verification_sha256=sha(RUN/'assessment-verification.json'))
    (OUT/'workbook-data.json').write_text(json.dumps(payload,indent=2)+'\n')
    pdfmetrics.registerFont(TTFont('DejaVu', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
    pdfmetrics.registerFont(TTFont('DejaVuBold', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
    styles=getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = 'DejaVuBold' if style.name in ('Title','Heading1','Heading2') else 'DejaVu' 
    styles.add(ParagraphStyle(name='BodyCustom',fontName='DejaVu',fontSize=9.5,leading=13,spaceAfter=9))
    styles.add(ParagraphStyle(name='CellCustom',fontName='DejaVu',fontSize=8,leading=10))
    story=[]
    def para(text):return Paragraph(escape(text),styles['BodyCustom'])
    def heading(text):story.append(Paragraph(escape(text),styles['Heading2']))
    def table(headers, data, widths):
        values=[[Paragraph(escape(str(x)),styles['CellCustom']) for x in row] for row in [headers]+data]
        t=Table(values,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8edf2')),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#8091a5')),('BOTTOMPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f6f7f9')])]))
        story.append(t);story.append(Spacer(1,10))
    story += [Paragraph('Mission2 native baseline',styles['Title']),para('Verified assessment results | 20 December 2026'),para(paragraphs['abstract'])]
    heading('Primary assessment: all six anomaly IDs')
    table(primary_headers,primary,[59,108,33,63,55,53,78,70])
    story.append(para('Reference = channels 18-28; Full = all 47 targets. All-event scores include rare events. Rows are reported in the frozen design order, not ranked or selected from assessment.'))
    story.append(PageBreak());heading('Scope and event identity')
    story.extend([para(paragraphs['scope']),para(paragraphs['events'])])
    table(['ID','Annotated channel numbers','Reference','Full'],[[r['ID'],', '.join(c.replace('channel_','') for c in r['annotated_channels']),str(r['reference_input_covered']),str(r['full_input_covered'])] for r in inventory],[55,327,68,69])
    heading('Verification and failures');story.extend([para(paragraphs['audit']),para(paragraphs['failures'])])
    story.append(PageBreak());heading('Methods and calibration')
    story.extend([para(paragraphs['design']),para(paragraphs['preparation']),para(paragraphs['selection'])])
    table(cal_headers,calibration,[59,134,40,82,61,65,78])
    story.append(PageBreak());heading('Compute and limits')
    story.extend([para(paragraphs['compute']),para(paragraphs['limits'])]);heading('Next research step');story.append(para(paragraphs['next']))
    heading('Evidence and references')
    for s in ['Complete 280-row metrics and event-ID exports, all seeds, calibration/annual figures and independent receipts accompany this report.',
              'Protocol: mission2-native-baseline-protocol-2026-12-18.md. Evidence review: mission2-solution-research-2026-12-18.md.',
              'ESA-ADB official benchmark paper: https://data.mlr.press/assets/pdf/v03-23.pdf',
              'Scikit-learn distance arithmetic: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.euclidean_distances.html',
              'No migration destination-copy verification is claimed. No historical experiment or frozen model was rewritten.']:
        story.append(para(s))
    pdf=OUT/'mission2-native-results-20261220.pdf'
    def footer(canvas,doc):
        canvas.setFont('DejaVu',8);canvas.setFillColor(colors.HexColor('#66717e'));canvas.drawString(38,23,'ESA-ADB | Mission2 native baseline | Verified 20 December 2026');canvas.drawRightString(A4[0]-38,23,str(doc.page))
    SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=38,leftMargin=38,topMargin=35,bottomMargin=37).build(story,onFirstPage=footer,onLaterPages=footer)
    receipt=dict(time=datetime.now(timezone.utc).isoformat(),passed=True,metric_records=280,event_id_records=280,
        assessment_verification_sha256=sha(RUN/'assessment-verification.json'),report_sha256=sha(report),pdf_sha256=sha(pdf),
        builder_sha256=sha(__file__),pdf_visual_verification_pending=True,
        files={str(p.relative_to(ROOT)):sha(p) for p in (TABLES/'verified_metrics_20261220.csv',TABLES/'verified_event_ids_20261220.csv',TABLES/'verified_results_with_ids_20261220.csv')})
    (TABLES/'compact-exports-20261220.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
