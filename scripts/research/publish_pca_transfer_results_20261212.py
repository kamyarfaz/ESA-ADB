"""Publish verified PCA evaluation tables, then download and compare all rows."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import wandb

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results_longrun/pca_transfer_20261205_v1'
TABLES = ROOT / 'docs/research/tables/pca-transfer-2026-12-05'
OUT = ROOT / 'outputs/pca-transfer-20261212'
PROJECT = 'kamyarfaz-politecnico-di-torino/esa-thesis-finetuning'
GROUP = 'source-only-pca-transfer-20261205-v1-evaluation'
METRICS = ['EW_F_0.50', 'EW_precision', 'EW_recall', 'TPe', 'FPe', 'FNe',
           'num_true_events', 'num_pred_events', 'alarming_precision',
           'nominal_seconds', 'false_positive_seconds', 'nominal_false_alarm_rate',
           'false_alarms_per_day']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def gate():
    audit = json.loads((TABLES / 'assessment-results-20261212.json').read_text())
    assert audit['passed'] and audit['metric_rows'] == 864 and audit['assessed_runs'] == 36
    assert sha(RUN / 'metrics.csv') == sha(TABLES / 'verified_results.csv') == audit['metrics_sha256']
    assert sha(RUN / 'selection_complete.json') == audit['joint_selection_sha256']
    assert sha(RUN / 'frozen/protocol.json') == audit['protocol_sha256']
    plan = json.loads((RUN / 'frozen/protocol.json').read_text())
    for path, digest in plan['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    assert sha(Path(plan['installed_service'])) == plan['service_sha256']
    selections = json.loads((RUN / 'selection_complete.json').read_text())['selections']
    assert len(selections) == 18
    for s in selections:
        for name, key in [('model.pt', 'model_sha256'), ('trained.json', 'trained_sha256')]:
            assert sha(RUN / 'runs' / s['job']['name'] / name) == s[key]
    for name in ['calibration-20261211T1659Z.json', 'inference-calibration-20261211T1659Z.json',
                 'assessment-preparation-m1-20261211T1659Z.json', 'assessment-preparation-m2-20261212.json',
                 'inference-assessment-m1-20261212.json', 'inference-assessment-m2-20261212.json',
                 'final-frozen-check-20261212.json']:
        assert json.loads((TABLES / name).read_text())['passed'], name
    df = pd.read_csv(TABLES / 'verified_results.csv', dtype={'period': str})
    ids = pd.read_csv(TABLES / 'verified_event_ids.csv', dtype={'period': str})
    assert len(df) == len(ids) == 864
    keys = ['name', 'mission', 'period', 'event_definition', 'scope']
    assert not df.duplicated(keys).any() and not ids.duplicated(keys).any()
    joined = df.merge(ids, on=list(ids.columns[:9]), validate='one_to_one')
    for row in joined.itertuples():
        assert len(json.loads(row.detected_ids)) == row.TPe
        assert len(json.loads(row.missed_ids)) == row.FNe
    return audit, selections, df, ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    audit, selections, df, ids = gate()
    if args.check_only:
        print('Publication gate passed: 18 selected models, 864 metrics/ID rows, frozen source/service.')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    path = TABLES / 'wandb-evaluation.json'
    done = json.loads(path.read_text()) if path.exists() else {}
    for i, selection in enumerate(selections, 1):
        job = selection['job']; key = job['name']
        frame = df[df.name == key].reset_index(drop=True)
        events = ids[ids.name == key].reset_index(drop=True)
        assert len(frame) == len(events) == 48
        if key in done:
            continue
        rid = f'pca1205-eval-{i:02d}-s{job["seed"]}'
        config = {**job, 'source_mission': 1, 'source_training': '2000-2005',
                  'source_calibration': '2006', 'assessment_m1': '2007-2013',
                  'assessment_m2': '2001-10-01 to 2003-06-30',
                  'model_sha256': selection['model_sha256'], 'selected_rule': selection['rule'],
                  'assessment_used_for_selection': False, 'target_fitting': False,
                  'independently_verified': True, 'reused_benchmark': True,
                  'target_informed_unstable_historical_mapping': True,
                  'source_only_learning_conditional_on_mapping': True,
                  'target_anomaly_count': 6, 'seeds': [42, 43, 44],
                  'verification_sha256': sha(TABLES / 'assessment-results-20261212.json'),
                  'protocol_sha256': audit['protocol_sha256'],
                  'score': 'inverse PCA original scaled channel window MSE, overlap average, channel max',
                  'limitations': 'Reused benchmark; six target anomalies; three seeds; anonymized unstable target-informed map; changed preparation/calibration/representation/score; added compute; host reboot/driver change; no robust generalization claim.'}
        with wandb.init(entity=PROJECT.split('/')[0], project=PROJECT.split('/')[1],
                        id=rid, resume='allow', name='verified-' + key, group=GROUP,
                        job_type='verified-evaluation', mode='online', dir=str(OUT), config=config,
                        settings=wandb.Settings(disable_git=True, save_code=False)) as run:
            run.log({'assessment/annual_and_pooled': wandb.Table(dataframe=frame),
                     'assessment/event_ids': wandb.Table(dataframe=events)})
            for _, row in frame[frame.period == 'pooled'].iterrows():
                prefix = f'assessment/m{row.mission}/{row.event_definition}/{row.scope}/'
                for metric in METRICS:
                    run.summary[prefix + metric] = float(row[metric])
            run.summary['metric_rows'] = 48
            run.summary['independently_verified'] = True
            record = dict(id=rid, url=run.url, name=key, metric_rows=48)
        done[key] = record
        path.write_text(json.dumps(done, indent=2) + '\n')
        print('Published', key, flush=True)
    checked = []
    api = wandb.Api(timeout=60)
    for selection in selections:
        key = selection['job']['name']; record = done[key]
        cloud_run = api.run(PROJECT + '/' + record['id'])
        assert cloud_run.state == 'finished'
        for k, v in selection['job'].items():
            assert cloud_run.config[k] == v
        assert cloud_run.config['assessment_used_for_selection'] is False
        assert cloud_run.config['target_fitting'] is False
        assert cloud_run.config['model_sha256'] == selection['model_sha256']
        cloud = OUT / 'cloud-check' / record['id']
        cloud_run.file('wandb-summary.json').download(root=str(cloud), replace=True)
        summary = json.loads((cloud / 'wandb-summary.json').read_text())
        assert summary['metric_rows'] == 48 and summary['independently_verified']
        for label, expected in [('assessment/annual_and_pooled', df[df.name == key]),
                                ('assessment/event_ids', ids[ids.name == key])]:
            filename = summary[label]['path']
            cloud_run.file(filename).download(root=str(cloud), replace=True)
            table = json.loads((cloud / filename).read_text())
            actual = pd.DataFrame(table['data'], columns=table['columns'])
            pd.testing.assert_frame_equal(actual, expected.reset_index(drop=True),
                                          check_dtype=False, rtol=1e-12, atol=1e-12)
        for _, row in df[(df.name == key) & (df.period == 'pooled')].iterrows():
            prefix = f'assessment/m{row.mission}/{row.event_definition}/{row.scope}/'
            for metric in METRICS:
                assert np.isclose(summary[prefix + metric], row[metric], rtol=1e-12, atol=1e-12)
        checked.append({**record, 'state': cloud_run.state})
        print('Downloaded metrics and IDs verified', key, flush=True)
    (TABLES / 'wandb-cloud-verification.json').write_text(json.dumps(dict(
        verified=True, checked_at_utc=datetime.now(timezone.utc).isoformat(),
        group_url='https://wandb.ai/' + PROJECT + '/groups/' + GROUP,
        runs=18, downloaded_metric_rows=864, downloaded_event_id_rows=864,
        summary_numeric_values_checked=18*8*len(METRICS), checked=checked), indent=2) + '\n')


if __name__ == '__main__':
    main()
