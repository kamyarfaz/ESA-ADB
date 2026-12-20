"""Publish audited native Mission2 evaluations and verify fresh cloud downloads."""
import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import wandb

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results_longrun/mission2_native_20261218_v1'
TABLES = ROOT / 'docs/research/tables/mission2-research-2026-12-18'
OUT = ROOT / 'outputs/mission2-native-20261220'
PROJECT = 'kamyarfaz-politecnico-di-torino/esa-thesis-finetuning'
GROUP = 'mission2-native-20261218-v1-evaluation'
NUMERIC = ['EW_F_0.50','EW_precision','EW_recall','TPe','FPe','FNe','num_true_events',
           'num_pred_events','alarming_precision','nominal_seconds','false_positive_seconds',
           'nominal_false_alarm_rate','false_alarms_per_day','score_coverage_fraction','alarm_seconds']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
    return h.hexdigest()

def read(path): return json.loads(path.read_text())

def gate():
    audit=read(RUN/'assessment-verification.json')
    assert audit['passed'] and audit['metric_records']==audit['event_id_records']==280
    assert audit['predictions_fully_replayed'] and len(audit['components'])==112
    assert sha(RUN/'assessment-report/complete.json')==audit['report_receipt_sha256']
    assert sha(RUN/'assessment-freeze.json')==audit['assessment_freeze_sha256']
    for fn in ['freeze.json','assessment-freeze.json']:
        for p,h in read(RUN/fn)['source'].items(): assert sha(ROOT/p)==h,p
    for p,h in read(RUN/'assessment-report/complete.json')['files'].items():
        assert sha(RUN/'assessment-report'/p)==h,p
    return read(RUN/'freeze.json')['jobs'],read(RUN/'assessment-report/metrics.json'),read(RUN/'assessment-report/event-ids.json')

def equal(actual,expected):
    if isinstance(expected,(int,float)) and not isinstance(expected,bool):
        assert isinstance(actual,(int,float)) and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12),(actual,expected)
    else: assert actual==expected,(actual,expected)

def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');args=p.parse_args()
    jobs,rows,ids=gate()
    if args.check_only:
        print('Passed publication gate: 14 jobs, 280 metrics and IDs, independent audit and frozen sources.');return
    path=TABLES/'wandb-evaluation.json';done=read(path) if path.exists() else {}
    for i,job in enumerate(jobs,1):
        name=job['name'];frame=[r for r in rows if r['job']==name];events=[r for r in ids if r['job']==name]
        assert len(frame)==len(events)==20
        if name in done: continue
        rid=f'm2native1218-eval-{i:02d}'
        config=dict(**job,training='Mission2 2000',calibration='Mission2 Jan-Sep 2001',
            assessment='Mission2 Oct 2001-Jun 2003',target_trained=True,source_only_transfer=False,
            calibration_nominal_time_fpr_cap=0.01,assessment_used_for_selection=False,
            verification_sha256=sha(RUN/'assessment-verification.json'),freeze_sha256=sha(RUN/'freeze.json'),
            joint_selection_sha256=sha(RUN/'joint-selections.json'),independently_verified=True,
            reused_benchmark=True,calibration_anomalies=5,assessment_anomalies=6,seeds=[42,43,44],
            limitations='Reused benchmark; target annotations; small anomaly counts; three seeds; anonymized channels; full regime group27 numerical sensitivity; temporal overlap is not localization; no robust generalization or thesis-target claim.',
            retained_failures='Initial preparation variance mismatch; original calibration distance audit; pre-freeze import metadata guard. Execution-faithful calibration v2 pass does not establish numerical robustness.')
        with wandb.init(entity=PROJECT.split('/')[0],project=PROJECT.split('/')[1],id=rid,resume='allow',
            name='verified-'+name,group=GROUP,job_type='verified-evaluation',mode='online',dir=str(OUT),
            config=config,settings=wandb.Settings(disable_git=True,save_code=False)) as run:
            metrics_columns=list(frame[0]);id_columns=list(events[0])
            run.log({'evaluation/metrics':wandb.Table(columns=metrics_columns,data=[[r[c] for c in metrics_columns] for r in frame]),
                     'evaluation/event_ids':wandb.Table(columns=id_columns,data=[[r[c] for c in id_columns] for r in events])})
            for row in frame:
                if row['period']!='pooled':continue
                prefix=f"{row['split']}/{row['scope']}/{row['event_definition']}/"
                for metric in NUMERIC:run.summary[prefix+metric]=row[metric]
            run.summary['metric_rows']=20;run.summary['independently_verified']=True
            record=dict(id=rid,url=run.url,name=name,metric_rows=20)
        done[name]=record;path.write_text(json.dumps(done,indent=2)+'\n');print('Published',name,flush=True)
    checked=[];api=wandb.Api(timeout=60)
    for job in jobs:
        name=job['name'];record=done[name];remote=api.run(PROJECT+'/'+record['id'])
        assert remote.state=='finished'
        for k,v in job.items():assert remote.config[k]==v
        assert remote.config['target_trained'] and not remote.config['assessment_used_for_selection']
        assert remote.config['verification_sha256']==sha(RUN/'assessment-verification.json')
        dest=OUT/'cloud-check'/record['id'];remote.file('wandb-summary.json').download(root=str(dest),replace=True)
        summary=read(dest/'wandb-summary.json');assert summary['metric_rows']==20 and summary['independently_verified']
        for label,expected in [('evaluation/metrics',[r for r in rows if r['job']==name]),('evaluation/event_ids',[r for r in ids if r['job']==name])]:
            filename=summary[label]['path'];remote.file(filename).download(root=str(dest),replace=True)
            actual=read(dest/filename);columns=list(expected[0]);assert actual['columns']==columns and len(actual['data'])==20
            for observed,wanted in zip(actual['data'],expected):
                for value,k in zip(observed,columns):equal(value,wanted[k])
        for row in [r for r in rows if r['job']==name and r['period']=='pooled']:
            prefix=f"{row['split']}/{row['scope']}/{row['event_definition']}/"
            for metric in NUMERIC:equal(summary[prefix+metric],row[metric])
        checked.append({**record,'state':remote.state});print('Verified cloud download',name,flush=True)
    (TABLES/'wandb-cloud-verification.json').write_text(json.dumps(dict(verified=True,
        checked_at_utc=datetime.now(timezone.utc).isoformat(),group_url='https://wandb.ai/'+PROJECT+'/groups/'+GROUP,
        runs=14,downloaded_metric_rows=280,downloaded_event_id_records=280,summary_numeric_values_checked=14*8*len(NUMERIC),
        assessment_verification_sha256=sha(RUN/'assessment-verification.json'),checked=checked),indent=2)+'\n')

if __name__=='__main__':main()
