"""Sequential fit/calibration runner. Requires explicit authorization and freeze.

This stage stops after jointly freezing all14 selections. Assessment is not
performed by this runner. Completed group checkpoints are reused only after
receipt verification. An interrupted unfinished sklearn fit restarts that same
group/seed from its deterministic initialization; no completed fit is discarded.
"""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .mission2_native import GroupDetector, sample_indices, combine_scores, calibrate
from .mission2_native_preparation import ROOT,sha,write_json
from .evaluation.esa import EventEvaluator

OUTPUT=ROOT/'results_longrun/mission2_native_20261218_v1'
PREP=OUTPUT/'prepared'
SERVICE=ROOT/'scripts/research/esa-mission2-native.service'
SOURCE_FILES=('esa_thesis/mission2_native.py','esa_thesis/mission2_features.py',
              'esa_thesis/mission2_native_preparation.py','esa_thesis/mission2_native_runner.py',
              'esa_thesis/evaluation/esa.py','scripts/research/esa-mission2-native.service',
              'docs/research/mission2-native-baseline-protocol-2026-12-18.md')


def now():return datetime.now(timezone.utc).isoformat()


def runtime():
    return dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
        packages=sorted((d.metadata.get('Name','').lower(),d.version) for d in importlib.metadata.distributions()),
        threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})


def jobs():
    return [dict(name=f'{panel}_{method}_{"det" if seed is None else seed}',panel=panel,method=method,seed=seed)
            for panel in ('reference','full') for method,seeds in
            [('robust',(None,)),('iforest',(42,43,44)),('regime',(42,43,44))] for seed in seeds]


def checked_json(path):
    path=Path(path);value=json.loads(path.read_text())
    for name,digest in value.get('files',{}).items():
        if sha(path.parent/name)!=digest:raise ValueError(f'Artifact changed: {path.parent/name}')
    return value


def finish(folder,names,extra=None):
    receipt=dict(files={name:sha(folder/name) for name in names},completed_at=now(),**(extra or {}))
    write_json(folder/'complete.json',receipt)
    return receipt


def freeze():
    if (OUTPUT/'freeze.json').exists():raise FileExistsError('Do not replace an experiment freeze')
    authorization=json.loads((OUTPUT/'authorization.json').read_text())
    if authorization.get('current_machine_new_study_approved') is not True:
        raise ValueError('Current-machine study authorization not recorded')
    prep=checked_json(PREP/'preparation.json')
    audit=checked_json(OUTPUT/'preparation-verification.json')
    if not audit.get('passed') or audit['preparation_sha256']!=sha(PREP/'preparation.json'):
        raise ValueError('Independent preparation verification missing or stale')
    for path,digest in prep['source'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Preparation source changed')
    value=dict(created_at=now(),source={p:sha(ROOT/p) for p in SOURCE_FILES},
        raw=prep['raw'],preparation_sha256=sha(PREP/'preparation.json'),
        verification_sha256=sha(OUTPUT/'preparation-verification.json'),
        authorization_sha256=sha(OUTPUT/'authorization.json'),runtime=runtime(),jobs=jobs(),
        training_samples_maximum=50000,reference_samples_maximum=10000,
        assessment_in_this_service=False)
    for path,digest in value['raw'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Raw changed before freeze')
    write_json(OUTPUT/'freeze.json',value)


def verify_freeze(full=True):
    frozen=json.loads((OUTPUT/'freeze.json').read_text())
    if json.loads(json.dumps(runtime()))!=frozen['runtime']:raise ValueError('Runtime fingerprint changed')
    for path,digest in frozen['source'].items():
        if sha(ROOT/path)!=digest:raise ValueError(f'Frozen source changed: {path}')
    for name,key in [('authorization.json','authorization_sha256'),('preparation-verification.json','verification_sha256')]:
        if sha(OUTPUT/name)!=frozen[key]:raise ValueError(f'Frozen receipt changed: {name}')
    if sha(PREP/'preparation.json')!=frozen['preparation_sha256']:raise ValueError('Preparation receipt changed')
    if full:
        checked_json(PREP/'preparation.json')
        for path,digest in frozen['raw'].items():
            if sha(ROOT/path)!=digest:raise ValueError(f'Frozen raw changed: {path}')
    return frozen


def fit_and_calibrate():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=verify_freeze(full=True)
        prep=json.loads((PREP/'preparation.json').read_text())
        sampling_plans=json.loads((OUTPUT/'preparation-verification.json').read_text())['sampling_plans']
        times=np.load(PREP/'calibration/times.npy')
        data=ROOT/'data/ESA-Mission2'
        labels=pd.read_csv(data/'labels.csv').merge(pd.read_csv(data/'anomaly_types.csv'),on='ID',validate='many_to_one')
        # Restrict labels before any scoring operation; no assessment events enter.
        labels.StartTime=pd.to_datetime(labels.StartTime,utc=True)
        labels.EndTime=pd.to_datetime(labels.EndTime,utc=True)
        labels=labels[(labels.StartTime<=pd.Timestamp(times[-1],tz='UTC')) &
                      (labels.EndTime>=pd.Timestamp(times[0],tz='UTC'))]
        evaluator=EventEvaluator(times,labels,('Anomaly',))
        for job in frozen['jobs']:
            verify_freeze(full=False)
            folder=OUTPUT/'runs'/job['name'];folder.mkdir(parents=True,exist_ok=True)
            if (folder/'complete.json').exists():checked_json(folder/'complete.json');continue
            partial=[p for p in folder.iterdir() if p.is_file()]
            if partial:
                archive=folder/('incomplete_'+str(time.time_ns()));archive.mkdir()
                for p in partial:p.rename(archive/p.name)
            group_scores=[]
            for group in prep['panels'][job['panel']]:
                gfolder=folder/f'group_{group}';gfolder.mkdir(exist_ok=True)
                if not (gfolder/'complete.json').exists():
                    # Preserve any unfinished attempt before using the same
                    # frozen group/seed and deterministic sample selection again.
                    partial=[p for p in gfolder.iterdir() if p.is_file()]
                    if partial:
                        archive=gfolder/('incomplete_'+str(time.time_ns()));archive.mkdir()
                        for p in partial:p.rename(archive/p.name)
                    train=np.load(PREP/f'train/group_{group}_features.npy',mmap_mode='r')
                    eligible=np.load(PREP/f'train/group_{group}_eligible.npy')
                    seed=None if job['seed'] is None else job['seed']+1000*int(group)
                    indices=sample_indices(eligible,seed)
                    plan=sampling_plans[f'{group}:{"det" if job["seed"] is None else job["seed"]}']
                    index_hash=hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest()
                    if index_hash!=plan['indices_sha256'] or len(indices)!=plan['sample_count'] or seed!=plan['component_seed']:
                        raise ValueError(f'Training sampling differs from independent preparation audit: {group}')
                    np.save(gfolder/'sample_indices.npy',indices)
                    started=now();tic=time.monotonic()
                    model=GroupDetector(job['method'],seed).fit(train[indices])
                    with (gfolder/'model.pkl').open('wb') as f:pickle.dump(model,f,pickle.HIGHEST_PROTOCOL)
                    elapsed=time.monotonic()-tic
                    finish(gfolder,['model.pkl','sample_indices.npy'],dict(started_at=started,fit_seconds=elapsed,
                        group=group,method=job['method'],seed=seed,features_sha256=sha(PREP/f'train/group_{group}_features.npy')))
                    print('fit complete',job['name'],'group',group,'seconds',round(elapsed,3),flush=True)
                checked_json(gfolder/'complete.json')
                score_path=gfolder/'calibration_scores.npy'
                score_receipt=gfolder/'calibration.json'
                if score_receipt.exists():checked_json(score_receipt)
                else:
                    # Any unfinished score file is retained before replay.
                    if score_path.exists():score_path.rename(gfolder/f'calibration_scores_incomplete_{time.time_ns()}.npy')
                    with (gfolder/'model.pkl').open('rb') as f:model=pickle.load(f)
                    values=np.load(PREP/f'calibration/group_{group}_features.npy',mmap_mode='r')
                    score=model.score(values)
                    np.save(score_path,score)
                    write_json(score_receipt,dict(files={'calibration_scores.npy':sha(score_path)},completed_at=now()))
                    print('calibration scored',job['name'],'group',group,flush=True)
                group_scores.append(np.load(score_path))
            scores,coverage=combine_scores(group_scores)
            np.save(folder/'calibration_scores.npy',scores);np.save(folder/'calibration_coverage.npy',coverage)
            grid,selected=calibrate(scores,evaluator)
            write_json(folder/'calibration_grid.json',grid);write_json(folder/'selected.json',selected)
            artifacts=['calibration_scores.npy','calibration_coverage.npy','calibration_grid.json','selected.json']
            for group in prep['panels'][job['panel']]:
                artifacts.extend(f'group_{group}/{name}' for name in
                    ('model.pkl','sample_indices.npy','complete.json','calibration_scores.npy','calibration.json'))
            finish(folder,artifacts,
                   dict(job=job,calibration_detects_anomaly=selected['calibration_detects_anomaly']))
            print('selection complete',job['name'],selected,flush=True)
        # Explicit joint gate; freeze only when all fourteen complete receipts pass.
        verify_freeze(full=False)
        selections={}
        for job in frozen['jobs']:
            folder=OUTPUT/'runs'/job['name'];checked_json(folder/'complete.json')
            selections[job['name']]=dict(selection_sha256=sha(folder/'selected.json'),
                receipt_sha256=sha(folder/'complete.json'),selection=json.loads((folder/'selected.json').read_text()))
        if len(selections)!=14:raise ValueError('Incomplete joint selection')
        if not (OUTPUT/'joint-selections.json').exists():
            write_json(OUTPUT/'joint-selections.json',dict(created_at=now(),freeze_sha256=sha(OUTPUT/'freeze.json'),
                selections=selections,assessment_started=False,independently_verified=False))
        else:
            if json.loads((OUTPUT/'joint-selections.json').read_text())['selections']!=selections:
                raise ValueError('Joint selections changed')
        print('All14 selections frozen. Stopping before assessment; independent calibration audit required.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['freeze','verify','run'])
    stage=p.parse_args().stage
    try:
        if stage=='freeze':freeze()
        elif stage=='verify':verify_freeze(full=True);print('Frozen fingerprints match',flush=True)
        else:fit_and_calibrate()
    except Exception as exc:
        if OUTPUT.exists():
            with (OUTPUT/'failures.jsonl').open('a') as f:
                f.write(json.dumps(dict(time=now(),stage=stage,type=type(exc).__name__,message=str(exc)))+'\n')
        raise


if __name__=='__main__':main()
