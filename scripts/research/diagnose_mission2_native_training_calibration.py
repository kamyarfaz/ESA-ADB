"""Read-only conditioning and calibration group-dominance diagnostics; no fits."""
import fcntl
import hashlib
import json
import os
import pickle
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
RUN=ROOT/'results_longrun/mission2_native_20261218_v1'
OUT=ROOT/'results_longrun/mission2_native_diagnostics_20261220'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def read(p):return json.loads(p.read_text())

def dominance(scores,threshold):
    """Split tied positive maxima; pre-persistence point counts, never events."""
    a=np.asarray(scores,dtype=float)
    if a.ndim!=2 or len(a)==0:raise ValueError('Need group by timestamp matrix')
    available=np.isfinite(a);maximum=np.max(np.where(available,a,-np.inf),axis=0)
    positive=available.any(axis=0)&(maximum>0)
    hits=np.zeros(a.shape[1],bool) if threshold is None else available.any(axis=0)&(maximum>threshold)
    ties=available&(a==maximum);denom=np.maximum(1,ties.sum(axis=0))
    shares=ties/denom
    result=dict(available_timestamps=int(available.any(axis=0).sum()),positive_maximum_timestamps=int(positive.sum()),
        strict_threshold_hit_timestamps=int(hits.sum()),groups=[])
    for i in range(len(a)):
        finite=a[i,available[i]]
        result['groups'].append(dict(available=int(available[i].sum()),
            positive_dominance_credit=float(shares[i,positive].sum()),
            threshold_hit_dominance_credit=float(shares[i,hits].sum()),
            score_quantiles=None if not len(finite) else np.quantile(finite,[0,.5,.95,.99,1]).tolist()))
    assert np.isclose(sum(g['positive_dominance_credit'] for g in result['groups']),positive.sum())
    assert np.isclose(sum(g['threshold_hit_dominance_credit'] for g in result['groups']),hits.sum())
    return result

def main():
    if OUT.exists():raise FileExistsError('Retain previous attempts; do not overwrite')
    OUT.mkdir();started=datetime.now(timezone.utc).isoformat();inputs={}
    def checked(p,expected=None):
        value=sha(p)
        if expected is not None:assert value==expected,str(p)
        inputs[str(p.relative_to(ROOT))]=value
        return p
    with (RUN/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=dict(os.environ,DBUS_SESSION_BUS_ADDRESS='unix:path=/run/user/1015/bus')
        state=subprocess.check_output(['systemctl','--user','show','esa-mission2-native.service','esa-mission2-native-assessment.service','-p','Id','-p','ActiveState','-p','MainPID','-p','Result'],env=env,text=True)
        assert state.count('MainPID=0')==2 and state.count('Result=success')==2 and state.count('ActiveState=inactive')==2
        freeze=read(checked(RUN/'freeze.json'))
        for p,h in freeze['source'].items():checked(ROOT/p,h)
        prep=read(checked(RUN/'prepared/preparation.json'))
        checked(Path(__file__));checked(ROOT/'docs/research/mission2-native-diagnostic-protocol-2026-12-20.md')
        checked(ROOT/'scripts/research/test_mission2_native_diagnostics.py')
        features={}
        for group in prep['groups']:
            rel=f'train/group_{group}_features.npy';features[group]=np.load(checked(RUN/'prepared'/rel,prep['files'][rel]),mmap_mode='r')
        records=[];collections=[]
        for job in freeze['jobs']:
            name=job['name'];folder=RUN/'runs'/name;receipt=read(checked(folder/'complete.json'))
            selected=read(checked(folder/'selected.json',receipt['files']['selected.json']))
            groups=prep['panels'][job['panel']];scores=[]
            for group in groups:
                sub=f'group_{group}';model_path=checked(folder/sub/'model.pkl',receipt['files'][sub+'/model.pkl'])
                with model_path.open('rb') as f:model=pickle.load(f)
                sample=np.load(checked(folder/sub/'sample_indices.npy',receipt['files'][sub+'/sample_indices.npy']))
                x=np.asarray(features[group][sample],dtype=np.float64)
                sd=x.std(axis=0);z=(x-model.location)/model.scale
                feature_records=[]
                for j in range(x.shape[1]):
                    feature_records.append(dict(channel=prep['groups'][group][j//8],feature=prep['feature_names'][j%8],
                        saved_location=float(model.location[j]),saved_scale=float(model.scale[j]),sample_std=float(sd[j]),
                        scale_to_std=None if sd[j]==0 else float(model.scale[j]/sd[j]),max_abs_standardized=float(np.max(np.abs(z[:,j])))))
                record=dict(job=name,group=group,method=job['method'],seed=job['seed'],sample_rows=len(sample),
                    features=feature_records,score_location=model.score_location,score_scale=model.score_scale)
                if job['method']=='regime':
                    record.update(part_location=model.part_location.tolist(),part_scale=model.part_scale.tolist(),pca_components=int(model.pca.n_components_))
                records.append(record)
                scores.append(np.load(checked(folder/sub/'calibration_scores.npy',receipt['files'][sub+'/calibration_scores.npy'])))
                del x,z,model
            info=dominance(scores,selected['threshold']);info.update(job=name,groups_order=groups,
                selected_threshold=selected['threshold'],selected_persistence=selected['persistence'],interpretation='Pre-persistence calibration score dominance; not event metrics or localization')
            collections.append(info);print('Diagnosed',name,len(groups),'groups',flush=True)
            del scores
        for p,h in inputs.items():assert sha(ROOT/p)==h,p
        result=dict(started_at=started,completed_at=datetime.now(timezone.utc).isoformat(),passed=True,
            diagnostic_source_sha256=sha(Path(__file__)),new_fits=0,assessment_access=False,annotation_access=False,
            original_services=state,inputs=inputs,components=records,collections=collections)
        (OUT/'diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('Completed read-only diagnostic:',len(records),'components;',len(collections),'collections.',flush=True)

if __name__=='__main__':main()
