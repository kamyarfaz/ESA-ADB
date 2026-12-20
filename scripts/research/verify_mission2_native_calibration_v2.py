"""Version2: execution-faithful calibration replay after the fourteen-selection gate.

No fitting, tuning, assessment access or production prediction/scoring wrappers.
Uses the parity-tested corrected event evaluator and sklearn's fitted forest API;
PCA projection, centroid distance and novelty-LOF arithmetic are replayed here.
Inference is checked at predetermined spots, not claimed as full score replay.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from esa_thesis.evaluation.esa import EventEvaluator


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def receipt(path):
    value=read(path)
    for name,digest in value.get('files',{}).items():
        assert sha(Path(path).parent/name)==digest,f'Artifact changed: {name}'
    return value


def job_names():
    return [f'{panel}_{method}_{seed}' for panel in ('reference','full')
            for method,seeds in [('robust',('det',)),('iforest',('42','43','44')),
                                 ('regime',('42','43','44'))] for seed in seeds]


def joint_gate(run):
    frozen=read(run/'freeze.json');joint=read(run/'joint-selections.json')
    assert joint['freeze_sha256']==sha(run/'freeze.json')
    assert set(joint['selections'])==set(job_names()),'All14 selections are required'
    assert [job['name'] for job in frozen['jobs']]==job_names()
    for name,record in joint['selections'].items():
        folder=run/'runs'/name;receipt(folder/'complete.json')
        assert record['receipt_sha256']==sha(folder/'complete.json')
        assert record['selection_sha256']==sha(folder/'selected.json')
        assert record['selection']==read(folder/'selected.json')
    return frozen,joint


def prediction(scores,threshold,persistence):
    out=np.zeros(len(scores),np.uint8)
    if threshold is None:return out
    assert persistence in (1,3,10)
    hits=np.isfinite(scores)&(scores>threshold)
    edges=np.diff(np.r_[False,hits,False].astype(np.int8))
    starts=np.where(edges==1)[0];ends=np.where(edges==-1)[0]
    keep=ends-starts>=persistence
    onset=starts[keep]+persistence-1;offset=ends[keep]
    changes=np.zeros(len(scores)+1,np.int32)
    changes[onset]+=1;changes[offset]-=1
    return (np.cumsum(changes[:-1])>0).astype(np.uint8)


def assert_record(actual,expected):
    assert set(actual)==set(expected),(set(actual),set(expected))
    for key,value in expected.items():
        if isinstance(value,float) and key!='threshold':
            np.testing.assert_allclose(actual[key],value,rtol=1e-12,atol=1e-12,err_msg=key)
        else:assert actual[key]==value,(key,actual[key],value)


def event_ids(evaluator,pred):
    edges=np.diff(np.r_[0,pred,0].astype(np.int8))
    begin=np.where(edges==1)[0];end=np.where(edges==-1)[0]
    lo=evaluator.timestamps[begin];hi=evaluator.timestamps[np.minimum(end,len(pred)-1)]
    detected=[]
    for name,intervals in evaluator.by_id.items():
        if any(np.any((lo<=b)&((hi>a)|((hi==a)&(end==len(pred))))) for a,b in intervals):
            detected.append(name)
    return dict(detected=sorted(detected),missed=sorted(set(evaluator.by_id)-set(detected)))


def check_grid(scores,evaluator,actual_grid,actual_selected):
    usable=scores[np.isfinite(scores)];assert len(usable)>0
    thresholds=sorted(set(np.quantile(usable,[.9,.95,.97,.98,.99,.995,.9975,.999,.9995,.9999,1.])))+[None]
    expected=[]
    for threshold in thresholds:
        for persistence in (1,3,10):
            pred=prediction(scores,threshold,persistence)
            expected.append(dict(threshold=threshold,persistence=persistence,**evaluator.score(pred)))
    assert len(actual_grid)==len(expected)
    for actual,wanted in zip(actual_grid,expected):assert_record(actual,wanted)
    feasible=[row for row in expected if row['nominal_false_alarm_rate']<=.01]
    assert feasible
    selected=dict(sorted(feasible,key=lambda r:(-r['EW_F_0.50'],r['false_positive_seconds'],
        -(float('inf') if r['threshold'] is None else r['threshold']),r['persistence']))[0])
    selected['calibration_detects_anomaly']=selected['TPe']>0
    assert_record(actual_selected,selected)
    ids=event_ids(evaluator,prediction(scores,selected['threshold'],selected['persistence']))
    assert len(ids['detected'])==selected['TPe'] and len(ids['missed'])==selected['FNe']
    return dict(grid_rows=len(expected),selected=selected,event_ids=ids)


def location_scale(x):
    x=np.asarray(x,np.float64);loc=[];scale=[]
    assert np.isfinite(x).all()
    for col in x.T:
        m=np.median(col);a,b=np.percentile(col,[25,75]);s=b-a
        if s==0:s=(abs(m) or 1.) if np.all(col==col[0]) else np.std(col)
        assert s>0 and np.isfinite(s)
        loc.append(m);scale.append(s)
    return np.array(loc),np.array(scale)


def frozen_centroid_distances(points,centers):
    """Independent replay of the frozen sklearn float64 norm/dot operation order.

    This intentionally reproduces its floating-point result, including loss of
    precision for ill-conditioned inputs. It does NOT certify numerical stability
    or replace the retained v1 direct-difference diagnostic. No sklearn distance
    function or model transform is called here; tolerances remain unchanged.
    """
    assert points.dtype==centers.dtype==np.float64
    distance=-2*(points@centers.T)
    distance+=np.einsum('ij,ij->i',points,points)[:,None]
    distance+=np.einsum('ij,ij->i',centers,centers)[None,:]
    np.maximum(distance,0,out=distance)
    np.sqrt(distance,out=distance)
    return distance


def regime_parts(model,z):
    p=(z-model.pca.mean_)@model.pca.components_.T
    distances,neighbors=model.lof.kneighbors(p,n_neighbors=model.lof.n_neighbors_)
    kdist=model.lof._distances_fit_X_[neighbors,model.lof.n_neighbors_-1]
    local_density=1/(np.maximum(distances,kdist).mean(axis=1)+1e-10)
    lof=(model.lof._lrd[neighbors]/local_density[:,None]).mean(axis=1)
    nearest=frozen_centroid_distances(p,model.centers.cluster_centers_).min(axis=1)
    return np.column_stack((lof,nearest))


def raw_scores(model,z):
    if model.method=='robust':return np.abs(z).max(axis=1)
    if model.method=='iforest':return -model.detector.score_samples(z)
    assert model.method=='regime'
    parts=(regime_parts(model,z)-model.part_location)/model.part_scale
    return parts@np.array([.7,.3])


def replay_scores(model,x):
    result=np.full(len(x),np.nan);valid=np.isfinite(x).all(axis=1)
    z=(x[valid].astype(np.float64)-model.location)/model.scale
    if len(z):
        score=(raw_scores(model,z)-model.score_location)/model.score_scale
        result[valid]=np.maximum(score,100*np.any(x[valid,7::8]>0,axis=1))
    return result


def check_training_parameters(model,sampled):
    loc,scale=location_scale(sampled)
    np.testing.assert_array_equal(model.location,loc);np.testing.assert_array_equal(model.scale,scale)
    order=np.arange(len(sampled)) if model.seed is None else np.random.default_rng(model.seed).permutation(len(sampled))
    boundary=int(.8*len(sampled));fitting=order[:boundary];normal=order[boundary:]
    np.testing.assert_array_equal(model.fit_rows,fitting)
    np.testing.assert_array_equal(model.normalization_rows,normal)
    assert not np.intersect1d(fitting,normal).size
    z=(sampled.astype(np.float64)-loc)/scale
    if model.method=='iforest':
        params=model.detector.get_params()
        assert params['n_estimators']==200 and params['max_samples']==min(256,len(fitting))
        assert params['random_state']==model.seed and params['contamination']=='auto' and params['n_jobs']==2
    elif model.method=='regime':
        assert model.reference_limit==10000
        reference=fitting[:min(10000,len(fitting))]
        np.testing.assert_array_equal(model.reference_rows,reference)
        assert model.pca.n_components==.95 and model.pca.svd_solver=='full' and model.pca.whiten is False
        assert model.centers.n_clusters==8 and model.centers.n_init==10 and model.centers.max_iter==300
        assert model.centers.random_state==model.seed and model.centers.algorithm=='lloyd'
        assert model.lof.n_neighbors==20 and model.lof.novelty is True and model.lof.n_jobs==2
        expected=(z[reference]-model.pca.mean_)@model.pca.components_.T
        np.testing.assert_allclose(model.lof._fit_X,expected,rtol=2e-5,atol=1e-6)
        parts=regime_parts(model,z[normal]);a,b=location_scale(parts)
        np.testing.assert_allclose(model.part_location,a,rtol=2e-5,atol=1e-6)
        np.testing.assert_allclose(model.part_scale,b,rtol=2e-5,atol=1e-6)
    else:assert model.method=='robust'
    a,b=location_scale(raw_scores(model,z[normal])[:,None])
    np.testing.assert_allclose([model.score_location,model.score_scale],[a[0],b[0]],rtol=2e-5,atol=1e-6)


def verify(run,output):
    if output.exists():raise FileExistsError('Retain previous audit receipts')
    frozen,joint=joint_gate(run)
    for name,digest in {**frozen['source'],**frozen['raw']}.items():assert sha(ROOT/name)==digest,name
    current=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
        packages=sorted((d.metadata.get('Name','').lower(),d.version) for d in importlib.metadata.distributions()),
        threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})
    assert json.loads(json.dumps(current))==frozen['runtime'],'Runtime changed'
    assert sha(run/'authorization.json')==frozen['authorization_sha256']
    prepared=run/'prepared';prep=receipt(prepared/'preparation.json')
    assert sha(prepared/'preparation.json')==frozen['preparation_sha256']
    audit=read(run/'preparation-verification.json')
    assert sha(run/'preparation-verification.json')==frozen['verification_sha256']
    assert audit['passed'] and audit['preparation_sha256']==frozen['preparation_sha256']
    times=np.load(prepared/'calibration/times.npy')
    np.testing.assert_array_equal(times,pd.date_range('2001-01-01','2001-10-01',freq='18s',inclusive='left',tz='UTC').asi8)
    labels=pd.read_csv(ROOT/'data/ESA-Mission2/labels.csv').merge(pd.read_csv(ROOT/'data/ESA-Mission2/anomaly_types.csv'),on='ID',validate='many_to_one')
    for key in ('StartTime','EndTime'):labels[key]=pd.to_datetime(labels[key],utc=True)
    labels=labels[(labels.StartTime<=pd.Timestamp(times[-1],tz='UTC'))&(labels.EndTime>=pd.Timestamp(times[0],tz='UTC'))]
    evaluator=EventEvaluator(times,labels,('Anomaly',));reports=[];component_count=0
    # Fixed chronological positions, including startup and each monthly boundary.
    month_rows=np.searchsorted(times,pd.date_range('2001-01-01','2001-09-01',freq='MS',tz='UTC').asi8)
    spots=np.unique(np.r_[np.linspace(0,len(times)-1,33,dtype=int),np.arange(65),month_rows])
    for job in frozen['jobs']:
        folder=run/'runs'/job['name'];groups=[];components=[]
        for group in prep['panels'][job['panel']]:
            child=folder/f'group_{group}';receipt(child/'complete.json');receipt(child/'calibration.json')
            indices=np.load(child/'sample_indices.npy')
            key=f'{group}:{"det" if job["seed"] is None else job["seed"]}'
            plan=audit['sampling_plans'][key]
            assert hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest()==plan['indices_sha256']
            assert len(indices)==plan['sample_count']
            train=np.load(prepared/f'train/group_{group}_features.npy',mmap_mode='r')
            eligible=np.load(prepared/f'train/group_{group}_eligible.npy');assert eligible[indices].all()
            with (child/'model.pkl').open('rb') as f:model=pickle.load(f)
            assert model.method==job['method'] and model.seed==plan['component_seed']
            check_training_parameters(model,train[indices])
            x=np.load(prepared/f'calibration/group_{group}_features.npy',mmap_mode='r')
            actual=np.load(child/'calibration_scores.npy',mmap_mode='r')
            expected=replay_scores(model,x[spots])
            np.testing.assert_allclose(actual[spots],expected,rtol=2e-5,atol=1e-6)
            np.testing.assert_array_equal(np.isfinite(actual),np.load(prepared/f'calibration/group_{group}_valid.npy'))
            groups.append(actual);component_count+=1
            components.append(dict(group=group,inference_spots=len(spots),model_sha256=sha(child/'model.pkl')))
        matrix=np.asarray(groups);finite=np.isfinite(matrix)
        expected=np.where(finite,matrix,-np.inf).max(axis=0);expected[~finite.any(axis=0)]=np.nan
        np.testing.assert_array_equal(np.load(folder/'calibration_coverage.npy'),finite.sum(axis=0))
        scores=np.load(folder/'calibration_scores.npy');np.testing.assert_array_equal(scores,expected)
        record=check_grid(scores,evaluator,read(folder/'calibration_grid.json'),read(folder/'selected.json'))
        reports.append(dict(job=job,components=components,**record))
        print('independently verified',job['name'],flush=True)
    assert len(reports)==14 and component_count==112
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(passed=True,time=datetime.now(timezone.utc).isoformat(),
        verifier_sha256=sha(__file__),freeze_sha256=sha(run/'freeze.json'),
        joint_selection_sha256=sha(run/'joint-selections.json'),preparation_audit_sha256=sha(run/'preparation-verification.json'),
        collections=14,group_components=112,assessment_accessed=False,new_fits=0,
        inference_rtol=2e-5,inference_atol=1e-6,reports=reports,
        distance_replay='independent frozen sklearn float64 norm/dot arithmetic; not a numerical-stability certificate',
        original_direct_difference_audit='failed and retained; group27 all three full-regime seeds',
        numerical_sensitivity_diagnostic_sha256=sha(run/'calibration-normalization-diagnostic-20261219.json')),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'results_longrun/mission2_native_20261218_v1')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();verify(args.run,args.output)
