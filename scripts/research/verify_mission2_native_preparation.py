"""Independent pandas raw alignment and direct-window checks of M2 preparation.

No production preparation/feature functions are imported. Checks every raw
prepared value, age, count, availability flag, training exclusion and eligibility
entry; direct-window numeric feature replay is streamed for every group/row.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def verify(prepared,output):
    prepared=Path(prepared);output=Path(output)
    if output.exists():raise FileExistsError('Retain prior audit receipts')
    manifest=json.loads((prepared/'preparation.json').read_text())
    for name,digest in manifest['files'].items():
        assert sha(prepared/name)==digest,name
    for name,digest in manifest['raw'].items():assert sha(ROOT/name)==digest,name
    for name,digest in manifest['source'].items():assert sha(ROOT/name)==digest,name
    data=ROOT/'data/ESA-Mission2';metadata=pd.read_csv(data/'channels.csv')
    groups={str(int(group)):list(rows.Channel) for group,rows in
            metadata.loc[metadata.Target.eq('YES')].groupby('Group',sort=True)}
    assert manifest['groups']==groups
    assert manifest['panels']==dict(reference=['1','2','5'],full=list(groups))
    assert set(ch for group in ('1','2','5') for ch in groups[group])==set(f'channel_{i}' for i in range(18,29))
    assert manifest['steps_ns']==18000000000 and manifest['max_age_ns']==600000000000 and manifest['window']==64
    assert manifest['feature_names']==['level','endpoint_change','window_mean','window_std','group_residual',
                                       'log_age','log_raw_count','constant_departure']
    assert manifest['assessment_prepared'] is False and manifest['detectors_fitted']==0
    ann=pd.read_csv(data/'labels.csv').merge(pd.read_csv(data/'anomaly_types.csv'),on='ID')
    for col in ('StartTime','EndTime'):ann[col]=pd.to_datetime(ann[col],utc=True)
    ann=ann[(ann.StartTime<pd.Timestamp('2001-01-01',tz='UTC')) &
            (ann.EndTime>=pd.Timestamp('2000-01-01',tz='UTC'))]
    records=[];sampling_plans={}
    for split,start,end in [('train','2000-01-01','2001-01-01'),('calibration','2001-01-01','2001-10-01')]:
        folder=prepared/split;q=pd.date_range(start,end,freq='18s',inclusive='left',tz='UTC')
        grid=q.asi8;step=18000000000
        np.testing.assert_array_equal(np.load(folder/'times.npy'),grid)
        bad=np.zeros(len(q),bool)
        if split=='train':
            for row in ann.itertuples():
                if row.Category not in ('Anomaly','Communication Gap'):continue
                first=max(0,(row.StartTime.value-grid[0])//step)
                last=min(len(q)-1,(row.EndTime.value+600000000000-grid[0])//step)
                if last>=first:bad[first:last+1]=True
        np.testing.assert_array_equal(np.load(folder/'training_excluded.npy'),bad)
        for channel in metadata.loc[metadata.Target.eq('YES'),'Channel']:
            raw=pd.read_pickle(data/'channels'/f'{channel}.zip').iloc[:,0]
            raw.index=pd.to_datetime(raw.index,utc=True)
            raw=raw.loc[(raw.index>=q[0]) & (raw.index<pd.Timestamp(end,tz='UTC'))]
            finite=raw[np.isfinite(raw)]
            expected=finite.reindex(q,method='ffill',tolerance=pd.Timedelta(seconds=600)).to_numpy(dtype=float)
            last=pd.Series(finite.index,index=finite.index).reindex(q,method='ffill')
            age=(q-last.array).total_seconds().to_numpy();age[np.isnan(age)]=np.inf
            sample_bin=(raw.index.as_unit('ns').asi8-grid[0]+step-1)//step
            count=np.bincount(sample_bin[sample_bin<len(q)],minlength=len(q))
            finite_bin=(finite.index.as_unit('ns').asi8-grid[0]+step-1)//step
            finite_count=np.bincount(finite_bin[finite_bin<len(q)],minlength=len(q))
            arrays=dict(value=expected,age_seconds=age,raw_count=count,
                        finite_count=finite_count,available=np.isfinite(expected))
            for name,array in arrays.items():
                np.testing.assert_array_equal(np.load(folder/channel/f'{name}.npy',mmap_mode='r'),array,
                                               err_msg=f'{split}/{channel}/{name}')
            print(f'raw replay {split} {channel} every row',flush=True)
            del raw,finite,arrays
        for group,channels in manifest['groups'].items():
            x=np.column_stack([np.load(folder/ch/'value.npy',mmap_mode='r') for ch in channels])
            age=np.column_stack([np.load(folder/ch/'age_seconds.npy',mmap_mode='r') for ch in channels])
            count=np.column_stack([np.load(folder/ch/'raw_count.npy',mmap_mode='r') for ch in channels])
            norm=json.loads((prepared/f'group_{group}_normalization.json').read_text())
            loc=np.array(norm['location']);scale=np.array(norm['scale']);constant=np.array(norm['constant'])
            if split=='train':
                for j in range(len(channels)):
                    v=x[~bad & np.isfinite(x[:,j]),j]
                    m=float(np.median(v));q25,q75=np.percentile(v,[25,75]);s=q75-q25
                    c=len(np.unique(v))==1
                    if s==0:s=(abs(m) or 1) if c else v.std()
                    assert m==loc[j] and s==scale[j] and c==constant[j],channels[j]
            valid=pd.Series(np.isfinite(x).all(axis=1)).rolling(64,min_periods=64).sum().eq(64).to_numpy()
            np.testing.assert_array_equal(np.load(folder/f'group_{group}_valid.npy'),valid)
            if split=='train':
                eligible=valid & pd.Series(~bad).rolling(64,min_periods=64).sum().eq(64).to_numpy()
                np.testing.assert_array_equal(np.load(folder/f'group_{group}_eligible.npy'),eligible)
                available=np.where(eligible)[0]
                assert len(available)>=500,f'Insufficient training windows in group{group}'
                for seed in (None,42,43,44):
                    component_seed=None if seed is None else seed+1000*int(group)
                    if len(available)<=50000:indices=available.copy()
                    elif seed is None:indices=available[np.linspace(0,len(available)-1,50000,dtype=int)]
                    else:indices=np.sort(np.random.default_rng(component_seed).choice(available,50000,replace=False))
                    assert len(np.unique(indices))==len(indices) and eligible[indices].all()
                    sampling_plans[f'{group}:{"det" if seed is None else seed}']=dict(
                        eligible_windows=len(available),sample_count=len(indices),component_seed=component_seed,
                        indices_sha256=hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest())
            actual=np.load(folder/f'group_{group}_features.npy',mmap_mode='r')
            assert np.isnan(actual[~valid]).all()
            z=(x-loc)/scale
            max_error=0.
            for first in range(63,len(x),8192):
                last=min(len(x),first+8192)
                win=np.lib.stride_tricks.sliding_window_view(z[first-63:last],64,axis=0)
                expected=np.stack((z[first:last],z[first:last]-z[first-63:last-63],
                    win.mean(axis=2),win.std(axis=2),z[first:last]-np.median(z[first:last],axis=1)[:,None],
                    np.log1p(age[first:last]),np.log1p(count[first:last]),
                    constant & (x[first:last]!=loc)),axis=2).reshape(last-first,-1)
                keep=valid[first:last]
                if keep.any():
                    max_error=max(max_error,float(np.max(np.abs(actual[first:last][keep]-expected[keep]))))
                    np.testing.assert_allclose(actual[first:last][keep],expected[keep],rtol=2e-5,atol=2e-5,
                                               err_msg=f'{split} group{group} rows{first}:{last}')
            records.append(dict(split=split,group=group,rows=len(x),channels=channels,max_feature_absolute_error=max_error))
            print(f'full feature replay {split} group{group} max abs error {max_error:.3g}',flush=True)
            del x,age,count,z,actual
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(passed=True,preparation_sha256=sha(prepared/'preparation.json'),
        verifier_sha256=sha(__file__),raw_files=len(manifest['raw']),records=records,
        sampling_plans=sampling_plans,
        assessment_accessed=False,detectors_fitted=0),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();verify(a.prepared,a.output)
