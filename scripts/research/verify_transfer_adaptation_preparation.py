"""Independent full pandas lookup, full nominal masks and quantile verification."""
import gc
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from esa_thesis import transfer_adaptation as t


def annotation_mask(query,lo,hi,width=0):
    # Independent interval-to-index difference-array implementation, for sorted
    # timestamps (also permits repeated source timestamps from forward filling).
    delta=np.zeros(len(query)+1,np.int32)
    for a,b in zip(lo,hi):
        left=np.searchsorted(query,a-width,side='right') if width else np.searchsorted(query,a,side='left')
        right=np.searchsorted(query,b,side='right')
        if right>left:delta[left]+=1;delta[right]-=1
    return np.cumsum(delta[:-1])>0


def main():
    torch.set_num_threads(2);inputs=t.verify_prepared()
    annotations=pd.read_csv(ROOT/'data/ESA-Mission2/labels.csv')
    lo=pd.to_datetime(annotations.StartTime,utc=True).astype('int64').to_numpy()
    hi=pd.to_datetime(annotations.EndTime,utc=True).astype('int64').to_numpy()
    norm=t.read(t.history.OUTPUT/'target-normalization.json');records=[];checked=0
    for folder in (t.TRAIN,t.CALIBRATION):
        meta=t.read(folder/'metadata.json');split=meta['split'];start,end=map(pd.Timestamp,meta['bounds'])
        times=np.load(folder/'times.npy');x=np.load(folder/'values.npy',mmap_mode='r')
        av=np.load(folder/'available.npy',mmap_mode='r');age=np.load(folder/'age_ns.npy',mmap_mode='r')
        excluded=np.load(folder/'excluded.npy')!=0
        np.testing.assert_array_equal(times,np.arange(start.value,end.value,30*10**9,dtype=np.int64))
        assert meta['features']==list(inputs['mapping'].values()) and meta['max_age_seconds']==[600]*13
        qt=pd.to_datetime(times)
        expected_excluded=annotation_mask(times,lo,hi,30*10**9) if split=='train' else np.zeros(len(times),bool)
        for j,ch in enumerate(meta['features']):
            raw=pd.read_pickle(ROOT/f'data/ESA-Mission2/channels/{ch}.zip').iloc[:,0]
            raw.index=pd.DatetimeIndex(raw.index).tz_localize(None)
            raw=raw[(raw.index>=start)&(raw.index<end)]
            positions=raw.index.get_indexer(qt,method='pad')
            expected=raw.reindex(qt,method='ffill',tolerance=pd.Timedelta(seconds=600)).to_numpy(dtype=np.float32)
            expected[~np.isfinite(expected)]=np.nan
            np.testing.assert_allclose(x[:,j],expected,rtol=0,atol=0,equal_nan=True)
            np.testing.assert_array_equal(av[:,j],np.isfinite(expected))
            source=raw.index.as_unit('ns').asi8[np.maximum(positions,0)]
            np.testing.assert_array_equal(age[:,j],np.where(positions>=0,times-source,-1))
            expected_excluded|=~np.isfinite(expected)
            if split=='train':
                local=annotations.Channel==ch
                expected_excluded|=annotation_mask(source,lo[local],hi[local])
            checked+=len(times)
            print('Independently verified full lookup',split,ch,len(times),flush=True)
            del raw,positions,expected,source;gc.collect()
        np.testing.assert_array_equal(excluded,expected_excluded)
        record=dict(split=split,rows=len(times),channels=len(meta['features']),full_values_age_availability_masks_verified=True)
        if split=='train':
            valid=np.convolve(excluded.astype(np.int32),np.ones(256,np.int32),'valid')[::16]==0
            starts=np.flatnonzero(valid)*16
            np.testing.assert_array_equal(starts,t.nominal_starts(excluded))
            assert len(starts)>0
            record.update(nominal_windows=len(starts),batches_per_epoch=int(np.ceil(len(starts)/t.BATCH)))
            for j,ch in enumerate(meta['features']):
                vals=np.asarray(x[:,j][~excluded]);assert len(vals)>=100 and np.isfinite(vals).all()
                median=np.float32(np.median(vals));q=np.quantile(vals,[.25,.75]);iqr=np.float32(q[1]-q[0])
                if abs(iqr)<1e-8:iqr=np.float32(1)
                index=norm['features'].index(ch)
                assert median==np.float32(norm['median'][index]) and iqr==np.float32(norm['iqr'][index])
            record['all_scaler_components_exact']=True
        records.append(record)
    for source in inputs['sources']:
        assert source['mapped_features']==[inputs['mapping'][c] for c in source['job']['features']]
    t.seal(t.OUTPUT/'preflight-verification.json',dict(passed=True,source_sha256=t.source_hashes(),
         preparation_sha256=t.digest(t.OUTPUT/'preparation.json'),full_raw_cell_checks=checked,splits=records,
         source_models=9,raw_file_fingerprints=len(inputs['raw_files']),assessment_values_used=False))
    print('INDEPENDENT FULL PREPARATION VERIFICATION PASSED',checked,flush=True)


if __name__=='__main__':main()
