"""Full independent pandas resampling and covariance-eigen PCA verification."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from esa_thesis import pca_transfer_study as s
from esa_thesis.calibration_audit import digest


def main():
    if not s.verify_receipt(s.OUTPUT,'preparation.json'):
        raise ValueError('Missing or changed preparation')
    if s.verify_raw()!=s.read(s.OUTPUT/'inputs.json')['raw']:
        raise ValueError('Input hash inventory differs')
    records=[]
    for key in ('m1_train','m1_calibration'):
        folder=s.OUTPUT/'prepared'/key;meta=s.read(folder/'metadata.json')
        times=np.load(folder/'times.npy');q=pd.to_datetime(times)
        actual=np.load(folder/'values.npy',mmap_mode='r')
        bad=np.load(folder/'excluded_columns.npy',mmap_mode='r')
        all_annotations=np.load(folder/'all_annotations.npy')
        start,end=map(pd.Timestamp,meta['bounds'])
        expected_times=pd.date_range(start,end,freq='30s',inclusive='left').asi8
        np.testing.assert_array_equal(times,expected_times)
        ann=s.labels(1)
        ann.StartTime=pd.to_datetime(ann.StartTime,utc=True).dt.tz_localize(None)
        ann.EndTime=pd.to_datetime(ann.EndTime,utc=True).dt.tz_localize(None)
        expected_global=np.zeros(len(times),bool)
        if key=='m1_train':
            for row in ann.itertuples():
                # Direct integer bin arithmetic, independent of production searchsorted mask.
                first=max(0,(row.StartTime.value-start.value)//s.STEP)
                last=min(len(times)-1,(row.EndTime.value-start.value)//s.STEP)
                if last>=first:expected_global[first:last+1]=True
        np.testing.assert_array_equal(all_annotations,expected_global)
        for j,ch in enumerate(meta['features']):
            series=pd.read_pickle(ROOT/f'data/ESA-Mission1/channels/{ch}.zip').iloc[:,0]
            series.index=pd.DatetimeIndex(series.index).tz_localize(None)
            series=series[(series.index>=start)&(series.index<end)]
            expected=series.reindex(q,method='ffill',tolerance=pd.Timedelta(seconds=600)).to_numpy(dtype=np.float32)
            expected[~np.isfinite(expected)]=np.nan
            np.testing.assert_allclose(actual[:,j],expected,atol=0,rtol=0,equal_nan=True)
            expected_bad=~np.isfinite(expected)
            if key=='m1_train':
                raw_bad=pd.Series(False,index=series.index)
                for row in ann[ann.Channel==ch].itertuples():
                    raw_bad.loc[row.StartTime:row.EndTime]=True
                expected_bad|=raw_bad.reindex(q,method='ffill').fillna(True).to_numpy(dtype=bool)
            np.testing.assert_array_equal(bad[:,j],expected_bad)
            print('Independently checked every row',key,ch,len(times),flush=True)
        records.append(dict(split=key,rows=len(times),channels=len(meta['features']),all_rows_checked=True))
    pca_records=[]
    for panel in ('base','expanded'):
        raw,excluded,times=s.raw_split('m1_train',panel);fit=s.projection(panel)
        nominal=np.asarray(raw[~excluded],dtype=np.float64)
        assert np.isfinite(nominal).all() and len(nominal)==fit.n_fit_rows
        med=np.median(nominal,axis=0);q25,q75=np.percentile(nominal,[25,75],axis=0)
        scale=q75-q25;scale[scale<1e-8]=1
        np.testing.assert_array_equal(fit.median,med);np.testing.assert_array_equal(fit.scale,scale)
        z=np.clip((nominal-med)/scale,-10,10)
        center=z.mean(axis=0);np.testing.assert_allclose(fit.center,center,atol=1e-12,rtol=0)
        z-=center
        covariance=z.T@z/(len(z)-1)
        eig,axes=np.linalg.eigh(covariance);order=np.argsort(eig)[::-1]
        eig=np.maximum(eig[order],0);axes=axes[:,order];ratios=eig/eig.sum()
        k=min(len(eig),int(np.searchsorted(np.cumsum(ratios),.95))+1)
        assert k==len(fit.components)
        np.testing.assert_allclose(fit.variance_ratio,ratios,atol=1e-10,rtol=0)
        np.testing.assert_allclose(fit.components.T@fit.components,axes[:,:k]@axes[:,:k].T,atol=1e-8,rtol=0)
        counts=np.convolve(excluded.astype(np.int16),np.ones(256,dtype=np.int16),'valid')[::16]
        assert len(s.nominal_starts(excluded))==int((counts==0).sum())
        pca_records.append(dict(panel=panel,fit_rows=len(z),components=k,
                          retained_variance=float(ratios[:k].sum()),nominal_windows=int((counts==0).sum()),
                          sha256=digest(s.OUTPUT/'projections'/f'{panel}.npz')))
        del nominal,z,raw
    s.seal(s.OUTPUT/'preparation-verification.json',dict(passed=True,splits=records,projections=pca_records,
        preparation_sha256=digest(s.OUTPUT/'preparation.json'),verifier_sha256=digest(__file__),
        assessment_used=False,scope='Full selected-input fingerprints, all prepared rows, masks and PCA eigenspaces; not full-project migration'))
    print('Independent preparation verification PASSED',flush=True)


if __name__=='__main__':main()
