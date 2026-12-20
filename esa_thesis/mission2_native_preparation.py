"""Prepare only training/calibration for the new Mission2 native study.

No detector fits, calibration optimization or assessment access occurs here.
Run python -m esa_thesis.mission2_native_preparation --output NEW_DIRECTORY.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .mission2_features import (observation_features, training_location_scale,
                               group_window_features, trailing_complete, WINDOW_FEATURES)

ROOT = Path(__file__).resolve().parents[1]
STEP = 18 * 10**9
AGE = 600 * 10**9
WINDOW = 64
SPLITS = {'train':('2000-01-01','2001-01-01'),
          'calibration':('2001-01-01','2001-10-01')}
REFERENCE = [f'channel_{i}' for i in range(18,29)]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def training_exclusion(grid,annotations):
    """Exclude bins touching true anomalies and a 600s post-event hold margin.

    This conservative margin prevents stale annotated observations from being
    admitted as normal training values. It never changes the raw input values.
    Rare events remain normal-training evidence. Assessment labels never enter.
    """
    bad=np.zeros(len(grid),bool)
    for row in annotations.itertuples():
        if row.Category not in ('Anomaly','Communication Gap'): continue
        lo=pd.Timestamp(row.StartTime).value
        hi=pd.Timestamp(row.EndTime).value+AGE
        first=np.searchsorted(grid,lo-STEP,side='right')
        last=np.searchsorted(grid,hi,side='right')
        bad[first:last]=True
    return bad


def prepare(output):
    output=Path(output)
    if output.exists(): raise FileExistsError('Use a new preparation directory; retain prior attempts')
    output.mkdir(parents=True)
    expected=json.loads((ROOT/'docs/research/tables/cross-mission-2026-11-18/integrity.json').read_text())['raw']
    data=ROOT/'data/ESA-Mission2'
    fingerprints={}
    for name,value in expected.items():
        if name.startswith('data/ESA-Mission2/'):
            if sha(ROOT/name)!=value: raise ValueError(f'Raw fingerprint changed: {name}')
            fingerprints[name]=value
    metadata=pd.read_csv(data/'channels.csv')
    targets=metadata[metadata.Target.eq('YES')]
    groups={str(int(k)):list(g.Channel) for k,g in targets.groupby('Group',sort=True)}
    reference_groups=[k for k,members in groups.items() if set(members).issubset(REFERENCE)]
    if set(c for k in reference_groups for c in groups[k])!=set(REFERENCE):
        raise ValueError('Reference panel is not a union of complete target groups')
    labels=pd.read_csv(data/'labels.csv').merge(pd.read_csv(data/'anomaly_types.csv'),on='ID',validate='many_to_one')
    labels.StartTime=pd.to_datetime(labels.StartTime,utc=True)
    labels.EndTime=pd.to_datetime(labels.EndTime,utc=True)
    # Discard all calibration/assessment annotations before training preparation.
    training_labels=labels[(labels.StartTime<pd.Timestamp('2001-01-01',tz='UTC')) &
                          (labels.EndTime>=pd.Timestamp('2000-01-01',tz='UTC'))]
    del labels
    records={}
    for split,(start,end) in SPLITS.items():
        folder=output/split;folder.mkdir()
        grid=pd.date_range(start,end,freq='18s',inclusive='left',tz='UTC').asi8
        bad=training_exclusion(grid,training_labels) if split=='train' else np.zeros(len(grid),bool)
        np.save(folder/'times.npy',grid);np.save(folder/'training_excluded.npy',bad)
        for ch in targets.Channel:
            path=data/'channels'/f'{ch}.zip'; before=path.stat()
            raw=pd.read_pickle(path); dates=pd.to_datetime(raw.index,utc=True)
            use=(dates>=pd.Timestamp(start,tz='UTC')) & (dates<pd.Timestamp(end,tz='UTC'))
            values=raw.iloc[:,0].to_numpy(dtype=float)[use]
            times=dates[use].as_unit('ns').asi8
            features=observation_features(times,values,grid,bin_width_ns=STEP,max_age_ns=AGE)
            channel_folder=folder/ch;channel_folder.mkdir()
            for key,arr in features.items(): np.save(channel_folder/f'{key}.npy',arr)
            after=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                raise ValueError(f'Raw changed during preparation: {ch}')
            print(f'prepared {split} {ch} {features["available"].sum()}/{len(grid)}',flush=True)
            del raw,features,values,dates,times
        for group,members in groups.items():
            x=np.column_stack([np.load(folder/ch/'value.npy') for ch in members])
            age=np.column_stack([np.load(folder/ch/'age_seconds.npy') for ch in members])
            counts=np.column_stack([np.load(folder/ch/'raw_count.npy') for ch in members])
            if split=='train':
                loc,scale,constant=training_location_scale(x,~bad)
                norm=dict(channels=members,location=loc.tolist(),scale=scale.tolist(),constant=constant.tolist())
                write_json(output/f'group_{group}_normalization.json',norm)
            else:
                norm=json.loads((output/f'group_{group}_normalization.json').read_text())
                loc,scale,constant=[np.array(norm[k]) for k in ('location','scale','constant')]
            feat,valid=group_window_features(x,age,counts,loc,scale,constant,WINDOW)
            eligible=valid & trailing_complete(~bad,WINDOW)
            np.save(folder/f'group_{group}_features.npy',feat)
            np.save(folder/f'group_{group}_valid.npy',valid)
            if split=='train': np.save(folder/f'group_{group}_eligible.npy',eligible)
            records[f'{split}/{group}']=dict(rows=len(grid),valid=int(valid.sum()),
                                            eligible_training=int(eligible.sum()) if split=='train' else None)
            del x,age,counts,feat
    files={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    write_json(output/'preparation.json',dict(status='prepared_not_independently_verified',
        groups=groups,panels=dict(reference=reference_groups,full=list(groups)),
        steps_ns=STEP,max_age_ns=AGE,window=WINDOW,feature_names=WINDOW_FEATURES,
        raw=fingerprints,files=files,records=records,
        source={str(Path(__file__).relative_to(ROOT)):sha(__file__),
                'esa_thesis/mission2_features.py':sha(ROOT/'esa_thesis/mission2_features.py')},
        assessment_prepared=False,detectors_fitted=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    prepare(p.parse_args().output)
