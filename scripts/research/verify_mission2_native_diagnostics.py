"""Independent checks of diagnostic claims from training/calibration only."""
import hashlib
import json
import math
import pickle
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
def feature_index(channels, names, channel, feature):
    """Resolve channel-major feature columns from saved preparation metadata."""
    if len(set(channels)) != len(channels) or len(set(names)) != len(names):
        raise ValueError('Ambiguous channel/feature metadata')
    return channels.index(channel) * len(names) + names.index(feature)
def main():
    if (OUT/'verification.json').exists():raise FileExistsError('Retain previous verification receipt')
    d=read(OUT/'diagnostics.json');assert d['passed'] and not d['assessment_access'] and d['new_fits']==0
    prep=read(RUN/'prepared/preparation.json');checked=[]
    for collection in d['collections']:
        folder=RUN/'runs'/collection['job'];pool=np.load(folder/'calibration_scores.npy',mmap_mode='r');threshold=collection['selected_threshold']
        hit=np.zeros(len(pool),bool) if threshold is None else np.isfinite(pool)&(pool>threshold)
        assert int(hit.sum())==collection['strict_threshold_hit_timestamps']
        assert int((np.isfinite(pool)&(pool>0)).sum())==collection['positive_maximum_timestamps']
        check=dict(job=collection['job'],cached_pool_hits=int(hit.sum()))
        if collection['job']=='full_robust_det' or collection['job'].startswith('full_regime_'):
            own=np.load(folder/'group_27/calibration_scores.npy',mmap_mode='r')
            assert np.array_equal(own[hit],pool[hit])
            for group in collection['groups_order']:
                if group=='27':continue
                other=np.load(folder/f'group_{group}/calibration_scores.npy',mmap_mode='r')[hit]
                assert np.all(~np.isfinite(other)|(other<own[hit]))
            check['all_threshold_hits_uniquely_dominated_by_group27']=True
        checked.append(check)
    features=np.load(RUN/'prepared/train/group_27_features.npy',mmap_mode='r')
    feature=feature_index(prep['groups']['27'],prep['feature_names'],'channel_96','window_std')
    assert features.shape[1]==len(prep['groups']['27'])*len(prep['feature_names'])
    conditioning=[]
    for component in d['components']:
        if component['group']!='27':continue
        folder=RUN/'runs'/component['job']/'group_27'
        sample=np.load(folder/'sample_indices.npy')
        x=features[sample,feature].astype(float).tolist();mean=math.fsum(x)/len(x)
        sd=math.sqrt(math.fsum((v-mean)**2 for v in x)/len(x))
        with (folder/'model.pkl').open('rb') as f:model=pickle.load(f)
        maximum=max(abs((v-float(model.location[feature]))/float(model.scale[feature])) for v in x)
        target=component['features'][feature]
        assert target['channel']=='channel_96' and target['feature']=='window_std'
        assert math.isclose(sd,target['sample_std'],rel_tol=1e-12,abs_tol=1e-15)
        assert math.isclose(maximum,target['max_abs_standardized'],rel_tol=1e-12)
        conditioning.append(dict(job=component['job'],saved_scale=float(model.scale[feature]),independent_std=sd,independent_maximum=maximum))
    for p,h in d['inputs'].items():assert sha(ROOT/p)==h,p
    receipt=dict(passed=True,time=datetime.now(timezone.utc).isoformat(),diagnostics_sha256=sha(OUT/'diagnostics.json'),
        verifier_sha256=sha(Path(__file__)),new_fits=0,assessment_access=False,annotation_access=False,
        calibration_pool_checks=checked,independent_group27_training_checks=conditioning,input_hashes_rechecked=len(d['inputs']))
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Passed independent diagnostic checks:',len(checked),'calibration collections;',len(conditioning),'training components.')
if __name__=='__main__':main()
