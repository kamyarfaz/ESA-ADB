"""Mission2 native baseline primitives; real-data fitting requires a frozen runner.

The module is independent of historical study engines and never starts a fit on
import. All stochastic sampling and score normalization use training rows only.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from .mission2_features import training_location_scale, trailing_complete

QUANTILES = (.90,.95,.97,.98,.99,.995,.9975,.999,.9995,.9999,1.)
PERSISTENCE = (1,3,10)
FPR_CAP = .01


def sample_indices(eligible, seed, limit=50000):
    indices = np.flatnonzero(eligible)
    if len(indices) < 500:
        raise ValueError('Insufficient eligible group windows; no fitting fallback')
    if len(indices) <= limit:
        return indices
    if seed is None:
        return indices[np.linspace(0,len(indices)-1,limit,dtype=int)]
    return np.sort(np.random.default_rng(seed).choice(indices,limit,replace=False))


def robust_parameters(x):
    x = np.asarray(x, dtype=np.float64)
    return training_location_scale(x, np.ones(len(x), bool))[:2]


@dataclass
class GroupDetector:
    method: str
    seed: object
    reference_limit: int = 10000

    def fit(self, x):
        x = np.asarray(x,dtype=np.float64)
        if x.ndim != 2 or x.shape[1] % 8 or len(x) < 500 or not np.isfinite(x).all():
            raise ValueError('Need 500 finite training windows and eight features per channel')
        self.location, self.scale = robust_parameters(x)
        z = (x-self.location)/self.scale
        # Keep a disjoint training subset for score normalization. Novelty LOF
        # must not be queried on its own fitted reference points.
        order = np.arange(len(z)) if self.seed is None else np.random.default_rng(self.seed).permutation(len(z))
        split = int(len(z)*.8)
        self.fit_rows, self.normalization_rows = order[:split], order[split:]
        if len(self.normalization_rows) < 100:
            raise ValueError('Need 100 disjoint training normalization windows')
        fit = z[self.fit_rows]
        if self.method == 'iforest':
            self.detector = IsolationForest(n_estimators=200,max_samples=min(256,len(fit)),
                contamination='auto',random_state=self.seed,n_jobs=2).fit(fit)
        elif self.method == 'regime':
            if not np.any(np.var(fit,axis=0)>0):
                raise ValueError('Constant regime feature matrix, cannot fit PCA')
            self.pca = PCA(n_components=.95,svd_solver='full').fit(fit)
            reduced = self.pca.transform(fit)
            if len(np.unique(reduced,axis=0)) < 8:
                raise ValueError('Fewer than 8 distinct regime references')
            self.centers = KMeans(n_clusters=8,random_state=self.seed,n_init=10,
                                 max_iter=300,algorithm='lloyd').fit(reduced)
            self.reference_rows = self.fit_rows[:min(self.reference_limit,len(self.fit_rows))]
            self.lof = LocalOutlierFactor(n_neighbors=20,novelty=True,
                algorithm='auto',n_jobs=2).fit(zero_safe_transform(self.pca,z[self.reference_rows]))
            ref = z[self.normalization_rows]
            parts = self._regime_parts(ref)
            self.part_location,self.part_scale = robust_parameters(parts)
        elif self.method != 'robust':
            raise ValueError('Unknown detector')
        scores = self._raw(z[self.normalization_rows])
        loc,scale = robust_parameters(scores[:,None])
        self.score_location, self.score_scale = float(loc[0]), float(scale[0])
        return self

    def _regime_parts(self,z):
        p = zero_safe_transform(self.pca,z)
        distance = self.centers.transform(p).min(axis=1)
        return np.column_stack((-self.lof.score_samples(p),distance))

    def _raw(self,z):
        if self.method == 'robust':
            return np.max(np.abs(z),axis=1)
        if self.method == 'iforest':
            return -self.detector.score_samples(z)
        parts = (self._regime_parts(z)-self.part_location)/self.part_scale
        return .7*parts[:,0]+.3*parts[:,1]

    def score(self,x,batch=2048):
        x = np.asarray(x)
        out = np.full(len(x),np.nan,dtype=np.float64)
        for start in range(0,len(x),batch):
            sl = slice(start,min(start+batch,len(x)))
            finite = np.isfinite(x[sl]).all(axis=1)
            if finite.any():
                z = (x[sl][finite].astype(np.float64)-self.location)/self.scale
                result = (self._raw(z)-self.score_location)/self.score_scale
                # Tree/PCA models cannot learn deviations in an exactly constant
                # input. The same explicit constant-departure guard is included
                # in every method and calibrated with its combined score.
                guard = (x[sl][finite,7::8] > 0).any(axis=1)
                result = np.maximum(result,100.*guard)
                if not np.isfinite(result).all():
                    raise ValueError('Nonfinite score; preserve failure')
                local = out[sl]; local[finite] = result
        return out


def zero_safe_transform(pca,x):
    """Named boundary for saved PCA inference, without data-dependent fallbacks."""
    return pca.transform(x)


def combine_scores(group_scores):
    arr = np.asarray(group_scores)
    if arr.ndim != 2 or not len(arr):
        raise ValueError('Need group by timestamp scores')
    available = np.isfinite(arr)
    out = np.max(np.where(available,arr,-np.inf),axis=0)
    out[~available.any(axis=0)] = np.nan
    return out,available.sum(axis=0)


def predict(scores,threshold,persistence):
    if threshold is None:
        return np.zeros(len(scores),dtype=np.uint8)
    hits = np.isfinite(scores) & (scores > threshold)
    return trailing_complete(hits,persistence).astype(np.uint8)


def calibrate(scores,evaluator):
    finite = np.asarray(scores)[np.isfinite(scores)]
    if not len(finite):
        raise ValueError('No available calibration scores')
    thresholds = np.unique(np.quantile(finite,QUANTILES)).tolist()+[None]
    rows = []
    for threshold in thresholds:
        for persistence in PERSISTENCE:
            row = dict(threshold=threshold,persistence=persistence,
                       **evaluator.score(predict(scores,threshold,persistence)))
            rows.append(row)
    selected = select_calibration(rows)
    return rows,selected


def select_calibration(rows):
    feasible = [r for r in rows if r['nominal_false_alarm_rate'] <= FPR_CAP]
    if not feasible:
        raise ValueError('No feasible threshold; cap cannot be relaxed')
    def key(r):
        return (-r['EW_F_0.50'],r['false_positive_seconds'],
                -(float('inf') if r['threshold'] is None else r['threshold']),r['persistence'])
    chosen = dict(min(feasible,key=key))
    chosen['calibration_detects_anomaly'] = chosen['TPe'] > 0
    return chosen
