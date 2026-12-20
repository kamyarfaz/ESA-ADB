import json
import pickle
import unittest
import numpy as np
import pandas as pd
from esa_thesis.evaluation.esa import EventEvaluator
from esa_thesis.mission2_features import group_window_features, trailing_complete, training_location_scale
from esa_thesis.mission2_native import (GroupDetector, sample_indices, predict,
                                      calibrate, combine_scores, select_calibration)
from esa_thesis.mission2_native_preparation import training_exclusion, STEP, AGE


class NativePreparationTests(unittest.TestCase):
    def test_features_match_direct_window_loop_and_are_causal(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(150,3));x[38,1]=np.nan
        age=np.zeros_like(x);count=np.ones_like(x)
        loc=np.array([1.,2.,3.]);scale=np.array([2.,3.,4.]);constant=np.zeros(3,bool)
        f,valid=group_window_features(x,age,count,loc,scale,constant,8)
        z=(x-loc)/scale
        for i in range(len(x)):
            expected_valid=i>=7 and np.isfinite(x[max(i-7,0):i+1]).all()
            self.assertEqual(valid[i],expected_valid)
            if not expected_valid:
                self.assertTrue(np.isnan(f[i]).all());continue
            w=z[i-7:i+1]
            expected=np.column_stack((z[i],z[i]-z[i-7],w.mean(axis=0),w.std(axis=0),
                                      z[i]-np.median(z[i]),np.zeros(3),np.full(3,np.log(2)),np.zeros(3))).ravel()
            np.testing.assert_allclose(f[i],expected,atol=2e-6,rtol=2e-6)
        x[100:]=999
        future,_=group_window_features(x,age,count,loc,scale,constant,8)
        np.testing.assert_equal(f[:100],future[:100])

    def test_missing_group_does_not_hide_other_group(self):
        a=np.full((2,20),np.nan);a[1]=np.arange(20)
        score,count=combine_scores(a)
        np.testing.assert_equal(score,np.arange(20));np.testing.assert_equal(count,np.ones(20))
        a[:,0]=np.nan
        self.assertTrue(np.isnan(combine_scores(a)[0][0]))

    def test_window_variance_does_not_depend_on_distant_large_values(self):
        rng=np.random.default_rng(42)
        x=np.ones((25000,2))*.123456789
        x[:18000]=rng.normal(1e6,1e5,size=(18000,2))
        x[20000:,1]+=rng.normal(0,1e-4,size=5000)
        f,valid=group_window_features(x,np.zeros_like(x),np.ones_like(x),
                                    np.zeros(2),np.ones(2),np.zeros(2,bool))
        for i in range(18063,len(x),23):
            expected=np.std(x[i-63:i+1],axis=0)
            np.testing.assert_allclose(f[i].reshape(2,8)[:,3],expected,atol=1e-10,rtol=1e-6)
        # The same local windows must match when the distant prefix is absent.
        local,_=group_window_features(x[18000:],np.zeros_like(x[18000:]),
                                    np.ones_like(x[18000:]),np.zeros(2),np.ones(2),np.zeros(2,bool))
        np.testing.assert_equal(f[18063:],local[63:])

    def test_training_mask_retains_rare_events_and_excludes_short_true_events(self):
        start=pd.Timestamp('2000-01-01',tz='UTC').value
        grid=start+np.arange(100)*STEP
        labels=pd.DataFrame({'ID':['a','r'],'StartTime':pd.to_datetime([start+5*STEP+1,start+70*STEP]),
            'EndTime':pd.to_datetime([start+5*STEP+2,start+75*STEP]),'Category':['Anomaly','Rare Event']})
        bad=training_exclusion(grid,labels)
        self.assertTrue(bad[5]);self.assertFalse(bad[4]);self.assertFalse(bad[70:76].any())
        self.assertTrue(bad[38]);self.assertFalse(bad[39])

    def test_constant_channel_departure_retained(self):
        x=np.zeros((100,1));x[90:]=1e-12
        f,v=group_window_features(x,np.zeros_like(x),np.ones_like(x),np.zeros(1),np.ones(1),np.ones(1,bool),8)
        np.testing.assert_equal(f[7:90,7],0);np.testing.assert_equal(f[90:,7],1)

    def test_sampling_reproducible_eligible_only(self):
        mask=np.arange(2000)%3!=0
        a=sample_indices(mask,42,500);b=sample_indices(mask,42,500)
        np.testing.assert_equal(a,b);self.assertEqual(len(a),500);self.assertTrue(mask[a].all())
        with self.assertRaises(ValueError):sample_indices(np.ones(499,bool),42)

    def test_complete_features_are_invariant_to_positive_physical_units(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(600,3))
        age=np.zeros_like(x);count=np.ones_like(x);nominal=np.ones(len(x),bool)
        normalizers=training_location_scale(x,nominal)
        original,valid=group_window_features(x,age,count,*normalizers)
        converted=x*np.array([1e-12,1e9,1e-6])
        changed,changed_valid=group_window_features(converted,age,count,
                                                   *training_location_scale(converted,nominal))
        np.testing.assert_array_equal(valid,changed_valid)
        np.testing.assert_allclose(original,changed,rtol=1e-6,atol=1e-6)


class NativeDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=np.random.default_rng(42).normal(size=(600,16))
        cls.x[:,7::8]=0

    def test_three_methods_roundtrip_and_constant_fault(self):
        for method in ('robust','iforest','regime'):
            with self.subTest(method=method):
                model=GroupDetector(method,42,reference_limit=300).fit(self.x)
                self.assertFalse(set(model.fit_rows)&set(model.normalization_rows))
                normal=self.x[-20:].copy();fault=normal.copy();fault[:,7]=1
                score=model.score(normal,batch=11)
                self.assertTrue(np.isfinite(score).all())
                self.assertTrue((model.score(fault)>=100).all())
                restored=pickle.loads(pickle.dumps(model))
                np.testing.assert_allclose(score,restored.score(normal,batch=3),atol=1e-10)
                missing=normal.copy();missing[0]=np.nan
                self.assertTrue(np.isnan(model.score(missing)[0]))

    def test_causal_persistence_never_backfills(self):
        p=predict(np.array([0,2,2,2,0,2,2,2]),1,3)
        np.testing.assert_equal(p,[0,0,0,1,0,0,0,1])
        np.testing.assert_equal(predict(np.full(4,999),None,1),np.zeros(4))
        np.testing.assert_equal(trailing_complete(np.ones(3,bool),5),np.zeros(3))

    def test_cap_uses_nominal_duration_and_selection_ignores_test_columns(self):
        base=dict(threshold=1.,persistence=1,false_positive_seconds=1.,
                  nominal_false_alarm_rate=.005,TPe=1,**{'EW_F_0.50':.7})
        bad=dict(base,threshold=2.,nominal_false_alarm_rate=.02,test_f05=1.)
        bad['EW_F_0.50']=.9
        chosen=select_calibration([base,bad]);self.assertEqual(chosen['threshold'],1.)
        none=dict(base,threshold=None,false_positive_seconds=0.,nominal_false_alarm_rate=0.,TPe=0)
        none['EW_F_0.50']=0.
        self.assertIsNone(select_calibration([dict(none,threshold=100.),none])['threshold'])

    def test_all_zero_calibration_preserves_no_alarm_failure(self):
        times=pd.to_datetime(np.arange(1000),unit='s').asi8
        ann=pd.DataFrame({'ID':['a'],'StartTime':[pd.Timestamp(400,unit='s')],
                          'EndTime':[pd.Timestamp(405,unit='s')],'Category':['Anomaly']})
        rows,chosen=calibrate(np.zeros(1000),EventEvaluator(times,ann,('Anomaly',)))
        self.assertFalse(chosen['calibration_detects_anomaly']);self.assertIsNone(chosen['threshold'])
        json.dumps(rows,allow_nan=False)


if __name__=='__main__':unittest.main()
