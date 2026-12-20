"""Synthetic checks only; these tests never open Mission2 experiment data."""
import copy
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import verify_mission2_native_calibration_v2 as audit
from esa_thesis.evaluation.esa import EventEvaluator
from esa_thesis.mission2_native import GroupDetector, calibrate


class CalibrationVerifierTests(unittest.TestCase):
    def test_float64_distance_contract_and_retained_instability(self):
        from sklearn.metrics.pairwise import euclidean_distances
        points=np.array([[1e15+1, 1.], [1e15+3, -2.], [5., 7.]],dtype=np.float64)
        centers=np.array([[1e15, 0.], [5., 5.]],dtype=np.float64)
        expected=euclidean_distances(points,centers)
        with patch('sklearn.metrics.pairwise.euclidean_distances',side_effect=AssertionError('library shortcut')):
            actual=audit.frozen_centroid_distances(points,centers)
        np.testing.assert_array_equal(actual,expected)
        stable=np.sqrt(((points[:,None,:]-centers[None,:,:])**2).sum(axis=2))
        self.assertFalse(np.allclose(actual,stable,rtol=2e-5,atol=1e-6))
        # Reproducing frozen float arithmetic is not an assertion of stability.

    def test_persistence_missing_breaks_strict_threshold_and_future_invariance(self):
        scores=np.array([2,2,2,1,2,np.nan,2,2,2,2,0],float)
        expected=[0,0,1,0,0,0,0,0,1,1,0]
        np.testing.assert_array_equal(audit.prediction(scores,1,3),expected)
        np.testing.assert_array_equal(audit.prediction(scores,None,1),np.zeros(len(scores)))
        changed=np.r_[scores,100*np.ones(40)]
        np.testing.assert_array_equal(audit.prediction(changed,1,3)[:len(scores)],expected)
        np.testing.assert_array_equal(audit.prediction(np.ones(9)*2,1,10),np.zeros(9))

    def test_unique_event_ids_neutral_intervals_and_final_closed_endpoint(self):
        times=pd.to_datetime(np.arange(20),unit='s').asi8
        labels=pd.DataFrame(dict(ID=['a','a','r','out','last'],
            StartTime=pd.to_datetime([4,7,10,13,19],unit='s'),
            EndTime=pd.to_datetime([5,8,11,14,19],unit='s'),
            Category=['Anomaly','Anomaly','Rare Event','Out of scope','Anomaly']))
        evaluator=EventEvaluator(times,labels,('Anomaly',))
        pred=np.zeros(20,np.uint8);pred[[4,7,10,13,19]]=1
        self.assertEqual(audit.event_ids(evaluator,pred),dict(detected=['a','last'],missed=[]))
        result=evaluator.score(pred)
        self.assertEqual(result['TPe'],2);self.assertEqual(result['FPe'],0)
        pred[19]=0;pred[18]=1  # [18,19) does not hit an event starting at19.
        self.assertEqual(audit.event_ids(evaluator,pred),dict(detected=['a'],missed=['last']))
        self.assertEqual(evaluator.score(pred)['TPe'],1)

    def test_grid_cap_selection_and_metric_corruption(self):
        times=pd.to_datetime(np.arange(2000),unit='s').asi8
        labels=pd.DataFrame(dict(ID=['a','a','b','r'],
            StartTime=pd.to_datetime([400,402,1400,800],unit='s'),
            EndTime=pd.to_datetime([420,421,1408,809],unit='s'),
            Category=['Anomaly','Anomaly','Anomaly','Rare Event']))
        evaluator=EventEvaluator(times,labels,('Anomaly',))
        scores=np.zeros(2000);scores[400:420]=10;scores[1400:1407]=5
        scores[800:809]=20;scores[1800:1900]=2;scores[:3]=np.nan
        grid,selected=calibrate(scores,evaluator)
        checked=audit.check_grid(scores,evaluator,grid,selected)
        self.assertLessEqual(selected['nominal_false_alarm_rate'],.01)
        self.assertGreater(selected['TPe'],0)
        self.assertEqual(len(checked['event_ids']['detected']),selected['TPe'])
        changed=copy.deepcopy(grid);changed[0]['EW_F_0.50']+=.01
        with self.assertRaises(AssertionError):audit.check_grid(scores,evaluator,changed,selected)
        changed=dict(selected,persistence=10 if selected['persistence']!=10 else 1)
        with self.assertRaises(AssertionError):audit.check_grid(scores,evaluator,grid,changed)
        grid,selected=calibrate(np.zeros(2000),evaluator)
        audit.check_grid(np.zeros(2000),evaluator,grid,selected)
        self.assertIsNone(selected['threshold']);self.assertFalse(selected['calibration_detects_anomaly'])

    def test_all_three_detectors_saved_inference_and_training_parameter_tampering(self):
        x=np.random.default_rng(42).normal(size=(600,16)).astype(np.float32)
        x[:,7::8]=0
        query=x[-30:].copy();query[0]=np.nan;query[1,7]=1
        for method in ('robust','iforest','regime'):
            with self.subTest(method=method):
                seed=None if method=='robust' else 42
                model=pickle.loads(pickle.dumps(GroupDetector(method,seed).fit(x)))
                expected=model.score(query,batch=11)
                # The auditor must not refit or call any production scoring wrapper.
                with patch.object(GroupDetector,'fit',side_effect=AssertionError('audit refit')), \
                     patch.object(GroupDetector,'score',side_effect=AssertionError('audit wrapper')), \
                     patch.object(GroupDetector,'_raw',side_effect=AssertionError('audit raw wrapper')), \
                     patch.object(GroupDetector,'_regime_parts',side_effect=AssertionError('audit regime wrapper')):
                    audit.check_training_parameters(model,x)
                    actual=audit.replay_scores(model,query)
                    np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=1e-6)
                    self.assertTrue(np.isnan(actual[0]));self.assertGreaterEqual(actual[1],100)
                    model.score_location+=1
                    with self.assertRaises(AssertionError):audit.check_training_parameters(model,x)
                    model.score_location-=1
                    model.normalization_rows[0]=model.fit_rows[0]
                    with self.assertRaises(AssertionError):audit.check_training_parameters(model,x)

    def test_joint_gate_requires_all_selections_and_unchanged_artifacts(self):
        def write(path,value):path.write_text(json.dumps(value))
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);frozen=dict(jobs=[dict(name=n) for n in audit.job_names()])
            write(run/'freeze.json',frozen);selections={}
            for name in audit.job_names():
                folder=run/'runs'/name;folder.mkdir(parents=True)
                value=dict(threshold=None,persistence=1)
                write(folder/'selected.json',value)
                write(folder/'complete.json',dict(files={'selected.json':audit.sha(folder/'selected.json')}))
                selections[name]=dict(selection=value,selection_sha256=audit.sha(folder/'selected.json'),
                                      receipt_sha256=audit.sha(folder/'complete.json'))
            joint=dict(freeze_sha256=audit.sha(run/'freeze.json'),selections=selections)
            write(run/'joint-selections.json',joint);audit.joint_gate(run)
            incomplete=copy.deepcopy(joint);del incomplete['selections'][audit.job_names()[0]]
            write(run/'joint-selections.json',incomplete)
            with self.assertRaises(AssertionError):audit.joint_gate(run)
            write(run/'joint-selections.json',joint)
            write(run/'runs'/audit.job_names()[0]/'selected.json',dict(threshold=99,persistence=1))
            with self.assertRaises(AssertionError):audit.joint_gate(run)


if __name__=='__main__':unittest.main(verbosity=2)
