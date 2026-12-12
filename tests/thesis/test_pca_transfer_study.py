"""Synthetic end-to-end recovery, calibration policy and projection scoring."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from esa_thesis import pca_transfer_study as s
from esa_thesis.source_pca import fit_source_pca


class PCATransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng=np.random.default_rng(42);u=rng.normal(size=300)
        cls.raw=np.column_stack((u,u+.01*rng.normal(size=300),rng.normal(size=300)))
        cls.times=np.datetime64('2000-01-01')+np.arange(300)*np.timedelta64(30,'s')
        cls.fit=fit_source_pca(cls.raw,mission=1,features=('a','b','c'),target_features=('x','y','z'),
                              timestamps=cls.times,nominal=np.ones(300,dtype=bool))
        cls.x=cls.fit.standardize(cls.raw,mission=1,features=('a','b','c')).astype(np.float32)

    def test_float32_projection_and_original_coordinate_scoring(self):
        x=self.x[:289]
        op=s.ProjectionOperator(self.fit,'pca','cpu')
        encoded=op.encode(torch.tensor(x.T[None,:,:,None])).squeeze().numpy().T
        np.testing.assert_allclose(encoded,(x-self.fit.center)@self.fit.components.T,atol=5e-7,rtol=1e-6)
        result=s.score(torch.nn.Identity(),x,op,'cpu')
        physical=self.fit.inverse_standardized((x-self.fit.center)@self.fit.components.T)
        expected=np.zeros_like(x,dtype=np.float64);counts=np.zeros(len(x))
        for start in (0,32,33):
            error=np.square(physical[start:start+256]-x[start:start+256]).mean(axis=0)
            expected[start:start+256]+=error;counts[start:start+256]+=1
        expected=(expected/counts[:,None]).max(axis=1)
        np.testing.assert_allclose(result,expected,atol=1e-8,rtol=1e-4)
        control=s.ProjectionOperator(self.fit,'control','cpu')
        np.testing.assert_array_equal(s.score(torch.nn.Identity(),x,control,'cpu'),np.zeros(len(x)))

    def test_physical_corruption_is_before_projection(self):
        physical=torch.tensor(self.x[:256].T[None,:,:,None])
        op=s.ProjectionOperator(self.fit,'pca','cpu');seen=[]
        def corruption(x,mode):
            self.assertEqual(x.shape[1],3);self.assertEqual(mode,'short_no_roll')
            return x+2
        def error(model,x,masked,phase):
            seen.append(x.clone());return x.square().mean(dim=(1,2,3))
        with patch.object(s,'make_training_anomaly',side_effect=corruption),patch.object(s,'reconstruction_error',side_effect=error):
            s.training_loss(None,physical,op,False,0)
        self.assertEqual(seen[0].shape[1],len(self.fit.components))
        torch.testing.assert_close(seen[1],op.encode(physical+2),rtol=0,atol=0)

    def test_calibration_uses_source_annotations_and_duration_cap(self):
        times=pd.date_range('2006-01-01',periods=1000,freq='30s').asi8
        ann=pd.DataFrame(dict(ID=['a','rare'],StartTime=pd.to_datetime(times[[10,100]]),
            EndTime=pd.to_datetime(times[[19,199]]),Category=['Anomaly','Rare Event']))
        scores=np.zeros(1000);scores[10:20]=2;scores[100:200]=1
        with patch.object(s,'labels',return_value=ann) as read_labels:
            rule,grid=s.choose_rule(scores,times)
        read_labels.assert_called_once_with(1)
        self.assertLessEqual(rule['val_nominal_false_alarm_rate'],.01)
        self.assertEqual(rule['val_num_true_events'],1)
        self.assertTrue((grid.threshold==scores.max()).any())
        self.assertEqual(rule['val_TPe'],1)

    def test_assessment_is_locked_and_design_contains_all_pairs(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(s,'OUTPUT',Path(tmp)):
            with self.assertRaisesRegex(ValueError,'locked'):s.prepare_split('m2_assessment')
            with self.assertRaisesRegex(ValueError,'complete declared'):s.joint_freeze(s.jobs()[:1])
            with self.assertRaisesRegex(ValueError,'Every source fit'):s.joint_freeze(s.jobs())
        jobs=s.jobs();self.assertEqual(len(jobs),18)
        for method in s.METHODS:
            for seed in s.SEEDS:
                self.assertEqual({j['arm'] for j in jobs if j['method']==method and j['seed']==seed},{'control','pca'})

    def test_resume_matches_uninterrupted_across_phase_and_terminal_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'frozen').mkdir();(root/'frozen/protocol.json').write_text('{}')
            (root/'projections').mkdir();self.fit.save(root/'projections/base.npz')
            def dataset(*args):return self.x[:272].copy(),np.zeros(272,dtype=bool),self.times[:272].astype('int64')
            def rule(*args):
                r=dict(val_esa_f05=.5,threshold=1.,merge_gap=0,min_dur=1)
                return r,pd.DataFrame([r])
            with patch.object(s,'OUTPUT',root),patch.object(s,'EPOCHS',2),patch.object(s,'PRETRAIN_EPOCHS',1),\
                 patch.object(s,'BATCH',2),patch.object(s,'CAL_EVERY',1),\
                 patch.object(s,'scaled_split',side_effect=dataset),patch.object(s,'choose_rule',side_effect=rule):
                for method,arm in (('short_no_roll','control'),('short_no_roll','pca'),('pretrain_finetune','pca')):
                    job=dict(name=method+'_'+arm,method=method,arm=arm,panel='base',seed=42)
                    folder=root/(job['name']+'_baseline');s.train(job,folder,'cpu')
                    expected=torch.load(folder/'model.pt',map_location='cpu',weights_only=False)
                    for target in ((1,1),(2,0),(3,0)):
                        interrupted=root/f'{job["name"]}_{target[0]}_{target[1]}'
                        def save_and_interrupt(payload,path):
                            s.atomic_save_original(payload,path)
                            if path.name=='last.pt' and (payload['epoch'],payload['batch'])==target:
                                raise RuntimeError('Synthetic durable checkpoint interruption')
                        with patch.object(s,'atomic_save_original',s.atomic_save,create=True),\
                             patch.object(s,'atomic_save',side_effect=save_and_interrupt):
                            with self.assertRaisesRegex(RuntimeError,'Synthetic durable'):
                                s.train(job,interrupted,'cpu')
                        s.train(job,interrupted,'cpu')
                        actual=torch.load(interrupted/'model.pt',map_location='cpu',weights_only=False)
                        for name in expected['model_state_dict']:
                            self.assertTrue(torch.equal(actual['model_state_dict'][name],expected['model_state_dict'][name]),name)
                        self.assertEqual((folder/'history.csv').read_text(),(interrupted/'history.csv').read_text())
                        self.assertEqual(s.read(folder/'frozen_rule.json'),s.read(interrupted/'frozen_rule.json'))


if __name__=='__main__':unittest.main()
