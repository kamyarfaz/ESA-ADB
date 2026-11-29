"""Behavioral protection for the approved limited transfer study."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

from esa_thesis import transfer_adaptation as t
from esa_thesis.development_recovery import atomic_save, capture_rng, restore_rng
from esa_thesis.evaluation.esa import EventEvaluator
from esa_thesis.models import MultivariateAE
from esa_thesis.runtime import set_seed
from esa_thesis.thresholds import sweep_thresholds


class TransferAdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_only_approved_tensors_change_and_resumed_step_is_exact(self):
        set_seed(42)
        model = MultivariateAE(3)
        original = copy.deepcopy(model.state_dict())
        optimizer = t.optimizer_for(model)
        self.assertEqual({n for n,p in model.named_parameters() if p.requires_grad}, set(t.TRAINABLE))
        inputs = torch.randn(2,3,256,1)
        t.adaptation_step(model, optimizer, inputs)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'resume.pt'
            atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=capture_rng()), path)
            uninterrupted_loss = t.adaptation_step(model, optimizer, inputs)
            expected = copy.deepcopy(model.state_dict())
            saved = torch.load(path, map_location='cpu', weights_only=False)
            recovered = MultivariateAE(3); opt = t.optimizer_for(recovered)
            recovered.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
            restore_rng(saved['rng'])
            self.assertEqual(uninterrupted_loss, t.adaptation_step(recovered, opt, inputs))
            for name, value in recovered.state_dict().items():
                self.assertTrue(torch.equal(value, expected[name]), name)
            self.assertEqual(set(t.verify_frozen_state(recovered, original, True)), set(t.TRAINABLE))
            with self.assertRaisesRegex(ValueError, 'Frozen source tensor'):
                t.verify_frozen_state(recovered, original, False)
            with torch.no_grad():
                recovered.patch_proj.weight[0,0] += 1
            with self.assertRaisesRegex(ValueError, 'Frozen source tensor'):
                t.verify_frozen_state(recovered, original, True)

    def test_duration_cap_is_not_sample_fraction_and_ties_are_fixed(self):
        grid = pd.DataFrame([
            dict(val_esa_f05=.9, val_false_positive_seconds=20, val_nominal_seconds=1000,
                 val_nominal_false_alarm_rate=.02, val_pred_anomaly_rate=.001, threshold=1, merge_gap=0,min_dur=1),
            dict(val_esa_f05=.8, val_false_positive_seconds=5, val_nominal_seconds=1000,
                 val_nominal_false_alarm_rate=.005, val_pred_anomaly_rate=.2, threshold=2, merge_gap=0,min_dur=1),
            dict(val_esa_f05=.8, val_false_positive_seconds=5, val_nominal_seconds=1000,
                 val_nominal_false_alarm_rate=.005, val_pred_anomaly_rate=.2, threshold=3, merge_gap=0,min_dur=1)])
        self.assertEqual(t.select_duration_capped(grid)['threshold'], 3)
        self.assertEqual(t.select_duration_capped(grid.iloc[::-1])['threshold'], 3)
        grid.val_nominal_false_alarm_rate = .02
        with self.assertRaises(ValueError): t.select_duration_capped(grid)

    def test_production_resume_at_epoch_end_and_terminal_cursor(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'frozen').mkdir();(root/'frozen/protocol.json').write_text('{}')
            set_seed(42); initial=MultivariateAE(3)
            src=root/'source';src.mkdir()
            features=['a','b','c']
            atomic_save(dict(model_state_dict=initial.state_dict(),features=features,masked=False,
                scaler_median=np.zeros(3,np.float32),scaler_iqr=np.ones(3,np.float32)),src/'model.pt')
            source=dict(job=dict(name='source',seed=42,features=features),model_sha256=t.digest(src/'model.pt'),mapped_features=features)
            scaler=t.RobustChannelScaler();scaler.median_=np.zeros(3,np.float32);scaler.iqr_=np.ones(3,np.float32)
            x=np.random.default_rng(7).normal(size=(320,3)).astype(np.float32)
            def data(*args):return x.copy(),np.zeros(320,np.int8),np.arange(320)
            with patch.object(t,'OUTPUT',root),patch.object(t.history,'SOURCE',root),patch.object(t,'EPOCHS',2),patch.object(t,'BATCH',2),patch.object(t,'load_target',side_effect=data),patch.object(t,'target_scaler',return_value=scaler):
                baseline=root/'baseline';baseline.mkdir();t.build_model(source,baseline,'C','cpu')
                expected=torch.load(baseline/'model.pt',weights_only=False)['model_state_dict']
                for epoch,batch in ((0,3),(2,0)):
                    folder=root/f'interrupted-{epoch}';folder.mkdir()
                    def interrupt(payload,path):
                        atomic_save(payload,path)
                        if path.name=='checkpoint_last.pt' and payload['epoch']==epoch and payload['batch']==batch:
                            raise RuntimeError('synthetic interruption after durable checkpoint')
                    with patch.object(t,'atomic_save',side_effect=interrupt):
                        with self.assertRaisesRegex(RuntimeError,'synthetic interruption'):
                            t.build_model(source,folder,'C','cpu')
                    t.build_model(source,folder,'C','cpu')
                    actual=torch.load(folder/'model.pt',weights_only=False)['model_state_dict']
                    for name in expected:self.assertTrue(torch.equal(expected[name],actual[name]),name)
                    self.assertEqual((baseline/'history.csv').read_text(),(folder/'history.csv').read_text())
                self.assertEqual(t.digest(src/'model.pt'),source['model_sha256'])

    def test_anomaly_only_rare_intervals_neutral_and_noalarm_candidate(self):
        times = pd.to_datetime(np.arange(1000), unit='s').asi8
        labels = pd.DataFrame(dict(ID=['anomaly','rare'], StartTime=pd.to_datetime([100,200],unit='s'),
            EndTime=pd.to_datetime([110,400],unit='s'), Category=['Anomaly','Rare Event']))
        ev = EventEvaluator(times, labels, ('Anomaly',))
        score = np.zeros(1000); score[100:110] = 1; score[200:400] = 1
        grid = sweep_thresholds(score,evaluator=ev,threshold_values=[.5],merge_gaps=[0],min_durs=[1])
        chosen = t.select_duration_capped(grid)
        self.assertEqual(chosen['val_TPe'], 1)
        self.assertEqual(chosen['val_nominal_false_alarm_rate'], 0)
        self.assertGreater(chosen['val_pred_anomaly_rate'], .01)
        noalarm = grid.loc[grid.threshold==1].iloc[0]
        self.assertEqual(noalarm.val_num_pred_events, 0)
        self.assertEqual(noalarm.val_TPe, 0)

    def test_nonfinite_and_absent_nominal_time_rejected(self):
        row = dict(val_esa_f05=0,val_false_positive_seconds=0,val_nominal_seconds=0,
                   val_nominal_false_alarm_rate=0,threshold=1,merge_gap=0,min_dur=1)
        with self.assertRaises(ValueError): t.select_duration_capped(pd.DataFrame([row]))
        row.update(val_nominal_seconds=100,threshold=np.nan)
        with self.assertRaises(ValueError): t.select_duration_capped(pd.DataFrame([row]))

    def test_assessment_cannot_open_values_before_all18_calibrations(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(t, 'OUTPUT', Path(temp)):
            t.write_json(Path(temp)/'inputs.json', dict(sources=[dict(job=dict(name='incomplete'))]))
            with patch.object(t, 'load_target') as load:
                with self.assertRaisesRegex(ValueError, 'All18'):
                    t.assess({}, Path(temp), 'B', {})
                load.assert_not_called()

    def test_seal_rejects_mutation_and_normalization_respects_mapped_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'record.json'
            t.seal(path,dict(a=1)); t.seal(path,dict(a=1))
            with self.assertRaises(ValueError): t.seal(path,dict(a=2))
        with patch.object(t, 'read', return_value=dict(features=['b','a'],median=[20,10],iqr=[2,1])):
            scaler = t.target_scaler(['a','b'])
            np.testing.assert_array_equal(scaler.median_, [10,20])
            np.testing.assert_array_equal(scaler.iqr_, [1,2])

    def test_historical_nested_receipt_is_anchored_in_all_six_recorded_members(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(t,'ROOT',Path(temp)),patch.object(t.history,'OUTPUT',Path(temp)):
            folder=Path(temp)/'prepared';folder.mkdir()
            names=['values.npy','available.npy','age_ns.npy','times.npy','excluded.npy','metadata.json']
            for name in names:(folder/name).write_text('synthetic preserved bytes')
            t.receipt(folder,'complete.json',names)
            manifest={str((folder/n).relative_to(temp)):t.digest(folder/n) for n in names}
            self.assertEqual(len(t.verified_historical_split(folder,manifest)),7)
            (folder/'values.npy').write_text('changed')
            with self.assertRaises(ValueError):t.verified_historical_split(folder,manifest)


if __name__ == '__main__':
    unittest.main()
