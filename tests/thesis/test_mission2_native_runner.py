import contextlib
import io
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from esa_thesis import mission2_native_runner as runner
from esa_thesis.mission2_native_preparation import sha,write_json


class NativeRunnerTests(unittest.TestCase):
    def test_fourteen_synthetic_jobs_freeze_and_resume_without_refitting(self):
        # All data/checkpoints here are disposable synthetic fixtures, never
        # Mission2 study inputs or an authorization for the real service.
        with tempfile.TemporaryDirectory(prefix='m2-native-test-',dir=runner.ROOT/'outputs') as tmp:
            root=Path(tmp);output=root/'study';prep=output/'prepared'
            (prep/'train').mkdir(parents=True);(prep/'calibration').mkdir()
            (root/'data/ESA-Mission2').mkdir(parents=True)
            (root/'fixture-source.txt').write_text('Synthetic runner fixture\n')
            rng=np.random.default_rng(42)
            for split,n in [('train',600),('calibration',700)]:
                features=rng.normal(size=(n,8)).astype(np.float32);features[:,7]=0
                np.save(prep/split/'group_1_features.npy',features)
            np.save(prep/'train/group_1_eligible.npy',np.ones(600,bool))
            times=pd.date_range('2001-01-01',periods=700,freq='18s',tz='UTC').asi8
            np.save(prep/'calibration/times.npy',times)
            pd.DataFrame({'ID':['a'],'Channel':['channel_18'],
                'StartTime':['2001-01-01 01:00:00'],'EndTime':['2001-01-01 01:02:00']}).to_csv(root/'data/ESA-Mission2/labels.csv',index=False)
            pd.DataFrame({'ID':['a'],'Category':['Anomaly']}).to_csv(root/'data/ESA-Mission2/anomaly_types.csv',index=False)
            files={str(p.relative_to(prep)):sha(p) for p in prep.rglob('*') if p.is_file()}
            write_json(prep/'preparation.json',dict(files=files,source={'fixture-source.txt':sha(root/'fixture-source.txt')},raw={},panels={'reference':['1'],'full':['1']}))
            plans={f'1:{"det" if seed is None else seed}':dict(sample_count=600,
                   component_seed=None if seed is None else seed+1000,
                   indices_sha256=hashlib.sha256(np.arange(600,dtype='<i8').tobytes()).hexdigest())
                   for seed in (None,42,43,44)}
            write_json(output/'preparation-verification.json',dict(passed=True,preparation_sha256=sha(prep/'preparation.json'),sampling_plans=plans))
            with patch.object(runner,'ROOT',root),patch.object(runner,'OUTPUT',output),patch.object(runner,'PREP',prep),patch.object(runner,'SOURCE_FILES',('fixture-source.txt',)):
                # Missing current-machine authorization must prevent a freeze.
                with self.assertRaises(FileNotFoundError):runner.freeze()
                write_json(output/'authorization.json',dict(current_machine_new_study_approved=True,synthetic_fixture_only=True))
                runner.freeze()
                with patch.object(runner,'sample_indices',return_value=np.arange(599)):
                    with self.assertRaisesRegex(ValueError,'Training sampling differs'):
                        runner.fit_and_calibrate()
                with contextlib.redirect_stdout(io.StringIO()):runner.fit_and_calibrate()
                joint=json.loads((output/'joint-selections.json').read_text())
                self.assertEqual(len(joint['selections']),14)
                self.assertFalse(joint['assessment_started'])
                before=sha(output/'joint-selections.json')
                with patch.object(runner.GroupDetector,'fit',side_effect=AssertionError('Must not refit completed checkpoint')):
                    with contextlib.redirect_stdout(io.StringIO()):runner.fit_and_calibrate()
                self.assertEqual(before,sha(output/'joint-selections.json'))
                path=output/'runs/reference_robust_det/group_1/model.pkl'
                path.write_bytes(path.read_bytes()+b'changed')
                with self.assertRaisesRegex(ValueError,'Artifact changed'):
                    with contextlib.redirect_stdout(io.StringIO()):runner.fit_and_calibrate()


if __name__=='__main__':unittest.main()
