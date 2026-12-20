import unittest
import numpy as np
from diagnose_mission2_native_training_calibration import dominance

class DominanceTests(unittest.TestCase):
    def test_ties_and_unavailable(self):
        r=dominance([[1,2,np.nan,np.nan],[1,1,3,np.nan]],1.5)
        self.assertEqual(r['available_timestamps'],3)
        self.assertEqual(r['positive_maximum_timestamps'],3)
        self.assertEqual([x['positive_dominance_credit'] for x in r['groups']],[1.5,1.5])
        self.assertEqual([x['threshold_hit_dominance_credit'] for x in r['groups']],[1,1])
    def test_zero_and_no_alarm(self):
        r=dominance([[0,-1,np.nan],[0,-2,np.nan]],None)
        self.assertEqual(r['positive_maximum_timestamps'],0)
        self.assertEqual(r['strict_threshold_hit_timestamps'],0)
    def test_strict_boundary(self):
        r=dominance([[1,2],[0,2]],2)
        self.assertEqual(r['strict_threshold_hit_timestamps'],0)
    def test_all_unavailable(self):
        r=dominance([[np.nan,np.nan]],0)
        self.assertEqual(r['available_timestamps'],0)
        self.assertIsNone(r['groups'][0]['score_quantiles'])

if __name__=='__main__':unittest.main()
