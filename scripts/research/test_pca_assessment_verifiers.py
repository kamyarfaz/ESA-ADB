"""Synthetic and fail-closed tests for post-freeze read-only audit tooling."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import verify_pca_assessment_preparation as preparation
import verify_pca_assessment_inference as inference
import verify_pca_assessment_results as results


class AssessmentAuditTests(unittest.TestCase):
    def test_resampling_boundaries_and_missing_values(self):
        self.assertEqual(len(preparation.self_checks()), 3)

    def test_prediction_intervals_and_scope_ids(self):
        self.assertEqual(len(results.self_checks()), 3)

    def test_preparation_does_not_read_values_before_joint_gate(self):
        with patch.object(sys, 'argv', ['audit', '--split', 'm1_assessment', '--output', '/unused']), \
             patch.object(preparation, 'check_joint_selection', side_effect=ValueError('not frozen')), \
             patch.object(preparation.np, 'load') as load:
            with self.assertRaisesRegex(ValueError, 'not frozen'):
                preparation.main()
            load.assert_not_called()

    def test_inference_does_not_read_values_before_joint_gate(self):
        argv = ['audit', '--split', 'm2_assessment', '--calibration-audit', '/unused-cal',
                '--preparation-audit', '/unused-prep', '--output', '/unused']
        with patch.object(sys, 'argv', argv), \
             patch.object(inference, 'check_joint_selection', side_effect=ValueError('not frozen')), \
             patch.object(inference.np, 'load') as load:
            with self.assertRaisesRegex(ValueError, 'not frozen'):
                inference.main()
            load.assert_not_called()

    def test_results_do_not_read_values_before_joint_gate(self):
        argv = ['audit', '--calibration-audit', '/unused-cal', '--preparation-audits', '/p1', '/p2',
                '--inference-audits', '/i1', '/i2', '--output', '/unused']
        with patch.object(sys, 'argv', argv), \
             patch.object(results, 'check_joint_selection', side_effect=ValueError('not frozen')), \
             patch.object(results.np, 'load') as load:
            with self.assertRaisesRegex(ValueError, 'not frozen'):
                results.main()
            load.assert_not_called()

    def test_failed_or_mismatched_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'receipt.json'
            for value in [dict(passed=False, protocol_sha256='p'),
                          dict(passed=True, protocol_sha256='different'),
                          dict(passed=True, protocol_sha256='p', joint_selection_sha256='different')]:
                path.write_text(json.dumps(value))
                with self.assertRaises(AssertionError):
                    results.evidence([path], 'preparation', 'p', 's')

    def test_inference_cannot_refer_to_other_calibration_or_preparation(self):
        prep = {split: ({}, 'prep-' + split) for split in results.SPLITS}
        inf = {split: (dict(calibration_audit_sha256='cal',
                           preparation_audit_sha256='prep-' + split), 'receipt')
               for split in results.SPLITS}
        results.check_audit_chain('cal', prep, inf)
        with self.assertRaises(AssertionError):
            results.check_audit_chain('different-cal', prep, inf)
        inf['m2_assessment'][0]['preparation_audit_sha256'] = 'prep-m1_assessment'
        with self.assertRaises(AssertionError):
            results.check_audit_chain('cal', prep, inf)


if __name__ == '__main__':
    unittest.main()
