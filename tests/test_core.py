import json
import tempfile
import unittest
from pathlib import Path
from gnani.checkpoint import commit, complete
from gnani.core import coverage, decide, stable_id

class CoreTests(unittest.TestCase):
    def test_coverage_and_abstention(self):
        self.assertEqual(coverage([(0,10)],[(2,8)])['uncovered_speech_fraction'],.4)
        self.assertEqual(decide([],1.0), 'HUMAN_REVIEW')
        self.assertEqual(decide(['SPEAKER_UNCERTAIN'],1.0,{'approved':True,'required_evidence_complete':True,'threshold':.5}), 'HUMAN_REVIEW')
    def test_resume_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            self.assertFalse(complete(p,'one'))
            commit(p,'one',{'manifest.jsonl':b'{"id":"a"}\n'})
            self.assertTrue(complete(p,'one'))
            self.assertFalse(complete(p,'two'))
            (p/'manifest.jsonl').write_bytes(b'corrupt')
            self.assertFalse(complete(p,'one'))
            commit(p,'one',{'manifest.jsonl':b'{"id":"a"}\n'})
            self.assertTrue(complete(p,'one'))
    def test_stable_id(self):
        self.assertEqual(stable_id('r',1),stable_id('r',1))

if __name__=='__main__': unittest.main()
