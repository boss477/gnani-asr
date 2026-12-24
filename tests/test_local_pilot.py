"""Pilot glue tested with fake models: no audio files or model downloads."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import local_pilot as lp  # noqa: E402

SR = lp.SR


class Fake:
    def __init__(self, text='hello there friend', lang='en', asr_lang='en', diar=None, fail_asr=False, alt_text=None):
        self.text, self.lang, self.asr_lang, self.diar, self.fail_asr = text, lang, asr_lang, diar, fail_asr
        self.alt_text = alt_text
        self.versions = {}

    def vad(self, y):
        return [(SR, 3 * SR)]

    def diarize(self, y):
        return self.diar

    def lid(self, clip):
        return {'language': self.lang, 'score': .9, 'reason': None}

    def asr(self, clip, language=None):
        if self.fail_asr:
            raise RuntimeError('boom')
        text = self.alt_text if language and self.alt_text else self.text
        n = len(text.split())
        span = int(1.8 * SR / max(n, 1))
        words = [{'text': w, 'start': int(.2 * SR) + i * span, 'end': int(.2 * SR) + (i + 1) * span,
                  'probability': .9} for i, w in enumerate(text.split())]
        return {'text': text, 'language': language or self.asr_lang, 'words': words,
                'avg_logprob': -.2, 'no_speech_prob': .01, 'compression_ratio': 1.2}


class PilotTests(unittest.TestCase):
    y = np.zeros(5 * SR, dtype=np.float32)

    def run_(self, m):
        return lp.run_recording(self.y, 'rec', m, 60)

    def test_no_diarization_means_review_not_accept(self):
        rows, fails, _ = self.run_(Fake())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['quality'], 'HUMAN_REVIEW')
        self.assertIn('SPEAKER_UNCERTAIN', rows[0]['flags'])
        self.assertIn('VERIFIER_MISSING', rows[0]['flags'])

    def test_hallucination_phrase_flagged(self):
        rows, _, _ = self.run_(Fake(text='thank you for watching'))
        self.assertIn('POSSIBLE_HALLUCINATION', rows[0]['flags'])

    def test_language_conflict_flagged(self):
        rows, _, _ = self.run_(Fake(lang='hi', asr_lang='en'))
        self.assertIn('LID_CONFLICT', rows[0]['flags'])

    def test_wrong_script_flagged_even_when_language_agrees(self):
        rows, _, _ = self.run_(Fake(text='अगिर भोदो', lang='kn', asr_lang='kn'))
        self.assertIn('SCRIPT_MISMATCH', rows[0]['flags'])

    def test_conflict_tries_lid_language_once_and_stays_in_review(self):
        rows, _, _ = self.run_(Fake(text='उंगट कल्लाम', lang='ta', asr_lang='hi', alt_text='உங்கட் கல்லாம்'))
        self.assertEqual(rows[0]['transcript_hypothesis'], 'உங்கட் கல்லாம்')
        self.assertEqual(len(rows[0]['asr_attempts']), 2)
        self.assertIn('LID_CONFLICT', rows[0]['flags'])
        self.assertEqual(rows[0]['quality'], 'HUMAN_REVIEW')

    def test_bad_alternate_is_not_selected(self):
        rows, _, _ = self.run_(Fake(text='நம்ம', lang='kn', asr_lang='ta', alt_text='अगिर'))
        self.assertEqual(rows[0]['transcript_hypothesis'], 'நம்ம')

    def test_join_pauses(self):
        near, far = int(.36 * SR), 2 * SR
        self.assertEqual(lp.join_pauses([(0, SR), (SR + near, 2 * SR)]), [(0, 2 * SR)])
        self.assertEqual(len(lp.join_pauses([(0, SR), (SR + far, 4 * SR)])), 2)
        self.assertEqual(len(lp.join_pauses([(0, 15 * SR), (15 * SR + near, 25 * SR)])), 2)

    def test_overlap_detected(self):
        diar = [(SR, 3 * SR, 'A'), (2 * SR, 3 * SR, 'B')]
        rows, _, _ = self.run_(Fake(diar=diar))
        self.assertTrue(any(r['overlap'] for r in rows))
        self.assertTrue(all(r['quality'] != 'ACCEPT' for r in rows))

    def test_asr_failure_recorded_not_hidden(self):
        rows, fails, _ = self.run_(Fake(fail_asr=True))
        self.assertEqual(rows[0]['flags'], ['ASR_ERROR'])
        self.assertEqual(fails[0]['stage'], 'asr')

    def test_time_budget_marks_pending(self):
        rows, _, _ = lp.run_recording(self.y, 'rec', Fake(), -1)
        self.assertEqual(rows[0]['quality'], 'PENDING')

    def test_crashed_recording_is_not_checkpointed_as_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.wav'
            bad.write_bytes(b'not audio')
            argv = ['local_pilot.py', '--audio', str(bad), '--out', tmp + '/out']
            for _ in range(2):  # the second run must try again, not skip
                with mock.patch.object(sys, 'argv', argv), self.assertRaises(SystemExit) as stop:
                    lp.main()
                self.assertEqual(stop.exception.code, 1)


if __name__ == '__main__':
    unittest.main()
