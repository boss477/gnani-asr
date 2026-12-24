import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from second_opinion import apply_opinion, ctc_text, disagreement, main_language  # noqa: E402

ROW = {'transcript_hypothesis': 'की', 'flags': ['VERIFIER_MISSING'], 'features': {}, 'model_versions': {},
       'quality': 'HUMAN_REVIEW'}


class SecondOpinionTests(unittest.TestCase):
    def test_vowel_signs_count_as_differences(self):
        self.assertGreater(disagreement('की', 'का'), 0)
        self.assertGreater(disagreement('கி', 'கா'), 0)

    def test_punctuation_is_ignored(self):
        self.assertEqual(disagreement('क्या?', 'क्या'), 0)

    def test_empty_second_text_is_full_disagreement(self):
        self.assertEqual(disagreement('abc', ''), 1)

    def test_conflict_replaces_missing_and_stays_in_review(self):
        r = apply_opinion(ROW, 'का', 'hi')
        self.assertEqual((r['flags'], r['quality']), (['TEXT_CONFLICT'], 'HUMAN_REVIEW'))

    def test_agreement_clears_flag_but_does_not_accept(self):
        r = apply_opinion(ROW, 'की', 'hi')
        self.assertEqual((r['flags'], r['quality']), ([], 'HUMAN_REVIEW'))

    def test_ctc_merges_repeats_but_keeps_doubles_split_by_blank(self):
        self.assertEqual(ctc_text([0, 0, 9, 0, 1], ['\u2581a', 'b'], blank=9), 'a ab')

    def test_main_language_uses_time_and_ignores_unknown(self):
        rows = [{'language': 'und', 'duration_s': 9}, {'language': 'km', 'duration_s': 1},
                {'language': 'ta', 'duration_s': 5}]
        self.assertEqual(main_language(rows), 'ta')


if __name__ == '__main__':
    unittest.main()
