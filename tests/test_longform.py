import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from gnani.longform import pack_windows, pool_language, speaker_of, split_streams, turns_from_words  # noqa: E402
from gnani.scoring import align, bootstrap, errors, normalise  # noqa: E402
from second_opinion import ctc_words  # noqa: E402


class Longform(unittest.TestCase):
    def test_independent_channels_stay_apart_and_copies_are_mixed(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=5000), rng.normal(size=5000)
        self.assertEqual([n for n, _ in split_streams(np.stack([a, b], 1))], ['ch0', 'ch1'])
        self.assertEqual([n for n, _ in split_streams(np.stack([a, a], 1))], ['mix'])
        self.assertEqual([n for n, _ in split_streams(np.stack([a, a * 0], 1))], ['mix'])

    def test_windows_cut_at_longest_late_silence_and_lose_nothing(self):
        speech = [(0, 21), (22, 24), (27, 28), (29, 35)]
        self.assertEqual(pack_windows(speech, rate=1), [(0, 24), (27, 35)])

    def test_long_island_is_split_within_limit(self):
        w = pack_windows([(0, 70)], rate=1)
        self.assertEqual((w[0][0], w[-1][1]), (0, 70))
        self.assertTrue(all(b - a <= 28 for a, b in w))

    def test_language_is_weighted_by_duration(self):
        self.assertEqual(pool_language([(20, {'ta': .8, 'hi': .2}), (1, {'hi': 1.0})])[0], 'ta')
        self.assertEqual(pool_language([])[0], 'und')

    def test_speaker_overlap_then_nearest(self):
        tracks = [(0, 10, 'A'), (10, 30, 'B')]
        self.assertEqual(speaker_of(8, 14, tracks, 5), 'B')
        self.assertEqual(speaker_of(33, 34, tracks, 5), 'B')
        self.assertIsNone(speaker_of(50, 51, tracks, 5))

    def test_turns_split_on_speaker_and_pause(self):
        w = [{'start': s, 'end': s + 1, 'speaker': k} for s, k in ((0, 'A'), (1, 'A'), (2, 'B'), (9, 'B'))]
        self.assertEqual([len(t) for t in turns_from_words(w, 3)], [2, 1, 1])

    def test_ctc_words_have_times(self):
        w = ctc_words([9, 0, 0, 1, 9, 2], {0: '\u2581a', 1: 'b', 2: '\u2581c'}, 600, blank=9)
        self.assertEqual([(x['text'], x['start'], x['end']) for x in w], [('ab', 100, 400), ('c', 500, 600)])


class Scoring(unittest.TestCase):
    def test_vowel_signs_count_and_joiners_do_not(self):
        self.assertNotEqual(normalise('\u0b95\u0bbf'), normalise('\u0b95\u0bc0'))
        self.assertEqual(normalise('\u0915\u094d\u200d\u0937'), normalise('\u0915\u094d\u0937'))
        self.assertEqual(normalise('OK, \u0967!'), 'ok 1')

    def test_edits(self):
        self.assertEqual(errors('kitten', 'sitting'), (3, 6))
        self.assertEqual([o for o, _, _ in align('ab', 'b')], ['D', '='])

    def test_one_recording_has_no_interval(self):
        self.assertIsNone(bootstrap([('r', 1, 10)]))


if __name__ == '__main__':
    unittest.main()
