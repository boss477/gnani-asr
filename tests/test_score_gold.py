import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from accept_rules import segment_errors  # noqa: E402
from score_gold import score_clip  # noqa: E402


class ScoreClip(unittest.TestCase):
    def test_edits_land_in_the_bucket_of_the_segment_that_made_them(self):
        s = score_clip('abc defg', [(0, 'abc', .5), (1, 'dxfg', 5)])
        self.assertEqual((s['edits'], s['chars'], s['word_edits']), (1, 7, 1))
        self.assertEqual({k: tuple(v) for k, v in s['buckets'].items()}, {'<1s': (0, 3), '>3s': (1, 4)})

    def test_no_output_is_all_deletions(self):
        s = score_clip('abc [?]', [])
        self.assertEqual((s['edits'], s['chars'], dict(s['buckets'])), (3, 3, {'no output': [3, 3]}))

    def test_english_words_are_counted_apart(self):
        s = score_clip('\u0b85\u0bae\u0bcd\u0bae\u0bbe guess', [(0, '\u0b85\u0bae\u0bcd\u0bae\u0bbe', 4)])
        self.assertEqual((s['latin_wrong'], s['latin']), (1, 1))

    def test_native_spelling_of_an_english_word_is_accepted(self):
        movie = '\u0bae\u0bc2\u0bb5\u0bbf'
        self.assertEqual(score_clip('movie', [(0, movie, 4)], {'movie': [movie]})['edits'], 0)
        self.assertEqual(score_clip('movie', [(0, 'movie', 4)], {'movie': [movie]})['edits'], 0)
        self.assertGreater(score_clip('movie', [(0, movie, 4)])['edits'], 0)

    def test_segment_errors_belong_to_the_segment_that_made_them(self):
        got = segment_errors('abc defg', [(0, 'abc', 'one'), (1, 'dxfg', 'two')], {})
        self.assertEqual(got, {'one': (0, 3), 'two': (1, 4)})


if __name__ == '__main__':
    unittest.main()
