import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_dataset import merge  # noqa: E402

ROW = {'speaker_id': 'S0', 'quality': 'HUMAN_REVIEW', 'transcript_hypothesis': 'x'}


class ExportTests(unittest.TestCase):
    def test_unreviewed_is_never_accepted(self):
        self.assertEqual(merge(ROW, None)['quality'], 'HUMAN_REVIEW')

    def test_open_issue_blocks_accept(self):
        r = merge(ROW, {'validated_transcript': 'x', 'open_issues': ['SECOND_REVIEW_PENDING']})
        self.assertEqual((r['quality'], r['human_review']), ('HUMAN_REVIEW', True))

    def test_unknown_speaker_blocks_accept(self):
        self.assertEqual(merge({**ROW, 'speaker_id': None}, {'validated_transcript': 'x', 'open_issues': []})['quality'], 'HUMAN_REVIEW')

    def test_clean_review_is_accepted(self):
        r = merge(ROW, {'validated_transcript': 'y', 'open_issues': ['SPEAKER_UNCERTAIN']})
        self.assertEqual((r['quality'], r['validated_transcript'], r['transcript_hypothesis']), ('ACCEPT', 'y', 'x'))

    def test_rejected_stays_rejected(self):
        self.assertEqual(merge({**ROW, 'quality': 'REJECT'}, {'validated_transcript': 'x', 'open_issues': []})['quality'], 'REJECT')


if __name__ == '__main__':
    unittest.main()
