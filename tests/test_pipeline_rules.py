import unittest
from gnani.segmentation import segment_turns
from gnani.validation import evidence

class RuleTests(unittest.TestCase):
    def test_short_turn_and_provenance(self):
        clips=segment_turns('rec','ch0',[{'start':1000,'end':3000,'speakers':['s1']}],[(1000,3000)])
        self.assertEqual(len(clips),1)
        self.assertEqual(clips[0]['speech_start'],1000)
        self.assertEqual(clips[0]['speakers'],['s1'])
        self.assertTrue(clips[0]['segment_id'])
    def test_nested_speaker_turn_keeps_both_clips_whole(self):
        turns=[{'start':10000,'end':90000,'speakers':['s1']},{'start':40000,'end':48000,'speakers':['s2']}]
        clips=segment_turns('rec','ch0',turns,[(0,100000)])
        self.assertEqual(len(clips),2)
        for c in clips:
            self.assertLessEqual(c['start'],c['speech_start'])
            self.assertGreaterEqual(c['end'],c['speech_end'])
    def test_uncertain_never_accepted(self):
        row=evidence('hello','hello',[(100,400)],[(120,300)],'und',['s1','s2'],True)
        self.assertEqual(row['quality'],'HUMAN_REVIEW')
        self.assertIn('SPEAKER_UNCERTAIN',row['flags'])
    def test_silence_rejected(self):
        self.assertEqual(evidence('hello','hello',[],[(1,2)],'en',['s1'])['quality'],'REJECT')

if __name__=='__main__': unittest.main()
