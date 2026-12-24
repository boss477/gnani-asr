"""Sample-clock segmentation from diarized turns and VAD intervals."""
from __future__ import annotations
from .core import intervals_union, stable_id


def segment_turns(recording_id, stream_id, turns, speech, rate=16000, max_seconds=28, gap_ms=300, pad_ms=150):
    """Return half-open clips. Overlap and unknown speakers are retained for review."""
    if rate <= 0: raise ValueError('rate')
    max_frames=round(max_seconds*rate)
    gap=round(gap_ms*rate/1000)
    pad=round(pad_ms*rate/1000)
    if max_frames <= 2*pad: raise ValueError('max_seconds')
    speech=intervals_union(speech)
    ordered=sorted(turns,key=lambda x:(x['start'],x['end']))
    out=[]
    for turn in ordered:
        start,end=int(turn['start']),int(turn['end'])
        if start<0 or end<=start: raise ValueError('turn bounds')
        speakers=tuple(sorted(set(turn.get('speakers') or [])))
        active=[]
        for a,b in speech:
            lo,hi=max(start,a),min(end,b)
            if lo<hi: active.append((lo,hi))
        for a,b in active:
            if out and out[-1]['speakers']==speakers and a-out[-1]['speech_end']<=gap and b-out[-1]['start']<=max_frames-2*pad and not out[-1]['overlap'] and len(speakers)==1:
                out[-1]['speech_end']=b
                continue
            out.append({'start':a,'speech_end':b,'speakers':speakers,'overlap':len(speakers)!=1})
    clips=[]
    for i,item in enumerate(out):
        a,b=item['start'],item['speech_end']
        while a<b:
            cut=min(b,a+max_frames-2*pad)
            left=max(0,a-pad)
            right=cut+pad
            # Trim shared padding only; when speakers overlap, both clips keep their full speech.
            if clips and clips[-1]['speech_end']<=a and clips[-1]['end']>left:
                midpoint=(clips[-1]['speech_end']+a)//2
                clips[-1]['end']=min(clips[-1]['end'],midpoint)
                left=max(left,midpoint)
            if right-left>max_frames: right=left+max_frames
            flags=[]
            if cut<b: flags.append('HARD_CUT')
            if item['overlap']: flags.append('SPEAKER_UNCERTAIN')
            clips.append({'recording_id':recording_id,'stream_id':stream_id,'start':left,'end':right,'speech_start':a,'speech_end':cut,'speakers':list(item['speakers']),'flags':flags,'segment_id':stable_id(recording_id,stream_id,left,right,item['speakers'])})
            a=cut
    return clips
