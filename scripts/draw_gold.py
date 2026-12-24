"""Draw blind gold windows from the raw audio (seed fixed; no model output used)."""
import csv,io,json,random,sys,wave,zipfile
from pathlib import Path
Z,OUT,SCAN=sys.argv[1:4]; OUT=Path(OUT); rng=random.Random(20261224)
z=zipfile.ZipFile(Z); scan={r['file']:r for r in json.load(open(SCAN,encoding='utf-8'))}
TUNE={'audio_014.wav','audio_022.wav','audio_035.wav','audio_074.wav'}  # already seen in the pilot
def cut(f,a,b,dst):
    with z.open('combined_audio/'+f) as s, wave.open(s) as r:
        sr=r.getframerate(); r.readframes(int(a*sr)); d=r.readframes(int((b-a)*sr)); p=r.getparams()
    with wave.open(str(dst),'wb') as w: w.setparams(p); w.writeframes(d)
    with wave.open(str(dst)) as w: return w.getnframes()/w.getframerate()
(OUT/'transcribe').mkdir(parents=True); (OUT/'speech_check').mkdir()
rows=[]
for f,r in sorted(scan.items()):
    if r['top']!='ta': continue
    d=r['dur']
    if d<60: rows.append((f,0,d)); continue
    lo=120 if f in TUNE else 0; w=(d-lo)/3          # skip the 2 min of audio_022 already reviewed
    for i in range(3):
        a=round(rng.uniform(lo+i*w,lo+(i+1)*w-60),2); rows.append((f,a,a+60))
rng.shuffle(rows)
with open(OUT/'KEY_do_not_open_while_transcribing.csv','w',newline='',encoding='utf-8') as fh:
    c=csv.writer(fh); c.writerow('clip source start_s end_s split'.split())
    for n,(f,a,b) in enumerate(rows,1):
        got=cut(f,a,b,OUT/f'transcribe/T{n:02d}.wav'); assert abs(got-(b-a))<.1,(f,a,b,got)
        (OUT/f'transcribe/T{n:02d}.txt').write_text('',encoding='utf-8')
        c.writerow([f'T{n:02d}',f,a,round(b,2),'tune' if f in TUNE else 'test'])
    long=[r for r in scan.values() if r['dur']>=30]; W=[r['dur'] for r in long]
    v=[]
    for n in range(1,21):
        r=rng.choices(long,W)[0]; a=round(rng.uniform(0,r['dur']-30),2)
        cut(r['file'],a,a+30,OUT/f'speech_check/V{n:02d}.wav'); c.writerow([f'V{n:02d}',r['file'],a,round(a+30,2),'vad']); v.append(f'V{n:02d}')
with open(OUT/'speech_check/speech_check.csv','w',newline='',encoding='utf-8-sig') as fh:
    c=csv.writer(fh); c.writerow(['clip','speech_present_yes_no','speech_seconds']); c.writerows([x,'',''] for x in v)
import collections
print(len(rows),'transcribe clips',round(sum(b-a for _,a,b in rows)/60,2),'min', {s:round(sum(b-a for f,a,b in rows if (f in TUNE)==(s=='tune'))/60,1) for s in('tune','test')})
