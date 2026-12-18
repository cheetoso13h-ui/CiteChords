import unittest,tempfile,sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
class Tests(unittest.TestCase):
 def test_audio_chords(self):
    with tempfile.TemporaryDirectory() as d:
      p=Path(d)/'synthetic.wav'
      # Original synthetic test material: C, Am/E, F, G7, repeated twice.
      groups=[[48,60,64,67],[40,57,60,64],[41,57,60,65],[43,55,59,62,65]]*2
      t=np.arange(SR*2)/SR
      pieces=[]
      for ns in groups:
        a=sum(np.sin(2*np.pi*440*2**((n-69)/12)*t) for n in ns)*.12
        a*=np.minimum(1,t/.01)*np.minimum(1,(2-t)/.02)
        pieces.append(a)
      wavfile.write(p,SR,np.concatenate(pieces).astype(np.float32))
      r=analyse_audio(p,bpm=120,offset=0,subdivision=2)
      print('audio result',[(c.name,round(c.start,2),round(c.confidence,2)) for c in r.chords])
      wanted=['C','Am/E','F','G7']*2
      actual=[next(c.name for c in r.chords if c.start<=i*2+1<c.end) for i in range(len(wanted))]
      self.assertEqual(actual,wanted)
      self.assertTrue(any(s.occurrences>=2 for s in r.sections))
      output=export_result(r,Path(d)/'out');self.assertTrue((output/'01_Full_Arrangement.mid').exists())
      midi,bpm,meter,var,dur=read_midi(output/'01_Full_Arrangement.mid');self.assertEqual(bpm,120);self.assertEqual(meter,4);self.assertTrue(midi)
 def test_midi_and_silence(self):
    with tempfile.TemporaryDirectory() as d:
      p=Path(d)/'source.mid'
      cs=[Chord(0,1,'Am7/C',9,48,[48,52,55,57],1),Chord(1,2,'N.C.',None,None,[],0),Chord(2,3,'G',7,43,[43,55,59,62],1)]
      p.write_bytes(midi_bytes(cs,120))
      notes,bpm,meter,_,duration=read_midi(p)
      self.assertEqual(bpm,120);self.assertTrue(any(n.note==48 for n in notes))
      r=analyse_midi(p,120,0,4,2)
      print('MIDI result',[(c.name,c.notes) for c in r.chords])
      self.assertIn('Am7/C',[r.chords[0].name]+r.chords[0].alternatives);self.assertEqual(r.chords[0].notes,[48,52,55,57]);self.assertEqual(r.chords[1].name,'N.C.');self.assertEqual(r.chords[-1].name,'G')
 def test_noncontiguous_pattern(self):
    a=['C','Am','F','G'];b=['Dm','Em','Bb','Gm']
    seq=['A (note)']*2+a+b+a*4
    frames=[Chord(i*.5,(i+1)*.5,n,0,48,[48,52,55],1) for i,n in enumerate([n for n in seq for _ in range(4)])]
    sections=pattern_analysis(frames,120,0,4,1,[])
    first=next(x for x in sections if x.start==4)
    last=next(x for x in sections if x.start==20)
    self.assertEqual(first.pattern,last.pattern)
    self.assertEqual(last.occurrences,4)
 def test_single_note(self):
    c=np.zeros(12);c[9]=1;ids=np.arange(128);v=np.zeros(128);v[57]=1
    self.assertEqual(recognize(c,ids,v,57,1)[0],'A (note)')
 def test_tempo(self):
    x=np.zeros(SR*10);rng=np.random.default_rng(42)
    for idx in range(20):i=int(idx*.5*SR);x[i:i+512]=rng.normal(size=512)*np.hanning(512)
    bpm,conf,_=estimate_tempo(x);print('tempo',bpm,conf);self.assertLess(abs(bpm-120),2)
if __name__=='__main__':unittest.main()
