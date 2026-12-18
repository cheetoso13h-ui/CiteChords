"""Offline harmony extraction: CPU spectral baseline, MIDI observations, pattern consensus."""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
from pathlib import Path
import math, json, struct, re
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 22050
NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
TYPES = {
    '':(0,4,7), 'm':(0,3,7), 'dim':(0,3,6), 'aug':(0,4,8),
    'sus2':(0,2,7),'sus4':(0,5,7),'6':(0,4,7,9),'m6':(0,3,7,9),
    '7':(0,4,7,10),'maj7':(0,4,7,11),'m7':(0,3,7,10),
    'm7b5':(0,3,6,10),'dim7':(0,3,6,9),'add9':(0,2,4,7),
    'madd9':(0,2,3,7),'9':(0,2,4,7,10),'maj9':(0,2,4,7,11),
    'm9':(0,2,3,7,10),'11':(0,2,4,5,7,10),'13':(0,2,4,7,9,10),
}
CHORDS = [(root,kind,tuple(sorted((root+i)%12 for i in ints))) for root in range(12) for kind,ints in TYPES.items()]
MASKS = np.array([[float(n in pcs) for n in range(12)] for _,_,pcs in CHORDS])
SIZES = MASKS.sum(1)
ROOTS = np.array([r for r,_,_ in CHORDS])
@dataclass
class Chord:
    start: float
    end: float
    name: str
    root: int | None
    bass: int | None
    notes: list[int]
    confidence: float
    source: str = 'analysis'
    alternatives: list[str] = field(default_factory=list)
@dataclass
class Section:
    start: float
    end: float
    pattern: str
    cycle_bars: int
    occurrences: int
@dataclass
class Result:
    bpm: float
    bpm_confidence: float
    start: float
    duration: float
    meter: int
    key: str
    chords: list[Chord]
    sections: list[Section]
    messages: list[str]
    waveform: list[float]
    source_mode: str
@dataclass
class MidiNote:
    start: float
    end: float
    note: int
    velocity: int
    track: str
    channel: int
    program: int

def read_audio(path):
    try:
        import soundfile as sf
        x,sr=sf.read(str(path),dtype='float32',always_2d=True)
    except (ImportError,RuntimeError,ValueError,OSError):
        sr,raw=wavfile.read(str(path))
        if raw.dtype.kind in 'iu':
            info=np.iinfo(raw.dtype)
            x=(raw.astype(np.float32)-128)/128 if raw.dtype==np.uint8 else raw.astype(np.float32)/max(abs(info.min),info.max)
        else: x=raw.astype(np.float32)
        if x.ndim==1:x=x[:,None]
    x=np.nan_to_num(x).mean(axis=1)
    if sr!=SR:
        g=math.gcd(int(sr),SR);x=signal.resample_poly(x,SR//g,int(sr)//g).astype(np.float32)
    return x

def estimate_tempo(x, min_bpm=70, max_bpm=180):
    # Positive spectral flux; pulse periodicity by autocorrelation. This is a
    # candidate tempo estimator, not a guarantee of correct metre/downbeat.
    hop=256;nfft=1024
    if len(x)<SR*2:return 120.,0.,0.
    _,_,z=signal.stft(x,SR,nperseg=nfft,noverlap=nfft-hop,boundary=None,padded=False)
    mag=np.log1p(30*np.abs(z))
    env=np.maximum(0,np.diff(mag,axis=1,prepend=mag[:,:1])).mean(axis=0)
    env-=np.mean(env)
    if np.std(env)<1e-8:return 120.,0.,0.
    ac=signal.correlate(env,env,method='fft')[len(env)-1:]
    ac=ac/(ac[0]+1e-9)
    fps=SR/hop;lo=max(1,int(fps*60/max_bpm));hi=min(len(ac)-1,int(np.ceil(fps*60/min_bpm)))
    if hi<=lo:return 120.,0.,0.
    idx=np.arange(lo,hi+1);bonus=np.array([max(0.,ac[2*i]) if 2*i<len(ac) else 0 for i in idx])
    score=ac[idx]+.22*bonus
    lag=int(idx[np.argmax(score)])
    # Refine the period between sampled hops.
    d=0.
    if 1<=lag<len(ac)-1:
        den=ac[lag-1]-2*ac[lag]+ac[lag+1]
        if abs(den)>1e-9:d=float(np.clip(.5*(ac[lag-1]-ac[lag+1])/den,-.5,.5))
    bpm=float(np.clip(60*fps/(lag+d),min_bpm,max_bpm))
    period=60/bpm
    phase=np.linspace(0,period,64,endpoint=False)
    on=np.maximum(0,env)
    times=np.arange(len(env))/fps
    weights=np.maximum(0,1-np.abs(np.remainder(times[:,None]-phase+period/2,period)-period/2)/(period*.1))
    phi=float(phase[np.argmax(on@weights)])
    return round(bpm,3),float(np.clip(ac[lag],0,1)),phi

def spectrum_features(x,centre,width):
    # Long zero-padded window improves bass resolution; real window is bounded
    # by the requested analysis interval to avoid smearing across chord changes.
    n=max(1024,min(16384,int(width*SR)))
    if n%2:n+=1
    i=int(centre*SR)-n//2
    seg=np.zeros(n)
    a=max(0,i);b=min(len(x),i+n)
    if b>a:seg[a-i:b-i]=x[a:b]
    rms=float(np.sqrt(np.mean(seg*seg)))
    win=np.hanning(n)
    fftsize=max(16384,2**int(math.ceil(math.log2(n*2))))
    spec=np.abs(np.fft.rfft(seg*win,n=fftsize))/(win.sum()+1e-10)
    db=SR/fftsize
    ids=np.arange(24,96)
    freqs=440*2**((ids-69)/12)
    # Peak prominence at fundamentals. Bin neighbourhood covers small tuning errors.
    # Harmonic subtraction only suppresses a candidate if a lower observed note
    # plausibly supplies its partial. Conservative so octave notes remain possible.
    amp=np.zeros(len(ids))
    for j,f in enumerate(freqs):
        k=f/db;rad=max(1,int(f*.012/db));lo=max(1,int(round(k))-rad);hi=min(len(spec),int(round(k))+rad+1)
        if hi>lo:amp[j]=float(np.max(spec[lo:hi]))
    # A pitch is accepted only when supported by a local spectral peak. This
    # avoids reading broad low-frequency spectral leakage as neighbouring notes.
    peaks,_=signal.find_peaks(spec)
    peakf=peaks*db
    for j,f in enumerate(freqs):
        if not np.any(np.abs(peakf-f)<max(db*1.35,f*.018)):amp[j]*=.08
    clean=amp.copy()
    for j in range(len(ids)):
        # Typical 2nd/3rd/4th/5th harmonics, reduced rather than fully removed.
        for sem,coef in ((12,.32),(19,.25),(24,.18),(28,.12)):
            if j>=sem:clean[j]-=coef*amp[j-sem]
    clean=np.maximum(0,clean)
    if clean.max()>0:clean[clean<clean.max()*.08]=0
    return ids,clean,rms

def obs_audio(harm,bass,start,end):
    dur=end-start;centres=[start+dur*.36,start+dur*.64]
    width=min(.45,max(.07,dur*.69))
    h=[];b=[];strength=[]
    for c in centres:
        ids,a,r=spectrum_features(harm,c,width);_,bb,br=spectrum_features(bass,c,max(width,.14));h.append(a);b.append(bb);strength.append(max(r,br))
    a=np.mean(h,axis=0);bb=np.mean(b,axis=0)
    # Bass is lowest confident fundamental near strongest low-frequency evidence,
    # not automatically chord root. Respect an isolated bass input when supplied.
    low=bb.copy();low[ids>59]=0
    bassnote=None
    if low.max()>1e-6:
        cand=np.where(low>=low.max()*.32)[0]
        if len(cand):bassnote=int(ids[cand[0]])
    chrom=np.array([a[ids%12==p].sum() for p in range(12)])
    if bassnote is not None:chrom[bassnote%12]+=max(chrom.max()*.3,low.max()*.15)
    return chrom,ids,a,bassnote,max(strength)

def recognize(chrom,ids,amp,bass,strength):
    if strength<1e-5 or chrom.max()<1e-8:return 'N.C.',None,None,[],.0
    ch=chrom/max(chrom.max(),1e-9)
    sig=np.where(ch>=.19)[0]
    if len(sig)<3:
        if len(sig)==1:
            pc=int(sig[0]);note=int(ids[np.argmax(amp*(ids%12==pc))]) if np.any(amp*(ids%12==pc)) else 48+pc
            return NAMES[pc]+' (note)',pc,bass,[note],.85
        return 'N.C. (dyad)',None,bass,[],.2
    # Exact template support + evidence coverage; penalize notes not present and
    # unnecessary extensions; allow a slash bass outside chord tones.
    present=MASKS@ch
    coverage=present/(ch.sum()+1e-8)
    completeness=(MASKS@np.minimum(ch/.28,1))/SIZES
    missing=(MASKS@(ch<.15).astype(float))/SIZES
    root_strength=ch[ROOTS]
    scores=.52*coverage+.34*completeness-.30*missing+.06*root_strength-.022*(SIZES-3)
    if bass is not None:
        scores+=.055*(ROOTS==bass%12)+.035*MASKS[:,bass%12]
    order=np.argsort(scores);idx=int(order[-1]);root,kind,pcs=CHORDS[idx]
    second=float(scores[order[-2]]);conf=float(np.clip((scores[idx]-.55)*1.5+(scores[idx]-second)*2,0,1))
    name=NAMES[root]+kind
    if bass is not None and bass%12!=root:name+='/'+NAMES[bass%12]
    # Detected-register attempt: strongest actual evidence for each chord class,
    # use a bass note and complete any missing class above it. Avoid adding melody.
    notes=[]
    if bass is not None:notes.append(bass)
    for pc in pcs:
        if bass is not None and pc==bass%12:continue
        possible=np.where((ids%12==pc)&(ids>=48)&(ids<=84)&(ids>(bass if bass is not None else 35)))[0]
        if len(possible) and float(amp[possible].max())>amp.max()*.08:
            n=int(ids[possible[np.argmax(amp[possible])]])
        else:
            n=48+pc
            while bass is not None and n<=bass:n+=12
        notes.append(n)
    return name,root,bass,sorted(set(notes)),conf

def annotate_alternatives(chords):
    for c in chords:
        if c.root is None or ' (note)' in c.name:continue
        kind=c.name.split('/')[0][len(NAMES[c.root]):]
        if kind not in TYPES:continue
        pcs=tuple(sorted((c.root+i)%12 for i in TYPES[kind]))
        for r,k,q in CHORDS:
            if q!=pcs:continue
            label=NAMES[r]+k
            if c.bass is not None and c.bass%12!=r:label+='/'+NAMES[c.bass%12]
            if label!=c.name and label not in c.alternatives:c.alternatives.append(label)
    return chords

def standard_voicing(c):
    if c.root is None or ' (note)' in c.name:return c.notes.copy()
    kind=c.name.split('/')[0][len(NAMES[c.root]):]
    pcs=TYPES.get(kind,(0,4,7))
    bass=c.bass if c.bass is not None else 48+c.root
    low=48+bass%12
    notes=[low]
    for pc in [(c.root+i)%12 for i in pcs]:
        if pc==low%12:continue
        n=48+pc
        while n<=low:n+=12
        notes.append(n)
    return sorted(notes)

def _merge(events):
    if not events:return []
    out=[events[0]]
    for c in events[1:]:
        prev=out[-1]
        if prev.name==c.name and abs(prev.end-c.start)<.001:
            dur=prev.end-prev.start;newdur=c.end-c.start
            notes=prev.notes if prev.confidence>=c.confidence else c.notes
            out[-1]=Chord(prev.start,c.end,prev.name,prev.root,prev.bass,notes,(prev.confidence*dur+c.confidence*newdur)/max(dur+newdur,1e-8),prev.source)
        else:out.append(c)
    return out

def recognize_key(chords):
    weights=np.zeros(12)
    for c in chords:
        if c.root is None:continue
        for p in set(n%12 for n in c.notes):weights[p]+=(c.end-c.start)*max(.2,c.confidence)
    if weights.sum()<1e-8:return 'Unknown'
    # Rotate established tonal profile shape; context only AFTER chord recognition.
    major=np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
    minor=np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
    if np.std(weights)<1e-8:return 'Unknown'
    scores=[(float(np.corrcoef(weights,np.roll(p,r))[0,1]),r,label) for p,label in [(major,'major'),(minor,'minor')] for r in range(12)]
    scores.sort(reverse=True);best=scores[0]
    return NAMES[best[1]]+' '+best[2]+(' (?)' if best[0]-scores[1][0]<.025 else '')

def pattern_analysis(frames,bpm,start,meter,subdivision,messages):
    # Compare complete bar-aligned cycles. Confident variants are not overwritten;
    # corrections require repeated matching cycles plus low-confidence mismatch.
    perbar=meter*subdivision;bars=len(frames)//perbar
    if bars<1:return [Section(start,frames[-1].end,'A',0,1)] if frames else []
    tokens=[x.name for x in frames]
    end=len(frames);sections=[];groups={};pos=0;letters=0
    # Index recurring phrases anywhere in the arrangement, even across a build.
    from collections import defaultdict
    global_cycles={}
    for length in (4,8,16,32):
        idx=defaultdict(list)
        for j in range(bars-length+1):
            sig=tuple(tokens[j*perbar:(j+length)*perbar])
            if len(set(sig))<2:continue
            if any(sig==sig[:k*perbar]*(length//k) for k in (1,2,4,8,16) if k<length and length%k==0):continue
            idx[sig].append(j)
        for sig,locations in idx.items():
            for j in locations:
                if any(abs(j-k)>=length for k in locations):
                    global_cycles[j]=max(length,global_cycles.get(j,0))
    while pos<bars:
        best=None
        for cycle in (1,2,4,8,16,32):
            if pos+2*cycle>bars:continue
            base=tokens[pos*perbar:(pos+cycle)*perbar]
            if len(set(base))<2:continue
            reps=1
            while pos+(reps+1)*cycle<=bars:
                j=(pos+reps*cycle)*perbar;other=tokens[j:j+len(base)]
                match=sum(a==b for a,b in zip(base,other))/len(base)
                if match<.8 or any(a!=b and frames[pos*perbar+k].confidence>=.5 and frames[j+k].confidence>=.5 for k,(a,b) in enumerate(zip(base,other))):break
                reps+=1
            if reps>=2:
                val=(cycle*reps,-cycle)
                if best is None or val>best[0]:best=(val,cycle,reps)
        if best:
            _,cycle,reps=best;length=cycle*reps
            # Consensus correction only for LOW-confidence labels when majority
            # agrees with at least two high confidence repetitions.
            if reps>=3:
                for q in range(cycle*perbar):
                    inds=[(pos+k*cycle)*perbar+q for k in range(reps)]
                    votes={}
                    for ix in inds:
                        c=frames[ix]
                        if c.confidence>=.50:votes.setdefault(c.name,[]).append(c)
                    if votes:
                        label,winners=max(votes.items(),key=lambda it:len(it[1]))
                        if len(winners)>=2 and len(winners)*2>reps:
                            chosen=max(winners,key=lambda c:c.confidence)
                            for ix in inds:
                                c=frames[ix]
                                if c.name!=label and c.confidence<.25:
                                    frames[ix]=Chord(c.start,c.end,chosen.name,chosen.root,chosen.bass,chosen.notes.copy(),min(.65,chosen.confidence),'pattern consensus')
                                    tokens[ix]=label
        elif pos in global_cycles:
            cycle=length=global_cycles[pos];reps=1
        else:
            # One-off regions are not forced to have a four-chord progression.
            cycle=1;reps=1;length=1
            # Group consecutive bars until next clearly repeating cycle.
            while pos+length<bars and length<4:
                j=(pos+length)*perbar
                potential=False
                for c in (1,2,4,8,16,32):
                    n=c*perbar
                    if j+2*n<=bars*perbar:
                        a=tokens[j:j+n];b=tokens[j+n:j+2*n]
                        if len(set(a))>=2 and sum(x==y for x,y in zip(a,b))/n>=.8 and not any(x!=y and frames[j+k].confidence>=.5 and frames[j+n+k].confidence>=.5 for k,(x,y) in enumerate(zip(a,b))):potential=True;break
                if potential or pos+length in global_cycles:break
                if len(set(tokens[pos*perbar:(pos+1)*perbar]))==1 and tokens[j:j+perbar]!=tokens[pos*perbar:(pos+1)*perbar]:break
                length+=1
            cycle=length
        a=pos*perbar;b=(pos+cycle)*perbar
        signature=tuple(tokens[a:b])
        if signature not in groups:groups[signature]=f'P{letters+1}';letters+=1
        endidx=min(end,(pos+length)*perbar)-1
        sections.append(Section(frames[a].start,frames[endidx].end,groups[signature],cycle,reps))
        pos+=length
    if bars*perbar<end:
        sections.append(Section(frames[bars*perbar].start,frames[-1].end,'Tail',0,1))
    return sections

def analyse_audio(path, bass_path=None, drums_path=None, bpm=None, offset=None,meter=4,subdivision=2,progress=lambda *_:None,harmonic_path=None):
    progress('Loading audio...',0.03)
    mix=read_audio(path);harm=read_audio(harmonic_path) if harmonic_path else mix
    bass=read_audio(bass_path) if bass_path else mix
    drums=read_audio(drums_path) if drums_path else mix
    duration=len(mix)/SR
    if duration<.15:raise ValueError('Audio file too short')
    if bpm is None or offset is None:
        progress('Finding beat period and phase...',.08);det,bc,phase=estimate_tempo(drums)
    else:det,bc,phase=float(bpm),1.,float(offset)
    bpm=float(bpm or det);start=float(phase if offset is None else offset)
    if not 30<=bpm<=300 or start<0 or start>=duration:raise ValueError('BPM 30–300; start must lie inside audio')
    messages=['Automatic tempo is an estimate; check the initial beat manually.'] if bc<.45 else []
    messages+=['No tonality restriction was used.','Bass/voicing are estimates, not guaranteed note-for-note transcription.']
    if not harmonic_path:messages+=['Full mix mode: for better accuracy import isolated harmonic, bass and drum stems if available.']
    dt=60/bpm/subdivision;edges=np.minimum(duration,start+np.arange(int(math.ceil((duration-start)/dt))+1)*dt)
    frames=[]
    for k in range(len(edges)-1):
        a,b=float(edges[k]),float(edges[k+1]);ch,ids,amp,bn,r=obs_audio(harm,bass,a,b)
        name,root,bn,notes,conf=recognize(ch,ids,amp,bn,r)
        frames.append(Chord(a,b,name,root,bn,notes,conf))
        if k%16==0:progress('Analysing pitch and bass...',.15+.68*k/max(1,len(edges)-1))
    progress('Finding repeated progressions...',.88)
    sections=pattern_analysis(frames,bpm,start,meter,subdivision,messages)
    chords=annotate_alternatives(_merge(frames));key=recognize_key(chords)
    bins=np.array_split(np.abs(mix),min(1000,len(mix)))
    waveform=[float(np.max(x)) for x in bins if len(x)]
    return Result(bpm,bc,start,duration,meter,key,chords,sections,messages,waveform,'audio / supplied stems' if harmonic_path or bass_path else 'audio / full mix')

def vlq(n):
    n=int(max(0,n));b=[n&127];n>>=7
    while n:b.append((n&127)|128);n>>=7
    return bytes(reversed(b))
def read_vlq(data,pos):
    n=0
    for _ in range(4):
        if pos>=len(data):raise ValueError('Truncated MIDI variable length value')
        v=data[pos];pos+=1;n=(n<<7)|(v&127)
        if v<128:return n,pos
    raise ValueError('Invalid MIDI variable length value')
def midi_track(events,end_tick=None):
    out=bytearray();last=0
    for tick,prior,data in sorted(events,key=lambda e:(e[0],e[1])):
        out+=vlq(tick-last)+data;last=tick
    out+=vlq(max(0,(end_tick or last)-last))+b'\xff\x2f\x00'
    return b'MTrk'+struct.pack('>I',len(out))+out
def midi_bytes(chords,bpm,origin=0.,duration=None,voicing='detected',meter=4,mode='chords'):
    ppq=960;scale=bpm*ppq/60
    tempo=int(round(60e6/bpm))
    meta=[(0,0,b'\xff\x51\x03'+tempo.to_bytes(3,'big')),(0,1,bytes([255,88,4,meter,2,24,8]))]
    end_tick=int(round((duration if duration is not None else max((c.end-origin for c in chords),default=0))*scale))
    tracks=[midi_track(meta,end_tick)]
    harmony=[(0,0,b'\xff\x03\x06Chords')];bass=[(0,0,b'\xff\x03\x04Bass')]
    for c in chords:
        start=max(0,c.start-origin);end=c.end-origin
        if duration is not None:end=min(end,duration)
        a=int(round(start*scale));b=int(round(end*scale))
        if b<=a:continue
        notes=c.notes if voicing=='detected' else standard_voicing(c)
        for n in notes:
            if 0<=n<=127:harmony.extend([(a,2,bytes([0x90,n,90])),(b,1,bytes([0x80,n,0]))])
        if c.bass is not None:
            n=int(c.bass)
            if 0<=n<=127:bass.extend([(a,2,bytes([0x91,n,90])),(b,1,bytes([0x81,n,0]))])
    if mode=='bass':tracks.append(midi_track(bass,end_tick))
    else:tracks.append(midi_track(harmony,end_tick))
    return b'MThd'+struct.pack('>IHHH',6,1,len(tracks),ppq)+b''.join(tracks)

def read_midi(path):
    data=Path(path).read_bytes()
    if data[:4]!=b'MThd' or len(data)<14:raise ValueError('Not a standard MIDI file')
    hlen,fmt,tracks,ppq=struct.unpack('>IHHH',data[4:14])
    if ppq&0x8000 or fmt==2 or ppq==0:raise ValueError('Only metrical MIDI format 0/1 is supported')
    pos=8+hlen;tempos=[(0,500000)];raw=[];last_tick=0;meter=4
    for track in range(tracks):
        if data[pos:pos+4]!=b'MTrk':raise ValueError('Missing MIDI track')
        n=struct.unpack('>I',data[pos+4:pos+8])[0];body=data[pos+8:pos+8+n];pos+=8+n
        j=t=0;running=None;program=[0]*16;active={};label=f'Track {track+1}';tmp=[]
        while j<len(body):
            dt,j=read_vlq(body,j);t+=dt;last_tick=max(last_tick,t)
            if j==len(body):break
            st=body[j]
            if st>=128:j+=1
            elif running is not None:st=running
            else:raise ValueError('Invalid MIDI running status')
            if st==0xff:
                typ=body[j];j+=1;n,j=read_vlq(body,j);v=body[j:j+n];j+=n;running=None
                if typ==0x51 and n==3:tempos.append((t,int.from_bytes(v,'big')))
                if typ==3:label=v.decode('utf-8','replace')
                if typ==0x58 and n>=2 and t==0 and v[1]==2:meter=int(v[0])
                if typ==0x2f:break
            elif st in (0xf0,0xf7):
                n,j=read_vlq(body,j);j+=n;running=None
            elif 0x80<=st<0xf0:
                running=st;op=st&0xf0;c=st&15;size=1 if op in (0xc0,0xd0) else 2
                if j+size>len(body):raise ValueError('Truncated MIDI event')
                a=body[j];b=body[j+1] if size==2 else 0;j+=size
                if op==0xc0:program[c]=a
                if op==0x90 and b:
                    if (c,a) in active:
                        s,v,p=active.pop((c,a));tmp.append((s,t,a,v,c,p))
                    active[(c,a)]=(t,b,program[c])
                elif op in (0x80,0x90):
                    if (c,a) in active:
                        s,v,p=active.pop((c,a));tmp.append((s,t,a,v,c,p))
            else:raise ValueError('Unsupported MIDI event')
        for (c,a),(s,v,p) in active.items():tmp.append((s,t,a,v,c,p))
        raw.extend((s,e,a,v,label,c,p) for s,e,a,v,c,p in tmp if e>s)
    tempos=sorted(dict(tempos).items())
    ticks=np.array([k for k,_ in tempos]);rates=np.array([v/1e6/ppq for _,v in tempos])
    sec=np.r_[0,np.cumsum(np.diff(ticks)*rates[:-1])]
    def time(t):
        k=max(0,int(np.searchsorted(ticks,t,side='right')-1));return float(sec[k]+(t-ticks[k])*rates[k])
    notes=[MidiNote(time(s),time(e),a,v,label,c,p) for s,e,a,v,label,c,p in raw]
    return notes,60e6/tempos[0][1],meter,len(tempos)>1,time(last_tick)

def analyse_midi(path,bpm=None,offset=0.,meter=None,subdivision=2,progress=lambda *_:None):
    notes,src_bpm,src_meter,variable,duration=read_midi(path)
    bpm=float(bpm or src_bpm);meter=meter or src_meter;start=float(offset or 0)
    if not 30<=bpm<=300 or start<0 or duration<=start:raise ValueError('Invalid BPM/start or empty MIDI')
    # Exclude channel 10 drums and explicitly named voice tracks.
    def weight(n):
        name=n.track.lower()
        if n.channel==9 or any(s in name for s in ['drum','percussion','vocal','voice','singer']):return 0.
        if any(s in name for s in ['lead','melody','solo']):return .25
        return 1.
    notes=[n for n in notes if weight(n)>0]
    dt=60/bpm/subdivision;edges=np.minimum(duration,start+np.arange(int(math.ceil((duration-start)/dt))+1)*dt)
    frames=[];ids=np.arange(0,128)
    for k in range(len(edges)-1):
        a,b=float(edges[k]),float(edges[k+1]);amp=np.zeros(128);bassset=[]
        for n in notes:
            overlap=min(b,n.end)-max(a,n.start)
            if overlap<=0:continue
            val=overlap/(b-a)*weight(n)*n.velocity/127
            amp[n.note]+=val
            if (32<=n.program<=39 or 'bass' in n.track.lower()) and overlap>(b-a)*.35:bassset.append(n.note)
        low=np.where(amp>=max(.04,amp.max()*.23))[0]
        bn=min(bassset) if bassset else (int(low[0]) if len(low) else None)
        ch=np.array([amp[ids%12==p].sum() for p in range(12)])
        name,r,bn,voicing,conf=recognize(ch,ids,amp,bn,float(amp.max()))
        # MIDI evidence gives actual pitch registers for chord tones, including
        # low inversions; if no matching high confidence note is available retain
        # the conservative reconstruction from recognize().
        if r is not None and '(note)' not in name:
            kind=name.split('/')[0][len(NAMES[r]):];pcs={(r+i)%12 for i in TYPES.get(kind,(0,4,7))}
            actual=[int(n) for n in low if int(n)%12 in pcs]
            if bn is not None and bn not in actual:actual.append(bn)
            if pcs.issubset({n%12 for n in actual}):voicing=sorted(set(actual))
        frames.append(Chord(a,b,name,r,bn,voicing,conf,'MIDI observations'))
        if k%16==0:progress('Analysing transcribed notes...',.1+.75*k/max(1,len(edges)-1))
    messages=['MIDI analysis uses original note timing; no preselected tonality.','Vocal and percussion tracks are excluded when identifiable.']
    if variable:messages.append('Source MIDI tempo changes were respected in note timestamps; analysis/export uses a single selected target tempo.')
    sections=pattern_analysis(frames,bpm,start,meter,subdivision,messages)
    chords=annotate_alternatives(_merge(frames))
    return Result(bpm,1.,start,duration,meter,recognize_key(chords),chords,sections,messages,[],'MIDI / transcribed notes')

def export_result(result,directory,voicing='detected'):
    folder=Path(directory);folder.mkdir(parents=True,exist_ok=True)
    (folder/'01_Full_Arrangement.mid').write_bytes(midi_bytes(result.chords,result.bpm,0,duration=result.duration,voicing=voicing,meter=result.meter))
    (folder/'02_Bass_Only.mid').write_bytes(midi_bytes(result.chords,result.bpm,0,duration=result.duration,meter=result.meter,mode='bass'))
    seen=set()
    for i,s in enumerate(result.sections,10):
        subset=[c for c in result.chords if c.end>s.start and c.start<s.end]
        (folder/f'{i:02d}_{s.pattern}_{s.cycle_bars}bars_x{s.occurrences}.mid').write_bytes(midi_bytes(subset,result.bpm,s.start,s.end-s.start,voicing,result.meter))
        if s.pattern not in seen and s.cycle_bars>0:
            seen.add(s.pattern);end=s.start+s.cycle_bars*result.meter*60/result.bpm
            (folder/f'Unique_{s.pattern}.mid').write_bytes(midi_bytes(subset,result.bpm,s.start,end-s.start,voicing,result.meter))
    (folder/'analysis.json').write_text(json.dumps(asdict(result),ensure_ascii=False,indent=2),encoding='utf-8')
    import csv
    with (folder/'chords.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['Start seconds','End seconds','Chord','Bass MIDI','Notes MIDI','Confidence','Source','Alternatives'])
        for c in result.chords:w.writerow([round(c.start,4),round(c.end,4),c.name,c.bass,' '.join(map(str,c.notes)),round(c.confidence,3),c.source,' | '.join(c.alternatives)])
    return folder
