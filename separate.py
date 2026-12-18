"""Optional external Demucs pre-processing. Requires a separate Python environment with Demucs installed."""
import argparse,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from core import read_audio,SR

def prepare_stems(folder,output=None):
    folder=Path(folder)
    paths=[p for name in ['other','piano','guitar','keys','synth'] for p in (folder/(name+'.wav'),) if p.is_file()]
    if not paths:raise ValueError('Stem directory needs other.wav and/or piano.wav, guitar.wav, keys.wav, synth.wav')
    arr=[read_audio(p) for p in paths];size=max(map(len,arr));mix=np.zeros(size,np.float32)
    for x in arr:mix[:len(x)]+=x
    peak=float(np.max(np.abs(mix)))
    if peak>1:mix/=peak
    out=Path(output or folder/'harmonic.wav')
    wavfile.write(out,SR,mix)
    return out,folder/'bass.wav' if (folder/'bass.wav').exists() else None,folder/'drums.wav' if (folder/'drums.wav').exists() else None

def main():
    p=argparse.ArgumentParser(description='Optional Demucs stem preprocessing')
    p.add_argument('audio');p.add_argument('--python',default=sys.executable);p.add_argument('--output',default='stems');p.add_argument('--model',default='htdemucs_6s')
    a=p.parse_args()
    subprocess.run([a.python,'-m','demucs','-n',a.model,'-o',a.output,a.audio],check=True)
    f=Path(a.output)/a.model/Path(a.audio).stem
    print('Harmonic, bass, drums:',prepare_stems(f))
if __name__=='__main__':main()
