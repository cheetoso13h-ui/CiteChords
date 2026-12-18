"""CiteChord offline analysis workbench, original Tk interface."""
from __future__ import annotations
import argparse, threading, queue, traceback, tempfile, uuid
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from core import analyse_audio,analyse_midi,export_result,NAMES,midi_bytes
try:
    from tkinterdnd2 import TkinterDnD, DND_FILES, COPY
except ImportError:
    TkinterDnD=None; DND_FILES="DND_Files"; COPY="copy"
from separate import prepare_stems

BG='#10191f';PANEL='#1a282f';LINE='#30434a';TEXT='#e1ece9';MUTE='#a0b7b9';ACCENT='#60d8bf';AMBER='#ffbf73'
class App:
 def __init__(self,root):
    self.root=root;root.title('CiteChord · Harmonic Structure Analyzer');root.geometry('1180x760');root.minsize(1000,650);root.configure(bg=BG)
    style=ttk.Style(root);style.theme_use('clam')
    style.configure('.',background=PANEL,foreground=TEXT,fieldbackground=BG,font=('Segoe UI',10))
    style.configure('TButton',padding=8,background=LINE,foreground=TEXT)
    style.map('TButton',background=[('active','#416359'),('disabled','#24333a')])
    style.configure('Treeview',background=BG,fieldbackground=BG,foreground=TEXT,rowheight=25,borderwidth=0)
    style.configure('Treeview.Heading',background=PANEL,foreground=ACCENT,font=('Segoe UI',10,'bold'))
    style.map('Treeview',background=[('selected','#285f54')])
    style.configure('Horizontal.TProgressbar',troughcolor=BG,background=ACCENT)
    self.src=tk.StringVar();self.harm=tk.StringVar();self.bass=tk.StringVar();self.drums=tk.StringVar()
    self.bpm=tk.StringVar();self.offset=tk.StringVar();self.meter=tk.StringVar(value='4');self.sub=tk.StringVar(value='2');self.voicing=tk.StringVar(value='detected')
    self.info=tk.StringVar(value='Load an audio file or MIDI transcription to start.');self.stats=tk.StringVar(value='BPM —   |   KEY —   |   SECTIONS —')
    self.progress=tk.DoubleVar();self.q=queue.Queue();self.result=None;self.busy=False;self.dragdir=Path(tempfile.mkdtemp(prefix="CiteChord_MIDI_"))
    self.drag_widgets=[]
    self.build();root.after(50,self.poll)
 def label(self,parent,text,size=10,color=MUTE):
    return tk.Label(parent,text=text,bg=BG,fg=color,font=('Segoe UI',size),anchor='w')
 def build(self):
    header=tk.Frame(self.root,bg=BG,padx=22,pady=14);header.pack(fill='x')
    logo=tk.Canvas(header,width=51,height=45,bg=BG,highlightthickness=0);logo.pack(side='left')
    for x,y,w in [(9,7,12),(24,7,14),(3,16,12),(3,25,12),(9,34,12),(24,34,14)]:
        logo.create_rectangle(x,y,x+w,y+5,fill=ACCENT,outline='')
    tk.Label(header,text='CITECHORD',bg=BG,fg=TEXT,font=('Segoe UI',24,'bold')).pack(side='left')
    tk.Label(header,text='  /  HARMONIC STRUCTURE',bg=BG,fg=MUTE,font=('Segoe UI',11)).pack(side='left',padx=7)
    tk.Label(header,textvariable=self.stats,bg=BG,fg=ACCENT,font=('Segoe UI',11,'bold')).pack(side='right')
    wrap=tk.Frame(self.root,bg=BG,padx=22);wrap.pack(fill='both',expand=True)
    source=tk.Frame(wrap,bg=BG);source.pack(fill='x',pady=(0,8))
    ttk.Button(source,text='Open audio / MIDI',command=lambda:self.open_file(self.src,True)).pack(side='left')
    ttk.Entry(source,textvariable=self.src).pack(side='left',fill='x',expand=True,padx=8)
    self.runbtn=ttk.Button(source,text='ANALYZE',command=self.run);self.runbtn.pack(side='left',padx=(0,7))
    self.exportbtn=ttk.Button(source,text='Export MIDI',command=self.export,state='disabled');self.exportbtn.pack(side='left')
    stem=tk.Frame(wrap,bg=BG);stem.pack(fill='x',pady=3)
    self.label(stem,'OPTIONAL STEMS').pack(side='left',padx=(0,8))
    for title,var in [('Harmony',self.harm),('Bass',self.bass),('Drums',self.drums)]:
        ttk.Button(stem,text=title,command=lambda v=var:self.open_file(v,False)).pack(side='left',padx=2)
        ttk.Entry(stem,textvariable=var,width=17).pack(side='left',padx=(1,6))
    ttk.Button(stem,text='Stem folder',command=self.stem_folder).pack(side='left',padx=4)
    cfg=tk.Frame(wrap,bg=BG);cfg.pack(fill='x',pady=9)
    for name,var in [('BPM (blank = auto)',self.bpm),('Start sec (auto)',self.offset)]:
        self.label(cfg,name).pack(side='left',padx=(0,5));ttk.Entry(cfg,width=8,textvariable=var).pack(side='left',padx=(0,12))
    self.label(cfg,'Beats/bar').pack(side='left');ttk.Combobox(cfg,width=4,textvariable=self.meter,values=['3','4','5','6','7'],state='readonly').pack(side='left',padx=6)
    self.label(cfg,'Resolution').pack(side='left');ttk.Combobox(cfg,width=4,textvariable=self.sub,values=['1','2','4'],state='readonly').pack(side='left',padx=6)
    self.label(cfg,'Voicing').pack(side='left');ttk.Combobox(cfg,width=11,textvariable=self.voicing,values=['detected','standard'],state='readonly').pack(side='left',padx=6)
    self.canvas=tk.Canvas(wrap,height=200,bg=PANEL,highlightthickness=1,highlightbackground=LINE);self.canvas.pack(fill='x',pady=5);self.canvas.bind('<Configure>',lambda _:self.draw())
    split=tk.PanedWindow(wrap,orient=tk.HORIZONTAL,bg=BG,sashwidth=5,bd=0);split.pack(fill='both',expand=True,pady=8)
    left=tk.Frame(split,bg=BG);right=tk.Frame(split,bg=BG);split.add(left,stretch='always',minsize=590);split.add(right,stretch='always',minsize=290)
    self.label(left,'DETECTED CHORDS',13,TEXT).pack(fill='x',pady=4)
    columns=('time','chord','bass','confidence','alternatives')
    self.chordtree=ttk.Treeview(left,columns=columns,show='headings',selectmode='browse')
    for col,name,w in zip(columns,['Time','Chord','Bass','Confidence','Alternative interpretation'],[110,95,65,90,210]):
        self.chordtree.heading(col,text=name);self.chordtree.column(col,width=w,anchor='w')
    sb=ttk.Scrollbar(left,orient='vertical',command=self.chordtree.yview);self.chordtree.configure(yscrollcommand=sb.set);sb.pack(side='right',fill='y');self.chordtree.pack(fill='both',expand=True)
    self.label(right,'SECTIONS / REPEATS',13,TEXT).pack(fill='x',pady=4)
    self.sections=ttk.Treeview(right,columns=('name','bars','reps','start'),show='headings')
    for col,name,w in zip(('name','bars','reps','start'),('Pattern','Bars','Repeats','Start (s)'),(70,60,65,90)):
        self.sections.heading(col,text=name);self.sections.column(col,width=w)
    self.sections.pack(fill='both',expand=True)
    self.sections.bind('<<TreeviewSelect>>',lambda _:self.update_drag_labels())
    drag=tk.Frame(wrap,bg=PANEL,padx=12,pady=9);drag.pack(fill='x',pady=(0,5))
    tk.Label(drag,text='DRAG MIDI TO DAW',bg=PANEL,fg=ACCENT,font=('Segoe UI',11,'bold')).pack(side='left',padx=(0,14))
    for mode,title in [('full','Full arrangement'),('section','Selected section'),('cycle','One cycle'),('bass','Bass only')]:
        chip=tk.Label(drag,text='⋮⋮  '+title+'  .MID',bg=LINE,fg=MUTE,padx=12,pady=8,font=('Segoe UI',10,'bold'),cursor='hand2')
        chip.pack(side='left',padx=4);self.drag_widgets.append((mode,chip))
        if TkinterDnD is not None:
            chip.drag_source_register(1,DND_FILES)
            chip.dnd_bind('<<DragInitCmd>>',lambda event,m=mode:self.drag_init(m))
    self.drag_hint=tk.Label(drag,text='Analyze first',bg=PANEL,fg=MUTE,font=('Segoe UI',9))
    self.drag_hint.pack(side='right')
    status=tk.Frame(wrap,bg=BG);status.pack(fill='x',pady=(4,14));ttk.Progressbar(status,variable=self.progress,maximum=1,length=180).pack(side='right');tk.Label(status,textvariable=self.info,bg=BG,fg=MUTE,anchor='w',wraplength=900,justify='left').pack(side='left',fill='x',expand=True)
 def open_file(self,var,allow_midi):
    patterns='*.wav *.flac *.ogg *.aif *.aiff *.mp3' + (' *.mid *.midi' if allow_midi else '')
    p=filedialog.askopenfilename(filetypes=[('Supported files',patterns),('All files','*.*')])
    if p:var.set(p)
 def stem_folder(self):
    p=filedialog.askdirectory()
    if not p:return
    try:
        h,b,d=prepare_stems(p);self.harm.set(str(h));self.bass.set(str(b or ''));self.drums.set(str(d or ''));self.info.set('Stem folder loaded. Select the original track as source.')
    except Exception as e:messagebox.showerror('Stems',str(e))
 def run(self):
    if self.busy:return
    try:
        path=Path(self.src.get())
        if not path.is_file():raise ValueError('Choose an audio or MIDI file.')
        bpm=float(self.bpm.get()) if self.bpm.get().strip() else None
        offset=float(self.offset.get()) if self.offset.get().strip() else None
        meter=int(self.meter.get());sub=int(self.sub.get());h=self.harm.get() or None;b=self.bass.get() or None;d=self.drums.get() or None
    except Exception as e:messagebox.showerror('Input',str(e));return
    self.busy=True;self.update_drag_labels();self.progress.set(0);self.runbtn.configure(state='disabled');self.exportbtn.configure(state='disabled')
    def job():
        try:
            cb=lambda msg,p:self.q.put(('progress',msg,p))
            if path.suffix.lower() in ('.mid','.midi'):result=analyse_midi(path,bpm,offset,meter,sub,cb)
            else:result=analyse_audio(path,b,d,bpm,offset,meter,sub,cb,h)
            self.q.put(('result',result))
        except Exception as e:self.q.put(('error',str(e),traceback.format_exc()))
    threading.Thread(target=job,daemon=True).start()
 def poll(self):
    try:
        while True:
            msg=self.q.get_nowait()
            if msg[0]=='progress':self.info.set(msg[1]);self.progress.set(msg[2])
            else:
                self.busy=False;self.runbtn.configure(state='normal')
                if msg[0]=='error':self.info.set(msg[1]);messagebox.showerror('Analysis failed',msg[1]);self.progress.set(0)
                else:self.result=msg[1];self.show_result();self.exportbtn.configure(state='normal');self.progress.set(1)
    except queue.Empty:pass
    self.root.after(50,self.poll)
 def show_result(self):
    r=self.result;self.stats.set(f'BPM {r.bpm:.2f}  |  KEY {r.key}  |  SECTIONS {len(r.sections)}')
    self.info.set(f'{r.source_mode} • {len(r.chords)} chord events • tempo confidence {r.bpm_confidence:.0%}. '+r.messages[0])
    self.chordtree.delete(*self.chordtree.get_children())
    for i,c in enumerate(r.chords):
        bass=NAMES[c.bass%12]+str(c.bass//12-1) if c.bass is not None else '—'
        self.chordtree.insert('', 'end',iid=str(i),values=(f'{c.start:.2f}–{c.end:.2f}',c.name,bass,f'{c.confidence:.0%}',' / '.join(c.alternatives)))
    self.sections.delete(*self.sections.get_children())
    for i,s in enumerate(r.sections):self.sections.insert('','end',iid=str(i),values=(s.pattern,s.cycle_bars,s.occurrences,f'{s.start:.2f}'))
    if r.sections:self.sections.selection_set('0')
    self.update_drag_labels();self.draw()
 def update_drag_labels(self):
    ready=bool(self.result) and not self.busy
    sel=self.sections.selection()
    current=self.result.sections[int(sel[0])] if ready and sel else None
    for mode,chip in self.drag_widgets:
        enabled=ready and (mode in ('full','bass') or (current is not None and (mode!='cycle' or current.cycle_bars>0)))
        chip.configure(fg=TEXT if enabled else MUTE,bg='#285f54' if enabled else LINE)
    self.drag_hint.configure(text=(f'{current.pattern} selected' if current else 'Drag a MIDI file') if ready else 'Analyze first')
 def drag_init(self,mode):
    if not self.result or self.busy:return ('refuse_drop',DND_FILES,'')
    try:
        r=self.result;start=0.;duration=r.duration;chords=r.chords;label=mode
        if mode in ('section','cycle'):
            selected=self.sections.selection()
            if not selected:return ('refuse_drop',DND_FILES,'')
            section=r.sections[int(selected[0])];start=section.start;duration=section.end-start
            if mode=='cycle':
                if section.cycle_bars<=0:return ('refuse_drop',DND_FILES,'')
                duration=min(duration,section.cycle_bars*r.meter*60/r.bpm)
            chords=[c for c in chords if c.end>start and c.start<start+duration]
            label=section.pattern+'_'+mode
        path=self.dragdir/(f'CiteChord_{label}_{uuid.uuid4().hex[:6]}.mid')
        path.write_bytes(midi_bytes(chords,r.bpm,start,duration,self.voicing.get(),r.meter,mode='bass' if mode=='bass' else 'chords'))
        return (COPY,DND_FILES,(str(path),))
    except Exception as e:
        self.info.set(str(e));return ('refuse_drop',DND_FILES,'')
 def draw(self):
    c=self.canvas;c.delete('all');w=max(1,c.winfo_width());h=max(1,c.winfo_height());r=self.result
    if not r:
        c.create_text(w/2,h/2,text='Audio waveform • Chord timeline • Repeating sections',fill=MUTE,font=('Segoe UI',13));return
    scale=(w-30)/max(.001,r.duration);x=lambda t:15+t*scale
    c.create_text(15,13,text='SOURCE AUDIO',anchor='w',fill=MUTE,font=('Segoe UI',9))
    if r.waveform:
        for i,v in enumerate(r.waveform):
            a=15+(w-30)*i/len(r.waveform);v=min(1.,v)*32;c.create_line(a,57-v,a,57+v,fill=ACCENT)
    bar_duration=60/r.bpm*r.meter
    total_bars=max(1,int((r.duration-r.start)/bar_duration)+1)
    step=max(1,(total_bars+14)//15)
    for k in range(0,total_bars,step):
        xx=x(r.start+k*bar_duration)
        c.create_line(xx,91,xx,195,fill='#263940')
        c.create_text(xx+2,91,text=str(k+1),fill=MUTE,anchor='w',font=('Segoe UI',8))
    colors=['#347e72','#527baf','#ab8848','#805e9c','#397c9b']
    c.create_text(15,105,text='HARMONY',anchor='w',fill=MUTE,font=('Segoe UI',9))
    for k,n in enumerate(r.chords):
        a,b=x(n.start),x(n.end);color=colors[(n.root or 0)%len(colors)] if n.root is not None else '#39464b'
        c.create_rectangle(a,118,b,149,fill=color,outline=BG)
        if b-a>35:c.create_text((a+b)/2,133,text=n.name,fill=TEXT,font=('Segoe UI',8))
    c.create_text(15,165,text='PATTERNS',anchor='w',fill=MUTE,font=('Segoe UI',9))
    for s in r.sections:
        a,b=x(s.start),x(s.end);color=colors[(int(s.pattern[1:])-1)%len(colors)] if s.pattern[1:].isdigit() else LINE
        c.create_rectangle(a,176,b,196,fill=color,outline=BG)
        if b-a>25:c.create_text((a+b)/2,186,text=s.pattern+(' ×'+str(s.occurrences) if s.occurrences>1 else ''),fill=TEXT,font=('Segoe UI',8))
 def export(self):
    if not self.result:return
    p=filedialog.askdirectory()
    if p:
        try:export_result(self.result,p,self.voicing.get());self.info.set('MIDI and reports exported to '+p)
        except Exception as e:messagebox.showerror('Export failed',str(e))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--audio');parser.add_argument('--midi');parser.add_argument('--bass');parser.add_argument('--harmonic');parser.add_argument('--drums');parser.add_argument('--bpm',type=float);parser.add_argument('--offset',type=float);parser.add_argument('--export');parser.add_argument('--meter',type=int,default=4);parser.add_argument('--subdivision',type=int,default=2);parser.add_argument('--voicing',choices=['detected','standard'],default='detected')
    a=parser.parse_args()
    if a.audio or a.midi:
        if not a.export:parser.error('--export is required for CLI analysis')
        cb=lambda msg,p:print(f'{p:.0%} {msg}')
        r=analyse_midi(a.midi,a.bpm,a.offset,a.meter,a.subdivision,cb) if a.midi else analyse_audio(a.audio,a.bass,a.drums,a.bpm,a.offset,a.meter,a.subdivision,cb,a.harmonic)
        export_result(r,a.export,a.voicing);return
    root=TkinterDnD.Tk() if TkinterDnD is not None else tk.Tk();App(root);root.mainloop()
if __name__=='__main__':main()
