#!/usr/bin/env python3
"""Pack the dashboard's pictures, fonts and phrases into one file: dash_pack.py ART_DIR OUT. Needs Pillow and fontTools; the result is kept in Git (dash/dash.pak)."""
import io,struct,subprocess,sys,tempfile
from pathlib import Path
from PIL import Image
import numpy as np
art,out=Path(sys.argv[1]),Path(sys.argv[2]); here=Path(__file__).resolve().parents[1]/'dash'; files={}
def png(i):
    b=io.BytesIO(); i.save(b,'PNG',optimize=True); return b.getvalue()
def crop(p): i=Image.open(p).convert('RGBA'); return i.crop(i.getchannel('A').point(lambda v:255*(v>8)).getbbox())
W,H=1920,1080; y,x=np.mgrid[0:H,0:W]; d=np.clip(1-np.hypot((x-1580)/1500,(y-560)/1100),0,1)**1.5
g=np.array([5,12,34])[None,None]*(1-d[...,None])+np.array([22,60,138])[None,None]*d[...,None]+np.random.default_rng(1).normal(0,1.1,(H,W,1))
b=io.BytesIO(); Image.fromarray(np.clip(g,0,255).astype('uint8')).save(b,'JPEG',quality=90); files['back.jpg']=b.getvalue()
frames={f'{m}-{k:02}':Image.open(art/f'anim/{m}-{k*2:03}.png').convert('RGBA') for m in ('neutral','happy','worried','angry') for k in range(16)}
frames.update({f'{m}-blink':Image.open(art/f'anim/{m}-blink.png').convert('RGBA') for m in ('neutral','happy','worried','angry')})
bb=[i.getchannel('A').point(lambda v:255*(v>8)).getbbox() for i in frames.values()]; bb=(min(q[0] for q in bb),min(q[1] for q in bb),max(q[2] for q in bb),max(q[3] for q in bb)); size=(round((bb[2]-bb[0])*560/(bb[3]-bb[1])),560)
for n,i in frames.items():   # colour as JPEG over a dark ground, transparency apart: small, and without colour steps
    i=i.crop(bb).resize(size,Image.LANCZOS); r=np.asarray(i).astype(float); al=r[...,3:]/255; c=Image.fromarray(np.where(al>0,r[...,:3],10).astype('uint8')); b=io.BytesIO(); c.save(b,'JPEG',quality=90,subsampling=0); files[n+'.jpg']=b.getvalue(); b=io.BytesIO(); i.getchannel('A').quantize(32).save(b,'PNG',optimize=True); files[n+'.a']=b.getvalue()
print('mascot',size)
gar=crop(art/'parts/garlico_suit.png'); files['garlico.png']=png(gar.resize((round(gar.width*300/gar.height),300),Image.LANCZOS))
for n in ('Regular','SemiBold'):
    with tempfile.NamedTemporaryFile(suffix='.ttf') as t:
        subprocess.run([sys.executable,'-m','fontTools.subset',f'/usr/share/fonts/rsms-inter-fonts/Inter-{n}.ttf','--unicodes=U+0020-024F,U+2010-2026,U+2030,U+20AC,U+2190-2193,U+2212,U+25CF,U+00B0','--no-hinting','--layout-features=',f'--output-file={t.name}'],check=True); files[f'{n.lower()}.ttf']=Path(t.name).read_bytes()
files['thinking.txt']=(here/'thinking.txt').read_bytes()
o=8+32*len(files); head=b'NLPK'+struct.pack('<I',len(files)); body=b''
for n,v in files.items(): head+=n.encode().ljust(24,b'\0')+struct.pack('<II',o+len(body),len(v)); body+=v+bytes(-len(v)%4)
out.write_bytes(head+body); print(len(files),'files',len(head+body)>>10,'KiB')
