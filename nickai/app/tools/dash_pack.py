#!/usr/bin/env python3
"""Pack the dashboard's pictures, fonts and phrases into one file: dash_pack.py ART_DIR OUT. Needs Pillow and fontTools; the result is kept in Git (dash/dash.pak)."""
import io,json,struct,subprocess,sys,tempfile
from pathlib import Path
from PIL import Image
import numpy as np
art,out=Path(sys.argv[1]),Path(sys.argv[2]); here=Path(__file__).resolve().parents[1]/'dash'; files={}
def png(i):
    b=io.BytesIO(); i.save(b,'PNG',optimize=True); return b.getvalue()
W,H=1920,1080; y,x=np.mgrid[0:H,0:W]; d=np.clip(1-np.hypot((x-1580)/1500,(y-560)/1100),0,1)**1.5
g=np.array([5,12,34])[None,None]*(1-d[...,None])+np.array([22,60,138])[None,None]*d[...,None]+np.random.default_rng(1).normal(0,1.1,(H,W,1))
b=io.BytesIO(); Image.fromarray(np.clip(g,0,255).astype('uint8')).save(b,'JPEG',quality=90); files['back.jpg']=b.getvalue()
# the figures: rig/ is made by the mascot workshop (rig.py cuts the approved pictures, heads.sh renders Labito's head and rings)
rig=[]; M=('neutral','happy','worried','angry')
def sprite(n,i): r=np.asarray(i).astype(float); al=r[...,3:]/255; c=Image.fromarray(np.where(al>0,r[...,:3],10).astype('uint8')); b=io.BytesIO(); c.save(b,'JPEG',quality=88,subsampling=0); files[n+'.jpg']=b.getvalue(); b=io.BytesIO(); i.getchannel('A').quantize(48).save(b,'PNG',optimize=True); files[n+'.a']=b.getvalue()
for v in 'bfk':   # everything / what is in front of the body / closed eyes
    fr={f'{v}-{m}-{k:02}':Image.open(art/f'rig/head/{m}-{v}-{k:03}.png').convert('RGBA') for m in M for k in range(16)}
    bb=(126,146,270,204)
    if v!='k': bb=[i.getchannel('A').point(lambda x:255*(x>6)).getbbox() for i in fr.values()]; bb=(min(q[0] for q in bb),min(q[1] for q in bb),max(q[2] for q in bb),max(q[3] for q in bb))
    for n,i in fr.items(): sprite(n,i.crop(bb))
    rig.append(f'h-{v} {180-bb[0]} {275-bb[1]}')
for n,(px,py,w,h) in json.loads((art/'rig/rig.json').read_text()).items(): sprite(n,Image.open(art/f'rig/{n}.png').convert('RGBA')); rig.append(f'{n} {px} {py}')
files['rig.txt']='\n'.join(rig).encode()
for n in ('Regular','SemiBold'):
    with tempfile.NamedTemporaryFile(suffix='.ttf') as t:
        subprocess.run([sys.executable,'-m','fontTools.subset',f'/usr/share/fonts/rsms-inter-fonts/Inter-{n}.ttf','--unicodes=U+0020-024F,U+2010-2026,U+2030,U+20AC,U+2190-2193,U+2212,U+25CF,U+00B0','--no-hinting','--layout-features=',f'--output-file={t.name}'],check=True); files[f'{n.lower()}.ttf']=Path(t.name).read_bytes()
files['thinking.txt']=(here/'thinking.txt').read_bytes()
o=8+32*len(files); head=b'NLPK'+struct.pack('<I',len(files)); body=b''
for n,v in files.items(): head+=n.encode().ljust(24,b'\0')+struct.pack('<II',o+len(body),len(v)); body+=v+bytes(-len(v)%4)
out.write_bytes(head+body); print(len(files),'files',len(head+body)>>10,'KiB')
