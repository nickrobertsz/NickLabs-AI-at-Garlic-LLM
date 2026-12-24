"""Compile shaders/dory.cl for the PS4 GPU, refuse register spills and unsupported instructions, print register use.
usage: build_dory.py ZIG_0.13.0 WORKDIR [--k8 | --tq]   (attention keys in 8 bits | the whole attention cache in 4 bits)"""
import hashlib, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'c09'))
from build_kernels import ROOT, CLANG, compile_pack, read
zig, work = sys.argv[1], Path(sys.argv[2]); work.mkdir(parents=True, exist_ok=True)
if subprocess.check_output([zig, 'version'], text=True).strip() != '0.13.0': sys.exit('requires Zig 0.13.0')
asm = work / 'dory.s'; flags = ['-DDORY_K8'] if '--k8' in sys.argv else ['-DDORY_TQ'] if '--tq' in sys.argv else []; subprocess.run([zig, *CLANG[1:], *flags, '-S', ROOT / 'engine/shaders/dory.cl', '-o', asm], check=True)
bad = re.search(r'^\s*(flat_\w+|ds_(?:read|write)_b128)\b', asm.read_text(), re.M)
if bad: sys.exit(f'forbidden GCN2 instruction {bad[1]}')
compile_pack(zig, work, 'dory.cl', work / 'kernels_dory.bin', flags)
for n, (_, r1, *_) in sorted(read(work / 'kernels_dory.bin')[0].items()):
    if re.match('gdp|relu2|film|scale|add_scaled|loop|dory|attn|qk|tq', n): print(f'{n:22} VGPR {4 * ((r1 & 63) + 1):3} SGPR {8 * (((r1 >> 6) & 15) + 1):3}')
b = (work / 'kernels_dory.bin').read_bytes(); print(len(b), 'bytes, SHA-256', hashlib.sha256(b).hexdigest())
