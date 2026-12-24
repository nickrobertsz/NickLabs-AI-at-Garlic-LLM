#!/usr/bin/env python3
"""C08: pack an amdgcn object into kernels.bin exactly as upstream export_chat.export_kernels does,
and compare two kernels.bin files kernel by kernel (name, rsrc1/rsrc2, user SGPRs, code span).

  kpack.py pack <obj> <out kernels.bin>
  kpack.py diff <a kernels.bin> <b kernels.bin>
"""
import struct, sys
from pathlib import Path

GARLIC = Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(GARLIC / 'pc'))
from gpu import Kernel, elf_symbols  # noqa: E402  (read-only use of upstream code)


def pack(obj, out):
    syms, sections = elf_symbols(Path(obj).read_bytes())
    text = sections['.text']
    recs = []
    for sym, (sec, value, _size) in sorted(syms.items()):
        if sym.endswith('.kd'):
            name = sym[:-3]
            entry = syms[name][1]
            assert entry % 256 == 0, name
            k = Kernel(name, entry, sections[sec][value: value + 64])
            recs.append(struct.pack('<32sIIIII', name.encode(), entry, k.rsrc1, k.rsrc2, k.user_sgprs, k.kernarg_sgpr))
    data = struct.pack('<4sII', b'PKRN', len(recs), len(text)) + b''.join(recs) + text
    Path(out).write_bytes(data)
    print(f'{out}: {len(recs)} kernels, {len(text)} bytes of code')


def read(path):
    d = Path(path).read_bytes()
    n, tl = struct.unpack('<II', d[4:12])
    ks = {}
    for i in range(n):
        name, entry, r1, r2, us, ka = struct.unpack('<32sIIIII', d[12 + i * 52: 12 + (i + 1) * 52])
        ks[name.rstrip(b'\0').decode()] = (entry, r1, r2, us, ka)
    return ks, tl


def diff(a, b):
    ka, ta = read(a)
    kb, tb = read(b)
    print(f'A {len(ka)} kernels {ta} code bytes | B {len(kb)} kernels {tb} code bytes')
    only_a, only_b = sorted(set(ka) - set(kb)), sorted(set(kb) - set(ka))
    if only_a: print('only in A:', only_a)
    if only_b: print('only in B:', only_b)
    same = changed = 0
    for n in sorted(set(ka) & set(kb)):
        (_, r1a, r2a, ua, kaa), (_, r1b, r2b, ub, kab) = ka[n], kb[n]
        if (r1a, r2a, ua, kaa) == (r1b, r2b, ub, kab):
            same += 1
        else:
            changed += 1
            # rsrc1: VGPR blocks bits 0-5, SGPR blocks bits 6-9
            print(f'  {n}: rsrc1 {r1a:#x}->{r1b:#x} (vgpr blk {r1a & 63}->{r1b & 63}, sgpr blk {r1a >> 6 & 15}->{r1b >> 6 & 15})'
                  f' rsrc2 {r2a:#x}->{r2b:#x} user_sgprs {ua}->{ub}')
    print(f'identical descriptors: {same}, different: {changed}')


if __name__ == '__main__':
    {'pack': lambda: pack(sys.argv[2], sys.argv[3]), 'diff': lambda: diff(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
