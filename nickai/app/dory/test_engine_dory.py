"""chat/engine_dory.inc with the converted Q4 model on the CPU, against the reference with the same 4-bit weights (quant_dory.py),
so only the engine is judged; the distance to the float model is printed as information. Limits: KL 0.01 to the 4-bit
reference. With K > 1 the reference keeps a cache per loop and the engine one for all, so there it is 0.03.
usage: test_engine_dory.py DIR_OF_dory_ref.py CONVERTED_DIR WORKDIR [K ...]"""
import ctypes, re, subprocess, sys
from pathlib import Path
import torch
sys.path.insert(0, sys.argv[1]); from dory_ref import Dory; sys.path.insert(0, str(Path(__file__).parent)); from quant_dory import Q
R = Path(__file__).resolve().parents[2]; SH = R / 'engine/shaders'; W = Path(sys.argv[3]); W.mkdir(parents=True, exist_ok=True)
src = {f: (SH / f).read_text() for f in ('common.h', 'attn.h', 'prefill.h', 'dory.cl')}
def body(s, name):
    a = s.index(f'\nvoid {name}(') + 6; b = s.index('\n}', a); return 'static Lane ' + re.sub(r'\breturn;', 'co_return;', s[a:b]) + '\n    co_return;\n}\n'
d, at = src['dory.cl'], src['attn.h']; names = re.findall(r'\nvoid (\w+)\(', d)
flags = d[d.index('#define HEAD_DIM'):d.index('#include "common.h"')]; i = at.index('// Groups 0..'); comb = at.rindex('#ifdef DENSE_RUNTIME_STRIDE', 0, at.index('// One group of HEAD_DIM'))
inc = flags + '#define __builtin_rintf std::rint\n' + at[:i] + body(at, 'ATTN_NAME(qk_rope_cache)') + body(at, 'ATTN_NAME(attn_part)') + at[comb:at.index('// One group of HEAD_DIM')] + body(at, 'ATTN_NAME(attn_combine)')
inc += d[d.index('#define PK 64'):d.index('// Group = value head')] + d[d.index('#define EACH'):d.index('kernel', d.index('#define EACH'))].replace('return;', 'co_return;')
inc += body(src['common.h'], 'copy_f32') + body(src['common.h'], 'embed_q4i') + body(src['prefill.h'], 'conv_silu_rows') + ''.join(body(d, n) for n in names)
TQ = b'dory2_tq' in (Path(sys.argv[2]) / 'kernels.bin').read_bytes(); tqn = []
if TQ:   # 4-bit cache: a helper with a barrier cannot be a plain call in a coroutine, so its body is put in place of the call
    t = (SH / 'dory_tq.h').read_text(); inc += t[:t.index('\n\n')] + '\n'; helpers = {}
    for m in re.finditer(r'^static (\w+) (\w+)\((.*?)\) \{\n(.*?)^\}\n', t, re.M | re.S):
        if 'BARRIER' in m[4]: helpers[m[2]] = ([re.search(r'(\w+)$', a.strip())[1] for a in m[3].split(',')], m[4])
        else: inc += m[0]
    tqn = re.findall(r'\nvoid (\w+)\(', t)
    for n in tqn:
        b = body(t, n)
        for h, (ps, hb) in helpers.items():
            b = re.sub(r'\b' + h + r'\(([^;]*)\);', lambda m: '{ ' + ' '.join(f'auto a{i}_ = {a.strip()};' for i, a in enumerate(m[1].split(','))) + ' { ' + ' '.join(f'auto {q} = a{i}_;' for i, q in enumerate(ps)) + '\n' + hb + '} }', b)
        inc += b
inc = inc.replace('__restrict', '').replace(' restrict ', ' ').replace('#define ushort', '')
inc += '#define KERNELS(X) ' + ' '.join(f'X({n})' for n in ['qk_rope_cache', 'attn_part', 'attn_combine', 'copy_f32', 'embed_q4i', 'conv_silu_rows', *names, *tqn]) + '\n'
(W / 'engine_bodies.inc').write_text(inc); so = W / 'engine_host.so'
subprocess.run(['clang++', '-std=c++20', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-fopenmp', '-shared', '-fPIC', '-w', '-DGARLIC_4B', *(['-DDORY_K8'] if b'dory2_k8' in (Path(sys.argv[2]) / 'kernels.bin').read_bytes() else []), '-I', W, '-I', R / 'engine/chat', Path(__file__).with_name('engine_host.cpp'), '-o', so], check=True)
L = ctypes.CDLL(str(so)); L.host_open.restype = L.host_save.restype = ctypes.c_uint64; U = ctypes.c_uint64
e = L.host_open(sys.argv[2].encode(), U(4448)); assert e, 'engine did not start'
def run(ids, pos):
    lo = torch.zeros(131072); nx = ctypes.c_uint32(); r = L.host_run(U(e), (ctypes.c_uint32 * len(ids))(*ids), len(ids), pos, ctypes.c_void_p(lo.data_ptr()), ctypes.byref(nx)); assert r == 0 and nx.value == lo.argmax(); return lo.log_softmax(-1)
text = 'The quick brown fox jumps over the lazy dog. Paris is the capital of France, and Rome is the capital of Italy. ' * 5
from tokenizers import Tokenizer; ids = Tokenizer.from_file(str(Path(Dory.__init__.__defaults__[0]) / 'tokenizer.json')).encode(text).ids[:100]; ref, refq = Dory(), Q(); bad = 0
for K in map(int, sys.argv[4:] or ['1', '2']):
    L.host_loops(U(e), K); whole = run(ids, 0)                     # 32 + 32 + 32 + 4 rows, past one attention block
    L.host_loops(U(e), K); run(ids[:96], 0); snap = L.host_save(U(e)); [run([t], 96 + i) for i, t in enumerate(ids[96:99])]; one = run([ids[99]], 99)
    L.host_restore(U(e), U(snap)); [run([t], 96 + i) for i, t in enumerate(ids[96:99])]; again = run([ids[99]], 99)
    full = ref.forward(torch.tensor(ids), K)[-1].log_softmax(-1); want = refq.forward(torch.tensor(ids), K)[-1].log_softmax(-1); p = want.exp(); lim = .01 if K == 1 else .03; info = (full.exp() * (full - whole)).sum().item(); kl = lambda q: (p * (want - q)).sum().item()
    ok = whole.argmax() == want.argmax() and kl(whole) < lim and kl(one) < lim and torch.equal(one, again); bad += not ok
    print(f'K{K}: KL to the 4-bit reference {kl(whole):.4f} (batches), {kl(one):.4f} (last 4 one by one); to the float model {info:.4f}; same top token {bool(whole.argmax() == want.argmax())}; snapshot replay identical {torch.equal(one, again)}: {"PASS" if ok else "FAIL"}', flush=True)
sys.exit(bad > 0)
