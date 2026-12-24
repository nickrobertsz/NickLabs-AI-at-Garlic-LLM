"""Runs the whole of Dory 2.0 with the kernel bodies of shaders/dory.cl on the CPU and compares with the reference.
Matrix products and attention are PyTorch's (those kernels are shared with the other models), weights are float32,
and the tokens go in as batches of 7, 1, 1, ... so the carried states are tested as well.
usage: test_dory.py DIR_OF_dory_ref.py WORKDIR [K ...]"""
import ctypes, math, re, subprocess, sys
from pathlib import Path
import torch, torch.nn.functional as F
sys.path.insert(0, sys.argv[1]); from dory_ref import Dory
SH = Path(__file__).resolve().parents[2] / 'engine/shaders'; W = Path(sys.argv[2]); W.mkdir(parents=True, exist_ok=True)
def body(src, name):
    a = src.index(f'\nvoid {name}(') + 6; b = src.index('\n}', a); return 'Lane ' + src[a:b].replace('return;', 'co_return;') + '\n    co_return;\n}\n'
d, p = (SH / 'dory.cl').read_text(), (SH / 'prefill.h').read_text()
defs = d[d.index('#define PK 64'):d.index('// Group = value head')] + d[d.index('#define EACH'):d.index('kernel', d.index('#define EACH'))].replace('return;', 'co_return;')
(W / 'dory_bodies.inc').write_text(defs + body(p, 'conv_silu_rows') + ''.join(body(d, n) for n in re.findall(r'\nvoid (\w+)\(', d)))
subprocess.run(['g++', '-std=c++20', '-O2', '-fopenmp', '-shared', '-fPIC', '-w', '-I', W, Path(__file__).with_name('dory_host.cpp'), '-o', W / 'dory_host.so'], check=True)
L = ctypes.CDLL(str(W / 'dory_host.so'))
def call(f, *a): getattr(L, f)(*[ctypes.c_void_p(x.data_ptr()) if torch.is_tensor(x) else ctypes.c_float(x) if isinstance(x, float) else ctypes.c_uint(x) for x in a])
class K(Dory):
    def __init__(s): super().__init__(); s.st = {}; s.cache = {}; s.key = None
    def gdp(s, p, x):
        T = len(x); m = torch.cat([s.lin(p + n, x) for n in ('v_proj', 'k_proj', 'q_proj', 'z_proj', 'b_proj', 'a_proj')], -1).contiguous()
        conv, S = s.st.setdefault((p, s.key), (torch.zeros(11264, 3), torch.zeros(96, 64, 32))); o = torch.zeros(T, 3072)
        call('h_conv', m, s.raw(p + 'conv1d.weight').contiguous(), conv, 11264, m.shape[1], T)
        call('h_gdp', m, -torch.exp(s.raw(p + 'A_log')), s.raw(p + 'dt_bias').contiguous(), S, o, m.shape[1], T)
        call('h_gdp_norm', o, s.raw(p + 'norm.weight').contiguous(), float(s.c['rms_norm_eps']), T); return s.lin(p + 'out_proj', o)
    def attn(s, p, x):      # per-loop cache, PyTorch
        T = len(x); q = s.lin(p + 'q_proj', x).view(T, 24, 128); k = s.lin(p + 'k_proj', x).view(T, 8, 128); v = s.lin(p + 'v_proj', x).view(T, 8, 128)
        old = s.cache.get((p, s.key)); k, v = (torch.cat([a, b]) for a, b in zip(old, (k, v))) if old else (k, v); s.cache[(p, s.key)] = (k, v)
        k, v = (t.repeat_interleave(3, 1) for t in (k, v)); a = torch.einsum('thd,shd->hts', q, k) / math.sqrt(128)
        a = a.masked_fill(torch.ones(T, len(k), dtype=torch.bool).triu(len(k) - T + 1), -math.inf).softmax(-1); return s.lin(p + 'o_proj', torch.einsum('hts,shd->thd', a, v).reshape(T, -1))
    def layer(s, i, x, c):
        p = f'model.layers.{i}.'; T = len(x); y = s.rms(x, s.raw(p + 'norm.weight')).contiguous(); lc = p + 'loop_conditioning.'; g = torch.ones(3072)
        if c is not None:
            call('h_film', y, 1 + s.lin(lc + 'gamma_head', c, True), s.lin(lc + 'beta_head', c, True), 3072, T); g = 1 + s.lin(lc + 'gate_head', c, True)
            a = s.lin(lc + 'down_proj', y).contiguous(); call('h_scale', a, s.lin(lc + 'adapter_gate', c, True), 256, T); y = y + s.lin(lc + 'up_proj', a)
        t = s.c['layer_types'][i]; p += 'mixer.'
        if t == 'mlp': u = s.lin(p + 'up_proj', y).contiguous(); call('h_relu2', u, 12288, T); y = s.lin(p + 'down_proj', u)
        else: y = s.attn(p, y) if t == 'full_attention' else s.gdp(p, y)
        x = x.clone().contiguous(); call('h_add', x, y.contiguous(), g, 3072, T); return x
    def step(s, ids, K):
        x = s.raw('model.embed_tokens.weight')[ids]; T = len(ids); cs = [s.cond(k, K) for k in range(K)]; s.key = None; Q = 'model.loop_seam.'
        for i in range(14): x = s.layer(i, x, None)
        h_in, state = x.contiguous(), x.clone().contiguous(); alpha = F.softplus(s.raw('model.state_update.base_alpha_raw'))
        for k, c in enumerate(cs):
            s.key = k; li = torch.zeros(T, 3072); call('h_input', state, h_in, li, 3072, T); x = li.clone()
            if k:
                x = s.rms(x, s.raw(Q + 'entry_norm.weight')).contiguous(); call('h_film', x, 1 + s.lin(Q + 'entry_gamma', c, True), s.lin(Q + 'entry_beta', c, True), 3072, T)
                call('h_add', x, h_in, s.lin(Q + 'input_mix', c, True), 3072, T)
            for i in range(14, 38): x = s.layer(i, x, c)
            a = (alpha * (s.lin(Q + 'exit_gate', c, True) + (1. if k == 0 else 0.))).expand(3072).contiguous()
            call('h_update', state, x, s.lin('model.state_update.proj', li).contiguous(), s.raw('model.state_update.proj.bias').contiguous(), a, 3072, T)
        x = state; s.key = None
        for i in range(38, 52): x = s.layer(i, x, cs[-1])
        return s.lin('lm_head', s.rms(x, s.raw('model.norm_f.weight')))
torch.manual_seed(1); ids = torch.randint(1000, 100000, (12,)); bad = 0
with torch.no_grad():
    for k in map(int, sys.argv[3:] or ['1', '2']):
        r = Dory().forward(ids, k); m = K(); o = torch.cat([m.step(ids[:7], k)] + [m.step(ids[i:i + 1], k) for i in range(7, 12)])
        e = (o.log_softmax(-1) - r.log_softmax(-1)).abs().max().item(); same = (o.argmax(-1) == r.argmax(-1)).all().item(); ok = e < 2e-2 and same; bad += not ok
        print(f'K{k}: largest log-probability difference over 12 positions x {r.shape[1]} tokens {e:.2e}, same top token everywhere {same}: {"PASS" if ok else "FAIL"}', flush=True)
sys.exit(bad > 0)
