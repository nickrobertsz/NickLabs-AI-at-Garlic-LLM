"""Independent Dory 2.0 forward pass (PyTorch, float32, CPU) straight from the BF16 safetensors.
Written from the checkpoint's shapes and the published equations as read in llama.cpp PR 32766; shares no code with it.
forward(ids, K, mode) -> logits for every position. `taps` collects intermediate tensors for validating kernels later."""
import json, math, os, torch, torch.nn.functional as F
from safetensors import safe_open
DIR = os.environ.get('DORY_DIR', 'dory2-4b-bf16')   # the folder with NVIDIA's files
class Dory:
    def __init__(s, d=DIR):
        s.c = json.load(open(d + '/config.json')); idx = json.load(open(d + '/model.safetensors.index.json'))['weight_map']
        fs = {f: safe_open(f'{d}/{f}', 'pt') for f in set(idx.values())}; s.raw = lambda n: fs[idx[n]].get_tensor(n).float()
    def lin(s, n, x, bias=False): y = x @ s.raw(n + '.weight').T; return y + s.raw(n + '.bias') if bias else y
    def rms(s, x, w): return x / torch.sqrt((x * x).mean(-1, keepdim=True) + s.c['rms_norm_eps']) * w
    def cond(s, k, K):
        h = s.c['loop_conditioning_hidden_size'] // 2; f = torch.exp(-math.log(100.) * torch.arange(h).float() / h)
        e = lambda v: torch.cat([torch.cos(100. * v * f), torch.sin(100. * v * f)])
        x = torch.cat([e((k + 1) / K), e(min(K, 4) / 4)])
        return s.lin('model.loop_conditioner.mlp.2', F.silu(s.lin('model.loop_conditioner.mlp.0', x, True)), True)
    def attn(s, p, x):
        T = len(x); q = s.lin(p + 'q_proj', x).view(T, 24, 128); k = s.lin(p + 'k_proj', x).view(T, 8, 128); v = s.lin(p + 'v_proj', x).view(T, 8, 128)
        k, v = (t.repeat_interleave(3, 1) for t in (k, v))       # GQA 24/8, no positional encoding
        a = torch.einsum('thd,shd->hts', q, k) / math.sqrt(128); a = a.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), -math.inf).softmax(-1)
        return s.lin(p + 'o_proj', torch.einsum('hts,shd->thd', a, v).reshape(T, -1))
    def gdp(s, p, x):
        T = len(x); hv, sv, hk, sk, m = 96, 32, 8, 64, 3
        mix = torch.cat([s.lin(p + 'v_proj', x), s.lin(p + 'k_proj', x), s.lin(p + 'q_proj', x)], -1); C = mix.shape[1]
        w = s.raw(p + 'conv1d.weight'); mix = F.silu(F.conv1d(F.pad(mix.T[None], (3, 0)), w, groups=C)[0].T)
        v, k, q = mix.split([m * hv * sv, m * hk * sk, hk * sk], -1); v = v.view(T, m, hv, sv); k = k.view(T, m, hk, sk); q = q.view(T, hk, sk)
        n = lambda t: t / torch.sqrt((t * t).sum(-1, keepdim=True) + 1e-6)
        k = n(k).repeat_interleave(hv // hk, 2); q = n(q).repeat_interleave(hv // hk, 1)
        g = torch.exp(-F.softplus(s.lin(p + 'a_proj', x) + s.raw(p + 'dt_bias')) * torch.exp(s.raw(p + 'A_log')))
        b = torch.sigmoid(s.lin(p + 'b_proj', x)).view(T, m, hv); S = torch.zeros(hv, sv, sk); out = []
        for t in range(T):
            S = S * g[t][:, None, None]                          # decay once per token, then m rank-one updates
            for j in range(m): d = (v[t, j] - torch.einsum('hvk,hk->hv', S, k[t, j])) * b[t, j][:, None]; S = S + torch.einsum('hv,hk->hvk', d, k[t, j])
            out.append(torch.einsum('hvk,hk->hv', S, q[t]) / math.sqrt(sk))
        o = torch.stack(out).reshape(T, -1) * F.silu(s.lin(p + 'z_proj', x)); o = s.rms(o.view(T, hk, -1), 1.).reshape(T, -1) * s.raw(p + 'norm.weight')
        return s.lin(p + 'out_proj', o)
    def layer(s, i, x, c):
        p = f'model.layers.{i}.'; y = s.rms(x, s.raw(p + 'norm.weight')); lc = p + 'loop_conditioning.'
        if c is not None:
            y = y * (1 + s.lin(lc + 'gamma_head', c, True)) + s.lin(lc + 'beta_head', c, True); gate = 1 + s.lin(lc + 'gate_head', c, True)
            y = y + s.lin(lc + 'up_proj', s.lin(lc + 'down_proj', y) * s.lin(lc + 'adapter_gate', c, True))
        t = s.c['layer_types'][i]; p += 'mixer.'
        y = s.attn(p, y) if t == 'full_attention' else s.gdp(p, y) if t == 'linear_attention' else s.lin(p + 'down_proj', F.relu(s.lin(p + 'up_proj', y)) ** 2)
        return x + (y * gate if c is not None else y)
    @torch.no_grad()
    def forward(s, ids, K, taps=None):
        x = s.raw('model.embed_tokens.weight')[ids]; cs = [s.cond(k, K) for k in range(K)]
        for i in range(14): x = s.layer(i, x, None)
        h_in = state = x; L = 'model.loop_seam.'; alpha = F.softplus(s.raw('model.state_update.base_alpha_raw'))
        for k, c in enumerate(cs):
            li = x = state + h_in
            if k: x = s.rms(x, s.raw(L + 'entry_norm.weight')) * (1 + s.lin(L + 'entry_gamma', c, True)) + s.lin(L + 'entry_beta', c, True) + h_in * s.lin(L + 'input_mix', c, True)
            for i in range(14, 38): x = s.layer(i, x, c)
            beta = torch.sigmoid(s.lin('model.state_update.proj', li, True)) * alpha
            state = state + beta * (x - state) * (s.lin(L + 'exit_gate', c, True) + (1. if k == 0 else 0.))
            if taps is not None: taps[f'state{k}'] = state
        x = state
        for i in range(38, 52): x = s.layer(i, x, cs[-1])
        return s.lin('lm_head', s.rms(x, s.raw('model.norm_f.weight')))
