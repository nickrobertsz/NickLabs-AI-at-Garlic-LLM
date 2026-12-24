"""dory_ref.py for a batch of texts on the laptop's GPU, one layer's weights at a time. `hook(name, x)` sees every matrix's input."""
import math, torch, torch.nn.functional as F
class Gpu:
    hook = None
    def __init__(s, *a): super().__init__(*a); r = s.raw; s.raw = lambda n: r(n) if n == 'model.embed_tokens.weight' else r(n).cuda()
    def lin(s, n, x, bias=False):
        if s.hook and x.dim() == 3: s.hook(n, x)
        y = x @ s.raw(n + '.weight').T; return y + s.raw(n + '.bias') if bias else y
    def cond(s, k, K):
        h = s.c['loop_conditioning_hidden_size'] // 2; f = torch.exp(-math.log(100.) * torch.arange(h).float() / h).cuda(); e = lambda v: torch.cat([torch.cos(100. * v * f), torch.sin(100. * v * f)])
        return s.lin('model.loop_conditioner.mlp.2', F.silu(s.lin('model.loop_conditioner.mlp.0', torch.cat([e((k + 1) / K), e(min(K, 4) / 4)]), True)), True)
    def attn(s, p, x):
        B, T, _ = x.shape; f = lambda n, h: s.lin(p + n, x).view(B, T, h, 128).transpose(1, 2); q, k, v = f('q_proj', 24), f('k_proj', 8), f('v_proj', 8)
        y = F.scaled_dot_product_attention(q, k.repeat_interleave(3, 1), v.repeat_interleave(3, 1), is_causal=True); return s.lin(p + 'o_proj', y.transpose(1, 2).reshape(B, T, -1))
    def gdp(s, p, x):
        B, T, _ = x.shape; hv, sv, hk, sk, m = 96, 32, 8, 64, 3
        mix = torch.cat([s.lin(p + n, x) for n in ('v_proj', 'k_proj', 'q_proj')], -1); mix = F.silu(F.conv1d(F.pad(mix.transpose(1, 2), (3, 0)), s.raw(p + 'conv1d.weight'), groups=mix.shape[-1]).transpose(1, 2))
        v, k, q = mix.split([m * hv * sv, m * hk * sk, hk * sk], -1); v = v.view(B, T, m, hv, sv); n = lambda t: t / torch.sqrt((t * t).sum(-1, keepdim=True) + 1e-6)
        k = n(k.view(B, T, m, hk, sk)).repeat_interleave(hv // hk, 3); q = n(q.view(B, T, hk, sk)).repeat_interleave(hv // hk, 2)
        g = torch.exp(-F.softplus(s.lin(p + 'a_proj', x) + s.raw(p + 'dt_bias')) * torch.exp(s.raw(p + 'A_log'))); b = torch.sigmoid(s.lin(p + 'b_proj', x)).view(B, T, m, hv, 1); S = torch.zeros(B, hv, sv, sk, device=x.device); out = []
        for t in range(T):
            S = S * g[:, t, :, None, None]
            for j in range(m): kj = k[:, t, j, :, :, None]; S = S + ((v[:, t, j] - (S @ kj)[..., 0]) * b[:, t, j])[..., None] * kj.transpose(-1, -2)
            out.append((S @ q[:, t, :, :, None])[..., 0] / math.sqrt(sk))
        o = torch.stack(out, 1).reshape(B, T, -1) * F.silu(s.lin(p + 'z_proj', x)); o = s.rms(o.view(B, T, hk, -1), 1.).reshape(B, T, -1) * s.raw(p + 'norm.weight'); return s.lin(p + 'out_proj', o)
@torch.no_grad()
def forward(s, ids, K):
    x = s.raw('model.embed_tokens.weight')[ids].cuda(); cs = [s.cond(k, K) for k in range(K)]
    for i in range(14): x = s.layer(i, x, None)
    h_in = state = x; L = 'model.loop_seam.'; alpha = F.softplus(s.raw('model.state_update.base_alpha_raw'))
    for k, c in enumerate(cs):
        li = x = state + h_in
        if k: x = s.rms(x, s.raw(L + 'entry_norm.weight')) * (1 + s.lin(L + 'entry_gamma', c, True)) + s.lin(L + 'entry_beta', c, True) + h_in * s.lin(L + 'input_mix', c, True)
        for i in range(14, 38): x = s.layer(i, x, c)
        beta = torch.sigmoid(s.lin('model.state_update.proj', li, True)) * alpha
        state = state + beta * (x - state) * (s.lin(L + 'exit_gate', c, True) + (1. if k == 0 else 0.))
        
    x = state
    for i in range(38, 52): x = s.layer(i, x, cs[-1])
    return s.lin('lm_head', s.rms(x, s.raw('model.norm_f.weight')))
