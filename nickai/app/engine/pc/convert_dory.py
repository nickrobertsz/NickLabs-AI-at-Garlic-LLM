"""Dory 2.0 4B (safetensors) -> model.idx ("PMDY") + q4 weights for the PS4 engine (chat/engine_dory.inc).

usage: convert_dory.py MODEL_DIR OUT_DIR [PATH_ON_CONSOLE] [--max-seq N] [--rounded DIR]
Matrices become q4i with the least-squares scale (pc/q4.py), or as DIR/<matrix>.npz holds them (GPTQ). The loop conditioning depends only on (loop, K), so it is
evaluated here for all ten pairs and stored as plain vectors.
"""
import json, math, struct, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
sys.path.insert(0, str(Path(__file__).resolve().parent))
from q4 import interleave_q4, quantize_q4_mse

def main(src, out, console='/data/nicklabs-native/models/dory2.0-4b/dory2-q4.bin', max_seq=65536, rounded=None):
    src, out = Path(src), Path(out); out.mkdir(parents=True, exist_ok=True)
    c = json.load(open(src / 'config.json')); where = json.load(open(src / 'model.safetensors.index.json'))['weight_map']
    fs = {f: safe_open(str(src / f), 'pt') for f in set(where.values())}; used = set()
    def raw(n): used.add(n); return fs[where[n]].get_tensor(n).float()
    stats = [0, 0]; recs, f, pos = [], open(out / Path(console).name, 'wb'), 0
    def put(data, rows, cols, scales, fmt):
        nonlocal pos
        pad = -pos % 256; f.write(b'\0' * pad); pos += pad
        recs.append((pos, len(data), rows, cols, scales, fmt)); f.write(data); pos += len(data)
    def vec(t, rows=1): t = t.contiguous(); put(t.numpy().astype('<f4').tobytes(), rows, t.numel() // rows, 0, 0)
    def mat(*names):
        parts = []
        for n in names:
            w = raw(n + '.weight').numpy(); z = Path(rounded or '') / f'{n}.npz'; done = rounded and z.exists(); r = np.load(z) if done else None; stats[bool(done)] += 1
            parts.append((r['packed'], r['d16']) if done else quantize_q4_mse(w)); assert parts[-1][0].shape == (w.shape[0], w.shape[1] // 2) and parts[-1][1].dtype == np.float16
        q, d = (np.concatenate(x) for x in zip(*parts)); nib, sc = interleave_q4(q, d); put(nib + sc, len(q), q.shape[1] * 2, len(nib), 3)
    lin = lambda n, x: x @ raw(n + '.weight').T + raw(n + '.bias')
    h = c['loop_conditioning_hidden_size'] // 2; fr = torch.exp(-math.log(100.) * torch.arange(h).float() / h); emb = lambda v: torch.cat([torch.cos(100. * v * fr), torch.sin(100. * v * fr)])
    def cond(k, K): return lin('model.loop_conditioner.mlp.2', F.silu(lin('model.loop_conditioner.mlp.0', torch.cat([emb((k + 1) / K), emb(min(K, 4) / 4)]))))
    pairs = [(k, K) for K in range(1, 5) for k in range(K)]; cs = {p: cond(*p) for p in pairs}
    n_in, n_rec, n_out = c['n_input_layers'], c['n_recurrent_layers'], c['n_output_layers']; kinds = [0] * 4
    mat('model.embed_tokens'); vec(raw('model.norm_f.weight'))
    for i, t in enumerate(c['layer_types']):
        kind = ('linear_attention', 'full_attention', 'mlp').index(t); kinds[i // 16] |= kind << (i % 16 * 2); p = f'model.layers.{i}.'; m = p + 'mixer.'
        vec(raw(p + 'norm.weight'))
        if kind == 0:
            mat(*(m + n for n in ('v_proj', 'k_proj', 'q_proj', 'z_proj', 'b_proj', 'a_proj'))); vec(raw(m + 'conv1d.weight').squeeze(1), 11264)
            vec(-torch.exp(raw(m + 'A_log'))); vec(raw(m + 'dt_bias')); vec(raw(m + 'norm.weight')); mat(m + 'out_proj')
        elif kind == 1: mat(m + 'q_proj', m + 'k_proj', m + 'v_proj'); mat(m + 'o_proj')
        else: mat(m + 'up_proj'); mat(m + 'down_proj')
        if i >= n_in:
            q = p + 'loop_conditioning.'; mat(q + 'down_proj'); mat(q + 'up_proj'); ps = pairs if i < n_in + n_rec else [(K - 1, K) for K in range(1, 5)]
            vec(torch.stack([torch.cat([1 + lin(q + 'gamma_head', cs[a]), lin(q + 'beta_head', cs[a]), 1 + lin(q + 'gate_head', cs[a]), lin(q + 'adapter_gate', cs[a])]) for a in ps]), len(ps))
        print(f'\rlayer {i + 1}/{len(c["layer_types"])}', end='', flush=True)
    s = 'model.loop_seam.'; alpha = F.softplus(raw('model.state_update.base_alpha_raw')); vec(raw(s + 'entry_norm.weight')); mat('model.state_update.proj'); vec(raw('model.state_update.proj.bias'))
    vec(torch.stack([torch.cat([1 + lin(s + 'entry_gamma', cs[a]), lin(s + 'entry_beta', cs[a]), lin(s + 'input_mix', cs[a]), alpha * (lin(s + 'exit_gate', cs[a]) + (a[0] == 0))]) for a in pairs]), 10)
    mat('lm_head'); f.close()
    if set(where) - used: sys.exit(f'tensors not converted: {sorted(set(where) - used)[:5]}')
    head = b'PMDY' + struct.pack('<10I', len(c['layer_types']), c['hidden_size'], c['intermediate_size'], c['num_attention_heads'], c['num_key_value_heads'], c['head_dim'], c['vocab_size'], max_seq, 11, 2)
    head += struct.pack('<2f', c['rms_norm_eps'], 0.) + console.encode().ljust(128, b'\0') + struct.pack('<QI', pos, len(recs)) + struct.pack('<8I', n_in, n_rec, n_out, 2, *kinds)
    assert len(head) == 224; (out / 'model.idx').write_bytes(head + b''.join(struct.pack('<QQIIQI', *r) for r in recs))
    print(f'\n{len(recs)} tensors, {pos / 2**20:.0f} MiB; matrices rounded here {stats[0]}, taken as given {stats[1]}')

if __name__ == '__main__':
    import argparse; a = argparse.ArgumentParser(); a.add_argument('src'); a.add_argument('out'); a.add_argument('console', nargs='?'); a.add_argument('--max-seq', type=int, default=65536); a.add_argument('--rounded'); a = a.parse_args(); torch.set_grad_enabled(False)
    main(a.src, a.out, *([a.console] if a.console else []), max_seq=a.max_seq, rounded=a.rounded)
