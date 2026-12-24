"""GPTQ rounding for Dory on the q4i grid (method as in upstream's pc/gptq_nemotron.py), on the GPU.
  gptq_dory.py hessians K...   -> gptq/h/<matrix input>.npy (H = X^T X over the calibration text)
  gptq_dory.py round           -> gptq/q/<matrix>.npz (packed, d16), read by convert_dory.py --rounded
Needs gptq/calib.json: {"calib": [[512 token ids], ...]} made from text of your own."""
import json, os, sys, time, numpy as np, torch
import gpu_ref; from gpu_ref import Gpu; from dory_ref import Dory
class G(Gpu, Dory): pass
torch.set_grad_enabled(False); os.makedirs('gptq/h', exist_ok=True); os.makedirs('gptq/q', exist_ok=True); g = G()
SAME = {'k_proj': 'v_proj', 'q_proj': 'v_proj', 'z_proj': 'v_proj', 'b_proj': 'v_proj', 'a_proj': 'v_proj'}   # these see the same input
def key(n): a, _, b = n.rpartition('.'); return f'{a}.{SAME[b]}' if b in SAME else n
def wanted(n): return n == 'lm_head' or n == 'model.state_update.proj' or '.mixer.' in n or n.endswith(('loop_conditioning.down_proj', 'loop_conditioning.up_proj'))
def hessians(Ks):
    ids = torch.tensor(json.load(open('gptq/calib.json'))['calib']); print(tuple(ids.shape), 'tokens', flush=True)
    def hook(n, x):
        if not wanted(n) or key(n) != n: return
        x = x.reshape(-1, x.shape[-1]); f = f'gptq/h/{n}.npy'; H = torch.zeros(x.shape[1], x.shape[1], device='cuda')
        for part in x.split(4096): H.addmm_(part.T, part)
        h = H.cpu().numpy() / len(x); del H
        if n in seen: h += np.load(f)
        seen.add(n); np.save(f, h)
    seen = set(); g.hook = hook
    for K in Ks:
        for b in ids.split(6): t = time.time(); gpu_ref.forward(g, b, K); print(f'K{K} {time.time() - t:.0f}s, GPU {torch.cuda.max_memory_allocated() >> 20} MiB', flush=True)
MIN = 6.2e-5
def scale(b):   # [rows, 32] -> the fp16 scale (of five) with the least squared error
    peak = b.gather(1, b.abs().argmax(1, keepdim=True)); best = err = None
    for f in (1.0, .95, .9, .85, .8):
        d = peak / -8 * f; d = torch.where(d.abs() < MIN, torch.where(d < 0, -MIN, MIN), d).half().float(); e = (((torch.clamp(torch.round(b / d), -8, 7)) * d - b) ** 2).sum(1, keepdim=True)
        best, err = (d, e) if best is None else (torch.where(e < err, d, best), torch.minimum(e, err))
    return best[:, 0]
def inverse(H):
    dead = H.diagonal() == 0; H[dead, dead] = 1; m = H.diagonal().mean().item(); n = len(H)
    for damp in (.01, .03, .1, .3, 1.):
        A = H.clone(); A.diagonal().add_(damp * m); L, bad = torch.linalg.cholesky_ex(A); del A
        if bad: continue
        I = torch.cholesky_inverse(L); del L; U, bad = torch.linalg.cholesky_ex(I, upper=True); del I
        if not bad: return U, dead, damp
    raise SystemExit('not positive definite')
def rounded(W, U, dead, block=128):
    rows, cols = W.shape; W = W.clone(); W[:, dead] = 0; Q = torch.zeros(rows, cols, dtype=torch.uint8, device=W.device); D = torch.zeros(rows, cols // 32, device=W.device)
    for i1 in range(0, cols, block):
        i2 = i1 + block; W1 = W[:, i1:i2].clone(); E = torch.zeros_like(W1); H = U[i1:i2, i1:i2]
        for i in range(W1.shape[1]):
            if i % 32 == 0: d = scale(W1[:, i:i + 32]); D[:, (i1 + i) // 32] = d
            w = W1[:, i]; q = torch.clamp(torch.round(w / d), -8, 7); Q[:, i1 + i] = (q + 8).to(torch.uint8); e = (w - q * d) / H[i, i]; W1[:, i:] -= e[:, None] * H[i, i:]; E[:, i] = e
        W[:, i2:] -= E @ U[i1:i2, i2:]
    q = Q.view(rows, -1, 32); return (q[..., :16] | (q[..., 16:] << 4)).view(rows, -1), D
def round_all():
    groups = {}
    for n in json.load(open(os.path.dirname(__import__('dory_ref').DIR + '/') + '/model.safetensors.index.json'))['weight_map']:
        n = n.removesuffix('.weight')
        if wanted(n) and os.path.exists(f'gptq/h/{key(n)}.npy') and not n.endswith(('norm', 'conv1d', 'A_log', 'dt_bias', '.bias')): groups.setdefault(key(n), []).append(n)
    for j, (k, names) in enumerate(groups.items()):
        t = time.time(); names = [n for n in names if not os.path.exists(f'gptq/q/{n}.npz')]
        if not names: continue
        H = torch.from_numpy(np.load(f'gptq/h/{k}.npy')).cuda(); U, dead, damp = inverse(H.clone()); info = []
        for n in names:
            W = g.raw(n + '.weight').cpu(); P, S = [], []; e = 0.
            for w in W.split(16384): w = w.cuda(); p, d = rounded(w, U, dead); x = torch.cat([p.view(len(w), -1, 16) & 15, p.view(len(w), -1, 16) >> 4], 2).float() - 8; r = (x * d.half().float()[..., None]).view_as(w) - w; e += ((r @ H) * r).sum().item(); P.append(p.cpu()); S.append(d.half().cpu())
            np.savez(f'gptq/q/{n}.npz', packed=torch.cat(P).numpy(), d16=torch.cat(S).numpy()); info.append(f'{n.split(".")[-1]} {e:.3g}')
        print(f'{j + 1}/{len(groups)} {k} damp {damp} {time.time() - t:.0f}s', *info, flush=True); del H, U
if sys.argv[1] == 'hessians': hessians(list(map(int, sys.argv[2:])))
else: round_all()
