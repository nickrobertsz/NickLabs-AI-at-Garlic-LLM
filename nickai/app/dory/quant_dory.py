"""Where the 4-bit loss comes from: the float reference against itself with the converted file's matrices, all of them or
without one group. Mean KL over every position of a mixed text; also saves the Q4 reference's last logits for the engine test.
usage: quant_dory.py DIR_OF_dory_ref.py CONVERTED_DIR [K ...]"""
import mmap, struct, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, sys.argv[1]); from dory_ref import Dory, DIR
D = Path(sys.argv[2]); idx = (D / 'model.idx').read_bytes(); n, = struct.unpack_from('<I', idx, 188); recs = [struct.unpack_from('<QQIIQI', idx, 224 + 36 * i) for i in range(n)]
f = open(D / 'dory2-q4.bin', 'rb'); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def mat(i):
    off, size, r, c, sc, fmt = recs[i]; assert fmt == 3; nb = c // 32
    q = np.frombuffer(mm, np.uint8, sc, off).reshape(r // 64, nb, 64, 16).transpose(0, 2, 1, 3).reshape(r, nb, 16); s = np.frombuffer(mm, '<f2', (size - sc) // 2, off + sc).reshape(r // 64, nb, 64).transpose(0, 2, 1).reshape(r, nb, 1)
    return torch.from_numpy(((np.concatenate([q & 15, q >> 4], 2).astype(np.float32) - 8) * s.astype(np.float32)).reshape(r, c))
class Q(Dory):
    def __init__(s, keep=()):
        super().__init__(); s.fl, s.keep, m, b = s.raw, keep, {}, 2; s.raw = s.look
        m['model.embed_tokens'] = (0, 0, None, 'embed')
        for i, t in enumerate(s.c['layer_types']):
            p = f'model.layers.{i}.mixer.'
            if t == 'linear_attention':
                o = 0
                for k, r in (('v', 9216), ('k', 1536), ('q', 512), ('z', 3072), ('b', 288), ('a', 96)): m[p + k + '_proj'] = (b + 1, o, r, 'gdp'); o += r
                m[p + 'out_proj'] = (b + 6, 0, None, 'gdp'); b += 7
            elif t == 'full_attention': m.update({p + 'q_proj': (b + 1, 0, 3072, 'attn'), p + 'k_proj': (b + 1, 3072, 1024, 'attn'), p + 'v_proj': (b + 1, 4096, 1024, 'attn'), p + 'o_proj': (b + 2, 0, None, 'attn')}); b += 3
            else: m.update({p + 'up_proj': (b + 1, 0, None, 'mlp'), p + 'down_proj': (b + 2, 0, None, 'mlp')}); b += 3
            if i >= 14: q = f'model.layers.{i}.loop_conditioning.'; m[q + 'down_proj'] = (b, 0, None, 'adapter'); m[q + 'up_proj'] = (b + 1, 0, None, 'adapter'); b += 3
        m['model.state_update.proj'] = (b + 1, 0, None, 'update'); m['lm_head'] = (b + 4, 0, None, 'head'); assert b + 5 == n; s.m = m
    def look(s, name):
        k = name.removesuffix('.weight')
        if not name.endswith('.weight') or k not in s.m or s.m[k][3] in s.keep: return s.fl(name)
        i, o, r, _ = s.m[k]; w = mat(i); return w[o:o + r] if r else w
if __name__ == '__main__':
    from tokenizers import Tokenizer
    text = 'The quick brown fox jumps over the lazy dog. Paris is the capital of France.\ndef mean(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total / len(xs)\n\nTo solve 3x + 5 = 20, subtract 5 from both sides to get 3x = 15, then divide by 3, so x = 5. El tren llega a las ocho y media, y despues salimos a cenar con unos amigos.'
    ids = torch.tensor(Tokenizer.from_file(DIR + '/tokenizer.json').encode(text).ids); print(len(ids), 'tokens')
    for K in map(int, sys.argv[3:] or ['1', '2', '4']):
        want = Dory().forward(ids, K).log_softmax(-1); p = want.exp()
        for name, keep in (('all matrices 4-bit', ()), ('head in float', ('head',)), ('adapters + update in float', ('adapter', 'update')), ('GDP in float', ('gdp',)), ('MLP in float', ('mlp',)), ('attention in float', ('attn',))):
            got = Q(keep).forward(ids, K).log_softmax(-1); kl = (p * (want - got)).sum(-1); print(f'K{K} {name:28} mean KL {kl.mean():.4f} median {kl.median():.4f} worst {kl.max():.3f} same top token {(got.argmax(-1) == want.argmax(-1)).float().mean():.1%}', flush=True)
