"""tokenizer.json of Dory 2.0 -> tokenizer.bin ("PTOK", chat/tokenizer.c). Added tokens become control tokens with their text.
usage: dory_tokenizer.py MODEL_DIR OUT_FILE"""
import json, struct, sys
from pathlib import Path
def build(src):
    t = json.loads((Path(src) / 'tokenizer.json').read_text()); v = t['model']['vocab']; added = {a['id']: a['content'] for a in t['added_tokens']}
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]; extra = [b for b in range(256) if b not in bs]; ch = {chr(b): b for b in bs}; ch.update({chr(256 + i): b for i, b in enumerate(extra)}); inv = {b: c for c, b in ch.items()}
    n = max(max(v.values()), max(added)) + 1; names = [None] * n
    for s, i in v.items(): names[i] = s
    o = [b'PTOK', struct.pack('<II', n, len(t['model']['merges'])), struct.pack('<256I', *(v[inv[b]] for b in range(256)))]
    for i, s in enumerate(names):
        raw = added[i].encode() if i in added else bytes(ch[c] for c in s) if s else b''; o.append(struct.pack('<BH', i in added or not raw, len(raw)) + raw)
    for m in t['model']['merges']: a, b = m if isinstance(m, list) else m.split(' '); o.append(struct.pack('<III', v[a], v[b], v[a + b]))
    return b''.join(o)
if __name__ == '__main__': Path(sys.argv[2]).write_bytes(build(sys.argv[1]))
