"""chat/tokenizer.c against Hugging Face's tokenizers, for Dory and (long pieces) Qwen. usage: test_tokenizer.py MODEL_DIR TOKENIZER_BIN WORKDIR [QWEN_TOKENIZER_BIN]"""
import ctypes, random, subprocess, sys, unicodedata
from pathlib import Path
from tokenizers import Tokenizer
R = Path(__file__).resolve().parents[2]; W = Path(sys.argv[3]); so = W / 'tok.so'; subprocess.run(['gcc', '-O2', '-shared', '-fPIC', '-Wall', R / 'engine/chat/tokenizer.c', '-o', so], check=True); L = ctypes.CDLL(str(so))
def load(path, tekken):
    d = Path(path).read_bytes(); t = ctypes.create_string_buffer(256); load.keep = getattr(load, 'keep', []) + [d, t]; assert L.tok_load(t, d, ctypes.c_size_t(len(d))) == 0; assert not tekken or L.tok_tekken(t) == 0; return t
def enc(t, s): b = s.encode(); o = (ctypes.c_uint32 * (len(b) + 1))(); return list(o[:L.tok_encode(t, b, o, len(b) + 1)])
hf, t = Tokenizer.from_file(sys.argv[1] + '/tokenizer.json'), load(sys.argv[2], 1); added = [a.content for a in hf.get_added_tokens_decoder().values()]; random.seed(7)
texts = [p.read_text(errors='ignore') for d in ('engine', 'native-app', 'docs') for p in sorted((R / d).rglob('*')) if p.suffix in ('.c', '.h', '.py', '.md', '.cl', '.cpp', '.hpp', '.txt') and p.stat().st_size < 200000]
texts += ['HTTPServer iPhone XMLHttpRequest ABC abc', 'a/b//c\n/x ./y', '  \n \n\n  x   ', 'مرحبا بالعالم', '日本語の文章' * 300, 'ǅ ʰa ÀÉÎ çe\u0301', '½ ⅷ ٣٤ 12345', '👩‍👩‍👧‍👦 ok', '=' * 3000, 'नमस्ते दुनिया', '\u00a0\u2003x', '\r\n\r\n', "it's DON'T", 'x' * 2000]
pool = [c for c in map(chr, range(9, 0x3100)) if unicodedata.category(c) not in ('Cn', 'Cs', 'Cc') or c in '\n\r\t']; texts += [''.join(random.choices('aAbB1 .\n/' + 'éÉ日ा', k=random.randint(1, 40))) for _ in range(20000)] + [''.join(random.choices(pool, k=20)) for _ in range(20000)]
bad = []; n = 0
for s in texts:
    if '\0' in s or any(a in s for a in added): continue
    n += 1; a, b = enc(t, s), hf.encode(s, add_special_tokens=False).ids
    if a != b: bad.append((s, a, b))
print(f'Dory: {n} texts, {len(bad)} different', [(s[:60], a[:8], b[:8]) for s, a, b in bad[:4]])
if len(sys.argv) > 4:
    q = load(sys.argv[4], 0); piece = ctypes.c_char_p(); L.tok_piece.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    def dec(ids):
        o = b''
        for i in ids: p = ctypes.c_void_p(); k = L.tok_piece(q, i, ctypes.byref(p)); o += ctypes.string_at(p, k)
        return o
    for s in ('日本語の文章' * 300, '=' * 3000, 'word ' * 50 + 'x' * 9000 + ' end'): ok = dec(enc(q, s)) == s.encode(); print('Qwen long piece kept whole:', ok); bad += [] if ok else [s]
sys.exit(bool(bad))
