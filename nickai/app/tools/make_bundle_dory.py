#!/usr/bin/env python3
"""Complete a Dory 2.0 bundle folder (engine/pc/convert_dory.py + dory_tokenizer.py output and kernels.bin) with bundle.json
and print its trust record. usage: make_bundle_dory.py DIR [--trusted-out FILE]"""
import hashlib, json, pathlib, sys
def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
d = pathlib.Path(sys.argv[1]); w = 'dory2-q4.bin'; names = ['model.idx', 'kernels.bin', 'tokenizer.bin', w]; idx = (d / 'model.idx').read_bytes()
if idx[:4] != b'PMDY' or idx[52:180].split(b'\0')[0].rsplit(b'/', 1)[-1] != w.encode(): sys.exit('model.idx does not belong to ' + w)
files = {n: {'bytes': (d / n).stat().st_size, 'sha256': sha(d / n)} for n in names}
m = {'version': 1, 'architecture': 'dory2-4b', 'name': 'dory2-4b-garlic', 'context_length': int.from_bytes(idx[32:36], 'little'), 'weights': w, 'files': files, 'template': 'dory2', 'quantization': 'q4i', 'mtp': False}
(d / 'bundle.json').write_text(json.dumps(m, sort_keys=True, indent=2) + '\n')
trust = {**{n: files[n]['sha256'] for n in names[:3]}, 'weights': files[w]['sha256']}; print(json.dumps(trust, indent=1))
if '--trusted-out' in sys.argv: pathlib.Path(sys.argv[sys.argv.index('--trusted-out') + 1]).write_text(json.dumps([trust], indent=1) + '\n')
