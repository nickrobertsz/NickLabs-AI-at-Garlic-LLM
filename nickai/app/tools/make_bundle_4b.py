#!/usr/bin/env python3
"""Assemble the NickLabs AI on Garlic LLM qwen3.5-4b bundle (4 files + bundle.json) from convert_qwen35_4b.py's output.

  make_bundle_4b.py BUILD_DIR OUT_DIR [--trusted-out FILE]
BUILD_DIR holds qwen3.5-4b-q4i.bin/.json. The bundle gets:
  model.idx     regenerated from the .json with the author's exact PMQ5 layout (pc/export_chat.py::export_model_index_qwen35) and COMPARED, byte for byte,
                with the shipped sources/garlic-llm/chat/assets_4b/model.idx: any difference means the conversion is not the layout the engine expects.
  kernels.bin   sources/garlic-llm/chat/assets/kernels.bin (the 4B app's compiled GPU code)
  tokenizer.bin sources/garlic-llm/chat/assets/tokenizer.bin (Qwen3.5 tokenizer shared with the 9B)
  <weights>     qwen3.5-4b-q4i.bin (hard-linked when on the same filesystem)
The trust record (SHA-256 of the three small files + weights) is printed and optionally written as JSON for trusted-assets.json."""
import hashlib, json, os, pathlib, shutil, struct, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHAT = ROOT / 'sources/garlic-llm/chat'
WEIGHTS = 'qwen3.5-4b-q4i.bin'
QWEN35_MAX_SEQ = 8192


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def model_idx(meta, name):
    """Port of export_model_index_qwen35 (same field order and packing)."""
    c, t = meta['config'], meta['tensors']; order, mask = ['embed', 'final_norm'], 0
    for i, kind in enumerate(c['layer_types']):
        full = kind == 'full_attention'; mask |= int(full) << i
        mixer = ('q_norm', 'k_norm', 'wqkv', 'wo') if full else ('w_in', 'conv', 'A', 'dt_bias', 'gnorm', 'wout')
        order += [f'{i}.{k}' for k in ('attn_norm', 'mlp_norm', *mixer, 'wgu', 'wdown')]
    flags = 0
    if 'lm_head' in t: order.append('lm_head'); flags |= 1
    if t['embed'].get('fmt') == 'q4row': flags |= 2
    rp = c['rope_parameters']; rope_dim = int(c['head_dim'] * rp.get('partial_rotary_factor', 1.0)); path = f'/data/{name}.bin'.encode()
    head = struct.pack('<4s10I2f128sQI', b'PMQ5', c['num_hidden_layers'], c['hidden_size'], c['intermediate_size'], c['num_attention_heads'], c['num_key_value_heads'],
                       c['head_dim'], c['vocab_size'], QWEN35_MAX_SEQ, 248046, 248044, c['rms_norm_eps'], rp['rope_theta'], path, meta.get('gpu_size', meta['size']), len(order))
    head += struct.pack('<8I', c['linear_num_key_heads'], c['linear_num_value_heads'], c['linear_key_head_dim'], c['linear_value_head_dim'], rope_dim, mask, 248045, flags)
    recs = []
    for k in order:
        e = t[k]; fmt = {'q4': 2, 'q8': 1, 'q4i': 3, 'q4row': 4, 'q3i': 5}.get(e.get('fmt'), 0)
        recs.append(struct.pack('<QQIIQI', e['offset'], e['size'], e.get('rows', 0), e.get('cols', 0), e.get('scales', 0), fmt))
    return head + b''.join(recs)


def main(build, out, trusted_out=None):
    build, out = pathlib.Path(build), pathlib.Path(out)
    meta = json.loads((build / 'qwen3.5-4b-q4i.json').read_text()); idx = model_idx(meta, 'qwen3.5-4b-q4i'); shipped = (CHAT / 'assets_4b/model.idx').read_bytes()
    if idx != shipped:
        sys.exit(f'REFUSING: regenerated model.idx ({len(idx)} bytes) differs from the shipped assets_4b/model.idx ({len(shipped)} bytes): the conversion does not match the layout the engine expects')
    print('model.idx: regenerated == shipped assets_4b/model.idx (byte-identical)')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'model.idx').write_bytes(idx); shutil.copyfile(CHAT / 'assets/kernels.bin', out / 'kernels.bin'); shutil.copyfile(CHAT / 'assets/tokenizer.bin', out / 'tokenizer.bin')
    try: os.link(build / WEIGHTS, out / WEIGHTS)
    except OSError: shutil.copyfile(build / WEIGHTS, out / WEIGHTS)
    files = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(out.iterdir())}
    manifest = {'version': 1, 'architecture': 'qwen3.5-4b', 'name': 'qwen3.5-4b-garlic', 'context_length': QWEN35_MAX_SEQ, 'weights': WEIGHTS, 'files': files,
                'template': 'garlic-qwen35-no-thinking-v1', 'quantization': 'q4i', 'mtp': False}
    (out / 'bundle.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
    trust = {'model.idx': files['model.idx']['sha256'], 'kernels.bin': files['kernels.bin']['sha256'], 'tokenizer.bin': files['tokenizer.bin']['sha256'], 'weights': files[WEIGHTS]['sha256']}
    print(json.dumps(trust, indent=1)); print('bundle.json sha256', sha(out / 'bundle.json'))
    if trusted_out: pathlib.Path(trusted_out).write_text(json.dumps(trust, indent=1) + '\n')


if __name__ == '__main__':
    a = sys.argv[1:]; t = None
    if '--trusted-out' in a: i = a.index('--trusted-out'); t = a[i + 1]; del a[i:i + 2]
    main(a[0], a[1], t)
