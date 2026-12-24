"""27B text decoder layout, streaming quantization and stage-compatible bundle."""
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import shutil

import numpy as np

from .dense_source import tokenizer
from .q3 import interleave_q3, quantize_q3
from .q4 import interleave_q4, quantize_q4
from .qwen35 import model_idx, sha
from .sources import PREFIX, Safetensors

NAME = 'qwen3.5-27b-mix'


def supported(c):
    expected = dict(hidden_size=5120, intermediate_size=17408, num_hidden_layers=64, head_dim=256,
                    num_attention_heads=24, num_key_value_heads=4, linear_conv_kernel_dim=4,
                    linear_num_key_heads=16, linear_num_value_heads=48, linear_key_head_dim=128,
                    linear_value_head_dim=128, vocab_size=248320)
    return (all(c.get(k) == v for k, v in expected.items()) and len(c.get('layer_types', [])) == 64
            and c.get('rope_parameters', {}).get('partial_rotary_factor') == 0.25)


def layout(c):
    """Global tensor records and the source row spans composing each matrix."""
    h, m, v = (c[k] for k in ('hidden_size', 'intermediate_size', 'vocab_size'))
    nq = c['num_attention_heads'] * c['head_dim']
    nk = c['num_key_value_heads'] * c['head_dim']
    vh = c['linear_num_value_heads']
    kd, vd = c['linear_num_key_heads'] * c['linear_key_head_dim'], vh * c['linear_value_head_dim']
    tensors, spans = {}, {}
    offset = 0

    def add(key, fmt, rows, cols, pieces):
        nonlocal offset
        offset = (offset + 255) & ~255
        size = rows * cols * {'f32': 64, 'q4i': 9, 'q3i': 7, 'q4row': 9}[fmt] // 16
        scales = 0 if fmt == 'f32' else cols // 2 if fmt == 'q4row' else rows * cols * (3 if fmt == 'q3i' else 4) // 8
        tensors[key] = dict(offset=offset, size=size, rows=rows, cols=cols, scales=scales, fmt=fmt)
        for name, src, dst, count in pieces:
            spans.setdefault(name, []).append((key, src, dst, count))
        offset += size

    def norm(key, name, length):
        add(key, 'f32', 1, length, [(name, 0, 0, 1)])

    norm('final_norm', PREFIX + 'norm.weight', h)
    for i, kind in enumerate(c['layer_types']):
        key, p = f'{i}.', f'{PREFIX}layers.{i}.'
        norm(key+'attn_norm', p+'input_layernorm.weight', h)
        norm(key+'mlp_norm', p+'post_attention_layernorm.weight', h)
        if kind == 'full_attention':
            a = p+'self_attn.'
            hd = c['head_dim']
            norm(key+'q_norm', a+'q_norm.weight', hd)
            norm(key+'k_norm', a+'k_norm.weight', hd)
            qg = [(a+'q_proj.weight', (2*j+g)*hd, j*hd+g*(nq+2*nk), hd)
                  for j in range(c['num_attention_heads']) for g in range(2)]
            add(key+'wqkv', 'q4i', 2*(nq+nk), h, qg+[(a+'k_proj.weight', 0, nq, nk),
                                                       (a+'v_proj.weight', 0, nq+nk, nk)])
            add(key+'wo', 'q4i', h, nq, [(a+'o_proj.weight', 0, 0, h)])
        elif kind == 'linear_attention':
            a = p+'linear_attn.'
            conv = 2*kd+vd
            # The projected b/a vectors are adjacent. Pad only after a.
            add(key+'w_in', 'q4i', (conv+vd+2*vh+63)//64*64, h, [
                (a+'in_proj_qkv.weight', 0, 0, conv), (a+'in_proj_z.weight', 0, conv, vd),
                (a+'in_proj_b.weight', 0, conv+vd, vh), (a+'in_proj_a.weight', 0, conv+vd+vh, vh)])
            norm(key+'conv', a+'conv1d.weight', conv*4)
            norm(key+'A', a+'A_log', vh)
            norm(key+'dt_bias', a+'dt_bias', vh)
            norm(key+'gnorm', a+'norm.weight', c['linear_value_head_dim'])
            add(key+'wout', 'q4i', h, vd, [(a+'out_proj.weight', 0, 0, h)])
        else:
            raise ValueError(f'unknown layer type {kind}')
        add(key+'wgu', 'q3i', 2*m, h, [(p+'mlp.gate_proj.weight', 0, 0, m),
                                          (p+'mlp.up_proj.weight', 0, m, m)])
        add(key+'wdown', 'q4i', h, m, [(p+'mlp.down_proj.weight', 0, 0, h)])
    add('lm_head', 'q4i', v, h, [('lm_head.weight', 0, 0, v)])
    gpu_size = (offset+255) & ~255
    add('embed', 'q4row', v, h, [(PREFIX+'embed_tokens.weight', 0, 0, v)])
    return dict(config=c, tensors=tensors, gpu_size=gpu_size, size=offset), spans


def write_tensor(out, reader, name, spans, records):
    def write(offset, data):
        out.seek(offset)
        out.write(data)

    for key, src, dst, count in spans:
        rec = records[key]
        off, cols, fmt = rec['offset'], rec['cols'], rec['fmt']
        if fmt == 'f32':
            w = reader.get(name).reshape(-1)
            if w.size != cols:
                raise ValueError(f'{name}: unexpected vector size')
            if key.endswith(('attn_norm', 'mlp_norm', 'q_norm', 'k_norm', 'final_norm')):
                w = 1 + w
            if key.endswith('.A'):
                w = -np.exp(w)
            write(off, w.astype('<f4').tobytes())
            continue
        expected_rows = sum(span[3] for span in spans)
        if reader.shape(name) != [expected_rows, cols]:
            raise ValueError(f'{name}: expected a {expected_rows} by {cols} matrix')
        for start in range(0, count, 512):
            end = min(count, start+512)
            row = dst+start
            w = reader.get(name, src+start, src+end)
            if fmt == 'q4row':
                p, d = quantize_q4(w)
                write(off+row*(cols*9//16), np.concatenate([p, d.view(np.uint8)], axis=1).tobytes())
                continue
            three = fmt == 'q3i'
            weight_bytes = cols*(3 if three else 4)//8
            quant, interleave = (quantize_q3, interleave_q3) if three else (quantize_q4, interleave_q4)
            if row % 64 or len(w) % 64:
                # Two 48-row b/a vectors share a tile. Scatter these few rows
                # by block, preserving the other vector even across shards.
                p, d = quant(w)
                for base, rows, width in ((off, p, 16), (off+rec['scales'], d.view(np.uint8), 2)):
                    blocks = cols//32
                    for tile in range(row//64, (row+len(w)+63)//64):
                        addr = base + tile*64*blocks*width
                        out.seek(addr)
                        data = np.frombuffer(bytearray(out.read(64*blocks*width)), np.uint8).reshape(blocks, 64, width)
                        lo, hi = max(tile*64, row), min((tile+1)*64, row+len(w))
                        data[:, lo-tile*64:hi-tile*64] = rows[lo-row:hi-row].reshape(-1, blocks, width).transpose(1, 0, 2)
                        write(addr, data.tobytes())
            else:
                weights, scales = interleave(*quant(w))
                write(off+row*weight_bytes, weights)
                write(off+rec['scales']+row*(cols//16), scales)


def write_shards(out, source, meta, spans, open_shard, progress, cancelled, reference=None,
                 completed=(), commit=lambda name: None):
    files = defaultdict(list)
    for name in spans:
        files[source.wmap[name]].append(name)
    for i, (filename, names) in enumerate(sorted(files.items())):
        if filename in completed:
            continue
        if Path(filename).name != filename or not filename.endswith('.safetensors'):
            raise ValueError('invalid shard filename')
        progress(filename, i / len(files))
        with open_shard(filename) as path:
            reader = Safetensors(path)
            try:
                for name in names:
                    if cancelled():
                        raise InterruptedError('cancelled')
                    write_tensor(out, reader, name, spans[name], meta['tensors'])
                    if reference and name.startswith((PREFIX+'layers.0.', PREFIX+'layers.3.')):
                        reference.mkdir(parents=True, exist_ok=True)
                        np.save(reference/(name+'.npy'), reader.get(name))
                commit(filename)
            finally:
                reader.mm.close()
                reader.f.close()


def finish(bundle, src, meta, kernels, provenance):
    weights = NAME+'.bin'
    (bundle/'model.idx').write_bytes(model_idx(meta, NAME))
    shutil.copyfile(kernels, bundle/'kernels.bin')
    tok, ids = tokenizer(src)
    if ids.get('<|im_start|>') != 248045 or ids.get('<|im_end|>') != 248046:
        raise ValueError('unexpected hybrid tokenizer special IDs')
    (bundle/'tokenizer.bin').write_bytes(tok)
    files = {name: dict(bytes=(bundle/name).stat().st_size, sha256=sha(bundle/name))
             for name in (weights, 'model.idx', 'kernels.bin', 'tokenizer.bin')}
    manifest = dict(version=1, name='Qwen3.5-27B', architecture='qwen3.5-27b', weights=weights,
                    quantization='q4i/q3i', context_length=16384, mtp=False,
                    template='garlic-qwen35-no-thinking-v1', source=provenance, files=files)
    (bundle/'bundle.json').write_text(json.dumps(manifest, sort_keys=True, indent=2)+'\n')
    trust = {name if name != weights else 'weights': info['sha256'] for name, info in files.items()}
    return dict(name=manifest['name'], weights_bytes=files[weights]['bytes'], trust=trust)


def build_bundle(src, dest, assets, progress, cancelled):
    """Hub import from a local HF snapshot. The caller publishes the completed directory."""
    if src.kind != 'hf' or not supported(src.cfg):
        raise ValueError('expected Qwen3.5-27B HF safetensors')
    meta, spans = layout(src.cfg)
    dest.mkdir()
    with (dest/(NAME+'.bin')).open('w+b') as out:
        out.truncate(meta['size'])
        write_shards(out, src, meta, spans, lambda n: nullcontext(src.dir/n), progress, cancelled)
    return finish(dest, src, meta, assets/'hybrid_gqa.bin', src.label())
