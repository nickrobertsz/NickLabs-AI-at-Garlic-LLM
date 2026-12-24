"""PMD1 dense decoder converter. Both sources expose Hugging Face names and row order."""

import json
import math
from pathlib import Path
import shutil
import struct

import numpy as np

from .. import stage_plan
from .dense_source import tokenizer
from . import q34
from .qwen35 import sha

ARCH = {'qwen2': 1, 'qwen3': 2, 'llama': 3}
ARENA = 4448 << 20
HEADER = struct.Struct('<4s10I2f128sQI')
EXT = struct.Struct('<4I3fI')
RECORD = struct.Struct('<QQIIQI')
ROPE = {'default': 0, 'none': 0, 'linear': 1, 'llama3': 2, 'explicit': 3}
# Weight formats per matrix role (PM C09-Q34). 'q8': E1 int8 blocks everywhere. 'q4': q4i everywhere. 'q34': the
# Qwen3.5-9B recipe (q3i MLP gate/up, q4i elsewhere). 'q3': q3i for every layer matrix, q4i embedding / head.
QUANTS = {
    'q8': dict(embed=q34.FMT_Q8B, attn=q34.FMT_Q8B, gate_up=q34.FMT_Q8B, down=q34.FMT_Q8B, head=q34.FMT_Q8B),
    'q4': dict(embed=q34.FMT_Q4I, attn=q34.FMT_Q4I, gate_up=q34.FMT_Q4I, down=q34.FMT_Q4I, head=q34.FMT_Q4I),
    'q34': dict(embed=q34.FMT_Q4I, attn=q34.FMT_Q4I, gate_up=q34.FMT_Q3I, down=q34.FMT_Q4I, head=q34.FMT_Q4I),
    'q3': dict(embed=q34.FMT_Q4I, attn=q34.FMT_Q4I, gate_up=q34.FMT_Q3I, down=q34.FMT_Q3I, head=q34.FMT_Q4I),
}


def dimensions(c):
    h, m = c['hidden_size'], c['intermediate_size']
    q, k = c['num_attention_heads'], c['num_key_value_heads']
    d = c.get('head_dim', h // q if q else 0)
    return h, m, q, k, d, c['num_hidden_layers'], c['vocab_size']


def model_shape(c, kv_precision, quant='q8'):
    arch = c['model_type']
    h, m, q, k, d, layers, v = dimensions(c)
    if arch not in ARCH or min(h, m, q, k, layers, v) <= 0 or d not in (64, 128, 256) or q % k or q // k > 8:
        raise ValueError('unsupported dense architecture, head dimension or GQA ratio')
    if (
        h % 32
        or m % 32
        or h > 65536
        or m > 262144
        or q > 512
        or layers > 128
        or v > 1 << 20
        or c.get('hidden_act', 'silu') != 'silu'
        or c.get('mlp_bias')
    ):
        raise ValueError('unsupported dense decoder dimensions, activation or context')
    if not math.isfinite(c['rms_norm_eps']) or c['rms_norm_eps'] <= 0:
        raise ValueError('invalid RMSNorm epsilon')
    if kv_precision not in ('fp16', 'int8'):
        raise ValueError('dense kv_precision must be fp16 or int8')
    window = c.get('sliding_window') if c.get('use_sliding_window', True) else None
    windows = ()
    if window:
        if type(window) is not int or not 0 < window <= 0xffffffff:
            raise ValueError('invalid attention window')
        types = c.get('layer_types')
        if types is None:
            first_local = c.get('max_window_layers', 0)
            types = ['sliding_attention' if i >= first_local else 'full_attention' for i in range(layers)]
        if len(types) != layers or set(types) - {'full_attention', 'sliding_attention'}:
            raise ValueError('unsupported dense attention layer types')
        windows = tuple(window if t == 'sliding_attention' else 0 for t in types)
    trained, ceiling = context_range(c)
    return stage_plan.Model(layers, h, m, q, v, arch, head_dim=d, kv_heads=k,
                            tied=c.get('tie_word_embeddings', False),
                            attention_bias=c.get('attention_bias', arch == 'qwen2'),
                            kv_precision=kv_precision, original_context=trained, rope_limit=ceiling,
                            windows=windows if any(windows) else (), quant=quant)


def context_range(c):
    declared = c.get('max_position_embeddings')
    if type(declared) is not int or declared < 1:
        raise ValueError('positive max_position_embeddings required for dense context')
    rp = c.get('rope_parameters') or c.get('rope_scaling') or {}
    scaled = rp.get('rope_type', rp.get('type', 'default')) not in ('none', 'default')
    trained = rp.get('original_max_position_embeddings', declared) if scaled else declared
    limit = declared
    # Some linear configs specify the original length and a multiplier. A config
    # that already declares its extended length must never be multiplied twice.
    if rp.get('rope_type', rp.get('type')) == 'linear' and rp.get('original_max_position_embeddings') == declared:
        limit = int(declared * float(rp.get('factor', 1)))
    if not 0 < trained or not 0 < limit <= 0xffffffff:
        raise ValueError('invalid dense RoPE context range')
    return trained, limit


def check_fit(c, *, pipeline=False, kv_precision='fp16', quant='q8'):
    """Return resident weight bytes or explain the minimum viable partition."""
    if quant not in QUANTS:
        raise ValueError(f'unknown quantization {quant!r}')
    shape = model_shape(c, kv_precision, quant)
    if shape.required(0, shape.layers, 1) > ARENA:
        ranges = stage_plan.plan(shape, 1)
        if not pipeline:
            raise ValueError(f'weights and workspace exceed the 4448 MiB arena. '
                             f'A whole-layer pipeline would need an estimated {len(ranges)} consoles.')
    return shape.weight_bytes(0, shape.layers)


def rope_config(c, dim):
    rp = c.get('rope_parameters') or c.get('rope_scaling') or {}
    if rp.get('partial_rotary_factor', 1.0) != 1.0:
        raise ValueError('partial rotary dimensions are unsupported for dense models')
    kind = rp.get('rope_type', rp.get('type', 'default'))
    if kind not in ROPE:
        raise ValueError(f'unsupported RoPE scaling {kind!r}')
    factor, low, high = (
        float(rp.get(k, default))
        for k, default in [('factor', 1), ('low_freq_factor', 1), ('high_freq_factor', 4)]
    )
    original = int(rp.get('original_max_position_embeddings', 0))
    theta = float(rp.get('rope_theta', c.get('rope_theta', 10000)))
    if not all(map(math.isfinite, (theta, factor, low, high))) or min(theta, factor) <= 0:
        raise ValueError('invalid RoPE parameters')
    if kind == 'llama3' and (original <= 0 or not 0 < low < high):
        raise ValueError('invalid Llama 3 frequency range')
    extra = np.array(rp.get('divisors', []), dtype='<f4')
    if kind == 'explicit' and (
        extra.shape != (dim // 2,) or not np.isfinite(extra).all() or np.any(extra <= 0)
    ):
        raise ValueError('invalid GGUF RoPE frequency vector')
    return theta, (ROPE[kind], original, factor, low, high), extra.tobytes() if kind == 'explicit' else b''


def build_bundle(src, out, name, assets, progress=lambda *_: None, cancelled=lambda: False, *,
                 pipeline=False, context=None, kv_precision='fp16', quant='q8'):
    c = src.cfg
    check_fit(c, pipeline=pipeline, kv_precision=kv_precision, quant=quant)
    fm = QUANTS[quant]
    shape = model_shape(c, kv_precision, quant)
    if context is not None and (type(context) is not int or context <= 0):
        raise ValueError('context cap must be a positive integer')
    ceiling = min(shape.limit, context or shape.limit)
    full_max = stage_plan.max_context(shape, 0, shape.layers, ARENA)
    # A pipeline-only source stores its ceiling until a placement chooses a stride.
    selected = min(ceiling, full_max) if full_max else ceiling
    h, m, q, k, d, layers, vocab_size = dimensions(c)
    arch = c['model_type']
    norm = arch == 'qwen3'
    bias = c.get('attention_bias', arch == 'qwen2')
    untied = not c.get('tie_word_embeddings', False)
    theta, scaling, divisors = rope_config(c, d)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok, ids = tokenizer(src)
    (out / 'tokenizer.bin').write_bytes(tok)
    shutil.copyfile(Path(assets) / 'dense' / f'dense_ctx_{d}_{int(norm)}_{kv_precision}.bin', out / 'kernels.bin')
    records = []
    wname = f'{name}-{"q8b" if quant == "q8" else quant}.bin'
    with (out / wname).open('wb') as f:

        def align():
            f.write(bytes(-f.tell() % 256))
            return f.tell()

        def vector(names, length):
            off = align()
            for key in names:
                arr = src.get(key)
                if arr.ndim != 1:
                    raise ValueError(f'{key}: expected vector')
                f.write(arr.astype('<f4', copy=False).tobytes())
            if f.tell() - off != 4 * length:
                raise ValueError(f'vector size mismatch for {names}')
            records.append(RECORD.pack(off, length * 4, length, 0, 0, 0))

        def matrix(parts, cols, fmt=q34.FMT_Q8B):
            off = align()
            scales = bytearray()
            rows = 0
            for key, count in parts:
                if tuple(src.shape(key)) != (count, cols):
                    raise ValueError(f'{key}: expected {count} x {cols}, found {src.shape(key)}')
                if fmt != q34.FMT_Q8B and count % 64:
                    raise ValueError(f'{key}: {count} rows is not a multiple of the 64-row q4i/q3i tile')
                rows += count
                for start in range(0, count, 256):
                    if cancelled():
                        raise InterruptedError('conversion cancelled')
                    if fmt == q34.FMT_Q8B:
                        x = src.get(key, start, min(count, start + 256)).reshape(-1, 32)
                        sc = np.maximum(np.abs(x).max(axis=1) / 127, np.finfo(np.float16).tiny).astype('<f2')
                        qv = np.clip(np.rint(x / sc.astype(np.float32)[:, None]), -127, 127)
                        f.write(qv.astype('i1').tobytes())
                        scales.extend(sc.tobytes())
                    else:   # whole 64-row tiles (count and 256 are multiples of 64)
                        x = np.asarray(src.get(key, start, min(count, start + 256)), dtype=np.float32).reshape(-1, cols)
                        data, sc = (q34.q4i_chunk if fmt == q34.FMT_Q4I else q34.q3i_chunk)(x)
                        f.write(data)
                        scales.extend(sc)
            payload, size = q34.payload_bytes(fmt, rows * cols)
            if f.tell() - off != payload:
                raise ValueError('matrix payload size mismatch')
            f.write(scales)
            if f.tell() - off != size:
                raise ValueError('matrix scale size mismatch')
            records.append(RECORD.pack(off, size, rows, cols, payload, fmt))

        matrix([('model.embed_tokens.weight', vocab_size)], h, fm['embed'])
        vector(['model.norm.weight'], h)
        for i in range(layers):
            p = f'model.layers.{i}.'
            vector([p + 'input_layernorm.weight'], h)
            vector([p + 'post_attention_layernorm.weight'], h)
            for kind in ('q', 'k'):
                vector([p + f'self_attn.{kind}_norm.weight'] if norm else [], d if norm else 0)
            proj = [p + f'self_attn.{kind}_proj' for kind in 'qkv']
            matrix([(key + '.weight', n * d) for key, n in zip(proj, (q, k, k))], h, fm['attn'])
            matrix([(p + 'self_attn.o_proj.weight', h)], q * d, fm['attn'])
            matrix([(p + 'mlp.gate_proj.weight', m), (p + 'mlp.up_proj.weight', m)], h, fm['gate_up'])
            matrix([(p + 'mlp.down_proj.weight', h)], m, fm['down'])
            if bias:
                vector([key + '.bias' for key in proj], (q + 2 * k) * d)
            progress(f'converted layer {i + 1}/{layers}', (i + 1) / (layers + 1))
        if untied:
            matrix([('lm_head.weight', vocab_size)], h, fm['head'])
        size = f.tell()
    eos = c['eos_token_id']
    ends = eos if isinstance(eos, list) else [eos]
    # Distill-Llama retains the Llama EOT token while its chat template uses DeepSeek sentence markers.
    if '<｜User｜>' in ids:
        start, end = ids['<｜begin▁of▁sentence｜>'], ids['<｜end▁of▁sentence｜>']
    else:
        end = ids.get('<|im_end|>', ids.get('<|eot_id|>', ends[0]))
        start = ids.get('<|im_start|>', ids.get('<|start_header_id|>', c.get('bos_token_id', end)))
    eos2 = next(
        (
            x
            for x in [*ends, ids.get('<|end_of_text|>'), ids.get('<|endoftext|>')]
            if x is not None and x != end
        ),
        end,
    )
    path = f'/data/{wname}'.encode()
    if len(path) >= 128:
        raise ValueError('model name too long for index')
    index = HEADER.pack(
        b'PMD1',
        layers,
        h,
        m,
        q,
        k,
        d,
        vocab_size,
        selected,
        end,
        eos2,
        c['rms_norm_eps'],
        theta,
        path,
        size,
        len(records),
    )
    flags = int(untied) | int(norm) << 1 | int(bias) << 2 | 8 | int(kv_precision == 'int8') << 4
    if shape.windows:
        flags |= 32
    index += EXT.pack(ARCH[arch], flags, *scaling, start) + divisors
    if shape.windows:
        index += struct.pack(f'<{layers}I', *shape.windows)
    (out / 'model.idx').write_bytes(index + b''.join(records))
    files = {
        n: {'bytes': (out / n).stat().st_size, 'sha256': sha(out / n)}
        for n in ('model.idx', 'kernels.bin', 'tokenizer.bin', wname)
    }
    manifest = dict(
        version=1,
        architecture=arch,
        name=name,
        context_length=selected,
        context_ceiling=ceiling,
        trained_context=shape.original_context,
        rope_limit=shape.limit,
        kv_precision=kv_precision,
        weights=wname,
        files=files,
        quantization={'q8': 'q8b', 'q4': 'q4i', 'q34': 'q4i+q3i', 'q3': 'q3i+q4i'}[quant],
        mtp=False,
    )
    if '<｜User｜>' in ids:
        manifest['template'] = 'deepseek-r1'
    elif arch == 'llama':
        manifest['template'] = 'llama3'
    else:
        manifest['template'] = 'chatml'
    params = vocab_size * h * (1 + untied) + layers * (2 * (q + k) * d * h + 3 * h * m)
    manifest['parameter_size'] = f'{params / 1e9:.2f}B'
    (out / 'bundle.json').write_text(json.dumps(manifest, indent=2) + '\n')
    trust = {('weights' if n == wname else n): v['sha256'] for n, v in files.items()}
    return dict(dir=str(out), trust=trust, weights_bytes=size, name=name, files=files)
