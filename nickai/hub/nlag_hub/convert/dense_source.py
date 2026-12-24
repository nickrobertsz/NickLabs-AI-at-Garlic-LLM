"""HF view of llama.cpp's dense decoder tensors and byte-level BPE vocabularies."""

import json
import struct

import numpy as np


def gguf_config(src, arch):
    def field(name, default=None):
        return src.meta.get(f'{arch}.{name}', default)

    heads = int(field('attention.head_count'))
    hidden = int(field('embedding_length'))
    dim = int(field('attention.key_length', hidden // heads))
    if int(field('rope.dimension_count', dim)) != dim or int(field('attention.value_length', dim)) != dim:
        raise ValueError('partial rotary or unequal key/value dimensions')
    scaling = {'rope_type': field('rope.scaling.type', 'default'), 'factor': field('rope.scaling.factor', 1)}
    original = field('rope.scaling.original_context_length')
    if 'rope_freqs.weight' in src.tensors:
        scaling = {'rope_type': 'explicit', 'divisors': src._raw('rope_freqs.weight').tolist()}
    if original:
        scaling['original_max_position_embeddings'] = int(original)
    fields = src.reader.fields
    eos = int(fields['tokenizer.ggml.eos_token_id'].contents())
    return dict(
        model_type=arch,
        hidden_size=hidden,
        head_dim=dim,
        num_attention_heads=heads,
        num_key_value_heads=int(field('attention.head_count_kv', heads)),
        vocab_size=int(src.tensors['token_embd.weight'].shape[1]),
        num_hidden_layers=int(field('block_count')),
        rms_norm_eps=float(field('attention.layer_norm_rms_epsilon')),
        intermediate_size=int(field('feed_forward_length')),
        tie_word_embeddings='output.weight' not in src.tensors,
        attention_bias='blk.0.attn_q.bias' in src.tensors,
        eos_token_id=eos,
        rope_theta=float(field('rope.freq_base', 10000)),
        rope_scaling=scaling,
        max_position_embeddings=int(field('context_length')),
        sliding_window=field('attention.sliding_window'),
    )


GLOBAL = {
    'model.embed_tokens.weight': 'token_embd.weight',
    'model.norm.weight': 'output_norm.weight',
    'lm_head.weight': 'output.weight',
}
LAYER = {
    'input_layernorm': 'attn_norm',
    'post_attention_layernorm': 'ffn_norm',
    'self_attn.q_norm': 'attn_q_norm',
    'self_attn.k_norm': 'attn_k_norm',
    'self_attn.q_proj': 'attn_q',
    'self_attn.k_proj': 'attn_k',
    'self_attn.v_proj': 'attn_v',
    'self_attn.o_proj': 'attn_output',
    'mlp.gate_proj': 'ffn_gate',
    'mlp.up_proj': 'ffn_up',
    'mlp.down_proj': 'ffn_down',
}


def gguf_tensor(src, name):
    key = GLOBAL.get(name)
    permute = False
    if key is None:
        layer, tail = name.removeprefix('model.layers.').split('.', 1)
        stem, kind = tail.rsplit('.', 1)
        key = f'blk.{int(layer)}.{LAYER[stem]}.{kind}'
        permute = src.cfg['model_type'] == 'llama' and stem in ('self_attn.q_proj', 'self_attn.k_proj')
    shape = tuple(map(int, src.tensors[key].shape[::-1]))

    def get(start=None, end=None):
        if not permute:
            return src._raw(key, start, end)
        # llama.cpp interleaves the two rotate-half components of each Q and K head.
        dim = src.cfg['head_dim']
        lo, hi = (0, shape[0]) if start is None else (start, end)
        first, last = lo // dim * dim, (hi + dim - 1) // dim * dim
        raw = src._raw(key, first, last) if len(shape) == 2 else src._raw(key)[first:last]
        heads = raw.reshape(-1, dim // 2, 2, *shape[1:]).swapaxes(1, 2)
        return heads.reshape(raw.shape)[lo - first : hi - first]

    return get, lambda: shape


def tokenizer(src):
    if src.kind == 'hf':
        tj = json.loads((src.dir / 'tokenizer.json').read_text())
        vocab, merges = tj['model']['vocab'], tj['model']['merges']
        specials = {a['id']: a['content'] for a in tj['added_tokens']}
    else:
        fields = src.reader.fields
        tokens = fields['tokenizer.ggml.tokens'].contents()
        vocab = {tok: i for i, tok in enumerate(tokens)}
        kinds = fields['tokenizer.ggml.token_type'].contents()
        specials = {i: tok for i, (tok, kind) in enumerate(zip(tokens, kinds)) if kind != 1}
        merges = fields['tokenizer.ggml.merges'].contents()
    # GPT-2 byte-to-Unicode alphabet used by all supported BPEs.
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    rest = sorted(set(range(256)) - set(direct))
    dec = dict(zip(map(chr, direct + list(range(256, 256 + len(rest)))), direct + rest))
    ids = {**vocab, **{s: i for i, s in specials.items()}}
    n = max(ids.values()) + 1
    if n > src.cfg['vocab_size']:
        raise ValueError('tokenizer IDs exceed embedding vocabulary')
    raw = [b''] * n
    for token, i in vocab.items():
        if i not in specials:
            raw[i] = bytes(dec[ch] for ch in token)
    for i, token in specials.items():
        raw[i] = token.encode()
    data = bytearray(struct.pack('<4sII', b'PTOK', n, len(merges)))
    byte_ids = [0] * 256
    for ch, b in dec.items():
        byte_ids[b] = vocab[ch]
    data.extend(struct.pack('<256I', *byte_ids))
    for i, token in enumerate(raw):
        data.extend(struct.pack('<BH', i in specials, len(token)))
        data.extend(token)
    for merge in merges:
        a, b = merge.split(' ') if isinstance(merge, str) else merge
        data.extend(struct.pack('<3I', vocab[a], vocab[b], vocab[a + b]))
    return data, ids
