"""NumPy causal forward pass directly from PMD1 records and Q8 block bytes.

Process a batch of known token prefixes together to amortize reading large matrices.
The causal mask and fp16 cached K/V reproduce the token-by-token dense decode math.
"""

import json
from pathlib import Path
import struct

import numpy as np


def cache_values(x, precision):
    if precision == 'fp32':
        return x
    if precision == 'fp16':
        return x.astype(np.float16).astype(np.float32)
    if precision != 'int8':
        raise ValueError(f'unknown KV precision {precision}')
    # Separate scale for every token and KV head, after rotary embedding.
    peak = np.max(np.abs(x), axis=-1, keepdims=True)
    inv = np.divide(np.float32(127), peak, out=np.zeros_like(peak), where=peak != 0)
    return np.rint(x * inv).astype(np.int8) * (peak / np.float32(127))


class DenseModel:
    def __init__(self, bundle):
        bundle = Path(bundle)
        index = (bundle / 'model.idx').read_bytes()
        (
            magic,
            self.layers,
            self.hidden,
            self.inter,
            self.heads,
            self.kv,
            self.dim,
            self.vocab,
            self.ctx,
            _,
            _,
            self.eps,
            theta,
            path,
            size,
            count,
        ) = struct.unpack_from('<4s10I2f128sQI', index)
        if magic != b'PMD1':
            raise ValueError('expected a dense index')
        _, self.flags, method, original, factor, low, high, _ = struct.unpack_from('<4I3fI', index, 192)
        offset = 224
        freq = theta ** (-np.arange(0, self.dim, 2, dtype=np.float64) / self.dim)
        if method == 1:
            freq /= factor
        elif method == 2:
            cycles = original * freq / (2 * np.pi)
            blend = np.clip((cycles - low) / (high - low), 0, 1)
            freq *= blend + (1 - blend) / factor
        elif method == 3:
            freq /= np.frombuffer(index, '<f4', self.dim // 2, offset)
            offset += 2 * self.dim
        elif method:
            raise ValueError('unsupported RoPE scaling')
        self.windows = np.zeros(self.layers, dtype=np.uint32)
        if self.flags & 32:
            self.windows = np.frombuffer(index, '<u4', self.layers, offset)
            offset += self.layers * 4
        self.freq = freq
        self.records = list(struct.iter_unpack('<QQIIQI', index[offset:]))
        self.weights = np.memmap(bundle / Path(path.rstrip(b'\0').decode()).name, mode='r', dtype='u1')
        if len(self.records) != count or len(self.weights) != size:
            raise ValueError('weight file or record count mismatch')

    def vector(self, idx):
        off, _, rows, _, _, fmt = self.records[idx]
        if fmt != 0:
            raise ValueError('expected fp32 vector')
        return np.frombuffer(self.weights, '<f4', rows, off)

    def matrix(self, idx, selected=slice(None)):
        off, _, rows, cols, scales, fmt = self.records[idx]
        if fmt in (3, 5):   # q4i / q3i (hub nlag_hub/convert/q34.py, the console's matvec_q4i / matvec_q3i layout)
            from nlag_hub.convert import q34
            if rows * cols > 1 << 26:   # large models: dequantize on demand (a 7B in fp32 would not fit in host RAM)
                return q34.dequantize(fmt, self.weights, off, scales, rows, cols)[selected]
            cache = self.__dict__.setdefault('_deq', {})
            if idx not in cache:
                cache[idx] = q34.dequantize(fmt, self.weights, off, scales, rows, cols)
            return cache[idx][selected]
        if fmt != 9:
            raise ValueError('expected Q8 block, q4i or q3i matrix')
        q = np.frombuffer(self.weights, 'i1', rows * cols, off).reshape(rows, cols // 32, 32)[selected]
        sc = np.frombuffer(self.weights, '<f2', rows * cols // 32, off + scales).reshape(rows, cols // 32)[
            selected
        ]
        return (q * sc.astype(np.float32)[..., None]).reshape(*q.shape[:-2], cols)

    def norm(self, x, idx):
        return x * (1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)) * self.vector(idx)

    def forward(self, ids, cache_roundtrip=None):
        ids = np.asarray(ids)
        batch, length = ids.shape
        if not 0 < length <= self.ctx or ids.min() < 0 or ids.max() >= self.vocab:
            raise ValueError('input outside decoder limits')
        x = self.matrix(0, ids)
        x = self.forward_layers(x, 0, self.layers, 0, None, cache_roundtrip)
        return self.logits(x)

    def forward_layers(self, x, l0, l1, pos, cache, cache_roundtrip=None):
        """Advance [l0,l1) on a batch with a common position and per-sequence KV."""
        if cache_roundtrip is None:

            def cache_roundtrip(x):
                return cache_values(x, 'int8' if self.flags & 16 else 'fp16')

        batch, length, _ = x.shape
        if not 0 <= l0 < l1 <= self.layers or not 0 <= pos <= self.ctx - length:
            raise ValueError('invalid layer range or position')
        positions = np.arange(pos, pos + length)
        angles = positions[:, None] * self.freq
        cos, sin = (fn(angles).astype(np.float32)[:, None] for fn in (np.cos, np.sin))
        future = np.arange(pos + length)[None, :] > positions[:, None]

        def rotate(a):
            lo, hi = np.split(a, 2, axis=-1)
            return np.concatenate([lo * cos - hi * sin, hi * cos + lo * sin], axis=-1)

        bias = bool(self.flags & 4)
        for i in range(l0, l1):
            b = 2 + i * (8 + bias)
            qkv = self.norm(x, b) @ self.matrix(b + 4).T
            if bias:
                qkv += self.vector(b + 8)
            q, k, v = np.split(
                qkv.reshape(batch, length, -1, self.dim), [self.heads, self.heads + self.kv], axis=2
            )
            if self.flags & 2:
                q, k = self.norm(q, b + 2), self.norm(k, b + 3)
            q = rotate(q).transpose(0, 2, 1, 3)
            k = cache_roundtrip(rotate(k))
            v = cache_roundtrip(v)
            if pos:
                prev_k, prev_v = cache[i]
                if prev_k.shape[1] != pos:
                    raise ValueError('cache position mismatch')
                k = np.concatenate((prev_k, k), axis=1)
                v = np.concatenate((prev_v, v), axis=1)
            if cache is not None:
                cache[i] = k, v
            repeats = self.heads // self.kv
            scores = (q @ k.repeat(repeats, axis=2).transpose(0, 2, 3, 1)) / np.float32(np.sqrt(self.dim))
            masked = future
            if self.windows[i]:
                masked = future | (np.arange(pos+length)[None, :] <= positions[:, None]-int(self.windows[i]))
            scores[..., masked] = -np.inf
            a = np.exp(scores - scores.max(axis=-1, keepdims=True))
            a /= a.sum(axis=-1, keepdims=True)
            attn = (a @ v.repeat(repeats, axis=2).transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
            x += attn.reshape(batch, length, -1) @ self.matrix(b + 5).T
            gate, up = np.split(self.norm(x, b + 1) @ self.matrix(b + 6).T, 2, axis=-1)
            silu = gate / (1 + np.exp(-np.clip(gate, -80, 80)))
            x += (silu * up) @ self.matrix(b + 7).T
        return x

    def logits(self, x):
        batch, length, _ = x.shape
        x = self.norm(x, 1)
        head = len(self.records) - 1 if self.flags & 1 else 0
        logits = np.empty((batch, length, self.vocab), dtype=np.float32)
        for start in range(0, self.vocab, 4096):
            rows = slice(start, start + 4096)
            logits[..., rows] = x @ self.matrix(head, rows).T
        return logits


def compare(bundle, teacher, cache_roundtrip=None):
    tokens = json.loads((teacher / 'tokens.json').read_text())
    target = np.load(teacher / 'logits.npy', mmap_mode='r')
    lengths = [len(row) - 1 for row in tokens]
    ids = np.zeros((len(tokens), max(lengths)), dtype=np.int32)
    for i, row in enumerate(tokens):
        ids[i, : lengths[i]] = row[:-1]
    result = DenseModel(bundle).forward(ids, cache_roundtrip)
    matches = []
    kls = []
    for i, end in enumerate(lengths):
        a = target[i]
        b = result[i, end - len(a) : end]
        if not np.array_equal(a.argmax(-1), tokens[i][-len(a) :]):
            raise ValueError('teacher tokens and logits disagree')
        matches.append(int(np.sum(a.argmax(-1) == b.argmax(-1))))

        def log_probs(logits):
            shifted = logits.astype(np.float64) - logits.max(axis=-1, keepdims=True)
            return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))

        pa, pb = log_probs(a), log_probs(b)
        kls.extend(np.sum(np.exp(pa) * (pa - pb), axis=-1))
    return dict(
        matches=matches, decisions=len(kls), agreement=sum(matches) / len(kls), kl=float(np.mean(kls))
    )


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument('bundle', type=Path)
    ap.add_argument('teacher', type=Path)
    args = ap.parse_args()
    metrics = compare(args.bundle, args.teacher)
    print(args.bundle.name, json.dumps(metrics), flush=True)
    if not metrics['agreement'] >= 0.9 or not np.isfinite(metrics['kl']):
        raise SystemExit(1)
