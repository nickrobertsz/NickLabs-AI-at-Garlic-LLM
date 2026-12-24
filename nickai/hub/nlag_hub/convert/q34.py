"""4-bit (q4i) and 3-bit (q3i) matrices for PMD1 dense bundles.

The quantizers and layouts are copied unchanged from engine/pc/q4.py and engine/pc/q3.py: the same formats the
Qwen3.5 bundles ship, read on the console by matvec_q4i / matvec_q3i / embed_q4i (engine/shaders/common.h).

q4i (format 3): per row, blocks of 32 weights, q = round(w / d) + 8 in 0..15, byte j of a block = q[j] | q[j+16] << 4;
  rows in tiles of 64, tile t / block b / row l at ((t * nb + b) * 64 + l) * 16 bytes, fp16 scales in the same order
  after all nibbles. 4.5 bits per weight.
q3i (format 5): q = round(w / d) + 4 in 0..7, 12 bytes per block (three little-endian words, see pack_q3), same tile
  order, scales after. 3.5 bits per weight.
"""

import numpy as np

FP16_MIN_NORMAL = 6.2e-5
Q4_FACTORS = (1.0, 0.95, 0.9, 0.85, 0.8)
Q3_FACTORS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
FMT_Q8B, FMT_Q4I, FMT_Q3I = 9, 3, 5


def _best_scale(w, levels, offset, factors):
    rows, cols = w.shape
    b = w.astype(np.float32).reshape(rows, cols // 32, 32)
    idx = np.abs(b).argmax(axis=2)
    peak = np.take_along_axis(b, idx[..., None], axis=2)[..., 0]
    best_q = best_d = best_err = None
    for f in factors:
        d = peak / -float(offset) * f
        d = np.where(np.abs(d) < FP16_MIN_NORMAL, np.where(d < 0, -FP16_MIN_NORMAL, FP16_MIN_NORMAL), d)
        d16 = d.astype(np.float16)
        df = d16.astype(np.float32)[..., None]
        q = np.clip(np.rint(b / df) + offset, 0, levels - 1)
        err = (((q - offset) * df - b) ** 2).sum(axis=2)
        if best_q is None:
            best_q, best_d, best_err = q, d16, err
        else:
            m = err < best_err
            best_q = np.where(m[..., None], q, best_q)
            best_d = np.where(m, d16, best_d)
            best_err = np.where(m, err, best_err)
    return best_q.astype(np.uint8), best_d          # q [rows, nb, 32], d16 [rows, nb]


def q4i_chunk(w):
    """w [rows (multiple of 64), cols] -> (nibble bytes, scale bytes) of whole 64-row tiles (q4.py quantize_q4_mse +
    interleave_q4)."""
    rows, cols = w.shape
    assert rows % 64 == 0 and cols % 32 == 0
    q, d16 = _best_scale(w, 16, 8, Q4_FACTORS)
    packed = q[..., :16] | (q[..., 16:] << 4)                                   # [rows, nb, 16]
    nb = cols // 32
    nib = packed.reshape(rows // 64, 64, nb, 16).transpose(0, 2, 1, 3)
    sc = d16.reshape(rows // 64, 64, nb).transpose(0, 2, 1)
    return np.ascontiguousarray(nib).tobytes(), np.ascontiguousarray(sc).astype('<f2').tobytes()


def pack_q3(q):
    """q [rows, nb, 32] (0..7) -> [rows, nb, 3] uint32 words (q3.py pack_q3)."""
    b = q.astype(np.uint32)
    lo, hi = b & 3, b >> 2
    words = np.zeros(q.shape[:2] + (3,), np.uint32)
    for half in range(2):
        for m in range(4):
            for k in range(4):
                words[..., half] |= lo[..., 16 * half + 4 * m + k] << (8 * k + 2 * m)
    for m in range(8):
        for k in range(4):
            words[..., 2] |= hi[..., 4 * m + k] << (8 * k + m)
    return words


def q3i_chunk(w):
    """w [rows (multiple of 64), cols] -> (packed bytes, scale bytes) of whole 64-row tiles (q3.py)."""
    rows, cols = w.shape
    assert rows % 64 == 0 and cols % 32 == 0
    q, d16 = _best_scale(w, 8, 4, Q3_FACTORS)
    nb = cols // 32
    words = pack_q3(q).reshape(rows // 64, 64, nb, 3).transpose(0, 2, 1, 3)
    sc = d16.reshape(rows // 64, 64, nb).transpose(0, 2, 1)
    return np.ascontiguousarray(words).astype('<u4').tobytes(), np.ascontiguousarray(sc).astype('<f2').tobytes()


def payload_bytes(fmt, n):
    """Bytes before the scale array (the record's `scales` field) and the whole record size for n weights."""
    if fmt == FMT_Q8B:
        return n, n + n // 16
    if fmt == FMT_Q4I:
        return n // 2, n // 2 + n // 16
    if fmt == FMT_Q3I:
        return n // 32 * 12, n // 32 * 12 + n // 16
    raise ValueError(f'unknown matrix format {fmt}')


def dequantize(fmt, buf, off, scales, rows, cols):
    """Reference dequantization of a q4i / q3i record -> float32 [rows, cols] in natural row order."""
    nb = cols // 32
    sc = np.frombuffer(buf, '<f2', rows * nb, off + scales).astype(np.float32)
    sc = sc.reshape(rows // 64, nb, 64).transpose(0, 2, 1).reshape(rows, nb)
    if fmt == FMT_Q4I:
        nib = np.frombuffer(buf, np.uint8, rows * nb * 16, off).reshape(rows // 64, nb, 64, 16).transpose(0, 2, 1, 3)
        nib = nib.reshape(rows, nb, 16)
        q = np.concatenate([nib & 15, nib >> 4], axis=2).astype(np.float32) - 8.0
    elif fmt == FMT_Q3I:
        words = np.frombuffer(buf, '<u4', rows * nb * 3, off).reshape(rows // 64, nb, 64, 3).transpose(0, 2, 1, 3)
        words = words.reshape(rows, nb, 3)
        q = np.zeros((rows, nb, 32), np.float32)
        for half in range(2):
            for m in range(4):
                for k in range(4):
                    q[..., 16 * half + 4 * m + k] = (words[..., half] >> (8 * k + 2 * m)) & 3
        for m in range(8):
            for k in range(4):
                q[..., 4 * m + k] += ((words[..., 2] >> (8 * k + m)) & 1) * 4
        q -= 4.0
    else:
        raise ValueError(f'unknown matrix format {fmt}')
    return (q * sc[..., None]).reshape(rows, cols)
