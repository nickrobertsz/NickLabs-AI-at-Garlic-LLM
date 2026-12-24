"""Plan contiguous pipeline stages. Run python -m nlag_hub.stage_plan --help."""

import argparse
from dataclasses import dataclass
from functools import cached_property, lru_cache
import json
from pathlib import Path
import struct

MIB = 1 << 20


def aligned(size):
    return (size + 255) & ~255


def dense_pack_info(path):
    with path.open('rb') as f:
        magic, count, code = struct.unpack('<4sII', f.read(12))
        if magic != b'PKRN' or count > 200:
            raise ValueError('invalid dense kernel pack')
        names = {struct.unpack('<32s20x', f.read(52))[0].rstrip(b'\0') for _ in range(count)}
    batched = {b'mm_q8b_rows', b'mm_q4i_rows', b'mm_q3i_rows', b'rmsnorm_rows',
               b'silu_mul_rows', b'add_bias_rows'}.issubset(names)
    return code, batched


@lru_cache
def dense_kernel_info(dim, norm, precision):
    name = f'dense_{dim}_{int(norm)}' if precision == 'legacy' else f'dense_ctx_{dim}_{int(norm)}_{precision}'
    pack = Path(__file__).resolve().parents[1] / 'assets/dense' / (name + '.bin')
    return dense_pack_info(pack)


@dataclass(frozen=True)
class Model:
    layers: int
    hidden: int
    inter: int
    heads: int
    vocab: int
    family: str
    value_heads: int = 0
    disk_embedding: bool = False
    head_dim: int = 128
    kv_heads: int = 8
    tied: bool = False
    # Converted hybrid shapes can carry actual resident layer sizes and endpoints.
    layer_prefix: tuple = ()
    embedding_bytes: int = 0
    output_bytes: int = 0
    full_mask: int | None = None
    key_heads: int = 16
    hybrid_kv_heads: int = 4
    rope_dim: int = 64

    rope_limit: int = 131072
    original_context: int | None = None
    kv_precision: str = 'fp16'
    attention_bias: bool | None = None
    legacy_stride: int = 0
    windows: tuple = ()
    quant: str = 'q8'   # PM C09-Q34 dense weight formats: q8 / q4 / q34 / q3 (convert/dense.py QUANTS)

    dense_pack: tuple = ()  # actual code size and batch capability when planning an existing bundle

    @property
    def limit(self):
        return self.rope_limit

    @cached_property
    def dense_weights(self):
        """Aligned tensor bytes in global PMD1 record order."""
        h, m, q, k, d = self.hidden, self.inter, self.heads, self.kv_heads, self.head_dim
        bias = self.family == 'qwen2' if self.attention_bias is None else self.attention_bias
        norm = 4 * d if self.family == 'qwen3' else 0
        # bytes per weight: q8b 17/16, q4i 9/16, q3i 7/16 (data + fp16 scale per 32); roles as convert/dense.py QUANTS
        b8, b4, b3 = (17, 16), (9, 16), (7, 16)
        fm = {'q8': (b8, b8, b8, b8), 'q4': (b4, b4, b4, b4), 'q34': (b4, b4, b3, b4),
              'q3': (b4, b4, b3, b3)}[self.quant]          # (embed/head, attention, gate/up, down)
        mb = lambda n, r: n*r[0]//r[1]
        layer = [4*h, 4*h, norm, norm, mb((q+2*k)*d*h, fm[1]), mb(h*q*d, fm[1]),
                 mb(2*m*h, fm[2]), mb(h*m, fm[3])]
        if bias:
            layer.append(4*(q+2*k)*d)
        table = mb(self.vocab*h, fm[0])
        return sum(map(aligned, layer)), layer[-1], table

    def weight_bytes(self, lo, hi):
        layer, tail, table = self.dense_weights
        embed = lo == 0 or (self.tied and hi == self.layers)
        last = hi == self.layers
        if last and not self.tied:
            tail = table
        return ((hi-lo)*layer + embed*aligned(table) + last*aligned(4*self.hidden)
                + (last and not self.tied)*aligned(table) - (aligned(tail)-tail))

    def required(self, lo, hi, context):
        """GPU bytes including endpoint tables, caches and a per-stage workspace."""
        n, h, m, q = hi - lo, self.hidden, self.inter, self.heads
        if not self.value_heads:
            d, kv, ctx = self.head_dim, self.kv_heads, self.legacy_stride or context
            # Match engine.c gpu_alloc order. Only the final weight has no trailing padding.
            code, batch = self.dense_pack or dense_kernel_info(
                d, self.family == 'qwen3', 'legacy' if self.legacy_stride else self.kv_precision)
            head_bytes = kv * (d+4 if self.kv_precision == 'int8' else 2*d)
            part_seq = ctx
            caches = 2*n*aligned(ctx*head_bytes)
            if self.windows:
                strides = [min(w or ctx, ctx) for w in self.windows[lo:hi]]
                caches = 2*sum(aligned(s*head_bytes) for s in strides)
                part_seq = max(strides)
            work = (4*MIB, 4*MIB, 256, 256, code, 1024, ctx*d*4, h*4, h*4, q*d*4,
                    q*((part_seq+63)//64)*(d+2)*4, m*4, max(h,m)//32*4+4096, 40*h*4,
                    (q+2*kv)*d*4, 256, h*4, 2*m*4, h*4, self.vocab*4, 256, 4096*4)
            if batch and not self.legacy_stride:
                work += tuple(32*w*4 for w in (h, h, max((q+2*kv)*d, 2*m), max(q*d, m)))
            return sum(map(aligned, work)) + caches + self.weight_bytes(lo, hi)

        # PMQ5 q4s projection and down, q3s gate/up, 4 KV heads.
        full = hi // 4 - lo // 4
        if self.full_mask is not None:
            full = ((self.full_mask >> lo) & ((1 << n) - 1)).bit_count()
        delta = n - full
        vh = self.value_heads
        conv = (2 * self.key_heads + vh) * 128
        common = 8 * h + h * m * (2 * 7 + 9) // 16
        attention = 2 * 256 * 4 + h * (3 * q + 8) * 256 * 9 // 16
        in_rows = ((conv + vh * 128 + 2 * vh + 127) // 128) * 128
        linear = h * (in_rows + vh * 128) * 9 // 16 + conv * 16 + 2 * 256 + 512
        recurrent = vh * 128 * 128 * 4 + conv * 12
        blocks = max(2, (context + 8191) // 8192)
        block_kv = 8192 * self.hybrid_kv_heads * (256 + 8)
        kv_bytes = blocks * block_kv if blocks > 2 else block_kv + 4096 * self.hybrid_kv_heads * (3 * 256 + 4)
        embedding = (lo == 0 and not self.disk_embedding) * self.vocab * h * 9 // 16
        head = (hi == self.layers) * (4 * h + self.vocab * h * 9 // 16)
        # Fixed workspace calibrated to C08 after subtracting state, KV, RoPE,
        # attention partials and weights; scale scratch for the projected 27B.
        scratch = (23 if h == 4096 else 40) * MIB
        compiled = next(k for k in (2, 3, 4, 8, 16) if k >= blocks)
        work = scratch + blocks * 8192 * self.rope_dim * 4 + q * (compiled * 8192 // 64) * 258 * 4
        weights = embedding + head + n * common + full * attention + delta * linear
        if self.layer_prefix:
            weights = self.layer_prefix[hi] - self.layer_prefix[lo]
            weights += (lo == 0) * self.embedding_bytes + (hi == self.layers) * self.output_bytes
            if self.tied and lo == 0 and hi == self.layers:
                weights -= self.embedding_bytes
        return work + weights + full * kv_bytes + delta * recurrent


LLAMA = Model(80, 8192, 28672, 64, 128256, "llama", original_context=8192)
MODELS = {
    "Qwen3.5-9B": Model(32, 4096, 12288, 16, 248192, "qwen35", 32, disk_embedding=True),
    "Qwen3.5-27B": Model(64, 5120, 17408, 24, 248320, "qwen35", 48, disk_embedding=True, rope_limit=16384),
    "Qwen3-0.6B": Model(28, 1024, 3072, 16, 151936, "qwen3", tied=True, rope_limit=40960),
    "Llama-3.2-1B": Model(16, 2048, 8192, 32, 128256, "llama", tied=True, head_dim=64,
                          original_context=8192),
    "Qwen3-14B": Model(40, 5120, 17408, 40, 151936, "qwen3", rope_limit=40960),
    "Qwen3-32B": Model(64, 5120, 25600, 64, 151936, "qwen3", rope_limit=40960),
    "Llama-3.1-70B": LLAMA,
    "DeepSeek-R1-Distill-Qwen-32B": Model(64, 5120, 27648, 40, 152064, "qwen2"),
    "DeepSeek-R1-Distill-Llama-70B": LLAMA,
}


def max_context(model, lo, hi, capacity):
    low, high = 0, model.limit
    while low < high:
        mid = (low + high + 1) // 2
        if model.required(lo, hi, mid) <= capacity:
            low = mid
        else:
            high = mid - 1
    return low


def fit_plan(model, cap, arena_mib, slots):
    """Maximize shared context over the available stages, then minimize stage count."""
    if slots < 1 or arena_mib <= 0:
        raise ValueError("a positive arena and at least one console are required")
    high = model.limit if cap is None else min(cap, model.limit)
    low = 0
    while low < high:
        mid = (low + high + 1) // 2
        # With fixed identical arenas, taking the longest fitting prefix minimizes
        # stages (positive layer costs, endpoints charged only on their owners).
        lo = 0
        for _ in range(slots):
            hi = lo
            while hi < model.layers and model.required(lo, hi+1, mid) <= arena_mib*MIB:
                hi += 1
            if hi == lo or hi == model.layers:
                break
            lo = hi
        if hi == model.layers:
            low = mid
        else:
            high = mid - 1
    if not low:
        raise ValueError('no feasible contiguous layer split')
    return low, plan(model, low, arena_mib)


def dense_fleet_plan(model, cap, arenas, fixed_order=False):
    """Maximum common stride for dense layers on individually sized arenas.

    Dense decoder layers have the same size. At each candidate context an arena
    can hold a known number as first, middle or last stage. Choosing endpoints
    changes only their contributions to the sum of these capacities.
    """
    if not arenas:
        raise ValueError('no available arenas')
    if not fixed_order and len(set(arenas.values())) == 1:
        budget = next(iter(arenas.values()))
        ctx, ranges = fit_plan(model, cap, budget, len(arenas))
        return ctx, list(arenas)[:len(ranges)], ranges

    def layout(ctx):
        layers = model.layers
        if model.windows:
            # Keep configured stage order. Track reachable layer boundaries,
            # allowing an unused worker unless the group has pinned alternates.
            paths = {0: []}
            for cid, budget in arenas.items():
                choices = {} if fixed_order else dict(paths)
                for lo, path in paths.items():
                    for hi in range(lo+1, layers+1):
                        if model.required(lo, hi, ctx) > budget*MIB:
                            break
                        if hi not in choices or len(path)+1 < len(choices[hi]):
                            choices[hi] = path + [(cid, hi-lo)]
                paths = choices
            return paths.get(layers)

        @lru_cache
        def count(budget, role):
            # In a split, the first/last stage must each leave a layer for
            # the other endpoint. A middle stage must leave both endpoints.
            low, high = 0, layers - (2 if role == 'middle' else 1)
            while low < high:
                n = (low + high + 1) // 2
                lo = 0 if role == 'first' else layers-n if role == 'last' else 1
                if model.required(lo, lo+n, ctx) <= budget*MIB:
                    low = n
                else:
                    high = n-1
            return low

        if not fixed_order or len(arenas) == 1:
            for cid, budget in arenas.items():
                if model.required(0, layers, ctx) <= budget*MIB:
                    return [(cid, layers)]
        if fixed_order:
            ids = list(arenas)
            if not 2 <= len(ids) <= layers:
                return None
        else:
            middle = {c: count(a, 'middle') for c, a in arenas.items()}
            lasts = sorted((c for c, a in arenas.items() if count(a, 'last')),
                           key=lambda c: count(arenas[c], 'last') - middle[c], reverse=True)
            best = None
            for first, budget in arenas.items():
                if not count(budget, 'first'):
                    continue
                last = next((c for c in lasts[:2] if c != first), None)
                if last is None:
                    continue
                gain = count(budget, 'first') - middle[first] + count(arenas[last], 'last') - middle[last]
                if best is None or gain > best[0]:
                    best = gain, first, last
            if best is None or sum(middle.values()) + best[0] < layers:
                return None
            _, first, last = best
            others = sorted((c for c in middle if c not in (first, last) and middle[c]),
                            key=middle.get, reverse=True)
            left = layers - count(arenas[first], 'first') - count(arenas[last], 'last')
            ids = [first]
            for cid in others:
                if left <= 0:
                    break
                left -= middle[cid]
                ids.append(cid)
            ids.append(last)
        result = []
        remain = layers
        for i, cid in enumerate(ids):
            role = 'first' if i == 0 else 'last' if i+1 == len(ids) else 'middle'
            n = min(count(arenas[cid], role), remain - (len(ids)-1-i))
            if n < 1:
                return None
            result.append((cid, n))
            remain -= n
        return None if remain else result

    low, high = 0, min(model.limit, cap or model.limit)
    while low < high:
        mid = (low+high+1)//2
        if layout(mid):
            low = mid
        else:
            high = mid-1
    if not low:
        raise ValueError('no feasible contiguous layer split')
    lo = 0
    ids, ranges = [], []
    for cid, count in layout(low):
        hi = lo + count
        ranges.append(dict(l0=lo, l1=hi, bytes=model.required(lo, hi, low),
                           max_context=max_context(model, lo, hi, arenas[cid]*MIB)))
        ids.append(cid)
        lo = hi
    return low, ids, ranges


def plan(model, context=None, arena_mib=4448):
    # Without inventory, use the smallest feasible group, then maximize its stride.
    if context is None:
        slots = len(plan(model, 1, arena_mib))
        return fit_plan(model, None, arena_mib, slots)[1]
    if arena_mib <= 0 or not 0 < context <= model.limit:
        raise ValueError(f"positive arena and context in 1..{model.limit} required")
    capacity = arena_mib * MIB
    # Optimal prefix ending at i, minimizing (stage count, peak resident bytes).
    best = [(0, 0, 0)]
    for hi in range(1, model.layers + 1):
        candidates = []
        for lo in range(hi):
            used = model.required(lo, hi, context)
            if used <= capacity and best[lo]:
                count, peak, _ = best[lo]
                candidates.append((count + 1, max(peak, used), lo))
        best.append(min(candidates, default=None))
    if best[-1] is None:
        raise ValueError("no feasible contiguous layer split")
    result = []
    hi = model.layers
    while hi:
        lo = best[hi][2]
        low = max_context(model, lo, hi, capacity)
        result.append(dict(l0=lo, l1=hi, bytes=model.required(lo, hi, context), max_context=low))
        hi = lo
    return result[::-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("context", type=int, nargs='?', help='optional context cap')
    parser.add_argument('--consoles', type=int, help='available console count')
    parser.add_argument('--kv-precision', choices=['fp16', 'int8'], default='fp16')
    parser.add_argument("--arena-mib", type=int, default=4448)
    args = parser.parse_args()
    from dataclasses import replace
    shape = replace(MODELS[args.model], kv_precision=args.kv_precision)
    if args.consoles is None:
        result = plan(shape, args.context, args.arena_mib)
    else:
        ctx, ranges = fit_plan(shape, args.context, args.arena_mib, args.consoles)
        result = dict(context=ctx, ranges=ranges)
    print(json.dumps(result, indent=2))
