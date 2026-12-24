"""Lay out stage bundles from global PMD1 / PMQ5 tensor records."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import tempfile

from . import stage_plan
from .ftp import sha256_file

RECORD = struct.Struct('<QQIIQI')
SHARED = ('kernels.bin', 'tokenizer.bin')


def encode(document):
    return (json.dumps(document, indent=2, sort_keys=True) + '\n').encode()


def file_info(path):
    return {'bytes': path.stat().st_size, 'sha256': sha256_file(path)}


class Bundle:
    def __init__(self, root):
        self.root = Path(root)
        manifest = (self.root / 'bundle.json').read_bytes()
        self.digest = hashlib.sha256(manifest).hexdigest()
        self.meta = json.loads(manifest)
        if 'stage' in self.meta:
            raise ValueError('expected a full source bundle')
        self.weights = self.meta['weights']
        if not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9._-]*\.bin', self.weights) or self.weights in SHARED:
            raise ValueError('invalid weights filename')
        self.index = (self.root / 'model.idx').read_bytes()
        idx = self.index
        if len(idx) < 224 or idx[:4] not in (b'PMD1', b'PMQ5'):
            raise ValueError('expected a PMD1 or PMQ5 index')
        layers, hidden, inter, heads, kv, dim, vocab = struct.unpack_from('<7I', idx, 4)
        gpu_size, count = struct.unpack_from('<QI', idx, 180)
        ext = struct.unpack_from('<8I', idx, 192)
        dense = idx[:4] == b'PMD1'
        self.rec0 = 224 + (2 * dim if dense and ext[2] == 3 else 0)
        mask = ext[5]
        if not dense:
            if not 1 <= layers <= 128 or bool(ext[7] & 8) != (layers > 32):
                raise ValueError('invalid PMQ5 layer mask')
            self.rec0 += 4 * ((layers - 1) // 32)
            mask |= int.from_bytes(idx[224:self.rec0], 'little') << 32
        window_offset = self.rec0
        if dense and ext[1] & 32:
            self.rec0 += layers * 4
        if not 0 < layers <= 128 or len(idx) != self.rec0 + count * RECORD.size:
            raise ValueError('invalid index length or layer count')
        self.records = list(RECORD.iter_unpack(idx[self.rec0:]))
        flags = ext[1] if dense else ext[7]
        self.head = bool(flags & 1)
        self.disk_embed = not dense and bool(flags & 2)
        self.ids = not dense and bool(flags & 4)
        self.bounds = [2]
        for i in range(layers):
            n = 8 + bool(flags & 4) if dense else (8 if mask & (1 << i) else 10)
            self.bounds.append(self.bounds[-1] + n)
        if self.bounds[-1] + self.head + self.ids != count or (self.ids and not self.head):
            raise ValueError('tensor count disagrees with layer layout')
        if idx[52:180].split(b'\0', 1)[0].split(b'/')[-1] != self.weights.encode():
            raise ValueError('index and manifest weights names differ')
        for name in (*SHARED, 'model.idx', self.weights):
            if self.meta['files'][name]['bytes'] != (self.root / name).stat().st_size:
                raise ValueError(f'{name} size differs from manifest')
        disk_size = self.meta['files'][self.weights]['bytes']
        for i, (off, size, _, _, scales, _) in enumerate(self.records):
            disk = self.disk_embed and i == 0 or self.ids and i == count - 1
            if off + size > (disk_size if disk else gpu_size) or gpu_size > disk_size or scales > size:
                raise ValueError(f'tensor {i} outside source weights')
        if dense:
            family = {1: 'qwen2', 2: 'qwen3', 3: 'llama'}[ext[0]]
            windows = struct.unpack_from(f'<{layers}I', idx, window_offset) if flags & 32 else ()
            stride = struct.unpack_from('<I', idx, 32)[0]
            dynamic = bool(flags & 8)
            limit = self.meta['context_ceiling'] if dynamic else stride
            if not stride == self.meta['context_length'] or not 0 < stride <= limit:
                raise ValueError('invalid dense bundle context')
            if dynamic and (not limit <= self.meta['rope_limit'] or
                            self.meta['kv_precision'] != ('int8' if flags & 16 else 'fp16')):
                raise ValueError('dense bundle disagrees with its RoPE limit or KV precision')
            self.shape = stage_plan.Model(layers, hidden, inter, heads, vocab, family,
                                          head_dim=dim, kv_heads=kv, tied=not self.head,
                                          rope_limit=limit, original_context=self.meta.get('trained_context'),
                                          attention_bias=bool(flags & 4),
                                          kv_precision='int8' if flags & 16 else 'fp16',
                                          legacy_stride=0 if dynamic else stride, windows=windows,
                                          quant={'q8b': 'q8', 'q4i': 'q4', 'q4i+q3i': 'q34',
                                                 'q3i+q4i': 'q3'}[self.meta.get('quantization', 'q8b')],
                                          dense_pack=stage_plan.dense_pack_info(self.root / 'kernels.bin') if dynamic else ())
        else:
            if dim != 256 or ext[2:4] != (128, 128):
                raise ValueError('unsupported PMQ5 attention dimensions')
            prefix = [0]
            for lo, hi in zip(self.bounds, self.bounds[1:]):
                prefix.append(prefix[-1] + sum((r[1] + 255) & ~255 for r in self.records[lo:hi]))
            self.shape = stage_plan.Model(
                layers, hidden, inter, heads, vocab, 'qwen35', ext[1], self.disk_embed,
                tied=not self.head, layer_prefix=tuple(prefix), full_mask=mask, key_heads=ext[0],
                hybrid_kv_heads=kv, rope_dim=ext[4],
                rope_limit=self.meta['context_length'] if flags & 8 else 131072,
                embedding_bytes=0 if self.disk_embed else self.records[0][1],
                output_bytes=self.records[1][1] + self.records[self.bounds[-1] if self.head else 0][1])

    def layout(self, lo, hi):
        """Return (global record, stage file offset) pairs and total bytes."""
        if not 0 <= lo < hi <= self.shape.layers:
            raise ValueError('invalid layer range')
        owned = set(range(self.bounds[lo], self.bounds[hi]))
        if lo == 0:
            owned.add(0)
        if hi == self.shape.layers:
            owned.update((1, self.bounds[-1] if self.head else 0))
            if self.ids:
                owned.add(len(self.records) - 1)
        cursor = 0
        layout = []
        # E3 consumes the compact payload in global record order.
        for i in sorted(owned):
            layout.append((i, cursor))
            cursor += self.records[i][1]
        return layout, cursor

    def describe(self, model, ranges, context, arena_mib):
        """Calculate exact file sizes without reading or writing the weight payload."""
        if not ranges or ranges[0]['l0'] != 0 or ranges[-1]['l1'] != self.shape.layers:
            raise ValueError('stage ranges must cover the model')
        stages = []
        for i, r in enumerate(ranges):
            lo, hi = r['l0'], r['l1']
            if i and lo != ranges[i-1]['l1']:
                raise ValueError('stage ranges must be contiguous')
            layout, total = self.layout(lo, hi)
            files = {n: dict(self.meta['files'][n]) for n in SHARED}
            for name, size in [('model.idx', len(self.index)), (self.weights, total)]:
                files[name] = dict(bytes=size, sha256='0' * 64)
            meta = {k: v for k, v in self.meta.items() if k not in ('files', 'mtp_weights')}
            if not self.shape.value_heads and not self.shape.legacy_stride:
                if not 0 < context <= min(self.shape.limit, r['max_context']):
                    raise ValueError('stage context exceeds capacity')
                meta['context_length'] = context
            stage = dict(model_id=model, model=self.digest, original_bytes=self.meta['files'][self.weights]['bytes'],
                         index=i, count=len(ranges),
                         l0=lo, l1=hi, owns_embed=lo == 0, owns_head=hi == self.shape.layers,
                         planner=dict(context=context, arena_mib=r.get('stage_arena_mib', arena_mib), shape=asdict(self.shape)),
                         resident_bytes=r['bytes'], max_context=r['max_context'])
            meta.update(stage=stage, name=model, mtp=False, files=files)
            stages.append(dict(manifest=meta, layout=layout,
                               bundle_bytes=sum(f['bytes'] for f in files.values()) + len(encode(meta))))
        return stages

    def write(self, stages, destination):
        """Publish a complete set under a new destination on the same filesystem."""
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        for name in ('model.idx', self.weights):
            if file_info(self.root / name) != self.meta['files'][name]:
                raise ValueError(f'{name} differs from source manifest')
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, (self.root / self.weights).open('rb') as src:
            tree = Path(tmp) / 'partitions'
            tree.mkdir()
            for i, part in enumerate(stages):
                folder = tree / str(i)
                folder.mkdir()
                manifest = {**part['manifest'], 'files': dict(part['manifest']['files'])}
                idx = bytearray(self.index)
                if not self.shape.value_heads and not self.shape.legacy_stride:
                    struct.pack_into('<I', idx, 32, manifest['context_length'])
                struct.pack_into('<Q', idx, 180, manifest['files'][self.weights]['bytes'])
                owned = {j for j, _ in part['layout']}
                for j, (_, _, rows, cols, _, fmt) in enumerate(self.records):
                    if j not in owned:
                        RECORD.pack_into(idx, self.rec0 + j * RECORD.size, 0, 0, rows, cols, 0, fmt)
                digest = hashlib.sha256()
                with (folder / self.weights).open('wb') as out:
                    for j, offset in part['layout']:
                        start, left = self.records[j][:2]
                        src.seek(start)
                        struct.pack_into('<Q', idx, self.rec0 + j * RECORD.size, offset)
                        while left:
                            block = src.read(min(4 << 20, left))
                            if not block:
                                raise ValueError('incomplete source weights')
                            out.write(block)
                            digest.update(block)
                            left -= len(block)
                manifest['files'][self.weights] = dict(bytes=(folder / self.weights).stat().st_size,
                                                       sha256=digest.hexdigest())
                (folder / 'model.idx').write_bytes(idx)
                manifest['files']['model.idx'] = file_info(folder / 'model.idx')
                for name in SHARED:
                    shutil.copyfile(self.root / name, folder / name)
                    if file_info(folder / name) != manifest['files'][name]:
                        raise ValueError(f'{name} differs from source manifest')
                (folder / 'bundle.json').write_bytes(encode(manifest))
            tree.rename(dest)
        return [dest / str(i) for i in range(len(stages))]


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Partition a converted bundle into contiguous console stages.')
    parser.add_argument('bundle', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--context', type=int, required=True)
    parser.add_argument('--arena-mib', type=int, default=4448)
    args = parser.parse_args()
    source = Bundle(args.bundle)
    ranges = stage_plan.plan(source.shape, args.context, args.arena_mib)
    stages = source.describe(source.meta['name'], ranges, args.context, args.arena_mib)
    for folder, r in zip(source.write(stages, args.destination), ranges):
        print(f"{folder} [{r['l0']},{r['l1']})")
