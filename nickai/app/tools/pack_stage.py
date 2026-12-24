#!/usr/bin/env python3
"""Pack a layer range from a verified full bundle. Print the operator trust record."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile


def pack(source, dest, l0, l1):
    original = (source / 'bundle.json').read_bytes()
    manifest = json.loads(original)
    if 'stage' in manifest:
        raise ValueError('expected a full bundle')
    weights = manifest['weights']
    if weights in ('model.idx', 'kernels.bin', 'tokenizer.bin', 'bundle.json') or Path(weights).name != weights:
        raise ValueError('invalid weights filename')
    # Verify the full source before deriving a new trust record from it.
    for name in ('model.idx', 'kernels.bin', 'tokenizer.bin', weights):
        with (source / name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != manifest['files'][name]['sha256']:
                raise ValueError(f'source hash mismatch for {name}')
    idx = (source / 'model.idx').read_bytes()
    layers, = struct.unpack_from('<I', idx, 4)
    count, = struct.unpack_from('<I', idx, 188)
    if idx[:4] not in (b'PMD1', b'PMQ5') or not 0 <= l0 < l1 <= layers:
        raise ValueError('invalid model or range')
    hybrid = idx[:4] == b'PMQ5'
    flags, = struct.unpack_from('<I', idx, 220 if hybrid else 196)
    mask, = struct.unpack_from('<I', idx, 212)
    if hybrid:
        if layers > 128 or bool(flags & 8) != (layers > 32):
            raise ValueError('invalid PMQ5 layer mask')
        header = 224 + 4 * ((layers - 1) // 32)
        if len(idx) != header + 36 * count:
            raise ValueError('invalid PMQ5 index length')
        mask |= int.from_bytes(idx[224:header], 'little') << 32
    starts = [2]
    for layer in range(layers):
        width = (8 if mask >> layer & 1 else 10) if hybrid else 8 + ((flags >> 2) & 1)
        starts.append(starts[-1] + width)
    has_head = bool(flags & 1)
    if count != starts[-1] + int(has_head) + int(hybrid and bool(flags & 4)):
        raise ValueError('inconsistent tensor count')
    owner = set(range(starts[l0], starts[l1]))
    if l0 == 0:
        owner.add(0)
    if l1 == layers:
        owner.update(range(starts[-1], count))
        owner.add(1)
        if not has_head:
            owner.add(0)
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / 'bundle'
        root.mkdir()
        digest = hashlib.sha256()
        with (source / weights).open('rb') as src, (root / weights).open('wb') as out:
            for i in sorted(owner):
                offset, size = struct.unpack_from('<QQ', idx, len(idx) - 36 * (count - i))
                src.seek(offset)
                while size:
                    buf = src.read(min(size, 4 << 20))
                    if not buf:
                        raise ValueError('short tensor')
                    out.write(buf)
                    digest.update(buf)
                    size -= len(buf)
        small = ('model.idx', 'kernels.bin', 'tokenizer.bin')
        for name in small:
            shutil.copyfile(source / name, root / name)
        manifest['stage'] = dict(l0=l0, l1=l1, model=hashlib.sha256(original).hexdigest(),
                                 original_bytes=(source / weights).stat().st_size)
        manifest['files'] = {name: manifest['files'][name] for name in small}
        manifest['files'][weights] = dict(bytes=(root / weights).stat().st_size, sha256=digest.hexdigest())
        manifest.pop('mtp_weights', None)
        manifest['mtp'] = False
        data = (json.dumps(manifest, indent=2) + '\n').encode()
        (root / 'bundle.json').write_bytes(data)
        root.rename(dest)
    return {'stage_manifest': hashlib.sha256(data).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('l0', type=int)
    parser.add_argument('l1', type=int)
    args = parser.parse_args()
    print(json.dumps(pack(args.source, args.dest, args.l0, args.l1)))
