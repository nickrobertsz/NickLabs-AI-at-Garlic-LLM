"""Convert the text decoder of Qwen/Qwen3.5-27B one safetensors shard at a time.

Use a local HF snapshot (--source) or download the pinned revision one shard at
a time (--download-cache). Only the converter's private temporary shards expire.
"""
import argparse
import fcntl
import os
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'hub/hub'))
from nlag_hub.convert.hybrid27 import NAME, finish, layout, supported, write_shards
from nlag_hub.convert.qwen35 import sha
from nlag_hub.convert.sources import HFSource

REPO = 'Qwen/Qwen3.5-27B'
REV = '81a287ca484a5e71148f5beb7f367bb5286d70f9'


def fetch(name, dest, resume=False):
    url = f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'
    subprocess.run(['curl', '-fsSL', '--retry', '5', '--retry-all-errors', '--connect-timeout', '20',
                    *(['-C', '-'] if resume else []), '-o', str(dest), url], check=True)


@contextmanager
def shard_file(source, cache, filename, expected):
    if Path(filename).name != filename or not filename.endswith('.safetensors'):
        raise ValueError('invalid shard name')
    if source:
        if sha(source/filename) != expected:
            raise ValueError(f'{filename} differs from the pinned revision')
        yield source / filename
        return
    # Use a private staging directory so a retry reuses a completed download.
    staging = cache / 'incoming'
    staging.mkdir(exist_ok=True)
    path = staging / filename
    with (staging/(filename+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists() or sha(path) != expected:
            partial = path.with_suffix('.safetensors.part')
            fetch(filename, partial, resume=True)
            if sha(partial) != expected:
                partial.unlink()
                raise ValueError(f'download SHA-256 mismatch for {filename}')
            partial.replace(path)
        yield path
        path.unlink(missing_ok=True)


def convert(source, cache, dest, kernels, reference):
    if dest.exists():
        raise FileExistsError(dest)
    root = source or cache
    if not source:
        cache.mkdir(exist_ok=True, parents=True)
        for name in ('config.json', 'model.safetensors.index.json', 'tokenizer.json'):
            fetch(name, root/name)
    src = HFSource(root)
    if not supported(src.cfg):
        raise ValueError('expected the 27B text decoder')
    meta, spans = layout(src.cfg)
    hashes = json.loads((Path(__file__).with_name('qwen35_27b_shards.json')).read_text())
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / ('.'+dest.name+'.converting')
    staging.mkdir(exist_ok=True)
    with (staging/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dest.exists():
            raise FileExistsError(dest)
        bundle = staging/'bundle'
        bundle.mkdir(exist_ok=True)
        weights = NAME+'.bin'
        journal = staging/'completed.json'
        fingerprint = [REV, sha(root/'config.json'), sha(root/'model.safetensors.index.json'),
                       str(reference.resolve()) if reference else None]
        state = json.loads(journal.read_text()) if journal.exists() else dict(inputs=fingerprint, shards=[])
        if state['inputs'] != fingerprint:
            raise ValueError(f'conversion inputs differ from {journal}')
        with (bundle/weights).open('r+b' if state['shards'] else 'w+b') as out:
            if state['shards'] and out.seek(0, 2) != meta['size']:
                raise ValueError('partial output has unexpected size')
            out.truncate(meta['size'])

            def commit(filename):
                out.flush()
                os.fsync(out.fileno())
                state['shards'].append(filename)
                pending = journal.with_suffix('.tmp')
                pending.write_text(json.dumps(state))
                pending.replace(journal)

            write_shards(out, src, meta, spans, lambda n: shard_file(source, cache, n, hashes[n]),
                         lambda name, fraction: print(name, flush=True), lambda: False, reference,
                         state['shards'], commit)
        finish(bundle, src, meta, kernels, f'{REPO}@{REV}')
        bundle.rename(dest)
        journal.unlink()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--source', type=Path)
    group.add_argument('--download-cache', type=Path)
    ap.add_argument('--reference', type=Path, help='save HF float32 layers 0 and 3 for numerical verification')
    ap.add_argument('kernels', type=Path)
    ap.add_argument('bundle', type=Path)
    args = ap.parse_args()
    convert(args.source, args.download_cache, args.bundle, args.kernels, args.reference)
