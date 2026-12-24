"""Hub-owned source bundles and immutable O2 partitions, indexed by manifest digest."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

from . import partition

MODEL_ID = re.compile(r'[A-Za-z0-9_-][A-Za-z0-9._-]{0,95}')


@dataclass(frozen=True)
class Part:
    folder: Path
    digest: str
    size: int
    stage: dict


class Catalog:
    def __init__(self, data):
        self.library = data / 'library'
        self.root = data / 'partitions'
        self.parts = {}
        for path in sorted(self.root.glob('*/*/*/bundle.json')):
            self.read_part(path.parent)

    def read_part(self, folder):
        raw = (folder / 'bundle.json').read_bytes()
        manifest = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        size = len(raw) + sum(info['bytes'] for info in manifest['files'].values())
        part = Part(folder, digest, size, manifest['stage'])
        self.parts[digest] = part
        return part

    def source(self, name):
        if not isinstance(name, str) or not MODEL_ID.fullmatch(name):
            raise ValueError('invalid library model ID')
        return partition.Bundle(self.library / name)

    def snapshot(self):
        sources = {}
        for path in sorted(self.library.glob('*/bundle.json')):
            name = path.parent.name
            src = self.source(name)
            sources[name] = dict(sha256=src.digest, files=src.meta['files'],
                                 bytes=path.stat().st_size + sum(f['bytes'] for f in src.meta['files'].values()),
                                 planner=asdict(src.shape), context_length=src.meta['context_length'])
        return dict(models=sources, partitions={p.digest: dict(bytes=p.size, **p.stage)
                                                for p in self.parts.copy().values()})

    def destination(self, name, src, context, arena, ranges):
        request = dict(source=src.digest, context=context, arena=arena, ranges=ranges)
        key = hashlib.sha256(partition.encode(request)).hexdigest()
        return self.root / name / key

    def preview(self, name, src, context, arena, ranges):
        folder = self.destination(name, src, context, arena, ranges)
        if folder.exists():
            return [self.read_part(folder / str(i)) for i in range(len(ranges))]
        return [Part(folder / str(i), '', p['bundle_bytes'], p['manifest']['stage'])
                for i, p in enumerate(src.describe(name, ranges, context, arena))]

    def materialize(self, name, src, context, arena, ranges):
        folder = self.destination(name, src, context, arena, ranges)
        if not folder.exists():
            src.write(src.describe(name, ranges, context, arena), folder)
        return [self.read_part(folder / str(i)) for i in range(len(ranges))]
