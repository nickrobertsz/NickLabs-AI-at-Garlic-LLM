"""Regressions at the dynamic planner, catalog and worker cache boundaries."""
from contextlib import closing
from itertools import permutations
import json
from pathlib import Path
import random
import tempfile
import unittest

from nlag_hub import announcements, ftp, placement, stage_ftp, stage_plan
from nlag_hub.catalog import Catalog, Part
from nlag_hub.cluster import NoRoute
from test_provision import LocalFTP, fixture


class Assignment(unittest.TestCase):
    def test_global_assignment_with_missing_edges(self):
        rng = random.Random(901)
        for width in range(1, 6):
            for _ in range(20):
                costs = [[rng.choice([None, 1, 2, 4, 8, 16]) for _ in range(width + 1)] for _ in range(width)]
                feasible = [sum(costs[i][j] for i, j in enumerate(order))
                            for order in permutations(range(width + 1), width)
                            if all(costs[i][j] is not None for i, j in enumerate(order))]
                result = placement.matching(costs)
                if feasible:
                    self.assertEqual(sum(costs[i][j] for i, j in enumerate(result)), min(feasible))
                else:
                    self.assertIsNone(result)

    def test_cost_then_latency_then_spare(self):
        a, b = (Part(Path(), d, n, dict(resident_bytes=100)) for d, n in [('a', 50), ('b', 100)])
        def w(name, hashes, ms):
            return placement.Worker(name, 1, 1000, frozenset(hashes), '', 0, 20, ms)
        workers = [w('a', 'ab', {'b': 5, 'c': 10}), w('b', 'a', {}), w('c', 'a', {})]
        ids, _, _ = placement.assign([[a, b]], workers)
        self.assertEqual(ids, ['b', 'a'])
        # Identical cache hit counts with different upload sizes.
        workers = [w('a', 'ab', {}), w('b', '', {})]
        self.assertEqual(placement.assign([[a, b]], workers)[0], ['b', 'a'])

    def test_spare_can_take_over_large_stage(self):
        small = Part(Path(), 's', 10, dict(resident_bytes=1 << 20))
        big = Part(Path(), 'b', 10, dict(resident_bytes=2 << 20))
        def worker(cid, arena):
            return placement.Worker(cid, arena, 100, frozenset(), '', 0, 1, {})
        workers = [worker('large-a', 2), worker('large-b', 2), worker('small', 1)]
        chains = [[small, big]]
        selected, covered = placement.with_spare(chains, workers, placement.assign(chains, workers))
        self.assertEqual(covered, 2)
        self.assertEqual(selected[0][0], 'small')

    def test_malformed_inventory(self):
        w = dict(arena_mib=4448, free_arena_mib=100, free_disk_bytes=12345,
                 active_sha256='a'*64, cached_partitions=['a'*64])
        self.assertTrue(announcements.valid_worker(w))
        for key, val in [('cached_partitions', ['a'*63]), ('active_sha256', [1]), ('free_disk_bytes', True),
                         ('free_arena_mib', -1), ('arena_mib', 10), ('peer_rtt_ms', {'x': float('nan')})]:
            self.assertFalse(announcements.valid_worker({**w, key: val}))


class LibraryAndCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.catalog = Catalog(self.root)
        self.src = fixture(self.catalog.library / 'tiny')
        self.ranges = stage_plan.plan(self.src.shape, 128, 4448)

    def part(self, ctx):
        ranges = stage_plan.plan(self.src.shape, ctx, 4448)
        return self.catalog.materialize('tiny', self.src, ctx, 4448, ranges)[0]

    def test_retained_catalog_and_runtime_inputs(self):
        part = self.part(128)
        self.assertNotEqual(part.digest, self.part(129).digest)
        catalog = Catalog(self.root)
        view = catalog.snapshot()
        self.assertEqual(view['models']['tiny']['sha256'], self.src.digest)
        self.assertEqual(view['partitions'][part.digest]['planner']['context'], 128)
        self.assertEqual(view['partitions'][part.digest]['bytes'], sum(p.stat().st_size for p in part.folder.iterdir()))
        worker = placement.Worker('only', 4448, 0, frozenset([part.digest]), part.digest, 0, 1, {})
        groups, targets = placement.solve(catalog, {'tiny': dict(agents=3, floor=128, max=False)}, [worker])
        self.assertEqual(groups, {'tiny': [[['only']]]})
        self.assertEqual(targets['only'], part)
        with self.assertRaises(NoRoute):
            placement.solve(catalog, {'tiny': dict(agents=1, floor=256, max=False)}, [worker])
        with self.assertRaises(ValueError):
            catalog.source('../tiny')

    def test_eviction_and_untrusted_cache_hits(self):
        local = LocalFTP(self.root / 'ftp')
        self.addCleanup(local.close)
        old, recent, current, incoming = [self.part(ctx) for ctx in range(100, 104)]
        paths = []
        for part in (old, recent, current):
            receipt = stage_ftp.stage_console(local.cfg, part.folder)
            stage_ftp.activate_console(local.cfg, receipt)
            paths.append(local.root / receipt['remote'][1:])
        with closing(ftp.connect(local.cfg)) as conn:
            stage_ftp.make_room(conn, incoming, incoming.size, [old, recent])
            self.assertTrue(all(p.exists() for p in paths))
            stage_ftp.make_room(conn, current, 0, [old, recent])
            self.assertTrue(all(p.exists() for p in paths))
            with self.assertRaisesRegex(OSError, 'insufficient worker disk'):
                stage_ftp.make_room(conn, incoming, 0, [current])
            # A previous eviction stopped after deleting one verified file.
            (paths[0] / 'kernels.bin').unlink()
            stage_ftp.make_room(conn, incoming, incoming.size - 128, [current, old, recent])
        self.assertFalse(paths[0].exists())
        self.assertTrue(all(p.exists() for p in paths[1:]))
        registry = json.loads((local.root / ftp.MODELS_JSON[1:]).read_bytes())
        self.assertEqual(len(registry['bundles']), 2)
        # Cached manifest still matches; same-size corruption must be repaired.
        weights = paths[-1] / self.src.weights
        with weights.open('r+b') as f:
            f.write(b'!')
        receipt = stage_ftp.stage_console(local.cfg, current.folder)
        self.assertEqual(receipt['uploaded_bytes'], weights.stat().st_size)
        self.assertEqual(stage_ftp.stage_console(local.cfg, current.folder)['uploaded_bytes'], 0)
