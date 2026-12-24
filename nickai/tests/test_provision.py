"""O2 operations against real loopback HTTP and FTP sockets."""
import asyncio
from contextlib import closing
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import struct
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
import warnings

from aiohttp import ClientSession
from aiohttp.test_utils import TestServer
try:
    from pyftpdlib.authorizers import DummyAuthorizer
except ImportError:
    raise unittest.SkipTest('pyftpdlib is installed by verify_O2.sh')
from pyftpdlib.handlers import FTPHandler
from pyftpdlib.ioloop import IOLoop
from pyftpdlib.servers import FTPServer

from nlag_hub import core, ftp, partition, server, stage_ftp, stage_plan
from nlag_hub.cluster import NoRoute
from nlag_hub.provision import placement
from test_hub import FakeConsole


class LocalFTP:
    def __init__(self, root, port=0):
        logging.getLogger('pyftpdlib').setLevel(logging.WARNING)
        root.mkdir()
        self.root = root
        auth = DummyAuthorizer()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            auth.add_anonymous(str(root), perm='elradfmwMT')
        self.commands = []
        commands = self.commands

        class Handler(FTPHandler):
            authorizer = auth

            def pre_process_command(self, line, cmd, arg):
                commands.append((cmd, arg))
                return super().pre_process_command(line, cmd, arg)

        self.server = FTPServer(('127.0.0.1', port), Handler, ioloop=IOLoop())
        self.cfg = dict(host='127.0.0.1', ftp_port=self.server.socket.getsockname()[1])
        self.running = True

        def run():
            while self.running:
                self.server.ioloop.loop(timeout=.01, blocking=False)

        self.thread = Thread(target=run, daemon=True)
        self.thread.start()

    def close(self):
        self.running = False
        self.thread.join()
        self.server.close_all()


class FTPTransfers(unittest.TestCase):
    def test_digest_skip_resume_repair_and_atomic_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = LocalFTP(Path(tmp) / 'ftp')
            self.addCleanup(local.close)
            desired = bytes(range(64)) * 2048
            digest = hashlib.sha256(desired).hexdigest()
            temp = Path(tmp) / 'ftp' / ('file.' + digest[:16] + '.part')
            final = local.root / 'file'
            final.write_bytes(b'x' * len(desired))
            temp.write_bytes(desired[:4031])
            with closing(ftp.connect(local.cfg)) as conn:
                def publish():
                    return stage_ftp.publish(conn, io.BytesIO(desired), '/file', len(desired), digest)
                self.assertEqual(publish(), 'published')
                self.assertIn(('REST', '4031'), local.commands)
                self.assertEqual(final.read_bytes(), desired)
                self.assertFalse(temp.exists())
                local.commands.clear()
                self.assertEqual(publish(), 'skipped')
                self.assertIn(('RETR', '/file'), local.commands)
                self.assertNotIn('STOR', [cmd for cmd, _ in local.commands])
                final.write_bytes(b'previous')
                temp.write_bytes(b'bad prefix')
                self.assertEqual(publish(), 'published')
                self.assertEqual(final.read_bytes(), desired)
                with self.assertRaisesRegex(IOError, 'SHA-256'):
                    stage_ftp.publish(conn, io.BytesIO(b'wrong'), '/file', 5, '0' * 64)
                self.assertEqual(final.read_bytes(), desired)
                self.assertNotIn(('STOR', '/file'), local.commands)


def fixture(root):
    """Small PMD1 file with a separate output matrix and four decoder layers."""
    root.mkdir(parents=True)
    name = 'weights.bin'
    h, m, q, k, dim, vocab, layers = 128, 256, 2, 1, 64, 256, 4
    shapes = [(vocab, h), (h, 0)]
    for _ in range(layers):
        shapes += [(h, 0), (h, 0), (dim, 0), (dim, 0), ((q + 2*k)*dim, h),
                   (h, q*dim), (2*m, h), (h, m)]
    shapes.append((vocab, h))
    records = bytearray()
    with (root / name).open('wb') as f:
        for i, (rows, cols) in enumerate(shapes):
            size = rows * cols * 17 // 16 if cols else rows * 4
            records.extend(partition.RECORD.pack(f.tell(), size, rows, cols, rows*cols, 9 if cols else 0))
            f.write(bytes([i+1]) * size)
        size = f.tell()
    header = struct.pack('<4s10I2f128sQI', b'PMD1', layers, h, m, q, k, dim, vocab, 2048, 1, 2,
                         1e-5, 10000, name.encode(), size, len(shapes))
    (root / 'model.idx').write_bytes(header + struct.pack('<4I3fI', 2, 3, 0, 0, 1, 1, 4, 0) + records)
    for asset in partition.SHARED:
        (root / asset).write_bytes(asset.encode())
    meta = dict(version=1, architecture='qwen3', weights=name, mtp=False, context_length=2048,
                files={p.name: partition.file_info(p) for p in root.iterdir()})
    (root / 'bundle.json').write_bytes(partition.encode(meta))
    return partition.Bundle(root)


class Apply(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = server.create_app(self.root / 'hub')
        self.cluster = self.app[server.FLEET].cluster
        self.bundle = fixture(core.DATA / 'library' / 'test')
        self.arena = next(a for a in range(10, 30) if
                          self.bundle.shape.required(0, 2, 128) <= a * stage_plan.MIB <
                          self.bundle.shape.required(0, 4, 128))
        self.ftps = []
        for i in range(2):
            fake = await FakeConsole().start()
            self.addAsyncCleanup(fake.server.close)
            local = LocalFTP(self.root / str(i))
            self.ftps.append(local)
            self.addCleanup(local.close)
            self.app[server.REGISTRY].add({**local.cfg, 'api_port': fake.port, 'id': f'node-{i}'})
        hub = TestServer(self.app)
        await hub.start_server()
        self.addAsyncCleanup(hub.close)
        self.url = str(hub.make_url('')).rstrip('/')
        for node in self.cluster.fleet.nodes.values():
            await self.cluster.fleet.poll(node)
            node.announcement['gpu_arena_mib'] = self.arena
        self.cluster.configure({'groups': {'other': [['reserved']]}, 'queue_limit': 17})

    async def command(self, *opts):
        p = await asyncio.create_subprocess_exec(sys.executable, '-m', 'nlag_hub.cli', 'cluster', 'apply',
                                                 'test', '--context', '128', *opts,
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                                                 env={**os.environ, 'NLAG_URL': self.url, 'NLAG_KEY': ''})
        stdout, stderr = await p.communicate()
        self.assertEqual(p.returncode, 0, stderr.decode())
        return json.loads(stdout)

    async def test_dense_plan_maximum_and_cap(self):
        # Upgrade the local fixture to the runtime-stride index and its real pack.
        root = self.bundle.root
        idx = bytearray(self.bundle.index)
        struct.pack_into('<I', idx, 196, 3 | 8)
        (root / 'model.idx').write_bytes(idx)
        pack = Path(__file__).resolve().parents[1] / 'hub/assets/dense/dense_ctx_64_1_fp16.bin'
        (root / 'kernels.bin').write_bytes(pack.read_bytes())
        meta = {**self.bundle.meta, 'trained_context': 65536, 'rope_limit': 65536,
                'context_ceiling': 65536, 'kv_precision': 'fp16'}
        for name in ('kernels.bin', 'model.idx'):
            meta['files'][name] = partition.file_info(root / name)
        (root / 'bundle.json').write_bytes(partition.encode(meta))
        for n in self.cluster.fleet.nodes.values():
            n.announcement['gpu_arena_mib'] = 20
        shape = partition.Bundle(root).shape
        async with ClientSession() as client:
            async def plan(**kwargs):
                async with client.post(self.url + '/cluster/plan', json=dict(model='test', **kwargs)) as response:
                    self.assertEqual(response.status, 200, await response.text())
                    return await response.json()
            auto = await plan()
            self.assertGreater(auto['context'], stage_plan.max_context(shape, 0, 4, 20*stage_plan.MIB))
            self.assertEqual(auto['context'], min(r['max_context'] for r in auto['ranges']))
            self.assertEqual(auto['trained_context'], 65536)
            self.assertEqual((await plan(context=2051))['context'], 2051)
            self.assertFalse(any(list(f.root.iterdir()) for f in self.ftps))

    async def test_cli_dry_run_apply_and_repeat(self):
        dry = await self.command('--dry-run')
        self.assertEqual(len(dry['consoles']), 2)
        self.assertTrue(all(c['bundle_bytes'] and c['seconds'] > 0 for c in dry['consoles']))
        self.assertFalse(any(list(f.root.iterdir()) for f in self.ftps))
        self.assertFalse((core.DATA / 'work').exists())
        self.assertNotIn('test', self.cluster.groups)
        with patch('nlag_hub.discovery.default_networks', return_value=[]) as discover:
            applied = await self.command()
            self.assertEqual(discover.call_count, 1)
        self.assertEqual(dry['config'], self.cluster.policy)
        self.assertEqual(applied['config'], dry['config'])
        self.assertEqual(applied['config']['groups']['other'], [[['reserved']]])
        for row, local in zip(dry['consoles'], self.ftps):
            cfg = json.loads((local.root / stage_ftp.LOCAL_CONFIG[1:]).read_bytes())
            folder = local.root / cfg['model_dirs'][0][1:]
            self.assertEqual(sum(p.stat().st_size for p in folder.iterdir()), row['bundle_bytes'])
            self.assertEqual((cfg['role'], cfg['l0'], cfg['l1']), ('stage', row['l0'], row['l1']))
            self.assertEqual(json.loads((local.root / ftp.TRUST_EXTRA[1:]).read_bytes()),
                             [{'stage_manifest': partition.file_info(folder / 'bundle.json')['sha256']}])
            local.commands.clear()
        with patch('nlag_hub.discovery.default_networks', return_value=[]):
            self.assertEqual(await self.command(), applied)
        for local in self.ftps:
            self.assertFalse(any(cmd == 'STOR' for cmd, _ in local.commands))

    async def test_failed_stage_and_stale_policy(self):
        ops = self.app[server.PROVISION]
        before = self.cluster.policy
        args = dict(model='test', context=128)
        with patch.object(stage_ftp, 'stage_console', side_effect=IOError('interrupted')):
            with self.assertRaisesRegex(IOError, 'interrupted'):
                await ops.prepare(args)
        self.assertEqual(self.cluster.policy, before)
        prepared = await ops.prepare(args)
        self.cluster.configure({**before, 'queue_limit': 18})
        with self.assertRaisesRegex(NoRoute, 'policy changed'):
            await ops.commit(prepared['prepared'], prepared['config'])
        self.assertNotIn('test', self.cluster.groups)
        self.assertTrue(all(not (f.root / stage_ftp.LOCAL_CONFIG[1:]).exists() for f in self.ftps))

    @unittest.skipUnless(os.environ.get('JSDOM_FROM'), 'jsdom required')
    async def test_live_cluster_dashboard(self):
        self.cluster.configure({'groups': {'test': [['node-0', ['node-1', 'spare']]]}})
        for node in self.cluster.fleet.nodes.values():
            node.status.update(role='stage', loaded='test', stage_port=41435)
            node.tags = [{'name': 'test'}]
        lease = await self.cluster.acquire('test', 'speaker', None)
        task = asyncio.create_task(self.cluster.acquire('test', '<waiting-agent>', None))
        await asyncio.sleep(0)
        try:
            p = await asyncio.create_subprocess_exec(
                'node', str(Path(__file__).parent / 'ui/cluster.test.mjs'),
                env={**os.environ, 'HUB_URL': self.url, 'ARENA': str(self.arena)})
            self.assertEqual(await asyncio.wait_for(p.wait(), 15), 0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.cluster.release(lease)

    async def test_missing_target_and_invalid_inputs(self):
        self.cluster.fleet.nodes['node-1'].fenced = True
        with self.assertRaises(NoRoute):
            placement(self.cluster, 'test', self.bundle.shape, 128)
        with self.assertRaisesRegex(ValueError, 'context'):
            await self.app[server.PROVISION].prepare(dict(model='test', context=2049))
        ranges = stage_plan.plan(self.bundle.shape, 128, self.arena)
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            self.bundle.describe('test', [ranges[0], {**ranges[1], 'l0': 0}], 128, self.arena)
        stages = self.bundle.describe('test', ranges, 128, self.arena)
        with (self.bundle.root / 'weights.bin').open('r+b') as corrupt:
            corrupt.write(b'!')
        with self.assertRaisesRegex(ValueError, 'source manifest'):
            self.bundle.write(stages, self.root / 'out')
        self.assertFalse((self.root / 'out').exists())
