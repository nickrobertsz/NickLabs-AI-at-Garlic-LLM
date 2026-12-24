"""O1 routing and discovery contracts. All HTTP traffic stays on loopback."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import ClientPayloadError, ClientSession, web
from aiohttp.test_utils import TestClient, TestServer
from dnslib import DNSRecord, PTR, QTYPE, RR, SRV

from nlag_hub import announcements as ann, core, server
from nlag_hub.cluster import Cluster
from nlag_hub.fleet import Fleet


def packet(cid='fat', host='192.168.2.5', **changes):
    fields = dict(app='nicklabs-native', build='E3', title_id='NLNA00001', console_id=cid, ip=host,
                  api_port=11434, stage_port=41435, role='single', models=['test'], gpu_arena_mib=4448,
                  ctx_limit=8192, busy=False)
    return json.dumps({**fields, **changes}).encode()


class Discovery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        data = Path(self.temp.name)
        self.app = server.create_app(data)
        self.addCleanup(self.app[server.CAPTURE].close)
        self.d = self.app[server.DISCOVERY]
        self.f = self.d.fleet
        self.udp = ann.Listener(self.d, False)

    async def test_advertise_two_consoles_move_expire(self):
        started = time.monotonic()
        for cid, ip in [('fat', '192.168.2.5'), ('slim', '10.0.0.7')]:
            self.udp.datagram_received(packet(cid, ip), (ip, 41434))
        # Exercise the actual /cluster handler without starting any discovery/poll sockets.
        response = await server.cluster_status(Mock(app=self.app))
        report = json.loads(response.body)
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(report['groups']['test']['replicas'], [['fat'], ['slim']])
        node, other = self.f.nodes.values()
        item = report['consoles'][0]
        self.assertEqual((item['role'], item['gpu_arena_mib'], item['ctx_limit'], item['models'][0]['name']),
                         ('single', 4448, 8192, 'test'))
        self.f.get = AsyncMock(return_value=None)
        await self.f.poll(node)
        self.assertTrue(node.online)
        # Advance heartbeat age without sleeping or changing system time.
        node.beacon_at -= 20
        ongoing = await self.f.cluster.acquire('test', 'A', 'fat')
        await self.f.poll(node)
        self.assertFalse(node.online)
        self.assertTrue(ongoing.lost.is_set())
        self.f.cluster.release(ongoing)
        lease = await self.f.cluster.acquire('test', 'A')
        self.assertEqual(lease.chain, (other,))
        self.f.cluster.release(lease)
        ip = '172.16.0.4'
        self.udp.datagram_received(packet(host=ip, role='stage'), (ip, 41434))
        self.assertEqual(len(self.f.nodes), 2)
        self.assertEqual(self.f.nodes['fat'].cfg['host'], ip)
        self.assertEqual(self.f.nodes['fat'].role, 'stage')
        self.assertEqual(core.Registry().get('fat')['host'], ip)

    async def test_udp_beacons_over_loopback_sockets(self):
        loop = asyncio.get_running_loop()
        receiver, _ = await loop.create_datagram_endpoint(lambda: self.udp, local_addr=('127.0.0.1', 0))
        sender, _ = await loop.create_datagram_endpoint(asyncio.DatagramProtocol, local_addr=('127.0.0.1', 0))
        try:
            with patch.object(ann, 'lan', lambda host: host == '127.0.0.1'):
                for port in (20001, 20002):
                    sender.sendto(packet(f'ps4-{port}', '127.0.0.1', api_port=port), receiver.get_extra_info('sockname'))
                async def wait_for_both():
                    while len(self.f.nodes) < 2:
                        await asyncio.sleep(.01)
                await asyncio.wait_for(wait_for_both(), 2)
            self.assertEqual(set(self.f.nodes), {'ps4-20001', 'ps4-20002'})
        finally:
            sender.close()
            receiver.close()

    async def test_sweep_then_beacon_preserves_placement_id_after_dhcp(self):
        old, new = '10.0.0.8', '10.0.0.9'
        cid = self.d.register(old, 11434).id
        for host in (old, new):
            self.udp.datagram_received(packet(host=host), (host, 42))
        self.assertEqual(list(self.f.nodes), [cid])
        self.assertEqual(self.f.nodes[cid].cfg['host'], new)

    async def test_only_rfc1918_source_no_redirect_from_payload(self):
        for addr in ('8.8.8.8', '127.0.0.1', '169.254.2.3', '100.64.0.1', '172.32.1.1', '::1'):
            self.udp.datagram_received(packet(host=addr), (addr, 42))
        host = '10.2.3.4'
        for raw in (packet(host='10.2.3.5'), packet(host=host, api_port=65536), packet(host=host, models=[{}]),
                    packet(host=host, role='other'), b'null', b'[]', b'{', b'x' * 20000):
            self.udp.datagram_received(raw, (host, 42))
        self.assertEqual(self.f.nodes, {})
        self.d.settings.values['ignored_hosts'] = [host]
        self.udp.datagram_received(packet(host=host), (host, 42))
        self.assertEqual(self.f.nodes, {})

    async def test_dns_sd_service_resolution_uses_source(self):
        listener = ann.Listener(self.d, True)
        listener.transport = Mock()
        self.d.service = Mock()
        name = 'Slim.' + ann.SERVICE
        response = DNSRecord.parse(ann.question(ann.SERVICE, 'PTR')).reply()
        response.add_answer(RR(ann.SERVICE, QTYPE.PTR, ttl=10, rdata=PTR(name)))
        listener.datagram_received(response.pack(), ('10.3.4.5', 5353))
        query, dest = listener.transport.sendto.call_args.args
        self.assertEqual((str(DNSRecord.parse(query).q.qname), DNSRecord.parse(query).q.qtype, dest),
                         (name.lower(), QTYPE.SRV, ann.MDNS))
        response.add_ar(RR(name, QTYPE.SRV, ttl=10, rdata=SRV(0, 0, 1234, 'untrusted.example.')))
        for host in ('8.8.8.8', '10.3.4.5'):
            listener.datagram_received(response.pack(), (host, 5353))
        self.d.service.assert_called_once_with('10.3.4.5', 1234)


class ClusterAPI(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = patch.dict(os.environ, NLAG_CAPTURE='0', NLAG_DISCOVERY='0')
        env.start()
        self.addCleanup(env.stop)
        self.app = server.create_app(self.temp.name)
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.f = self.app[server.FLEET]
        self.cluster = self.f.cluster
        self.calls = []
        self.failure = {}
        self.hold = {}
        self.streaming = set()
        self.entered = asyncio.Event()
        self.session = ClientSession()
        self.addAsyncCleanup(self.session.close)
        for cid in ('head', 'middle', 'spare', 'solo'):
            async def handle(request, cid=cid):
                if request.path == '/native/status':
                    return web.json_response(self.f.nodes[cid].status)
                if request.path == '/api/tags':
                    return web.json_response({'models': [{'name': 'm'}]})
                if request.path == '/hop':
                    return web.json_response({'id': cid})
                agent = request.headers.get('X-Agent-Id')
                self.calls.append((cid, agent, request.path))
                if cid in self.streaming:
                    stream = web.StreamResponse(headers={'Content-Type': 'text/event-stream', 'X-NickLabs-Chain': 'head,middle'})
                    await stream.prepare(request)
                    await stream.write(b'data: partial\n\n')
                    await self.hold[cid].wait()
                    return stream
                if cid in self.hold:
                    self.entered.set()
                    await self.hold[cid].wait()
                if cid in self.failure:
                    return web.json_response({'error': 'gpu_fenced'}, status=503)
                chain = json.loads(request.headers.get('X-NickLabs-Stages', '[]'))
                ids = [cid]
                for _, host, port in chain[1:]:
                    async with self.session.get(f'http://{host}:{port}/hop') as hop:
                        ids.append((await hop.json())['id'])
                return web.json_response({'chain': ids, 'agent': agent}, headers={'X-NickLabs-Chain': ','.join(ids)})
            upstream = web.Application()
            upstream.router.add_route('*', '/{path:.*}', handle)
            srv = TestServer(upstream)
            await srv.start_server()
            self.addAsyncCleanup(srv.close)
            self.f.registry.add(dict(id=cid, host='127.0.0.1', api_port=srv.port))
            self.f.sync()
            n = self.f.nodes[cid]
            n.online = True
            n.status = {'app': 'nicklabs-native', 'loaded': 'm', 'role': 'single' if cid == 'solo' else 'stage',
                        'stage_port': srv.port, 'gpu_arena_mib': 2048}
            n.tags = [{'name': 'm'}]

    async def configure(self, replicas, **policy):
        response = await self.client.put('/cluster/config', json={'groups': {'m': replicas}, **policy})
        self.assertEqual(response.status, 200, await response.text())

    async def post(self, path='/api/chat', agent='speaker', **body):
        return await self.client.post(path, json={'model': 'm', 'user': agent, **body})

    async def test_config_plan_persistence_and_validation(self):
        r = await self.client.post('/cluster/plan', json={'model': 'm', 'context': 8192, 'required_mib': 6144})
        self.assertEqual(len((await r.json())['stages']), 3)
        r = await self.client.post('/cluster/plan', json={'model': 'm', 'context': 8192, 'required_mib': 9000})
        self.assertEqual((r.status, r.headers['Retry-After']), (503, '1'))
        r = await self.client.post('/cluster/plan', json={'model': 'Qwen3.5-9B', 'context': 16384,
                                                          'arena_mib': 2048})
        layout = await r.json()
        self.assertEqual(len(layout['stages']), 3)
        self.assertEqual(layout['ranges'][0]['l0'], 0)
        self.assertEqual(layout['ranges'][-1]['l1'], 32)
        self.assertTrue(all(s['bytes'] <= 2048 << 20 for s in layout['ranges']))
        await self.configure([['head', ['middle', 'spare']], ['solo']])
        restored = Cluster(self.f, self.cluster.path)
        self.assertEqual(restored.policy, self.cluster.policy)
        bad = await self.client.put('/cluster/config', json={'groups': {'m': [['head', 'head']]}})
        self.assertEqual(bad.status, 400)
        self.assertEqual(restored.policy, Cluster(self.f, self.cluster.path).policy)

    async def test_protocols_and_chain_repair(self):
        await self.configure([['head', ['middle', 'spare']]])
        for path, body in [('/api/generate', {'options': {'agent': 'ollama'}}),
                           ('/v1/chat/completions', {'user': 'openai'}),
                           ('/v1/messages', {'metadata': {'user_id': 'anthropic'}})]:
            r = await self.post(path, agent='', **body)
            result = await r.json()
            self.assertEqual((r.status, result['chain']), (200, ['head', 'middle']))
            self.assertIn(result['agent'], ('ollama', 'openai', 'anthropic'))
        self.hold['head'] = asyncio.Event()
        task = asyncio.create_task(self.post('/v1/messages'))
        await asyncio.wait_for(self.entered.wait(), 2)
        self.f.nodes['middle'].online = False
        del self.hold['head']
        self.cluster.health_changed()
        r = await asyncio.wait_for(task, 2)
        self.assertEqual((await r.json())['chain'], ['head', 'spare'])
        self.assertEqual(len(self.calls), 5)
        self.assertFalse(self.cluster.owners)

    async def test_fence_failover_and_affinity(self):
        await self.configure([['head', 'middle'], ['solo']])
        self.failure['head'] = True
        for _ in range(2):
            r = await self.post()
            self.assertEqual((await r.json())['chain'], ['solo'])
        self.assertEqual([c[0] for c in self.calls], ['head', 'solo', 'solo'])
        self.assertTrue(self.f.nodes['head'].fenced)
        self.failure['solo'] = True
        r = await self.post()
        self.assertEqual((r.status, r.headers['Retry-After']), (503, '1'))
        self.f.nodes['solo'].status['backend'] = {'gpu_fenced': False}
        await self.f.poll(self.f.nodes['solo'])
        self.assertTrue(self.f.nodes['solo'].healthy)

    async def test_committed_stream_is_never_replayed(self):
        await self.configure([['head', 'middle'], ['solo']])
        self.hold['head'] = asyncio.Event()
        self.streaming.add('head')
        r = await self.post()
        self.assertEqual(await r.content.readline(), b'data: partial\n')
        self.f.nodes['middle'].online = False
        self.cluster.health_changed()
        with self.assertRaises(ClientPayloadError):
            await asyncio.wait_for(r.read(), 2)
        self.assertEqual([call[0] for call in self.calls], ['head'])

    async def test_rate_queue_and_task_cancellation(self):
        await self.configure([['solo']], queue_limit=1, agent_limits={'limited': 1})
        self.assertEqual((await self.post(agent='limited')).status, 200)
        r = await self.post(agent='limited')
        self.assertEqual(r.status, 429)
        self.assertGreater(int(r.headers['Retry-After']), 0)
        self.hold['solo'] = asyncio.Event()
        active = asyncio.create_task(self.post(agent='active'))
        await asyncio.wait_for(self.entered.wait(), 2)
        queued = asyncio.create_task(self.post(agent='queued'))
        for _ in range(100):
            if self.cluster.queued('m'):
                break
            await asyncio.sleep(.01)
        r = await self.post(agent='overflow')
        self.assertEqual((r.status, r.headers['Retry-After']), (429, '1'))
        for task in (queued, active):
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        for _ in range(100):
            if not self.cluster.owners and not self.cluster.queued('m'):
                break
            await asyncio.sleep(.01)
        self.assertFalse(self.cluster.owners)
        self.assertEqual(self.cluster.queued('m'), {})
        self.assertNotIn(('solo', 'queued', '/api/chat'), self.calls)

    async def test_priority_aging_and_cancel_at_handoff(self):
        await self.configure([['solo']])
        active = await self.cluster.acquire('m', 'active')
        low = asyncio.create_task(self.cluster.acquire('m', 'low'))
        high = asyncio.create_task(self.cluster.acquire('m', 'high', priority=2))
        await asyncio.sleep(0)
        self.cluster.release(active)
        self.assertFalse(low.done())
        high_lease = await high
        self.cluster.pending['m'][0].since -= 5
        another = asyncio.create_task(self.cluster.acquire('m', 'high', priority=2))
        await asyncio.sleep(0)
        self.cluster.release(high_lease)
        self.assertEqual(self.cluster.owners['solo'].agent, 'low')
        low.cancel()   # admitted, cancelled before resuming the task
        with self.assertRaises(asyncio.CancelledError):
            await low
        self.cluster.release(await asyncio.wait_for(another, 1))
        self.assertFalse(self.cluster.owners)
