"""Drive the hub and 64 simulated consoles over loopback HTTP for ten minutes."""
import argparse
import asyncio
from collections import Counter
from contextlib import AsyncExitStack
import json
import os
import random
import tempfile
import time

from aiohttp import ClientSession, TCPConnector, web
from aiohttp.test_utils import TestServer

from nlag_hub import server


class Console:
    def __init__(self, cid, model, width, index):
        self.id, self.model, self.width, self.index = cid, model, width, index
        self.online = True
        self.owner = None
        self.port = None

    async def status(self, request):
        if not self.online:
            return web.Response(status=503)
        return web.json_response(dict(app='nicklabs-native', loaded=self.model, gpu_arena_mib=4448,
                                      role='stage' if self.width > 1 else 'single', stage_index=self.index,
                                      stage_port=self.port, backend={'gpu_fenced': False}))

    async def tags(self, request):
        return web.json_response({'models': [{'name': self.model}]})


class Simulation:
    def __init__(self):
        self.nodes, self.groups = {}, {}
        self.submitted, self.finished, self.attempts = {}, set(), Counter()
        self.counts = Counter()
        self.repairs = self.faults = 0
        self.max_wait = 0
        self.rng = random.Random(41034)
        for model, count, width in [('small', 8, 1), ('medium', 8, 2), ('chat', 8, 1), ('large', 3, 8)]:
            self.groups[model] = []
            for replica in range(count):
                chain = []
                for stage in range(width):
                    slot = []
                    for _ in range(2 if model == 'large' and replica == 0 else 1):
                        cid = f'n{len(self.nodes)}'
                        self.nodes[cid] = Console(cid, model, width, stage)
                        slot.append(cid)
                    chain.append(slot)
                self.groups[model].append(chain)
        self.spares = {slot[1] for slot in self.groups['large'][0]}
        assert len(self.nodes) == 64

    async def generate(self, head, request):
        body = await request.json()
        key = body['prompt']
        route = json.loads(request.headers.get('X-NickLabs-Stages', '[]'))
        ids = [item[0] for item in route] or [head.id]
        chain = [self.nodes[cid] for cid in ids]
        assert len(chain) == head.width and chain[0] is head and body['model'] == head.model
        assert all(n.model == head.model and n.index == i for i, n in enumerate(chain))
        assert all(port == n.port and host == '127.0.0.1' for (_, host, port), n in zip(route, chain))
        self.attempts[key] += 1
        self.max_wait = max(self.max_wait, time.monotonic() - self.submitted[key])
        self.repairs += int(bool(self.spares.intersection(ids)))
        for n in chain:
            if not n.online:
                return web.Response(status=502, headers={'X-NickLabs-Failed-Stage': n.id})
            assert n.owner is None, f'GPU {n.id} allocated to both {n.owner} and {key}'
        for n in chain:
            n.owner = key
        try:
            # Simulated compute and activation transport for every generated token.
            tokens = self.rng.randint(8, 20)
            hop = self.rng.uniform(.004, .011)
            await asyncio.sleep(hop + tokens * (1 / self.rng.uniform(16, 32) + (len(chain) - 1) * hop))
            for n in chain:
                if not n.online:
                    return web.Response(status=502, headers={'X-NickLabs-Failed-Stage': n.id})
            assert key not in self.finished
            self.finished.add(key)
            return web.json_response({'response': key, 'done': True}, headers={'X-NickLabs-Chain': ','.join(ids)})
        finally:
            for n in chain:
                n.owner = None

    async def setup(self, stack):
        os.environ.update(NLAG_CAPTURE='0', NLAG_DISCOVERY='0')
        data = stack.enter_context(tempfile.TemporaryDirectory())
        app = server.create_app(data)
        for n in self.nodes.values():
            upstream = web.Application()
            upstream.router.add_get('/native/status', n.status)
            upstream.router.add_get('/api/tags', n.tags)
            async def infer(request, head=n):
                return await self.generate(head, request)
            upstream.router.add_post('/api/generate', infer)
            srv = TestServer(upstream)
            await srv.start_server()
            stack.push_async_callback(srv.close)
            n.port = srv.port
            app[server.REGISTRY].add(dict(id=n.id, host='127.0.0.1', api_port=n.port))
        app[server.SETTINGS].values['poll_seconds'] = 1
        self.hub = TestServer(app)
        await self.hub.start_server()
        stack.push_async_callback(self.hub.close)
        self.http = await stack.enter_async_context(ClientSession(connector=TCPConnector(limit=0)))
        async with self.http.put(self.hub.make_url('/cluster/config'), json={'groups': self.groups}) as response:
            assert response.status == 200, await response.text()
        async def ready():
            while True:
                async with self.http.get(self.hub.make_url('/cluster')) as response:
                    groups = (await response.json())['groups']
                if all(len(groups[m]['replicas']) == len(v) for m, v in self.groups.items()):
                    return
                await asyncio.sleep(.02)
        await asyncio.wait_for(ready(), 10)

    async def client(self, i, deadline):
        model = list(self.groups)[i % 4]
        headers = {'X-Agent-Id': f'agent-{i}', 'X-Agent-Priority': str(i % 3)}
        url = self.hub.make_url('/api/generate')
        while time.monotonic() < deadline:
            key = f'{i}/{self.counts[i]}'
            self.submitted[key] = time.monotonic()
            async with self.http.post(url, headers=headers, json={'model': model, 'prompt': key, 'stream': False}) as response:
                assert response.status == 200, (key, response.status, await response.text())
                assert (await response.json())['response'] == key
            self.counts[i] += 1
            await asyncio.sleep(self.rng.uniform(.04, .16))

    async def chaos(self, deadline):
        while time.monotonic() < deadline:
            await asyncio.sleep(min(4, max(0, deadline - time.monotonic())))
            if time.monotonic() >= deadline:
                return
            cid = self.groups['large'][self.faults % 2][1 + self.faults % 7][0]
            self.nodes[cid].online = False
            self.faults += 1
            await asyncio.sleep(2)
            self.nodes[cid].online = True

    async def run(self, seconds):
        async with AsyncExitStack() as stack:
            await self.setup(stack)
            start, cpu_start = time.monotonic(), time.process_time()
            deadline = start + seconds
            await asyncio.gather(self.chaos(deadline), *(self.client(i, deadline) for i in range(500)))
            elapsed, cpu = time.monotonic() - start, time.process_time() - cpu_start
            retries = sum(self.attempts.values()) - len(self.finished)
            assert self.finished == self.submitted.keys() and sum(self.counts.values()) == len(self.finished)
            assert len(self.counts) == 500 and self.max_wait < 150, 'starvation bound exceeded'
            assert self.faults and self.repairs and retries
            assert cpu < elapsed and all(n.owner is None for n in self.nodes.values())
            async with self.http.get(self.hub.make_url('/cluster')) as response:
                assert all(not g['active'] and not g['queued'] for g in (await response.json())['groups'].values())
            print(json.dumps(dict(consoles=64, groups=4, agents=500, load_seconds=seconds, elapsed_s=round(elapsed, 2),
                                  cpu_s=round(cpu, 2), cpu_cores=round(cpu/elapsed, 4), requests=len(self.finished),
                                  min_completed_per_agent=min(self.counts.values()), max_wait_s=round(self.max_wait, 2),
                                  stage_deaths=self.faults, retried_attempts=retries, spare_stage_attempts=self.repairs),
                             sort_keys=True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=int, default=600)
    asyncio.run(Simulation().run(parser.parse_args().seconds))
