"""Console health, model lifecycle and streaming proxy for the cluster scheduler."""
import asyncio
import collections
import json
import statistics
import time

import aiohttp
from aiohttp import web

from . import core, protocol
from .cluster import Cluster, NoRoute


class ConsoleGate:
    """Async admission gate: concurrency 1, round-robin across agents."""

    def __init__(self):
        self.busy = False
        self.current = ''
        self.waiters = []           # [seq, agent, future]
        self.seq = 0
        self.served = 0
        self.last_served = {}       # agent -> admission counter
        self.since = 0.0

    def depth(self):
        return len(self.waiters) + (1 if self.busy else 0)

    async def acquire(self, agent):
        if not self.busy and not self.waiters:
            self._admit(agent)
            return
        fut = asyncio.get_running_loop().create_future()
        self.seq += 1
        entry = [self.seq, agent, fut]
        self.waiters.append(entry)
        try:
            await fut
        except BaseException:
            if entry in self.waiters:
                self.waiters.remove(entry)
            elif fut.done() and not fut.cancelled():
                self.release()   # we were admitted at the very moment we were cancelled: pass the turn on
            raise

    def _admit(self, agent):
        self.busy = True
        self.current = agent
        self.served += 1
        self.last_served[agent] = self.served
        self.since = time.time()
        if len(self.last_served) > 512:
            self.last_served.pop(next(iter(self.last_served)))

    def release(self):
        self.busy = False
        self.current = ''
        if not self.waiters:
            return
        best = min(self.waiters, key=lambda w: (self.last_served.get(w[1], 0), w[0]))
        self.waiters.remove(best)
        self._admit(best[1])
        if not best[2].done():
            best[2].set_result(True)
        else:
            self.release()

    def snapshot(self):
        queued = collections.Counter(w[1] or 'anonymous' for w in self.waiters)
        return {'speaking': (self.current or 'anonymous') if self.busy else '', 'queued': dict(queued), 'speaking_for_s': round(time.time() - self.since, 1) if self.busy else 0}


class Node:
    def __init__(self, cfg):
        self.cfg = cfg
        self.online = False
        self.status = None
        self.announcement = {}
        self.cache_inventory = None
        self.rtt_ms = 10.0
        self.beacon_at = 0.0
        self.fenced = False
        self.tags = []
        self.tags_at = 0.0
        self.error = ''
        self.last_seen = 0.0
        self.gate = ConsoleGate()
        self.pending = None   # {"action": "load"|"unload", "model": ..., "since": ...}
        self.used = 0.0       # last time a request was routed here (tie-break)

    @property
    def id(self):
        return self.cfg['id']

    @property
    def url(self):
        return f"http://{self.cfg['host']}:{self.cfg['api_port']}"

    @property
    def loaded(self):
        return (self.status or {}).get('loaded') or ''

    @property
    def healthy(self):
        return self.online and not self.fenced

    @property
    def role(self):
        return (self.status or {}).get('role', self.announcement.get('role', 'single'))

    @property
    def arena(self):
        return (self.status or {}).get('gpu_arena_mib', self.announcement.get('gpu_arena_mib', 4448))

    @property
    def stage_port(self):
        return (self.status or {}).get('stage_port', self.announcement.get('stage_port'))

    @property
    def stage_index(self):
        return (self.status or {}).get('stage_index', self.announcement.get('stage_index'))

    def installed(self):
        return [m['name'] for m in self.tags if isinstance(m, dict) and isinstance(m.get('name'), str)]

    def summary(self):
        st = self.status or {}
        be = st.get('backend') if isinstance(st.get('backend'), dict) else {}
        return {'id': self.id, 'name': self.cfg['name'], 'host': self.cfg['host'], 'online': self.online, 'loaded': self.loaded if self.online else '',
                'models': [{'name': m['name'], 'size': m.get('size'), 'loaded': self.online and m['name'] == self.loaded} for m in self.tags if isinstance(m, dict) and 'name' in m],
                'uptime_s': st.get('uptime_s'), 'build': st.get('build', self.announcement.get('build')), 'ctx_limit': st.get('ctx_limit', self.announcement.get('ctx_limit')), 'gpu_reserved_bytes': be.get('gpu_reserved_bytes'),
                'tokens_per_second': be.get('tokens_per_second'), 'requests': st.get('requests'), 'errors': st.get('errors'), 'http': st.get('http'),
                'busy': bool(self.gate.busy or st.get('active_requests') or st.get('busy', self.announcement.get('busy', False))),
                'agents': self.gate.snapshot(), 'quarantined': self.fenced, 'role': self.role, 'gpu_arena_mib': self.arena, 'stage_port': self.stage_port, 'stage_index': self.stage_index, 'node_agents': st.get('agents'), 'pending': self.pending, 'error': '' if self.online else self.error,
                'worker': self.announcement.get('worker'), 'last_seen': self.last_seen, 'allow_release': (st.get('config') or {}).get('allow_release_restart')}


class Fleet:
    def __init__(self, registry, settings, log=lambda *a, **k: None):
        self.registry, self.settings, self.log = registry, settings, log
        self.nodes = {}
        self.session = None
        self.upstream = None
        self.metrics = collections.deque(maxlen=5000)   # (time, http status, ttft ms | None, console, agent)
        self.sticky = {}        # (agent, model) -> console id
        self.agents_seen = {}   # agent -> {"last": ts, "console": id, "requests": n}
        self._task = None
        self._seen_version = -1
        self.cluster = Cluster(self, core.DATA / 'cluster.json')

    # ------------------------------------------------------------------ lifecycle
    async def start(self):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, connect=5, sock_connect=5, sock_read=1800))
        self.upstream = aiohttp.ClientSession(timeout=self.session.timeout, connector=aiohttp.TCPConnector(limit=0))
        self.sync()
        self._task = asyncio.create_task(self._poll_loop())

    async def stop(self):
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        if self.upstream:
            await self.upstream.close()
        if self.session:
            await self.session.close()

    def sync(self):
        """Make `nodes` match the registry (consoles can be added and removed while running)."""
        want = {c['id']: c for c in self.registry.list()}
        for cid in list(self.nodes):
            if cid not in want:
                del self.nodes[cid]
        for cid, c in want.items():
            n = self.nodes.get(cid)
            if n and (n.cfg['host'], n.cfg['api_port']) == (c['host'], c['api_port']):
                n.cfg = c
            else:
                self.nodes[cid] = Node(c)
        self._seen_version = self.registry.version
        self.cluster.health_changed()

    async def _poll_loop(self):
        while True:
            try:
                if self._seen_version != self.registry.version:
                    self.sync()
                await asyncio.gather(*[self.poll(n) for n in list(self.nodes.values())], return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the poller must never die
                self.log('hub', f'poll error {type(exc).__name__}: {exc}')
            await asyncio.sleep(min(8, max(1, int(self.settings.values['poll_seconds']))))

    async def get(self, node, path, timeout=4):
        try:
            async with self.session.get(node.url + path, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                if r.status == 200:
                    return await r.json(content_type=None)
                node.error = f'HTTP {r.status} from {path}'
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            node.error = f'{type(exc).__name__}'
        return None

    async def poll(self, node):
        started = time.monotonic()
        st = await self.get(node, '/native/status', 3)
        before = (node.healthy, node.loaded, node.role, node.stage_port, node.stage_index, node.installed())
        was = node.online
        if isinstance(st, dict) and st.get('app') == 'nicklabs-native':
            node.rtt_ms = 0.8 * node.rtt_ms + 0.2 * (time.monotonic() - started) * 1000
            node.status, node.online, node.last_seen, node.error = st, True, time.time(), ''
            backend = st.get('backend') or {}
            if 'gpu_fenced' in backend or 'gpu_fenced' in st:
                node.fenced = bool(backend.get('gpu_fenced') or st.get('gpu_fenced'))
            if node.fenced:
                self.cluster.health_changed()
            if not was:
                self.log('hub', f'console {node.id} ({node.cfg["host"]}) is online: build {st.get("build")}, loaded {st.get("loaded") or "nothing"}')
            if time.time() - node.tags_at > 10 or not node.tags or (node.pending and time.time() - node.tags_at > 2):
                tg = await self.get(node, '/api/tags', 4)
                if isinstance(tg, dict) and isinstance(tg.get('models'), list):
                    node.tags = [m for m in tg['models'] if isinstance(m, dict) and isinstance(m.get('name'), str)]
                    node.tags_at = time.time()
            self._settle(node)
        else:
            node.online = bool(node.beacon_at and time.monotonic() - node.beacon_at < 10)
            if was and not node.online:
                self.log('hub', f'console {node.id} went offline ({node.error})')

        if node.announcement.get('worker') and time.monotonic() - node.beacon_at >= 12:
            node.announcement.pop('worker', None)
            self.cluster.on_announce(node)
            self.cluster.on_inventory()
        if before != (node.healthy, node.loaded, node.role, node.stage_port, node.stage_index, node.installed()):
            self.cluster.health_changed()

    def _settle(self, node):
        p = node.pending
        if not p:
            return
        if p['action'] == 'load' and node.loaded == p['model'] or p['action'] == 'unload' and node.loaded == '' and time.time() - p['since'] > 1.5:
            self.log('hub', f'console {node.id}: {p["action"]} {p.get("model") or ""} finished')
            node.pending = None
        elif time.time() - p['since'] > 1200:
            self.log('hub', f'console {node.id}: {p["action"]} timed out')
            node.pending = None

    # ------------------------------------------------------------------ management
    def get_node(self, cid):
        n = self.nodes.get(cid)
        if not n:
            raise NoRoute(f'unknown console {cid!r}', 404)
        return n

    async def post(self, node, path, body, timeout=60):
        """(status, json|None); (0, error) if the console dropped the connection (it relaunches itself to switch models)."""
        try:
            async with self.session.post(node.url + path, json=body, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                try:
                    return r.status, await r.json(content_type=None)
                except (ValueError, aiohttp.ClientError):
                    return r.status, None
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            return 0, type(exc).__name__

    async def load(self, cid, model):
        node = self.get_node(cid)
        if not node.online:
            raise NoRoute(f'console {cid} is offline', 502)
        if model not in node.installed():
            raise NoRoute(f'{model!r} is not installed on {cid}', 404)
        if node.loaded == model:
            return {'state': 'loaded'}
        node.pending = {'action': 'load', 'model': model, 'since': time.time()}
        self.log('hub', f'console {cid}: loading {model}')
        status, body = await self.post(node, '/native/load', {'model': model}, 900)
        if status == 200:
            node.status = {**(node.status or {}), 'loaded': model}
            node.pending = None
            return {'state': 'loaded'}
        if status in (0, 503) or (isinstance(body, dict) and 'swapping' in json.dumps(body)):
            return {'state': 'swapping'}     # the console relaunches into the model; the poller settles `pending`
        node.pending = None
        raise NoRoute(f'console {cid} refused the load (HTTP {status}): {json.dumps(body)[:200]}', 502)

    async def unload(self, cid):
        node = self.get_node(cid)
        if not node.online:
            raise NoRoute(f'console {cid} is offline', 502)
        if not node.loaded:
            return {'state': 'idle'}
        await self.post(node, '/native/config', {'allow_release_restart': True}, 10)
        node.pending = {'action': 'unload', 'model': '', 'since': time.time()}
        self.log('hub', f'console {cid}: unloading {node.loaded} (the app restarts to free the GPU)')
        await self.post(node, '/native/unload', {'release': True}, 60)
        return {'state': 'restarting'}

    # ------------------------------------------------------------------ routing
    def candidates(self, model, console=None):
        nodes = [n for n in self.nodes.values() if n.id not in self.cluster.assigned and n.id not in self.cluster.provisioning and n.role == 'single']
        if not self.nodes:
            raise NoRoute('no console is registered', 503)
        if console:
            n = self.nodes.get(console)
            if not n:
                raise NoRoute(f'unknown console {console!r}', 404)
            if not n.healthy or n not in nodes:
                raise NoRoute(f'console {console} unavailable', 503)
            if model not in n.installed():
                raise NoRoute(f'{model!r} is not installed on {console}', 404)
            return [n]
        have = [n for n in nodes if n.healthy and model in n.installed()]
        if not have:
            if any(model in n.installed() for n in nodes):
                raise NoRoute(f'no healthy replica for {model}', 503)
            raise NoRoute(f'model {model!r} is not installed on any online console', 404)
        loaded = [n for n in have if n.loaded == model and not (n.pending and n.pending['action'] == 'unload')]
        if loaded:
            return loaded
        loading = [n for n in have if n.pending and n.pending['action'] == 'load' and n.pending['model'] == model]
        if loading:
            return loading
        if self.settings.values['auto_load'] == 'idle-only':
            idle = [n for n in have if not n.loaded and not n.pending and (n.id not in self.cluster.owners or self.cluster.owners[n.id].model == model)]
            if idle:
                return idle
        raise NoRoute(f'model {model!r} is installed on {", ".join(n.id for n in have)} but not loaded, and every console is busy with another model: load it from the dashboard, '
                      f'or address a console explicitly ({model}@{have[0].id})', 409)

    async def ensure_loaded(self, node, model, deadline=900):
        """Called while holding the console's gate."""
        if node.loaded == model and not node.pending:
            return
        if not (node.pending and node.pending['action'] == 'load' and node.pending['model'] == model):
            r = await self.load(node.id, model)
            if r['state'] == 'loaded':
                return
        end = time.time() + deadline
        while time.time() < end:
            await asyncio.sleep(1.5)
            if node.loaded == model and node.online and not node.pending:
                return
            if not node.online and time.time() - node.last_seen > 20:
                raise NoRoute(f'console {node.id} did not return after model switch', 503)
            if node.pending is None and node.loaded != model and node.online:
                raise NoRoute(f'console {node.id} did not load {model}', 502)
        raise NoRoute(f'timed out waiting for {node.id} to load {model}', 504)

    def record(self, status, ttft, node, agent):
        self.metrics.append((time.time(), status, ttft, node.id if node else '', agent))
        if agent:
            a = self.agents_seen.setdefault(agent, {'requests': 0})
            a.update({'last': time.time(), 'console': node.id if node else ''})
            a['requests'] += 1

    def metrics_summary(self, window_s=86400):
        cutoff = time.time() - window_s
        rows = [r for r in self.metrics if r[0] >= cutoff]
        ttfts = [r[2] for r in rows if r[2] is not None and r[1] < 400]
        return {'window_h': window_s // 3600, 'ok': sum(1 for r in rows if r[1] < 400), 'failed': sum(1 for r in rows if r[1] >= 400 and r[1] != 499),
                'ttft_ms_median': statistics.median(ttfts) if ttfts else None}

    # ------------------------------------------------------------------ proxy
    async def forward(self, request, model, pin, body, public, agent, gated, priority):
        mark = {'t0': time.monotonic(), 'committed': False}
        status, node = 500, None
        tried = set()
        try:
            self.cluster.rate_check(agent)
            while True:
                lease = await self.cluster.acquire(model, agent, pin, priority, tried)
                node = lease.chain[0]
                tried.add(tuple(n.id for n in lease.chain))
                async def run():
                    if gated and node.role == 'single' and node.loaded != model:
                        lease.loading = True
                        try:
                            await self.ensure_loaded(node, model)
                        finally:
                            lease.loading = False
                    return await self._proxy(request, lease.chain, request.path, body, public, model, agent, mark)
                operation = asyncio.create_task(run())
                loss = asyncio.create_task(lease.lost.wait())
                try:
                    await asyncio.wait((operation, loss), return_when=asyncio.FIRST_COMPLETED)
                    if operation.done():
                        resp = operation.result()
                        status = resp.status
                        return resp
                    if mark['committed']:
                        # A partially delivered stream cannot be replayed on another GPU.
                        if request.transport is not None:
                            request.transport.close()
                        raise ConnectionResetError('stream stage lost')
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    if mark['committed']:
                        raise
                    self.log('hub', f'replica {node.id} unavailable: {type(exc).__name__}')
                except NoRoute as exc:
                    if exc.status not in (502, 503, 504):
                        raise
                finally:
                    operation.cancel()
                    loss.cancel()
                    try:
                        await asyncio.gather(operation, loss, return_exceptions=True)
                    finally:
                        self.cluster.release(lease)
        except NoRoute as exc:
            status = exc.status
            return web.json_response({'error': {'message': str(exc), 'type': 'no_route'}}, status=status, headers=exc.headers)
        except (asyncio.CancelledError, ConnectionResetError):
            status = 499
            raise
        finally:
            self.record(status, mark.get('ttft'), node, agent)

    async def _proxy(self, request, chain, path, body, public, bare, agent, mark):
        node = chain[0]
        headers = {k: v for k, v in request.headers.items() if k.lower() in ('content-type', 'accept')}
        if agent:
            headers['X-Agent-Id'] = agent
        url = node.url + path + (('?' + request.query_string) if request.query_string else '')
        if node.role == 'stage':
            headers['X-NickLabs-Stages'] = json.dumps(
                [[n.id, n.cfg['host'], n.stage_port] for n in chain], separators=(',', ':'))
        upstream = await self.upstream.request(request.method, url, data=body, headers=headers, allow_redirects=False)
        try:
            if upstream.status in (500, 502, 503, 504):
                raw = await upstream.read()
                failed_id = upstream.headers.get('X-NickLabs-Failed-Stage')
                failed = next((stage for stage in chain if stage.id == failed_id), node)
                fenced = b'gpu_fenced' in raw or b'gpu_fault' in raw
                if fenced:
                    failed.fenced = True
                    self.cluster.health_changed()
                elif failed_id == failed.id and upstream.status in (502, 504):
                    failed.online = False
                    self.cluster.health_changed()
                if fenced or upstream.status != 500:
                    raise NoRoute(f'replica {node.id} returned HTTP {upstream.status}', 503)
            if node.role == 'stage' and upstream.status < 400:
                expected = ','.join(n.id for n in chain)
                if upstream.headers.get('X-NickLabs-Chain') != expected:
                    raise NoRoute('stage entry did not acknowledge the selected chain', 503)
            out_headers = {k: v for k, v in upstream.headers.items() if k.lower() in protocol.PASS_HEADERS or k.lower().startswith('x-native-')}
            out_headers['X-NickLabs-Console'] = node.id
            if node.role == 'stage':
                out_headers['X-NickLabs-Chain'] = ','.join(n.id for n in chain)
            if upstream.status == 429:
                out_headers.setdefault('Retry-After', '1')
            ctype = upstream.headers.get('Content-Type', '')
            streaming = upstream.headers.get('Transfer-Encoding', '').lower() == 'chunked' or 'event-stream' in ctype or 'ndjson' in ctype
            if not streaming:
                raw = await upstream.read()
                if public and 'json' in ctype:
                    raw = protocol.rewrite_model_line(raw, public, bare)
                return web.Response(status=upstream.status, body=raw, headers=out_headers)
            resp = web.StreamResponse(status=upstream.status, headers={**out_headers, 'X-Accel-Buffering': 'no'})
            mark['committed'] = True
            await resp.prepare(request)
            pending = b''
            try:
                async for chunk in upstream.content.iter_any():
                    if 'ttft' not in mark and protocol.FIRST_TEXT.search(chunk):
                        mark['ttft'] = (time.monotonic() - mark['t0']) * 1000.0
                    pending += chunk
                    *lines, pending = pending.split(b'\n')
                    for line in lines:
                        await resp.write((protocol.rewrite_model_line(line, public, bare) if public else line) + b'\n')
                if pending:
                    await resp.write(protocol.rewrite_model_line(pending, public, bare) if public else pending)
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                err = json.dumps({'error': f'console {node.id} stream failed: {type(exc).__name__}'}).encode()
                await resp.write((b'data: ' + err + b'\n\n') if 'event-stream' in ctype else err + b'\n')
            await resp.write_eof()
            return resp
        finally:
            upstream.close()   # client gone or finished: closing the upstream socket makes the console cancel the generation
