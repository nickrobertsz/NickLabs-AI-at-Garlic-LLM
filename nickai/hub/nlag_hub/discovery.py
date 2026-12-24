"""Find the consoles on the local network and register them automatically.

A console that runs the app answers `GET :11434/native/status` with {"app": "nicklabs-native", ...}: those are registered without asking anything.
A console that only has the jailbreak's FTP (2121) and log (3232) servers open is listed as a candidate (the app is not installed there yet).

Inside Docker the hub cannot see the host's LAN by itself, so the launcher tells it which network(s) to scan (NLAG_SCAN_NETS, e.g. 192.168.1.0/24);
without it the hub scans the network of its own address when that is a private LAN address (running without Docker)."""
import asyncio
import hashlib
import ipaddress
import json
import os
import socket
import time

import aiohttp

from . import announcements as ann

API_PORT, FTP_PORT, KLOG_PORT = 11434, 2121, 3232
MAX_HOSTS = 1024


def default_networks():
    """Networks to scan: $NLAG_SCAN_NETS (comma separated CIDRs) or the /24 of this machine's LAN address."""
    env = os.environ.get('NLAG_SCAN_NETS', '').strip()
    nets = []
    if env:
        for part in env.split(','):
            try:
                nets.append(ipaddress.ip_network(part.strip(), strict=False))
            except ValueError:
                continue
        return nets
    try:   # the address used to reach the internet (no packet is sent)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('192.0.2.1', 9))
        ip = ipaddress.ip_address(s.getsockname()[0])
        s.close()
        if ann.lan(str(ip)):
            nets.append(ipaddress.ip_network(f'{ip}/24', strict=False))
    except OSError:
        pass
    return nets


async def _open(host, port, timeout=0.5):
    try:
        r, w = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
        w.close()
        try:
            await w.wait_closed()
        except OSError:
            pass
        return True
    except (OSError, asyncio.TimeoutError):
        return False


async def identify(session, host, port):
    try:
        async with session.get(f'http://{host}:{port}/api/version', allow_redirects=False,
                               timeout=aiohttp.ClientTimeout(total=0.8)) as response:
            if response.status != 200 or not isinstance((await response.json(content_type=None)).get('version'), str):
                return None
        async with session.get(f'http://{host}:{port}/native/status', allow_redirects=False,
                               timeout=aiohttp.ClientTimeout(total=1.5)) as response:
            st = await response.json(content_type=None)
            if response.status == 200 and isinstance(st, dict) and st.get('app') == 'nicklabs-native':
                return st
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, AttributeError):
        pass


async def scan(networks, session, api_port=API_PORT, concurrency=128, skip=(), candidates=True):
    hosts = set()
    for net in networks:
        if net.version != 4 or not ann.lan(str(net.network_address)) or not ann.lan(str(net.broadcast_address)):
            continue
        for h in net.hosts():
            if str(h) not in skip:
                hosts.add(str(h))
            if len(hosts) >= MAX_HOSTS:
                break
        if len(hosts) >= MAX_HOSTS:
            break
    sem = asyncio.Semaphore(concurrency)
    apps, cands = [], []

    async def probe(h):
        async with sem:
            st = await identify(session, h, api_port)
            if st:
                apps.append({'host': h, 'port': api_port, 'build': st.get('build'), 'loaded': st.get('loaded') or ''})
            elif candidates and await _open(h, FTP_PORT) and await _open(h, KLOG_PORT):
                cands.append({'host': h})
    await asyncio.gather(*(probe(h) for h in hosts))
    def key(item):
        return ipaddress.ip_address(item['host'])
    return {'apps': sorted(apps, key=key), 'candidates': sorted(cands, key=key), 'scanned': len(hosts)}


class Discovery:
    def __init__(self, registry, settings, fleet, log=lambda *a, **k: None):
        self.registry, self.settings, self.fleet, self.log = registry, settings, fleet, log
        self.last = {'time': 0, 'networks': [], 'apps': [], 'candidates': [], 'scanned': 0, 'running': False}
        self._task = None
        self.listeners = {}
        self.probes = {}
        self.session = None
        self._lock = asyncio.Lock()
        self.api_port = API_PORT

    async def start(self):
        self.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=128))
        for mdns in (False, True):
            try:
                self.listeners[mdns] = await ann.listen(self, mdns)
            except OSError as exc:
                self.log('discovery', f'UDP listener unavailable: {exc}')
        self._task = asyncio.create_task(self._loop())

    async def stop(self):
        for transport in self.listeners.values():
            transport.close()
        tasks = list(self.probes.values())
        if self._task:
            tasks.append(self._task)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.session:
            await self.session.close()

    def register(self, host, port, cid=None):
        if host in self.settings.values['ignored_hosts'] or not ann.lan(host):
            return None
        consoles = self.registry.list()
        identified = next((c for c in consoles if cid and c.get('beacon_id', c['id']) == cid), None)
        for c in consoles:
            if (c['host'], c['api_port']) == (host, port):
                if cid and c.get('beacon_id') != cid:
                    if c.get('beacon_id') or identified and identified['id'] != c['id']:
                        return None
                    self.registry.update(c['id'], {'beacon_id': cid})
                    self.fleet.sync()
                return self.fleet.nodes.get(c['id'])
        if identified:
            cid = identified['id']
            # Keep configured model placements stable across DHCP changes.
            self.registry.update(cid, {'host': host, 'api_port': port})
        else:
            values = {'host': host, 'api_port': port, 'name': f'PS4 {host}'}
            if cid:
                values['beacon_id'] = values['id'] = cid
            cid = self.registry.add(values)['id']
            self.log('discovery', f'found console {cid} at {host}:{port}')
        self.fleet.sync()
        return self.fleet.nodes[cid]

    def announce(self, host, msg):
        n = self.register(host, msg['api_port'], msg['console_id'])
        if not n:
            return
        if 'ftp_port' in msg and msg['ftp_port'] != n.cfg['ftp_port']:
            self.registry.update(n.id, {'ftp_port': msg['ftp_port']})
            self.fleet.sync()
        before = (n.healthy, n.role, n.stage_port, n.stage_index, n.installed())
        w = msg.get('worker') or {}
        digest = w.get('cache_list_sha256')
        if digest:
            if not n.cache_inventory or n.cache_inventory[0] != digest:
                self.fetch_inventory(n, msg['console_id'], digest)
                hashes = []
            else:
                hashes = n.cache_inventory[1]
            msg = {**msg, 'worker': {**w, 'cached_partitions': hashes}}
        else:
            n.cache_inventory = None
        previous = n.announcement
        n.announcement = msg
        n.tags = msg['models']
        n.status = {**(n.status or {}), **{k: msg[k] for k in
                    ('build', 'role', 'gpu_arena_mib', 'stage_port', 'stage_index', 'ctx_limit', 'loaded', 'busy') if k in msg}}
        n.online, n.last_seen, n.beacon_at = True, time.time(), time.monotonic()
        if msg.get('gpu_fenced') is True:
            n.fenced = True
        self.fleet.cluster.on_announce(n)
        changes = ('worker', 'busy', 'loaded', 'ctx_limit')
        if any(previous.get(key) != msg.get(key) for key in changes) or before != (n.healthy, n.role, n.stage_port, n.stage_index, n.installed()):
            self.fleet.cluster.health_changed()

    def fetch_inventory(self, node, beacon_id, digest):
        # Resolve only against the registered beacon source. The following
        # heartbeat adopts the result if it still advertises the same digest.
        key = ('worker', node.id)
        if key in self.probes:
            return

        async def resolve():
            try:
                reply = await self.fleet.get(node, '/native/worker', 5)
                if not isinstance(reply, dict) or reply.get('console_id') != beacon_id:
                    return
                w = reply.get('worker')
                if not ann.valid_worker(w):
                    return
                hashes = w['cached_partitions']
                raw = json.dumps(hashes, separators=(',', ':')).encode()
                if hashlib.sha256(raw).hexdigest() == digest:
                    node.cache_inventory = digest, hashes
            finally:
                self.probes.pop(key, None)
        self.probes[key] = asyncio.create_task(resolve())

    def service(self, host, port):
        key = (host, port)
        if not ann.lan(host) or host in self.settings.values['ignored_hosts'] or key in self.probes:
            return
        async def resolve():
            try:
                st = await identify(self.session or self.fleet.session, host, port)
                if st and self.settings.values['auto_discovery']:
                    n = self.register(host, port)
                    if n:
                        await self.fleet.poll(n)
            finally:
                self.probes.pop(key, None)
        self.probes[key] = asyncio.create_task(resolve())

    async def _loop(self):
        next_candidate_scan = 0
        while True:
            started = time.monotonic()
            try:
                if self.settings.values.get('auto_discovery', True):
                    if True in self.listeners:
                        self.listeners[True].sendto(ann.question(ann.SERVICE, 'PTR'), ann.MDNS)
                    detailed = started >= next_candidate_scan
                    await self.run(candidates=detailed)
                    if detailed:
                        next_candidate_scan = started + 60
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.log('discovery', f'error {type(exc).__name__}: {exc}')
            await asyncio.sleep(max(0.5, 5 - (time.monotonic() - started)))

    async def run(self, register=True, candidates=True):
        async with self._lock:
            nets = default_networks()
            registered = {c['host'] for c in self.registry.list()}
            self.last.update(running=True, networks=[str(n) for n in nets])
            try:
                res = await scan(nets, self.session or self.fleet.session, api_port=self.api_port, skip=registered, candidates=candidates) if nets else {'apps': [], 'candidates': [], 'scanned': 0}
            finally:
                self.last['running'] = False
            known = {(c['host'], c['api_port']) for c in self.registry.list()}
            ignored = set(self.settings.values.get('ignored_hosts') or [])
            added = []
            if register:
                for a in res['apps']:
                    if (a['host'], a['port']) in known or a['host'] in ignored:
                        continue
                    node = self.register(a['host'], a['port'])
                    if node:
                        added.append(node.cfg)
                if added:
                    await asyncio.gather(*(self.fleet.poll(self.fleet.nodes[c['id']]) for c in added))
            reg_hosts = {c['host'] for c in self.registry.list()}
            seen = res['candidates'] if candidates else self.last['candidates']
            res['candidates'] = [c for c in seen if c['host'] not in reg_hosts]
            self.last.update(time=time.time(), apps=res['apps'], candidates=res['candidates'], scanned=res['scanned'], added=[c['id'] for c in added])
            return dict(self.last)
