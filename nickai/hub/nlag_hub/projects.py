"""Persistent project intent and the event-driven worker provisioning loop."""
import asyncio
from contextlib import closing
import json
import time
import uuid

from . import announcements, core, ftp, placement, stage_ftp
from .catalog import Catalog
from .cluster import integer, NoRoute
from .provision import Provisioner


class Projects:
    def __init__(self, provisioner, data):
        self.provisioner = provisioner
        self.cluster = provisioner.cluster
        self.fleet = self.cluster.fleet
        self.catalog = Catalog(data)
        self.path = data / 'projects.json'
        state = json.loads(self.path.read_bytes()) if self.path.exists() else {}
        self.projects = state.get('projects', {})
        self.last_use = state.get('last_use', {})
        self.changed = asyncio.Event()
        self.task = None
        self.waiters = []
        self.targets = {}
        self.verified = {}
        self.restarts = {}
        self.retry_at = {}
        self.releases = {}
        self.errors = {}
        self.error = ''
        self.uploaded = 0
        self.cluster.on_inventory = self.inventory_changed
        self.cluster.on_announce = self.announce
        self.cluster.managed_models = set(self.demand())
        self.generation = 0

    def save(self):
        core.atomic_write(self.path, json.dumps(dict(projects=self.projects, last_use=self.last_use)))

    def wake(self):
        if self.projects or self.targets or self.waiters:
            self.changed.set()

    def demand(self, projects=None):
        models = {}
        for project in (self.projects if projects is None else projects).values():
            for req in project['models']:
                m = models.setdefault(req['model'], dict(agents=0, floor=1, max=False))
                m['agents'] += req['agents']
                ctx = project['context']
                if ctx == 'max':
                    m['max'] = True
                else:
                    m['floor'] = max(m['floor'], ctx)
        return models

    def snapshot(self):
        groups = self.cluster.dynamic
        nodes = self.fleet.nodes
        rows = {}
        for cid, part in self.targets.items():
            node = nodes.get(cid)
            ready = bool(node and self.cluster.worker_ready(node, part.stage['model_id']))
            rows[cid] = dict(sha256=part.digest, bytes=part.size, ready=ready, **part.stage)
        return dict(projects=self.projects, placement=groups, workers=rows, uploaded_bytes=self.uploaded,
                    spares=sorted(w.id for w in self.workers() if w.id not in self.targets),
                    error=self.error, worker_errors=dict(self.errors))

    async def updated(self):
        self.generation += 1
        self.cluster.managed_models = set(self.demand())
        self.save()
        waiter = asyncio.get_running_loop().create_future()
        self.waiters.append(waiter)
        self.wake()
        await waiter
        return self.snapshot()

    async def add(self, body):
        if set(body) - {'id', 'context', 'models'}:
            raise ValueError('unknown project field')
        pid = body.get('id', uuid.uuid4().hex[:16])
        if not isinstance(pid, str) or not core.ID_RE.fullmatch(pid):
            raise ValueError('invalid project ID')
        ctx = body.get('context', 'max')
        if ctx != 'max':
            integer(ctx, 'context')
        reqs = body.get('models')
        if not isinstance(reqs, list) or not reqs:
            raise ValueError('expected a nonempty model list')
        seen = set()
        for req in reqs:
            if not isinstance(req, dict) or set(req) != {'model', 'agents'}:
                raise ValueError('expected model and agents')
            model = req['model']
            src = self.catalog.source(model)
            integer(req['agents'], 'agents')
            if model in seen or model in self.cluster.policy['groups'] or model in self.provisioner.activating_models:
                raise NoRoute('duplicate or manually configured model')
            if ctx != 'max' and ctx > min(src.meta['context_length'], src.shape.limit):
                raise ValueError('requested context exceeds the source bundle limit')
            seen.add(model)
        project = dict(models=reqs, context=ctx)
        if pid in self.projects and self.projects[pid] != project:
            raise NoRoute('project ID already exists')
        self.projects[pid] = project
        return dict(id=pid, **await self.updated())

    async def remove(self, pid):
        if pid not in self.projects:
            raise NoRoute('unknown project', 404)
        del self.projects[pid]
        return await self.updated()

    def workers(self):
        manual = {cid for replicas in self.cluster.policy['groups'].values()
                  for chain in replicas for slot in chain for cid in slot}
        result = []
        for cid, node in sorted(self.fleet.nodes.items()):
            if self.retry_at.get(cid, 0) > time.monotonic():
                continue
            w = node.announcement.get('worker')
            if not (node.healthy and cid not in manual and announcements.valid_worker(w)
                    and time.monotonic() - node.beacon_at < 12):
                continue
            cached = frozenset(w['cached_partitions']).intersection(self.catalog.parts)
            active = w['active_sha256']
            reclaim = sum(self.catalog.parts[d].size for d in cached)
            result.append(placement.Worker(cid, w['arena_mib'], w['free_disk_bytes'], cached,
                                           active, reclaim, node.rtt_ms, w.get('peer_rtt_ms', {})))
        return result

    def inventory_changed(self):
        for cid, (node, _) in list(self.verified.items()):
            if not node.healthy or self.fleet.nodes.get(cid) is not node or time.monotonic() - node.beacon_at >= 12:
                self.verified.pop(cid)
                self.cluster.worker_verified.discard(cid)
        self.wake()

    def announce(self, node):
        """Replace cache claims on every beacon, including withdrawal of worker capability."""
        w = node.announcement.get('worker') or {}
        proof = self.verified.get(node.id)
        if proof and proof[1] not in w.get('cached_partitions', ()):
            self.cluster.worker_verified.discard(node.id)
            self.verified.pop(node.id, None)

    async def run(self):
        self.wake()
        while True:
            await self.changed.wait()
            self.changed.clear()
            generation = self.generation
            try:
                async with self.provisioner.lock:
                    await self.reconcile(generation)
            except Exception as exc:
                self.error = str(exc)
                self.fleet.log('projects', f'project placement pending: {exc}')
            finally:
                if generation == self.generation:
                    self.notify()
            if self.error or self.errors or self.restarts or self.releases or self.retry_at:
                # Retries also pick up corrected catalog files and unresponsive activation.
                try:
                    await asyncio.wait_for(self.changed.wait(), 5)
                except asyncio.TimeoutError:
                    self.changed.set()

    def notify(self):
        for waiter in self.waiters:
            if not waiter.done():
                waiter.set_result(None)
        self.waiters.clear()

    async def reconcile(self, generation):
        self.retry_at = {cid: t for cid, t in self.retry_at.items() if t > time.monotonic()}
        workers = self.workers()
        live = {w.id: w for w in workers}
        demand = self.demand()
        self.error = ''
        try:
            groups, targets = await Provisioner.io(placement.solve, self.catalog, demand, workers)
        except NoRoute as exc:
            # Preserve complete, still-runnable replicas during a capacity shortfall.
            self.error = str(exc)
            groups = {m: [c for c in chains if all(slot[0] in live for slot in c)]
                      for m, chains in self.cluster.dynamic.items() if m in demand}
            groups = {m: c for m, c in groups.items() if c}
            targets = {cid: self.targets[cid] for cs in groups.values() for c in cs for (cid,) in c}
            # An oversized pending project must not prevent repair or launch of
            # an independent project that still fits. Keep submission order.
            admitted = {}
            if len(self.projects) > 1:
                for pid, project in list(self.projects.items()):
                    candidate = {**admitted, pid: project}
                    try:
                        fit = await Provisioner.io(placement.solve, self.catalog, self.demand(candidate), workers)
                    except NoRoute:
                        continue
                    admitted, (groups, targets) = candidate, fit
        if generation != self.generation:
            return
        self.releases = {cid: ts for cid, ts in self.releases.items() if cid in targets and live[cid].active}
        self.targets = targets
        self.cluster.dynamic = groups
        self.cluster.worker_parts = targets
        self.cluster._index()
        self.errors = {cid: msg for cid, msg in self.errors.items() if cid in self.retry_at}
        for cid in list(self.verified):
            if cid not in targets or self.verified[cid] != (self.fleet.nodes.get(cid), targets[cid].digest):
                self.verified.pop(cid)
                self.cluster.worker_verified.discard(cid)
        self.restarts = {cid: t for cid, t in self.restarts.items() if cid in targets and t[0] == targets[cid].digest}
        self.notify()  # The API returns the plan; file transfer can take minutes.
        semaphore = asyncio.Semaphore(stage_ftp.MAX_WORKERS)

        async def serve(cid, part):
            async with semaphore:
                try:
                    if generation == self.generation:
                        await self.provision(cid, part, live[cid], generation)
                except Exception as exc:
                    self.errors[cid] = str(exc)
                    self.retry_at[cid] = time.monotonic() + 5
                    self.wake()
                    self.cluster.worker_verified.discard(cid)
                    self.verified.pop(cid, None)
        await asyncio.gather(*(serve(cid, part) for cid, part in targets.items()))
        self.cluster.health_changed(wake=False)

    async def provision(self, cid, part, worker, generation):
        node = self.fleet.nodes.get(cid)
        if not node or not node.healthy:
            return
        cfg = dict(node.cfg)
        identity = (node, part.digest)
        w = node.announcement.get('worker') or {}
        active = w.get('active_sha256') == part.digest and node.loaded == part.stage['model_id']
        if active:
            self.restarts.pop(cid, None)
        if active and self.verified.get(cid) == identity:
            if node.announcement.get('ctx_limit', 0) < part.stage['planner']['context']:
                raise NoRoute('loaded stage context is smaller than planned')
            return
        if cid in self.cluster.owners or node.summary()['busy'] or node.pending:
            self.errors[cid] = 'draining'
            return
        if time.monotonic() - self.restarts.get(cid, ('', -1e9))[1] < 600:
            return
        uses = self.last_use.get(cid, {})
        victims = sorted((self.catalog.parts[d] for d in worker.cached - {part.digest, worker.active}),
                         key=lambda p: (uses.get(p.digest, 0), p.digest))
        # A disk that can hold only one stage needs an idle relaunch before
        # reclaiming its resident partition (the embedding may be disk-backed).
        active_part = self.catalog.parts.get(worker.active)
        if (part.digest not in worker.cached and active_part and worker.active in worker.cached
                and worker.free + sum(p.size for p in victims) < part.size):
            if time.monotonic() - self.releases.get(cid, -1e9) >= 60:
                code, _ = await self.fleet.post(node, '/native/worker/release', {'sha256': worker.active}, 15)
                if code != 202:
                    raise NoRoute(f'worker refused disk release (HTTP {code})')
                self.releases[cid] = time.monotonic()
            return

        def stage():
            # Full read-back happens in stage_console, even for an advertised cache hit.
            if worker.free < part.size:
                with closing(ftp.connect(cfg)) as conn:
                    stage_ftp.make_room(conn, part, worker.free, victims)
            return stage_ftp.stage_console(cfg, part.folder)

        receipt = await Provisioner.io(stage)
        self.uploaded += receipt['uploaded_bytes']
        if generation != self.generation:
            return
        latest = node.announcement.get('worker') or {}
        if (not node.healthy or time.monotonic() - node.beacon_at >= 12
                or latest.get('arena_mib', 0) * (1 << 20) < part.stage['resident_bytes']
                or node.cfg != cfg or self.fleet.nodes.get(cid) is not node
                or cid in self.cluster.owners or node.summary()['busy'] or node.pending):
            raise NoRoute('worker changed during staging')
        if receipt['sha256'] != part.digest:
            raise ValueError('catalog partition changed during staging')
        if not active:
            await Provisioner.io(lambda: stage_ftp.activate_console(cfg, receipt, automatic=True))
            if generation != self.generation or node.cfg != cfg or not node.healthy:
                return
            status, _ = await self.fleet.post(node, '/native/worker/activate', {'sha256': part.digest}, 15)
            if status != 202:
                raise NoRoute(f'worker refused stage restart (HTTP {status})')
            self.restarts[cid] = (part.digest, time.monotonic())
        self.last_use.setdefault(cid, {})[part.digest] = time.time()
        self.save()
        self.verified[cid] = identity
        self.cluster.worker_verified.add(cid)

    async def start(self):
        self.task = asyncio.create_task(self.run())

    async def stop(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
