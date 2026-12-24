"""Atomic placement and admission on the hub's asyncio event loop."""
import asyncio
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, replace
import json
import math
import time

from . import core, stage_plan


class NoRoute(Exception):
    def __init__(self, message, status=409, retry_after=1):
        super().__init__(message)
        self.status = status
        self.headers = {'Retry-After': str(retry_after)} if status in (429, 503) else {}


DEFAULT = {'groups': {}, 'queue_limit': 512, 'requests_per_minute': 120, 'agent_limits': {}}


def integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def config(data):
    if not isinstance(data, dict) or data.keys() - DEFAULT.keys():
        raise ValueError('invalid cluster configuration')
    out = {**DEFAULT, **data}
    integer(out['queue_limit'], 'queue_limit', 0)
    integer(out['requests_per_minute'], 'requests_per_minute')
    if not isinstance(out['groups'], dict) or not isinstance(out['agent_limits'], dict):
        raise ValueError('groups and agent_limits must be objects')
    for agent, limit in out['agent_limits'].items():
        integer(limit, f'limit for {agent}')
    used = set()
    groups = {}
    for model, replicas in out['groups'].items():
        if not model or not isinstance(replicas, list) or not replicas:
            raise ValueError('each model needs a nonempty replica list')
        groups[model] = []
        for replica in replicas:
            if not isinstance(replica, list) or not replica:
                raise ValueError('each replica needs an ordered list of stages')
            stages = []
            for slot in replica:
                ids = [slot] if isinstance(slot, str) else slot
                if not ids or not isinstance(ids, list):
                    raise ValueError('each stage needs at least one console ID')
                for cid in ids:
                    if not isinstance(cid, str) or not core.ID_RE.fullmatch(cid) or cid in used:
                        raise ValueError(f'invalid or repeated console ID {cid!r}')
                    used.add(cid)
                stages.append(ids)
            groups[model].append(stages)
    return {**out, 'groups': groups}


def plan_stages(model, context, arenas, required_mib):
    """Place caller-sized workloads using the original provisional estimate."""
    integer(context, 'context')
    remaining = integer(required_mib, 'required_mib')
    stages = []
    for cid, arena in sorted(arenas.items(), key=lambda item: -item[1]):
        stages.append(cid)
        remaining -= arena
        if remaining <= 0:
            return stages
    raise NoRoute(f'insufficient available GPU memory for {model} at context {context}', 503)


@dataclass(eq=False)
class Ticket:
    model: str
    agent: str
    pin: str
    priority: int
    exclude: set
    arrival_turn: int
    future: asyncio.Future
    since: float = field(default_factory=time.monotonic)


@dataclass(eq=False)
class Lease:
    chain: tuple
    agent: str
    model: str
    loading: bool = False
    pins: dict = field(default_factory=dict)
    lost: asyncio.Event = field(default_factory=asyncio.Event)


class Cluster:
    def __init__(self, fleet, path, planner=plan_stages):
        self.fleet, self.path, self.planner = fleet, path, planner
        try:
            self.policy = config(json.loads(path.read_text()))
        except FileNotFoundError:
            self.policy = config({})
        self.dynamic = {}
        self.managed_models = set()
        self.worker_parts = {}
        self.worker_verified = set()
        self.on_inventory = lambda: None
        self.on_announce = lambda node: None
        self._index()
        self.pending = defaultdict(list)
        self.owners = {}
        self.provisioning = set()
        self.turn = 0
        self.served = {}
        self.arrivals = {}
        self.pruned = 0

    def _index(self):
        self.groups = {**self.policy['groups'], **self.dynamic}
        self.head_slots = {cid: stages[0] for replicas in self.groups.values() for stages in replicas for cid in stages[0]}
        self.assigned = {cid for replicas in self.groups.values() for stages in replicas for slot in stages for cid in slot}

    def configure(self, data):
        policy = config(data)
        manual = {cid for cs in policy['groups'].values() for c in cs for slot in c for cid in slot}
        if self.managed_models.intersection(policy['groups']) or manual.intersection(self.worker_parts):
            raise NoRoute('configuration overlaps an automatically managed project')
        core.atomic_write(self.path, json.dumps(policy, indent=2) + '\n')
        self.policy = policy
        self._index()
        self.on_inventory()
        for model in list(self.pending):
            self.dispatch(model)

    def place(self, body, *, details=False):
        model = body.get('model')
        if not isinstance(model, str) or not model:
            raise ValueError('model is required')
        arenas = {n.id: n.arena for n in self.fleet.nodes.values() if n.healthy and n.arena
                  and n.id not in self.assigned and n.id not in self.owners}
        if model in stage_plan.MODELS and body.get('required_mib') is None:
            context = None if body.get('context') is None else integer(body['context'], 'context')
            budget = integer(body.get('arena_mib', 4448), 'arena_mib')
            eligible = sorted(cid for cid, arena in arenas.items() if arena >= budget)
            shape = stage_plan.MODELS[model]
            if shape.value_heads:
                if context is None:
                    context, ranges = stage_plan.fit_plan(shape, None, budget, len(eligible))
                else:
                    ranges = stage_plan.plan(shape, context, budget)
            else:
                precision = body.get('kv_precision', 'fp16')
                if precision not in ('int8', 'fp16'):
                    raise ValueError('invalid KV precision')
                shape = replace(shape, kv_precision=precision)
                try:
                    budgets = {cid: budget for cid in eligible} if 'arena_mib' in body else arenas
                    context, eligible, ranges = stage_plan.dense_fleet_plan(shape, context, budgets)
                except ValueError as exc:
                    raise NoRoute(str(exc), 503) from exc
            if len(eligible) < len(ranges):
                raise NoRoute(f'{model} needs {len(ranges)} available {budget} MiB arenas', 503)
            stages = eligible[:len(ranges)]
            if details:
                result = dict(stages=stages, ranges=ranges, context=context)
                if not shape.value_heads:
                    result.update(rope_limit=shape.limit, trained_context=shape.original_context or shape.limit,
                                  kv_precision=shape.kv_precision)
                return result
            return stages
        stages = self.planner(model, body.get('context'), arenas, body.get('required_mib'))
        return {'stages': stages} if details else stages

    def worker_ready(self, node, model):
        part = self.worker_parts.get(node.id)
        if part is None:
            return model not in self.managed_models
        w = node.announcement.get('worker') or {}
        return (node.id in self.worker_verified and node.healthy and node.role == 'stage'
                and node.loaded == model and part.stage['model_id'] == model and node.stage_port
                and time.monotonic() - node.beacon_at < 12
                and w.get('arena_mib', 0) * stage_plan.MIB >= part.stage['resident_bytes']
                and node.announcement.get('ctx_limit', 0) >= part.stage['planner']['context']
                and w.get('active_sha256') == part.digest and part.digest in w.get('cached_partitions', ()))

    def chains(self, model, pin=None):
        if model not in self.groups:
            if model in self.managed_models:
                raise NoRoute(f'waiting for project workers for {model}', 503)
            return [(n,) for n in self.fleet.candidates(model, pin)]
        chains = []
        for stages in self.groups[model]:
            if pin and pin not in stages[0]:
                continue
            chain = []
            for i, slot in enumerate(stages):
                for cid in slot:
                    n = self.fleet.nodes.get(cid)
                    if not n or not n.healthy or cid in self.provisioning or model not in n.installed():
                        continue
                    if not self.worker_ready(n, model):
                        continue
                    if i == 0 and pin and cid != pin:
                        continue
                    if len(stages) > 1 or n.role == 'stage':
                        if n.role != 'stage' or not n.stage_port or n.stage_index not in (None, i):
                            continue
                    elif n.role != 'single':
                        continue
                    chain.append(n)
                    break
                else:
                    break
            if len(chain) == len(stages):
                chains.append(tuple(chain))
        if not chains:
            raise NoRoute(f'no healthy replica for {model}', 503)
        return chains

    def rate_check(self, agent):
        now = time.monotonic()
        if now - self.pruned >= 60:
            self.arrivals = {a: q for a, q in self.arrivals.items() if q[-1] > now - 60}
            self.pruned = now
        q = self.arrivals.setdefault(agent, deque())
        while q and q[0] <= now - 60:
            q.popleft()
        limit = self.policy['agent_limits'].get(agent, self.policy['requests_per_minute'])
        if len(q) >= limit:
            raise NoRoute('agent request rate exceeded', 429, max(1, math.ceil(q[0] + 60 - now)))
        q.append(now)

    async def acquire(self, model, agent, pin=None, priority=0, exclude=frozenset()):
        waiting = self.pending[model]
        t = Ticket(model, agent, pin, priority, exclude, self.turn, asyncio.get_running_loop().create_future())
        waiting.append(t)
        try:
            self.dispatch(model)
            if not t.future.done() and len(waiting) > self.policy['queue_limit']:
                raise NoRoute('model request queue is full', 429)
            return await t.future
        except BaseException:
            if t in waiting:
                waiting.remove(t)
            elif t.future.done() and not t.future.cancelled() and t.future.exception() is None:
                self.release(t.future.result())
            raise
        finally:
            if not waiting and self.pending.get(model) is waiting:
                self.pending.pop(model, None)

    def dispatch(self, model):
        waiting = self.pending.get(model)
        if not waiting:
            return
        # Refresh placement once per distinct pin. Only the oldest ticket of an agent competes.
        routes = {}
        blocked = set()
        now = time.monotonic()
        for t in list(waiting):
            if t.future.cancelled():
                waiting.remove(t)
                continue
            if t.pin not in routes:
                try:
                    routes[t.pin] = self.chains(model, t.pin)
                except NoRoute as exc:
                    routes[t.pin] = exc
            options = routes[t.pin]
            if isinstance(options, NoRoute) or (t.exclude and all(tuple(n.id for n in c) in t.exclude for c in options)):
                waiting.remove(t)
                t.future.set_exception(options if isinstance(options, NoRoute) else NoRoute('replicas unavailable', 503))
        def rank(t):
            # Age each priority band into the highest level, then rotate by last admission.
            level = min(2, t.priority + int((now - t.since) / 2))
            rotation = max(self.served.get((model, t.agent), 0), t.arrival_turn - 1)
            return -level, not t.exclude, rotation, t.since
        heads = {}
        for t in waiting:
            heads.setdefault(t.agent, t)
        for t in sorted(heads.values(), key=rank):
            if t.pin in blocked:
                continue
            free = [c for c in routes[t.pin] if self.available(c)]
            if not free:
                blocked.add(t.pin)
                continue
            free = [c for c in free if tuple(n.id for n in c) not in t.exclude]
            if not free:
                continue
            key = (t.agent, model)
            sticky = self.fleet.sticky.get(key) if self.fleet.settings.values['agent_routing'] == 'sticky' else None
            chain = min(free, key=lambda c: (c[0].id != sticky, c[0].used))
            lease = Lease(chain, t.agent, model)
            lease.pins = {n.id: self.worker_parts[n.id].digest for n in chain if n.id in self.worker_parts}
            for n in chain:
                self.owners[n.id] = lease
                n.gate._admit(t.agent)
                n.used = time.time()
            if t.agent:
                self.fleet.sticky[key] = chain[0].id
            self.turn += 1
            self.served[model, t.agent] = self.turn
            waiting.remove(t)
            t.future.set_result(lease)

    def available(self, chain):
        head = chain[0].id
        head_slot = self.head_slots.get(head, (head,))
        return all(cid not in self.owners for cid in head_slot) and all(n.id not in self.owners for n in chain[1:])

    def release(self, lease):
        for n in lease.chain:
            if self.owners.get(n.id) is lease:
                del self.owners[n.id]
                n.gate.release()
        for model in list(self.pending):
            self.dispatch(model)

    def health_changed(self, *, wake=True):
        if wake:
            self.on_inventory()
        for lease in set(self.owners.values()):
            for i, node in enumerate(lease.chain):
                swapping = lease.loading and node.pending and node.pending.get('model') == lease.model
                invalid = self.fleet.nodes.get(node.id) is not node or node.fenced or (not node.online and not swapping)
                if len(lease.chain) > 1 or node.role == 'stage':
                    invalid |= (node.role != 'stage' or not node.stage_port or node.stage_index not in (None, i)
                                or lease.model not in node.installed())
                if node.id in lease.pins:
                    invalid |= (node.announcement.get('worker') or {}).get('active_sha256') != lease.pins[node.id]
                if invalid:
                    lease.lost.set()
                    break
        for model in list(self.pending):
            self.dispatch(model)

    def queued(self, model):
        return dict(Counter(t.agent or 'anonymous' for t in self.pending.get(model, ())))

    def snapshot(self):
        models = set(self.groups) | {m for n in self.fleet.nodes.values() for m in n.installed()}
        groups = {}
        for model in sorted(models):
            try:
                ready = [[n.id for n in c] for c in self.chains(model)]
            except NoRoute:
                ready = []
            active = [{'stages': [n.id for n in lease.chain], 'agent': lease.agent}
                      for lease in set(self.owners.values()) if lease.model == model]
            groups[model] = {'replicas': ready, 'active': sorted(active, key=lambda a: a['stages']), 'queued': self.queued(model)}
        return {'consoles': [n.summary() for n in self.fleet.nodes.values()], 'groups': groups, 'config': self.policy}
