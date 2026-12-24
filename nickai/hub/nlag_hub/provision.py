"""Provision the primary replica of a model against the hub's discovered inventory."""
import asyncio
from copy import deepcopy
import heapq
from pathlib import Path
import re
import tempfile
import uuid

from . import models, partition, stage_ftp, stage_plan
from .cluster import NoRoute, integer


def available(node, cluster):
    return (node.healthy and not node.pending and not node.summary()['busy']
            and node.id not in cluster.owners and node.arena > 0)


def placement(cluster, model, shape, context, arena_mib=None):
    replicas = cluster.groups.get(model, [])
    previous = replicas[0] if replicas else []
    primary = [slot[0] for slot in previous]
    spares = {cid for slot in previous for cid in slot[1:]}
    nodes = {n.id: n for n in cluster.fleet.nodes.values() if available(n, cluster) and n.arena >= (arena_mib or 0)}
    candidates = [cid for cid in nodes if cid in primary or cid not in cluster.assigned]
    priority = {cid: i for i, cid in enumerate(primary)}
    candidates.sort(key=lambda cid: (priority.get(cid, len(primary)), cid))
    if not shape.value_heads and not shape.legacy_stride:
        if spares and any(cid not in nodes for slot in previous for cid in slot):
            raise NoRoute('configured alternate slot is unavailable')
        groups = previous if spares else [[cid] for cid in candidates]
        arenas = {slot[0]: (arena_mib or min(nodes[c].arena for c in slot)) for slot in groups}
        try:
            selected, ids, ranges = stage_plan.dense_fleet_plan(shape, context, arenas, fixed_order=bool(spares))
        except ValueError as exc:
            raise NoRoute(f'no feasible placement for {model}', 503) from exc
        slots = previous if spares else [[cid] for cid in ids]
        return slots, ranges, min(arenas[cid] for cid in ids), selected

    for budget in sorted({arena_mib or nodes[cid].arena for cid in candidates}, reverse=True):
        try:
            ranges = stage_plan.plan(shape, context or shape.limit, budget)
        except ValueError:
            continue
        eligible = [cid for cid in candidates if nodes[cid].arena >= budget]
        if len(eligible) < len(ranges):
            continue
        slots = [[cid] for cid in eligible[:len(ranges)]]
        # Restage configured alternates for their matching slot.
        if spares and len(slots) != len(previous):
            raise NoRoute('the new stage count changes existing alternate slots')
        for slot, old, r in zip(slots, previous, ranges):
            for cid in old[1:]:
                if cid not in nodes or nodes[cid].arena * stage_plan.MIB < r['bytes']:
                    raise NoRoute(f'alternate {cid} is unavailable or too small')
                slot.append(cid)
        for slot, r in zip(slots, ranges):
            capacity = (arena_mib or min(nodes[cid].arena for cid in slot)) * stage_plan.MIB
            r['max_context'] = stage_plan.max_context(shape, r['l0'], r['l1'], capacity)
        return slots, ranges, budget, context or shape.limit
    raise NoRoute(f'no feasible placement for {model} at context {context} on available consoles', 503)


class Provisioner:
    def __init__(self, cluster):
        self.cluster = cluster
        self.lock = asyncio.Lock()
        self.prepared = None
        self.activating_models = set()

    async def prepare(self, body):
        model = body.get('model')
        if not isinstance(model, str) or not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9._-]{0,95}', model):
            raise ValueError('expected a library model ID')
        context = None if body.get('context') is None else integer(body['context'], 'context')
        budget = integer(body['arena_mib'], 'arena_mib') if 'arena_mib' in body else None
        dry = body.get('dry_run', False)
        if type(dry) is not bool:
            raise ValueError('dry_run must be boolean')
        bundle = partition.Bundle(models.LIB() / model)
        if 'kv_precision' in body and body['kv_precision'] != bundle.meta.get('kv_precision', 'fp16'):
            raise ValueError('KV precision must match the library bundle')
        if bundle.shape.value_heads and context is None:
            context = min(bundle.shape.limit, bundle.meta['context_length'])
        if context and (bundle.shape.legacy_stride or bundle.shape.value_heads) and context > min(
                bundle.shape.limit, bundle.meta['context_length']):
            raise ValueError('requested context exceeds the source bundle limit')
        async with self.lock:
            cluster = self.cluster
            if model in cluster.managed_models:
                raise NoRoute(f"{model} is managed by a project")
            slots, ranges, arena, context = placement(cluster, model, bundle.shape, context, budget)
            for slot, r in zip(slots, ranges):
                r['stage_arena_mib'] = budget or min(cluster.fleet.nodes[cid].arena for cid in slot)
            stages = bundle.describe(model, ranges, context, arena)
            policy = deepcopy(cluster.policy)
            replicas = policy['groups'].setdefault(model, [])
            replicas[:1] = [slots]
            targets, indices, estimates = [], [], []
            for i, slot in enumerate(slots):
                for cid in slot:
                    node = cluster.fleet.nodes[cid]
                    size = stages[i]['bundle_bytes']
                    targets.append(dict(node.cfg))
                    indices.append(i)
                    estimates.append(dict(console=cid, host=node.cfg['host'], stage=i,
                                          arena_mib=node.arena, bundle_bytes=size, **ranges[i],
                                          seconds=round(2 * size / 12_500_000, 2)))
            # Model one dedicated link per worker, including queued transfers.
            finish = [0.0] * min(len(targets), stage_ftp.MAX_WORKERS)
            for estimate in estimates:
                next_free = finish[0]
                heapq.heapreplace(finish, next_free + estimate['seconds'])
            plan = dict(model=model, context=context, arena_mib=arena, consoles=estimates,
                        config=policy, link_mbit_s=100, source_sha256=bundle.digest,
                        parallel_seconds=round(max(finish), 2))
            if not bundle.shape.value_heads:
                plan.update(kv_precision=bundle.shape.kv_precision, rope_limit=bundle.meta.get('rope_limit'),
                            trained_context=bundle.meta.get('trained_context'))
            if dry:
                return plan
            baseline = cluster.policy

            def stage():
                work = models.WORK()
                work.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=work) as tmp:
                    folders = bundle.write(stages, Path(tmp) / 'partitions')
                    return stage_ftp.parallel(stage_ftp.stage_console, targets, [folders[i] for i in indices])

            receipts = await self.io(stage)
            token = uuid.uuid4().hex
            self.prepared = token, baseline, policy, targets, receipts
            return {**plan, 'prepared': token}

    @staticmethod
    async def io(fn, *args):
        # A disconnected HTTP client must not release the lock while FTP threads
        # are still writing. Let the current operation finish before unwinding.
        task = asyncio.create_task(asyncio.to_thread(fn, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    async def commit(self, token, policy):
        async with self.lock:
            cluster = self.cluster
            if token:
                if not self.prepared or self.prepared[0] != token:
                    raise NoRoute('staging receipt expired; repeat cluster apply')
                _, baseline, proposal, targets, receipts = self.prepared
                if policy != proposal or baseline != cluster.policy:
                    raise NoRoute('cluster policy changed since staging; repeat cluster apply')
                if any(r['stage']['model_id'] in cluster.managed_models for r in receipts):
                    raise NoRoute('model is now managed by a project')
                for target, receipt in zip(targets, receipts):
                    node = cluster.fleet.nodes.get(target['id'])
                    required = receipt['stage']['resident_bytes']
                    if (not node or node.cfg != target or not available(node, cluster)
                            or node.id in cluster.worker_parts or node.arena * stage_plan.MIB < required):
                        raise NoRoute(f"console {target['id']} changed since staging")
                self.activating_models = {r['stage']['model_id'] for r in receipts}
                cluster.provisioning.update(t['id'] for t in targets)
                try:
                    await self.io(stage_ftp.parallel, stage_ftp.activate_console, targets, receipts)
                    cluster.configure(policy)
                finally:
                    self.activating_models.clear()
                    cluster.provisioning.clear()
                    cluster.health_changed()
            else:
                cluster.configure(policy)
            self.prepared = None
