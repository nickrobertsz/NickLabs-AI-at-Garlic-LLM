"""Project-wide capacity, cache-aware stage matching and replica selection."""
from dataclasses import dataclass
from functools import lru_cache

from . import stage_plan
from .cluster import NoRoute


@dataclass(frozen=True)
class Worker:
    id: str
    arena: int
    free: int
    cached: frozenset
    active: str
    reclaimable: int
    rtt: float
    peers: dict


def matching(costs):
    """Minimum-cost rectangular assignment by shortest augmenting paths.

    Rows are stage slots. Columns are workers. None marks an infeasible edge.
    """
    n, m = len(costs), len(costs[0])
    if n > m:
        return None
    u, v = [0] * (n + 1), [0] * (m + 1)
    owner, parent = [0] * (m + 1), [0] * (m + 1)
    for row in range(1, n + 1):
        owner[0] = row
        col = 0
        used = set()
        distance = [float('inf')] * (m + 1)
        while owner[col]:
            used.add(col)
            i = owner[col]
            best, next_col = float('inf'), None
            for j, cost in enumerate(costs[i - 1], 1):
                if j in used:
                    continue
                if cost is not None and cost - u[i] - v[j] < distance[j]:
                    distance[j] = cost - u[i] - v[j]
                    parent[j] = col
                if distance[j] < best:
                    best, next_col = distance[j], j
            if next_col is None:
                return None
            for j in used:
                u[owner[j]] += best
                v[j] -= best
            for j in range(1, m + 1):
                if j not in used:
                    distance[j] -= best
            col = next_col
        while col:
            prev = parent[col]
            owner[col] = owner[prev]
            col = prev
    result = [0] * n
    for j, row in enumerate(owner[1:]):
        if row:
            result[row - 1] = j
    return result


def fits(part, worker):
    return (part.stage['resident_bytes'] <= worker.arena * stage_plan.MIB
            and (part.digest in worker.cached or part.size <= worker.free + worker.reclaimable))


def assign(chains, workers):
    parts = [p for chain in chains for p in chain]
    if len(parts) > len(workers) or not workers:
        return None
    factor = len(parts) + 1
    costs = []
    for p in parts:
        row = []
        for w in workers:
            hit = p.digest and p.digest in w.cached
            if not fits(p, w):
                row.append(None)
                continue
            # One byte dominates all tie-breaks across the entire assignment.
            row.append((0 if hit else p.size) * factor + int(not (hit and w.active == p.digest)))
        costs.append(row)
    order = matching(costs)
    if order is None:
        return None
    used = len(order)
    occupied = set(order)
    order.extend(i for i in range(len(workers)) if i not in occupied)
    edges = []
    base = 0
    for chain in chains:
        # E3's head carries every remote activation over its own socket.
        edges.extend((base, i) for i in range(base + 1, base + len(chain)))
        base += len(chain)
    def latency():
        total = 0
        for i, j in edges:
            a, b = workers[order[i]], workers[order[j]]
            total += a.peers.get(b.id, b.peers.get(a.id, a.rtt + b.rtt))
        return total
    # Improve head-to-peer RTT without sacrificing any cache savings or active pins.
    score = latency()
    for i in range(used):
        for j in range(i+1, len(order)):
            a, b = order[i], order[j]
            if costs[i][b] is None:
                continue
            before, after = costs[i][a], costs[i][b]
            if j < used:
                if costs[j][a] is None:
                    continue
                before += costs[j][b]
                after += costs[j][a]
            if before != after:
                continue
            order[i], order[j] = b, a
            trial = latency()
            if trial < score:
                score = trial
            else:
                order[i], order[j] = a, b
    ids = [workers[i].id for i in order[:used]]
    return ids, sum(costs[i][j] for i, j in enumerate(order[:used])), score


def with_spare(chains, workers, match):
    """Keep a worker able to take a failed stage when choosing optional replicas."""
    if not match or len(match[0]) == len(workers):
        return match, 0
    parts = {p.digest: p for chain in chains for p in chain}
    coverage = {w.id: {key for key, part in parts.items() if fits(part, w)} for w in workers}

    def covered(ids):
        spare_ids = coverage.keys() - set(ids)
        return len(set().union(*(coverage[cid] for cid in spare_ids)))

    best = match
    count = covered(match[0])
    if count == len(parts):
        return best, count
    # The lowest upload cost alone can leave only undersized spares. Check
    # alternative reservations before giving up single-stage failure coverage.
    for w in workers:
        if w.id not in match[0] or not coverage[w.id]:
            continue
        candidate = assign(chains, [other for other in workers if other.id != w.id])
        if candidate:
            n = covered(candidate[0])
            if n > count or (n == count and candidate[1:] < best[1:]):
                best, count = candidate, n
    return best, count


def solve(catalog, demand, workers):
    """Maximize feasible common context for 'max', bounded by each converted bundle."""
    if not demand:
        return {}, {}
    if not workers:
        raise NoRoute('waiting for worker beacons', 503)
    names = list(demand)
    sources = {m: catalog.source(m) for m in names}
    ceilings = {m: min(s.shape.limit, s.meta['context_length']) for m, s in sources.items()}
    budgets = sorted({w.arena for w in workers if w.arena}, reverse=True)

    @lru_cache(None)
    def options(m, ctx):
        result = []
        # A larger arena joining the group must not invalidate a fitting cached
        # layout just because its original planning budget is no longer advertised.
        retained = {p.stage['planner']['arena_mib'] for p in catalog.parts.copy().values()
                    if p.stage['model_id'] == m and p.stage['model'] == sources[m].digest
                    and p.stage['planner']['context'] == ctx}
        for budget in sorted(retained.union(budgets), reverse=True):
            try:
                ranges = stage_plan.plan(sources[m].shape, ctx, budget)
            except ValueError:
                continue
            parts = catalog.preview(m, sources[m], ctx, budget, ranges)
            result.append((ctx, budget, ranges, parts))
        return sorted(result, key=lambda v: len(v[2]))

    def primary(limit):
        choices = []
        for m in names:
            ctx = max(demand[m]['floor'], min(limit, ceilings[m]) if demand[m]['max'] else 0)
            choices.append(options(m, ctx))
        if any(not candidates for candidates in choices):
            return None
        # Prune partial layouts that cannot leave a primary for every remaining model.
        remaining = [0] * (len(names) + 1)
        for i in reversed(range(len(names))):
            remaining[i] = remaining[i + 1] + len(choices[i][0][2])
        best, result = None, None

        def search(layout, width):
            nonlocal best, result
            i = len(layout)
            bound = best[0] if best else len(workers)
            if width + remaining[i] > bound:
                return
            if i < len(names):
                for option in choices[i]:
                    search([*layout, option], width + len(option[2]))
                return
            match = assign([item[3] for item in layout], workers)
            if match:
                rank = (width, *match[1:])
                if best is None or rank < best:
                    best, result = rank, layout

        search([], 0)
        return result

    high = max((ceilings[m] for m in names if demand[m]['max']), default=1)
    layout = primary(high)
    if layout is None:
        layout = primary(1)
        if layout is None:
            widths = {m: min((len(o[2]) for o in options(m, demand[m]['floor'])), default=0) for m in names}
            if all(widths.values()) and sum(widths.values()) > len(workers):
                details = ', '.join(f'{m} needs {width}' for m, width in widths.items())
                raise NoRoute(f'{details}. At least {sum(widths.values())} workers required, '
                              f'{len(workers)} eligible', 503)
            raise NoRoute('insufficient eligible worker arenas or disk for the primary chains', 503)
        lo = 1
        while lo + 1 < high:
            mid = (lo + high) // 2
            trial = primary(mid)
            if trial is None:
                high = mid
            else:
                lo, layout = mid, trial

    sets = {}
    for m, (context, budget, ranges, _) in zip(names, layout):
        sets[m] = catalog.materialize(m, sources[m], context, budget, ranges)
    replicas = list(names)
    chains = [sets[m] for m in replicas]
    match, coverage = with_spare(chains, workers, assign(chains, workers))
    # Keep one unassigned worker when an extra replica would consume the last spare.
    while True:
        candidates = sorted(names, key=lambda m: (-demand[m]['agents'] / replicas.count(m), m))
        for m in candidates:
            if replicas.count(m) >= demand[m]['agents'] or sum(map(len, chains)) + len(sets[m]) >= len(workers):
                continue
            expanded = [*chains, sets[m]]
            trial, remaining = with_spare(expanded, workers, assign(expanded, workers))
            if trial and remaining >= max(1, coverage):
                replicas.append(m)
                chains.append(sets[m])
                match = trial
                break
        else:
            break
    groups, targets = {}, {}
    pos = 0
    for m, chain in zip(replicas, chains):
        ids = match[0][pos:pos + len(chain)]
        groups.setdefault(m, []).append([[cid] for cid in ids])
        targets.update(zip(ids, chain))
        pos += len(chain)
    return groups, targets
