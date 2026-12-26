"""One surface where roads meet (the user, 2026-12-23, #791: "join tangents and positions, hence bezier").

    lay(network, samples, chains, held) -> [coupling]     the joining roads' rows; each chain's cross slope unknowns set on it

A sample of a road inside another's pavement is on that road's surface: a plane across the road that goes along its line,
leaning by its cross slope (m per m toward its left); at a sample of its line, across the direction from the one before to
the next. Each sample is on one road's surface at most, the first in the one order of the roads that meet there (order), so the roads round a node never contradict each other. A coupling
(path a, sample i, path b, sample j, "on", d, t, (cos, sin), height, tangent) says of a's sample i, with its foot on b's line
between its samples j and j + 1 at t of the way, d m to b's left of it, the angle from a's direction to b's (cos, sin):
- height: z_a = z_b + d x b's cross slope;
- tangent: a's grade is the surface's slope along a. At the first sample past the pavement, where a's own curve starts;
- always: a's cross slope is the surface's slope across a (roads on the ground alone).

Inside a corner tighter than its own lanes a road is over itself: a point there is as near to the one leg as to the other. The
two are at one height at the inside edge of its lanes (corners; solve._corner_rows): a car's inside wheel climbed 0.11 to
0.18 m from the one to the other in a metre at Tamar, Silistra and Vienna's Kennedybruecke.

The chains get corners [(station, station, m to the left)], and, one value a sample: tilt (whether the cross slope is an unknown there), bank0 (what it is measured from: the
road's own superelevation, grading.bank), leans (the most it may be, inf where the surface it is on decides), ease (the most
it changes a metre to the next sample), lane (its lanes' half width); and must, the stations its curve has breakpoints at."""
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import grading as _grading

from . import network as _network

HALF_M = 250.0              # m either way of where a road meets others that its order there is read over (half the user's 500 m)
FREE_KNOTS = 2              # breakpoints in the link after a join: its height and tangent there and its bend are its own
FOLD_M = 0.5                # m of road from a corner to where its inside edge stops being over itself, at least: less is no step
FOLD_STEP_M = 0.25          # m: what that is read to
STEEPEST = 0.20             # the steepest cross slope a road can be asked for by a surface it joins (its road's grade)
# The edge of a carriageway climbs this much more than its line at most as the road leans over (AASHTO's Green Book, table
# 3-15, maximum relative gradients), by the speed it is driven at (km/h).
EASE_KMH = (20.0, 40.0, 60.0, 80.0, 100.0, 130.0)
EASE_GRADE = (0.0080, 0.0070, 0.0060, 0.0050, 0.0044, 0.0035)


def order(network, samples, chains):
    """(N,) the place of each sample's road in the order of the roads that meet there, -1 where none does: one that goes on past
    the point where another ends on it comes before that one (Marseille's street by the old port leaned 8 % along the fall of a
    yard's way that ends on it); of the others the faster first (posted, whatever its corners), then the wider, then by the map's
    own names. A road is read where it meets the others and half way on to where it meets some next (HALF_M at most): read over
    its whole path, the order at a place changed with how far that path had been read. The samples of roads on one pavement, or
    joined, and the ones between them along each road, are one place: its roads have one order there. Whether a road ends is read
    at the point, not at the place: that street itself ends 10 m on, on the next, in the same place."""
    N, off = len(samples), np.asarray(samples.off, np.int64)
    pid = np.repeat(np.arange(len(chains)), np.diff(off))
    ties = [(off[a] + i, off[b] + min(j + k, int(off[b + 1] - off[b]) - 1)) for a, i, b, j, t, _d, _c in samples.shared
            for k in ((0, 1) if t > 0 else (0,))]
    ties += [(off[a] + i % (off[a + 1] - off[a]), off[b] + j % (off[b + 1] - off[b])) for a, i, b, j in samples.joins]
    ties, on, out = np.array(ties, np.int64).reshape(-1, 2), np.zeros(N, bool), np.full(N, -1, np.int64)
    on[ties] = True
    v = np.flatnonzero(on[:-1] & on[1:] & (pid[:-1] == pid[1:]))
    e = np.r_[ties, np.c_[v, v + 1]]
    place = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)), directed=False)[1] if N else on
    at, key = np.flatnonzero(on), {}
    runs = np.split(at, np.flatnonzero((np.diff(at) > 1) | (np.diff(pid[at]) > 0)) + 1) if len(at) else []
    for n, run in enumerate(runs):
        p, o = int(pid[run[0]]), int(off[pid[run[0]]])
        c, s, a, b = chains[p], np.asarray(chains[p]["s"], np.float64), int(run[0]) - o, int(run[-1]) - o
        lo, hi = s[a] - HALF_M, s[b] + HALF_M
        if n and pid[runs[n - 1][-1]] == p:
            lo = max(lo, 0.5 * (s[a] + s[int(runs[n - 1][-1]) - o]))
        if n + 1 < len(runs) and pid[runs[n + 1][0]] == p:
            hi = min(hi, 0.5 * (s[b] + s[int(runs[n + 1][0]) - o]))
        near = (s >= lo) & (s <= hi)
        names = min(str(_network.way_of(network.members[m])) for m in set(samples.member[run].tolist()))
        mine = (-float(np.max(np.asarray(c["kmh"])[near])), -float(np.max(np.asarray(c["lane"])[near])), names, min(samples.xy[run].tolist()))
        had = key.get((int(place[run[0]]), p))
        key[int(place[run[0]]), p] = mine if had is None else tuple(map(min, had, mine))
    end = np.zeros(N, bool)
    for a, b in zip(off[:-1].tolist(), (off[1:] - 1).tolist()):
        end[[a, b]] = not np.array_equal(samples.xy[a], samples.xy[b])      # (a ring has no end)
    past = {}                               # {(place, path): the paths that go on past a point where it ends on them}
    for x, y in ties[len(ties) - len(samples.joins):].tolist():
        if end[x] != end[y]:
            x, y = (x, y) if end[x] else (y, x)
            past.setdefault((int(place[x]), int(pid[x])), set()).add((int(place[y]), int(pid[y])))
    left, rank = {}, {}
    for k in sorted(key, key=lambda k: (key[k], k)):
        left.setdefault(k[0], []).append(k)
    for ks in left.values():
        while ks:                           # (roads that end on each other in a circle: the first of them as the others are)
            k = next((k for k in ks if not past.get(k, set()) & set(ks) - {k}), ks[0])
            rank[k] = len(rank)
            ks.remove(k)
    for run in runs:
        out[run] = rank[int(place[run[0]]), int(pid[run[0]])]
    return out


def _unit(xy, i, j):
    """The direction of the line xy from its sample i to its j, both kept on it: at its last sample, its last segment's."""
    d = xy[min(j, len(xy) - 1)] - xy[max(min(i, len(xy) - 2), 0)]
    n = float(np.hypot(*d))
    return d / n if n > 0 else np.zeros(2)


def _foot(xy, q):
    """(j, t) of the point q's foot on the line xy, of two as near the one on the stretch whose place comes first; None past either
    end."""
    a, ab = xy[:-1], np.diff(xy, axis=0)
    L2 = np.maximum((ab * ab).sum(1), 1e-12)
    t = ((q - a) * ab).sum(1) / L2
    tc = np.clip(t, 0.0, 1.0)
    d = np.hypot(*(a + tc[:, None] * ab - q).T)
    near = np.flatnonzero(d <= d.min() + _network.PLACE_M)
    j = min(near.tolist(), key=lambda j: (2.0 * a[j] + ab[j]).tolist())
    if (j == 0 and t[j] < 0.0) or (j == len(ab) - 1 and t[j] > 1.0):
        return None
    at = float(_network.placed(tc[j]))
    return (j, at) if at < 1.0 else (j + 1, 0.0)        # (at a sample: that one, whichever way the line runs)


def _way(xy, j, t):
    """The direction of the line xy at its foot (j, t): its segment's, at a sample that from the one before to the next."""
    return _unit(xy, j, j + 1) if t > 0 else _unit(xy, j - 1, j + 1)


def corners(xy, s, lane, ground):
    """[(s1, s2, d)] of the line xy (its stations s, its lanes' half width lane and whether it is a road on the ground on its
    own surface, one a sample): the stations either side of a corner whose points d m to the left of the line are the same one."""
    ab = np.diff(xy, axis=0)
    way = ab / np.maximum(np.hypot(*ab.T), 1e-9)[:, None]
    turn = np.arctan2(way[:-1, 0] * way[1:, 1] - way[:-1, 1] * way[1:, 0], (way[:-1] * way[1:]).sum(1))
    folds = np.asarray(lane)[1:-1] * np.tan(np.minimum(np.abs(turn), 3.0) / 2.0) > FOLD_M
    found = []
    for i in (np.flatnonzero(folds & ground[:-2] & ground[1:-1] & ground[2:]) + 1).tolist():
        d = float(np.sign(turn[i - 1]) * lane[i])
        u = np.arange(FOLD_STEP_M, min(3.0 * abs(d), s[i] - s[0], s[-1] - s[i]) + 1e-9, FOLD_STEP_M)
        legs = []
        for at, side in ((s[i] - u, "right"), (s[i] + u, "left")):      # (at a sample: the segment nearer the corner)
            k = np.clip(np.searchsorted(s, at, side=side) - 1, 0, len(way) - 1)
            legs.append((np.column_stack([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])])
                         + d * np.column_stack([-way[k, 1], way[k, 0]]), way[k]))
        (a, wa), (b, wb) = legs
        past = np.flatnonzero(((b - a) * (wa + wb)).sum(1) >= 0.0)
        if len(past) and u[past[0]] >= FOLD_M:
            found.append((float(u[past[0]]), xy[i].tolist(), float(s[i]), d))
    out = []
    for u, _xy, at, d in sorted(found, key=lambda f: (-f[0], f[1])):       # (the corners of one bend: the widest)
        if all(at + u <= a or at - u >= b for a, b, _d in out):
            out.append((at - u, at + u, d))
    return sorted(out)


def _own_bank(network, samples, p, ground):
    """(k,) the superelevation of path p's bends (grading.bank), 0 off the ground and on a mapped roundabout's ring
    (grading.RING_LEVEL_ON). A path closed on itself goes on over its first point: a road's loop the map calls no roundabout
    leans into its turn as any bend of its class."""
    member, xy = samples.member[samples.of(p)], samples.xy[samples.of(p)]
    out = np.zeros(len(xy))
    if len(xy) < 3:
        return out
    loop = np.hypot(*(xy[0] - xy[-1])) < 1.0
    cut = np.flatnonzero(np.diff(np.where(ground, member, -1))) + 1
    for k in np.split(np.arange(len(xy)), cut):
        of = network.members[member[k[0]]]
        cls = str(of.cls)
        if not ground[k[0]] or len(k) < 3 or cls.partition("_")[0] not in _grading.BANK_DESIGN \
                or (of.ring and _grading.RING_LEVEL_ON):
            continue
        spec = SimpleNamespace(kind="paved", cls=cls.partition("_")[0], link=cls.endswith("_link"))
        more = (loop or k[0] > 0, loop or k[-1] + 1 < len(xy))
        on = (more[0] and ground[k[0] - 1], more[1] and ground[(k[-1] + 1) % len(xy)])
        b = _grading.bank(xy[k], spec, (more[0] and not on[0], more[1] and not on[1]), (int(on[0]), int(on[1])))
        if b is not None:
            out[k] = b
    return _network.placed(out)


def lay(network, samples, chains, held):
    """The module's docstring. held: the pairs a clearance holds or a wall parts, (path, sample, other path)."""
    road = np.array([m.kind == "ground" for m in network.members])
    lane = np.array([float(m.lane) for m in network.members])
    for p, c in enumerate(chains):
        m = samples.member[samples.of(p)]
        c.update(lane=lane[m], must=np.zeros(0))
        n = len(m)
        c.update(tilt=np.zeros(n, bool), leans=np.full(n, _grading.BANK_E_MAX), ease=np.zeros(n), bank0=_own_bank(network, samples, p, road[m]))
    rank, off = order(network, samples, chains), samples.off
    joined = {}
    for pa, ia, pb, ib in samples.joins:
        joined.setdefault((pa, ia % len(chains[pa]["s"])), set()).add(pb)
        joined.setdefault((pb, ib % len(chains[pb]["s"])), set()).add(pa)
    on = {}                                 # {path: {its sample: (the road whose surface it is on, j, t)}}
    for pa, ia, pb, jb, t, d, _c in samples.shared:
        ra, rb = rank[off[pa] + ia], rank[off[pb] + jb]
        if rb > ra or (pa, ia, pb) in held or (pb, jb, pa) in held or (t > 0 and (pb, jb + 1, pa) in held):
            continue
        xa, xb = samples.xy[samples.of(pa)], samples.xy[samples.of(pb)]
        cos = float(_unit(xa, ia - 1, ia + 1) @ _way(xb, jb, t))
        if d >= chains[pb]["lane"][jb + (t > 0.5)] + chains[pa]["lane"][ia] * abs(cos):
            continue                        # (no part of a's width there is on b)
        got = on.setdefault(pa, {}).get(ia)
        if got is None or rb < rank[off[got[0]] + got[1]]:
            on[pa][ia] = (pb, jb, t)
    for p, c in enumerate(chains):          # (a corner on another road's surface: that road's surface decides there)
        own = road[samples.member[samples.of(p)]]
        own[list(on.get(p, ()))] = False
        c["corners"] = corners(samples.xy[samples.of(p)], np.asarray(c["s"], np.float64), c["lane"], own) if len(own) > 2 else []
        c["must"] = _corner_knots(c)
    out = []
    for pa in sorted(on):
        at, xa = on[pa], samples.xy[samples.of(pa)]
        n = len(xa)
        past = {}                           # (between two roads' pavements: the first's of them in the order)
        for i in at:                        # (the first sample past the pavement: a's own curve starts there)
            for k in (i - 1, i + 1):
                if 0 <= k < n and k not in at:
                    past.setdefault(k, set()).add((int(rank[off[at[i][0]] + at[i][1]]), at[i][0]))
        for k in sorted(past):
            for _r, pb in sorted(past[k]):
                if k not in at:
                    foot = _foot(samples.xy[samples.of(pb)], xa[k]) if len(samples.xy[samples.of(pb)]) > 1 else None
                    if foot is not None and (pa, k, pb) not in held:
                        at[k] = (pb, *foot)
        own = sorted(at)
        tangent, must = set(), set(own)
        for i, k in zip([-1] + own, own + [n]):
            free = k - i - 1
            if free < 1:
                continue
            ends = [q for q in (i, k) if 0 <= q < n]
            if free >= FREE_KNOTS or len(ends) < 2:
                tangent.update(ends)
            for q, step in ((i, 1), (k, -1)):
                if 0 <= q < n:
                    must.update(q + step * m for m in range(1, FREE_KNOTS + 1) if i < q + step * m < k)
        chains[pa]["must"] = np.union1d(np.asarray(chains[pa]["s"], np.float64)[sorted(must)], chains[pa]["must"])
        for i in own:
            pb, j, t = at[i]
            xb = samples.xy[samples.of(pb)]
            u, v = _unit(xa, i - 1, i + 1), _way(xb, j, t)
            foot = xb[j] + t * (xb[min(j + 1, len(xb) - 1)] - xb[j])
            d = float(_network.placed((xa[i] - foot) @ np.array([-v[1], v[0]])))
            level = pb in joined.get((pa, i), ()) and abs(d) < 0.01       # (the map's own join holds the two at one height)
            out.append((pa, i, pb, j, "on", d, float(t), (float(u @ v), float(u[0] * v[1] - u[1] * v[0])), not level,
                        i in tangent))
    _slopes(samples, chains, road, on, out)
    return out


def _corner_knots(c):
    """The samples of chain c nearest its corners' stations and between them (of two as near, the one nearer the corner): its
    curve has breakpoints of its own there."""
    s = np.asarray(c["s"], np.float64)
    on = [k for a, b, _d in c["corners"] for k in (len(s) - 1 - np.abs(s[::-1] - a).argmin(), np.abs(s - (a + b) / 2.0).argmin(),
                                                   np.abs(s - b).argmin())]
    return s[np.unique(np.array(on, np.int64))]


def _slopes(samples, chains, road, on, rows):
    """Where the cross slopes are unknowns: at the feet of the roads joining, at a joining road's own samples on a surface,
    round a corner and where a road's own bank changes faster than a cross slope eases (one part of it ends and the next has
    another), and as far either way as the lean takes to go."""
    seeds, feet = [set() for _ in chains], [set() for _ in chains]
    for pa, i, pb, j, _k, _d, t, *_r in rows:
        seeds[pa].add(i)
        feet[pb].update((j, min(j + 1, len(chains[pb]["s"]) - 1)) if t > 0 else (j,))
    for own, under in zip(seeds, feet):
        own |= under
    for p, c in enumerate(chains):
        s = np.asarray(c["s"], np.float64)
        for a, b, _d in c["corners"]:
            seeds[p].update(range(max(0, int(np.searchsorted(s, a)) - 1), min(len(s), int(np.searchsorted(s, b)) + 1)))
        ground = road[samples.member[samples.of(p)]]
        kmh = 3.6 * np.asarray(c["v"], np.float64)
        ease = np.interp(np.where(np.isfinite(kmh), kmh, 50.0), EASE_KMH, EASE_GRADE) / np.maximum(c["lane"], 1.0)
        fast = np.flatnonzero((np.abs(np.diff(c["bank0"])) > ease[:-1] * np.diff(s)) & ground[:-1] & ground[1:])
        seeds[p].update(fast.tolist(), (fast + 1).tolist())
        if not seeds[p]:
            continue
        at = np.array(sorted(seeds[p]))
        off = np.abs(s[:, None] - s[at]).min(1)
        c["ease"] = ease
        c["tilt"] = ground & (off <= STEEPEST / ease)
        mine = np.array(sorted(on.get(p, ())), np.int64)
        if len(mine):                       # (the surface it is on decides its slope there, and it eases from it)
            c["leans"] = np.maximum(_grading.BANK_E_MAX, STEEPEST - ease * np.abs(s[:, None] - s[mine]).min(1))
            # (where a road joins it, it is the surface: within the limit, however near its own join)
            c["leans"][sorted(feet[p])] = _grading.BANK_E_MAX
            c["leans"][mine] = np.inf
