"""One surface where roads meet (the user, 2026-12-23, #791: "join tangents and positions, hence bezier").

    lay(network, samples, chains, held) -> [coupling]     the joining roads' rows; each chain's cross slope unknowns set on it

A sample of a road inside another's pavement is on that road's surface: a plane across the road that goes along its line,
leaning by its cross slope (m per m toward its left). Each sample is on one road's surface at most, the first in one order of
the ways there (order), so the roads round a node never contradict each other: read where they meet, not of the whole paths,
which go on as far as the map is read (#999). A coupling
(path a, sample i, path b, sample j, "on", d, t, (cos, sin), height, tangent) says of a's sample i, with its foot on b's line
between its samples j and j + 1 at t of the way, d m to b's left of it, the angle from a's direction to b's (cos, sin):
- height: z_a = z_b + d x b's cross slope;
- tangent: a's grade is the surface's slope along a. At the first sample past the pavement, where a's own curve starts;
- always: a's cross slope is the surface's slope across a (roads on the ground alone).

Inside a corner tighter than its own lanes a road is over itself: a point there is as near to the one leg as to the other. The
two are at one height at the inside edge of its lanes (corners; solve._corner_rows): a car's inside wheel climbed 0.11 to
0.18 m from the one to the other in a metre at Tamar, Silistra and Vienna's Kennedybruecke.

A road that ends where it begins is one surface with itself there: its last sample is on its first's (_closing, #1045).

The chains get corners [(station, station, m to the left)], and, one value a sample: tilt (whether the cross slope is an unknown there), bank0 (what it is measured from: the
road's own superelevation, grading.bank), leans (the most it may be, inf where the surface it is on decides), ease (the most
it changes a metre to the next sample), lane (its lanes' half width); and must, the stations its curve has breakpoints at."""
from types import SimpleNamespace

import numpy as np

import grading as _grading
import gradeshapes as _gsh

ONE_PLACE_M = 0.01          # m: a road's sample nearer than this to another's line is on it
FREE_KNOTS = 2              # breakpoints in the link after a join: its height and tangent there and its bend are its own
FOLD_M = 0.5                # m of road from a corner to where its inside edge stops being over itself, at least: less is no step
FOLD_STEP_M = 0.25          # m: what that is read to
CLIMB_M = 20.0              # m of road either side of where two meet that its climb there is read over (_climbing)
STEEPEST = 0.20             # the steepest cross slope a road can be asked for by a surface it joins (its road's grade)
# The edge of a carriageway climbs this much more than its line at most as the road leans over (AASHTO's Green Book, table
# 3-15, maximum relative gradients), by the speed it is driven at (km/h).
EASE_KMH = (20.0, 40.0, 60.0, 80.0, 100.0, 130.0)
EASE_GRADE = (0.0080, 0.0070, 0.0060, 0.0050, 0.0044, 0.0035)


def order(network, samples, chains):
    """(N,) each sample's place in the order of the ways: the faster there (posted, whatever its corners) first, then one that
    goes on before one that ends there (_ending: a wide road's stub on a narrower one took the one that goes on with it,
    Marseille), then the wider, then the one that climbs more on its own ground there (_climbing), then by their ids."""
    if not len(samples):
        return np.zeros(0, np.int64)
    ms = network.members
    ids = np.zeros(len(ms), np.int64)
    ids[sorted(range(len(ms)), key=lambda i: (_gsh.way_of(ms[i]), str(ms[i].key), i))] = np.arange(len(ms))
    key = np.c_[-np.concatenate([np.asarray(c["kmh"], np.float64) for c in chains]),
                _ending(network, samples), -np.concatenate([np.asarray(c["lane"], np.float64) for c in chains]),
                -_climbing(samples, chains), ids[samples.member]]
    return np.unique(key, axis=0, return_inverse=True)[1].ravel()


def _ending(network, samples):
    """(N,) bool: the samples of a road beside one it ends on (network.road_ends) and that goes on past there, from its end to
    where the two part."""
    out, off = np.zeros(len(samples), bool), np.asarray(samples.off, np.int64).tolist()
    by = {}                                 # {(path, another): {the one's sample: where it is along the other, in samples}}
    for pa, ia, pb, jb, t, *_r in samples.shared:
        by.setdefault((pa, pb), {})[ia] = jb + t
        for j in (jb, jb + 1) if t > 0 else (jb,):
            by.setdefault((pb, pa), {}).setdefault(j, ia)
    for (pa, pb), at in by.items():
        n, m = off[pa + 1] - off[pa], off[pb + 1] - off[pb]
        for end, i, way in ((0, 0, 1), (1, n - 1, -1)):
            if (pa, end) in network.ends and i in at \
                    and (0 < at[i] < m - 1 or (pb, int(at[i] > 0)) not in network.ends):
                while i in at:
                    out[off[pa] + i] = True
                    i += way
    return out


def _climbing(samples, chains):
    """(N,) how steep each road's own ground is where it meets another, m up or down a metre over CLIMB_M of it either side (as far
    as it goes); at a sample, that of the nearest meeting on its road, 0 where none is within CLIMB_M. A road climbs at its grade
    but leans only a little (BANK_E_MAX): the flat one of two crossing on a hillside can lie on the steep one, and the steep one on
    the flat one's surface has to leave its ground."""
    out, off = np.zeros(len(samples)), np.asarray(samples.off, np.int64).tolist()
    meets = {}
    for pa, ia, pb, ib in [*samples.joins, *(c[:4] for c in samples.crossings if c[4].upper is None)]:
        for p, i in ((pa, ia), (pb, ib)):
            meets.setdefault(p, set()).add(i % (off[p + 1] - off[p]))
    for p, at in meets.items():
        s, t, at = np.asarray(chains[p]["s"], np.float64), np.asarray(chains[p]["t"], np.float64), np.array(sorted(at))
        rise = np.r_[0.0, np.cumsum(np.abs(np.diff(t)))]
        a, b = np.maximum(s[at] - CLIMB_M, s[0]), np.minimum(s[at] + CLIMB_M, s[-1])
        steep = (np.interp(b, s, rise) - np.interp(a, s, rise)) / np.maximum(b - a, 1e-9)
        near = np.abs(s[:, None] - s[at]).argmin(1)
        out[off[p]:off[p + 1]] = np.where(np.abs(s - s[at][near]) <= CLIMB_M, steep[near], 0.0)
    return out


def _one_sided(on, off, rank):
    """on without the feet that go both ways (a road's sample on another's surface, and that one's by its foot on the first's):
    where a road's law changes beside another the first in the order is one on the one side of the change and the other past
    it. The surface of the first there of the two stays."""
    drop = [(pa, i) for pa, at in on.items() for i, (pb, j, _t) in at.items() for k in (j, j + 1)
            if (back := on.get(pb, {}).get(k)) is not None and back[0] == pa and back[1] - 1 <= i <= back[1] + 2
            and rank[off[pa] + back[1]] < rank[off[pb] + j]]
    for pa, i in drop:
        on[pa].pop(i, None)
    return {p: at for p, at in on.items() if at}


def _unit(xy, i, j):
    """The direction of the line xy from its sample i to its j, both kept on it: at its last sample, its last segment's."""
    d = xy[min(j, len(xy) - 1)] - xy[max(min(i, len(xy) - 2), 0)]
    n = float(np.hypot(*d))
    return d / n if n > 0 else np.zeros(2)


def _closed(xy):
    """Whether the line xy goes on over its first point."""
    return len(xy) > 2 and float(np.hypot(*(xy[0] - xy[-1]))) < 1.0


def _foot(xy, q, ends=True):
    """(j, t) of the point q's foot on the line xy; None past either end, where the line has ends."""
    a, ab = xy[:-1], np.diff(xy, axis=0)
    L2 = np.maximum((ab * ab).sum(1), 1e-12)
    t = ((q - a) * ab).sum(1) / L2
    tc = np.clip(t, 0.0, 1.0)
    j = int(np.argmin(np.hypot(*(a + tc[:, None] * ab - q).T)))
    if ends and ((j == 0 and t[j] < 0.0) or (j == len(ab) - 1 and t[j] > 1.0)):
        return None
    return j, float(tc[j])


def _foot_on_pass(xy, j, reach, q):
    """_foot on the pass of the line xy that is by its sample j: as far either way from there as it stays within reach (m) of q, over its
    first point where it is closed. A road that loops over or under itself has another there, at another height, which may be the
    nearer: at the Europabruecke in Zurich a ramp's own ground passes under its bridge half a metre before the road that joins the
    bridge ends, and that road was held to the ground, 6.35 m down (#968)."""
    n, loop = len(xy) - 1, _closed(xy)
    far, on = np.hypot(*(xy - q).T), [min(j, n - 1)]
    for way, end in ((-1, 0), (1, -1)):
        while len(on) < n and far[on[end] + (way > 0)] <= reach and (loop or 0 <= on[end] + way < n):
            on.insert(0 if way < 0 else len(on), (on[end] + way) % n)
    foot = _foot(xy[[*on, on[-1] + 1]], q, not loop)
    return None if foot is None else (on[foot[0]], foot[1])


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
        for at in (s[i] - u, s[i] + u):
            k = np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(way) - 1)
            legs.append((np.column_stack([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])])
                         + d * np.column_stack([-way[k, 1], way[k, 0]]), way[k]))
        (a, wa), (b, wb) = legs
        past = np.flatnonzero(((b - a) * (wa + wb)).sum(1) >= 0.0)
        if len(past) and u[past[0]] >= FOLD_M:
            found.append((float(u[past[0]]), float(s[i]), d))
    out = []
    for u, at, d in sorted(found, key=lambda f: -f[0]):       # (the corners of one bend: the widest)
        if all(at + u <= a or at - u >= b for a, b, _d in out):
            out.append((at - u, at + u, d))
    return sorted(out)


def _own_bank(network, samples, p, ground):
    """(k,) the superelevation of path p's bends (grading.bank), 0 off the ground and on a mapped roundabout's ring
    (grading.RING_LEVEL_ON). A path closed on itself goes on over its first point: a road's loop the map calls no roundabout
    leans into its turn as any bend of its class. The bends are the road's, not each member's: a motorway drawn in two pieces
    leant 1 % at the one's end and nothing at the other's start, 0.6 m on, and the slip road leaving it there, on its surface, had
    4 cm to climb in that 0.6 m: to ease it the solve raised the motorway 4.4 m (the A61, #1057). How far the map was read past a
    sample does not change its lean: that comes from the road within 190 m of it (BANK_STENCIL_M, half BANK_RUNOFF_M, 3
    BANK_SIGMA_M), and a road solved is read 259 m on (region._needs, cornerspeed.SLOW_M)."""
    member, xy = samples.member[samples.of(p)], samples.xy[samples.of(p)]
    out = np.zeros(len(xy))
    if len(xy) < 3:
        return out
    loop = _closed(xy)
    law = [(bool(g), network.members[m].cls, bool(network.members[m].ring)) if g else None for m, g in zip(member.tolist(), ground)]
    cut = [k for k in range(1, len(law)) if law[k] != law[k - 1]]
    for k in np.split(np.arange(len(xy)), cut):
        of = network.members[member[k[0]]]
        cls = str(of.cls)
        if not ground[k[0]] or len(k) < 3 or cls.partition("_")[0] not in _grading.BANK_DESIGN \
                or (of.ring and _grading.RING_LEVEL_ON):
            continue
        spec = SimpleNamespace(kind="paved", cls=cls.partition("_")[0], link=cls.endswith("_link"))
        more = (loop or k[0] > 0, loop or k[-1] + 1 < len(xy))
        on = (more[0] and ground[k[0] - 1], more[1] and ground[(k[-1] + 1) % len(xy)])
        b = _grading.bank(xy[k], spec, (more[0] and not on[0], more[1] and not on[1]), (int(on[0]), int(on[1])),
                          _gsh.STEP_M)
        if b is not None:
            out[k] = b
    return out


def lay(network, samples, chains, held):
    """The module's docstring. held: the pairs a clearance holds or a wall parts, (path, sample, other path)."""
    road = np.array([m.kind == "ground" for m in network.members])
    lane = np.array([float(m.lane) for m in network.members])
    for p, c in enumerate(chains):
        m = samples.member[samples.of(p)]
        c.update(lane=lane[m], must=np.zeros(0))
        n = len(m)
        c.update(tilt=np.zeros(n, bool), leans=np.full(n, _grading.BANK_E_MAX), ease=np.zeros(n), bank0=_own_bank(network, samples, p, road[m]))
    rank, off = order(network, samples, chains), np.asarray(samples.off, np.int64).tolist()
    joined = {}
    for pa, ia, pb, ib in samples.joins:
        joined.setdefault((pa, ia % len(chains[pa]["s"])), set()).add(pb)
        joined.setdefault((pb, ib % len(chains[pb]["s"])), set()).add(pa)
    on = {}                                 # {path: {its sample: (the road whose surface it is on, j, t)}}
    for pa, ia, pb, jb, t, d, _c in samples.shared:
        if rank[off[pb] + jb] > rank[off[pa] + ia] or (pa, ia, pb) in held or (pb, jb, pa) in held or (t > 0 and (pb, jb + 1, pa) in held):
            continue
        xa, xb = samples.xy[samples.of(pa)], samples.xy[samples.of(pb)]
        cos = float(_unit(xa, ia - 1, ia + 1) @ _unit(xb, jb, jb + 1))
        if d >= chains[pb]["lane"][jb] + chains[pa]["lane"][ia] * abs(cos):
            continue                        # (no part of a's width there is on b)
        got = on.setdefault(pa, {}).get(ia)
        if got is None or rank[off[pb] + jb] < rank[off[got[0]] + got[1]]:
            on[pa][ia] = (pb, jb, t)
    on = _one_sided(on, off, rank)
    for p, c in enumerate(chains):          # (a corner on another road's surface: that road's surface decides there)
        own = road[samples.member[samples.of(p)]]
        own[list(on.get(p, ()))] = False
        c["corners"] = corners(samples.xy[samples.of(p)], np.asarray(c["s"], np.float64), c["lane"], own) if len(own) > 2 else []
        c["must"] = _corner_knots(c)
    out = []
    for pa in sorted(on):
        at, xa = on[pa], samples.xy[samples.of(pa)]
        n = len(xa)
        for i in sorted(at):                # (the first sample past the pavement: a's own curve starts there)
            for k in (i - 1, i + 1):
                if 0 <= k < n and k not in at:
                    pb, j, _t = at[i]
                    # (as far as the lanes of the two can meet, from the pavement's last sample)
                    reach = chains[pa]["lane"][i] + chains[pb]["lane"][j] + float(np.hypot(*(xa[k] - xa[i])))
                    foot = _foot_on_pass(samples.xy[samples.of(pb)], j, reach, xa[k]) if len(samples.xy[samples.of(pb)]) > 1 else None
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
            u, v = _unit(xa, i - 1, i + 1), _unit(xb, j, j + 1)
            foot = xb[j] + t * (xb[min(j + 1, len(xb) - 1)] - xb[j])
            d = float((xa[i] - foot) @ np.array([-v[1], v[0]]))
            level = pb in joined.get((pa, i), ()) and abs(d) < ONE_PLACE_M       # (the map's own join holds the two at one height)
            out.append((pa, i, pb, j, "on", d, float(t), (float(u @ v), float(u[0] * v[1] - u[1] * v[0])), not level,
                        i in tangent))
    ends = _closing(samples, on)
    for p, i, j in ends:
        xy = samples.xy[samples.of(p)]
        u, v = _unit(xy, i - 1, i + 1), _unit(xy, j, j + 1)
        out.append((p, i, p, j, "on", 0.0, 0.0, (float(u @ v), float(u[0] * v[1] - u[1] * v[0])), False, True))
    _slopes(samples, chains, road, {p: {*on.get(p, ()), *(i for q, i, _j in ends if q == p)} for p in {*on, *(e[0] for e in ends)}}, out)
    return out


def _closing(samples, on):
    """[(path, its end's sample, the other's)] of the joins of a path's two ends to each other: the first is on the second's surface.
    None where another road's surface has both; where it has one, the other is on that one's."""
    out = []
    for pa, ia, pb, ib in samples.joins:
        last = int(samples.off[pa + 1] - samples.off[pa]) - 1
        if pa == pb and {ia, ib} == {0, last}:
            free = [i for i in (last, 0) if i not in on.get(pa, ())]
            if free:
                out.append((pa, free[0], last - free[0]))
    return out


def _corner_knots(c):
    """The samples of chain c nearest its corners' stations and between them: its curve has breakpoints of its own there."""
    s = np.asarray(c["s"], np.float64)
    on = [np.abs(s - v).argmin() for a, b, _d in c["corners"] for v in (a, (a + b) / 2.0, b)]
    return s[np.unique(np.array(on, np.int64))]


def _slopes(samples, chains, road, on, rows):
    """Where the cross slopes are unknowns: at the feet of the roads joining, at a joining road's own samples on a surface and
    round a corner, and as far either way as the lean takes to go."""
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
        if not seeds[p]:
            continue
        ground = road[samples.member[samples.of(p)]]
        kmh = 3.6 * np.asarray(c["v"], np.float64)
        ease = np.interp(np.where(np.isfinite(kmh), kmh, 50.0), EASE_KMH, EASE_GRADE) / np.maximum(c["lane"], 1.0)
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
