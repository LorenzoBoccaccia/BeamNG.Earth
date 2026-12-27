"""One surface where roads meet (the user, 2026-12-23, #791: "join tangents and positions, hence bezier").

    lay(network, samples, chains, held) -> [coupling]     the joining roads' rows; each chain's cross slope unknowns set on it

A sample of a road inside another's pavement is on that road's surface: a plane across the road that goes along its line,
leaning by its cross slope (m per m toward its left). Each sample is on one road's surface at most, the first in one fixed
order of the roads (order), so the roads round a node never contradict each other. A coupling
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

import grading as _grading

from .samples import line as _line

FREE_KNOTS = 2              # breakpoints in the link after a join: its height and tangent there and its bend are its own
FOLD_M = 0.5                # m of road from a corner to where its inside edge stops being over itself, at least: less is no step
FOLD_STEP_M = 0.25          # m: what that is read to
DRAWN_M = 0.5               # m: a line drawn for a curve lies this near it at most, else its vertices are corners
STEEPEST = 0.20             # the steepest cross slope a road can be asked for by a surface it joins (its road's grade)
# The edge of a carriageway climbs this much more than its line at most as the road leans over (AASHTO's Green Book, table
# 3-15, maximum relative gradients), by the speed it is driven at (km/h).
EASE_KMH = (20.0, 40.0, 60.0, 80.0, 100.0, 130.0)
EASE_GRADE = (0.0080, 0.0070, 0.0060, 0.0050, 0.0044, 0.0035)


def order(samples, chains):
    """(paths,) each path's place in the order of the roads: the faster (posted, whatever its corners) first, then the wider, then the longer."""
    key = [(-float(np.max(c["kmh"], initial=0.0)), -float(np.max(c["lane"], initial=0.0)), -float(c["s"][-1]), p)
           for p, c in enumerate(chains)]
    out = np.zeros(len(chains), np.int64)
    out[[k[-1] for k in sorted(key)]] = np.arange(len(chains))
    return out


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


def corners(xy, arc, s, lane, ground):
    """[(s1, s2, d)] of the road whose own line is xy, its vertices at the arc lengths arc (samples.line), and whose samples are at s
    (its lanes' half width lane and whether it is a road on the ground on its own surface, one a sample): the two stations of
    each place where the inside edge of its lanes, d m to the left of the line, crosses itself. It does where the road turns
    (_headings) tighter than its lanes, at one vertex or along a curve. Read on the chords between samples 4 m apart, every
    curve was a row of corners: Popoli's SR17, 3.3 m to a side on a curve of 13 m, had 15 where nothing folds (#1029)."""
    if len(xy) < 3 or len(s) < 3:
        return []
    at, (where, way) = arc[1:-1], _headings(xy, arc)
    turned = np.interp(at + FOLD_M, where, way) - np.interp(at - FOLD_M, where, way)
    # (the samples either side of each vertex, the one at it left out)
    i0, i1 = np.searchsorted(s, at - 1e-6, side="left") - 1, np.searchsorted(s, at + 1e-6, side="right")
    off = np.r_[0, np.cumsum(~np.asarray(ground, bool))]
    own = (i0 >= 0) & (i1 < len(s))
    own &= off[np.minimum(i1, len(s) - 1) + 1] == off[np.maximum(i0, 0)]
    half = np.asarray(lane, np.float64)[np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(s) - 1)]
    bent = np.flatnonzero(own & (half * np.tan(np.minimum(np.abs(turned), 3.0) / 2.0) > FOLD_M))
    out = []
    for run in np.split(bent, np.flatnonzero((np.diff(at[bent]) > FOLD_M) | (np.diff(np.sign(turned[bent])) != 0)) + 1):
        if not len(run):
            continue
        d = float(np.sign(turned[run[0]]) * half[run].max())
        # (a line that has turned back within its lanes' half width goes on aside, as where a lane begins: no corner)
        net = float(np.diff(np.interp([at[run[0]] - abs(d), at[run[-1]] + abs(d)], where, way))[0] * np.sign(d))
        if abs(d) * np.tan(np.clip(net, 0.0, 3.0) / 2.0) <= FOLD_M:
            continue
        a, b = max(at[run[0]] - 3.0 * abs(d), s[0]), min(at[run[-1]] + 3.0 * abs(d), s[-1])
        q = np.linspace(a, b, int(np.ceil((b - a) / FOLD_STEP_M)) + 1)
        h = np.interp(q, where, way)
        edge = np.column_stack([np.interp(q, arc, xy[:, 0]) - d * np.sin(h), np.interp(q, arc, xy[:, 1]) + d * np.cos(h)])
        for x, y in _crossed(q, edge):  # (the corners of one bend: the widest)
            if y - x > 2.0 * FOLD_M and x < at[run[-1]] and y > at[run[0]] and all(y <= p or x >= r for p, r, _d in out):
                out.append((x, y, d))
    return sorted(out)


def _headings(xy, arc):
    """(places, headings (rad)) of the road the line xy, its vertices at arc, is drawn for, straight between them: along a
    curve it turns evenly from the middle of one piece to the middle of the next, however few vertices the curve has; at a
    vertex by itself, all at once. Two vertices one after the other are on one curve where both turn the same way and the
    piece between them leaves that curve by DRAWN_M at most."""
    d = np.diff(xy, axis=0)
    way = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    at, piece, turn = arc[1:-1], np.diff(arc), np.diff(way)
    curve = np.r_[False, (turn[:-1] * turn[1:] > 0.0) & (piece[1:-1] * np.abs(turn[:-1] + turn[1:]) / 16.0 <= DRAWN_M), False]
    before, after = np.where(curve[:-1], piece[:-1] / 2.0, 0.0), np.where(curve[1:], piece[1:] / 2.0, 0.0)
    share = np.where(before + after > 0.0, before / np.maximum(before + after, 1e-12), 0.5)
    where = np.column_stack([at - np.maximum(before, 1e-6), at, at + np.maximum(after, 1e-6)]).ravel()
    return (np.maximum.accumulate(np.r_[arc[0], where, arc[-1]]),
            np.r_[way[0], np.column_stack([way[:-1], way[:-1] + share * turn, way[1:]]).ravel(), way[-1]])


def _crossed(q, line):
    """[(q1, q2)] where the line, read at the places q along it, crosses itself, the farthest apart first."""
    p, r = line[:-1], np.diff(line, axis=0)
    w = p[None] - p[:, None]            # ([i, j]: from piece i's start to piece j's)
    cross = r[:, None, 0] * r[None, :, 1] - r[:, None, 1] * r[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * r[None, :, 1] - w[..., 1] * r[None, :, 0]) / cross
        u = (w[..., 0] * r[:, None, 1] - w[..., 1] * r[:, None, 0]) / cross
        i, j = np.nonzero(np.triu((t >= 0.0) & (t < 1.0) & (u >= 0.0) & (u < 1.0), 2))
    step = np.diff(q)
    got = [(float(q[m] + t[m, n] * step[m]), float(q[n] + u[m, n] * step[n])) for m, n in zip(i.tolist(), j.tolist())]
    return sorted(got, key=lambda g: (g[0] - g[1], g))


def _own_bank(network, samples, p, ground):
    """(k,) the superelevation of path p's bends (grading.bank), 0 off the ground and on a mapped roundabout's ring
    (grading.RING_LEVEL_ON). A path closed on itself goes on over its first point: a road's loop the map calls no roundabout
    leans into its turn as any bend of its class."""
    member, xy = samples.member[samples.of(p)], samples.xy[samples.of(p)]
    out = np.zeros(len(xy))
    if len(xy) < 3:
        return out
    loop = _closed(xy)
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
    rank = order(samples, chains)
    joined = {}
    for pa, ia, pb, ib in samples.joins:
        joined.setdefault((pa, ia % len(chains[pa]["s"])), set()).add(pb)
        joined.setdefault((pb, ib % len(chains[pb]["s"])), set()).add(pa)
    on = {}                                 # {path: {its sample: (the road whose surface it is on, j, t)}}
    for pa, ia, pb, jb, t, d, _c in samples.shared:
        if rank[pb] > rank[pa] or (pa, ia, pb) in held or (pb, jb, pa) in held or (t > 0 and (pb, jb + 1, pa) in held):
            continue
        xa, xb = samples.xy[samples.of(pa)], samples.xy[samples.of(pb)]
        cos = float(_unit(xa, ia - 1, ia + 1) @ _unit(xb, jb, jb + 1))
        if d >= chains[pb]["lane"][jb] + chains[pa]["lane"][ia] * abs(cos):
            continue                        # (no part of a's width there is on b)
        got = on.setdefault(pa, {}).get(ia)
        if got is None or rank[pb] < rank[got[0]]:
            on[pa][ia] = (pb, jb, t)
    for p, c in enumerate(chains):          # (a corner on another road's surface: that road's surface decides there)
        own = road[samples.member[samples.of(p)]]
        own[list(on.get(p, ()))] = False
        c["corners"] = corners(*_line(network.net, network.paths[p]), np.asarray(c["s"], np.float64), c["lane"], own) if len(own) > 2 else []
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
            level = pb in joined.get((pa, i), ()) and abs(d) < 0.01       # (the map's own join holds the two at one height)
            out.append((pa, i, pb, j, "on", d, float(t), (float(u @ v), float(u[0] * v[1] - u[1] * v[0])), not level,
                        i in tangent))
    _slopes(samples, chains, road, on, out)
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
