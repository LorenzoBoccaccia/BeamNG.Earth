"""One surface where roads meet (the user, 2026-12-23, #791: "join tangents and positions, hence bezier").

    lay(network, samples, chains, held) -> [coupling]     the joining roads' rows; each chain's cross slope unknowns set on it

A sample of a road inside another's pavement is on that road's surface: a plane across the road that goes along its line,
leaning by its cross slope (m per m toward its left). Each sample is on one road's surface at most, the first in one fixed
order of the roads (order), so the roads round a node never contradict each other. A coupling
(path a, sample i, path b, sample j, "on", d, t, (cos, sin), height, tangent, edges) says of a's sample i, with its foot on b's line
between its samples j and j + 1 at t of the way, d m to b's left of it, the angle from a's direction to b's (cos, sin):
- height: z_a = z_b + d x b's cross slope;
- tangent: a's grade is the surface's slope along a. At the first sample past the pavement, where a's own curve starts;
- always: a's cross slope is the surface's slope across a (roads on the ground alone);
- edges [(e, k, t, d)]: the two are one surface as far across a as their painted carriageways overlap (edges, solve._edge_rows): the
  point e m to a's left is d m to the left of b's line, at t of the way from b's sample j + k to the next. b's own curve went on
  bending under the carriageway that lay flat over it: Porte Maillot's ramp fell 0.3 m within the 11 m half width of the primary
  it ends in, a ledge of 0.12 m along the primary's edge (#959). Roads on the ground alone, alone (a bridge has no cross
  slope to give: a row there lifts all of the road beside it), that meet across each other: within problem.MERGE_DEG the edge of a's
  pavement is half its half width further along b at most, where b's curve is a cm off its tangent.

Inside a corner tighter than its own lanes a road is over itself: a point there is as near to the one leg as to the other. The
two are at one height at the inside edge of its lanes (corners; solve._corner_rows): a car's inside wheel climbed 0.11 to
0.18 m from the one to the other in a metre at Tamar, Silistra and Vienna's Kennedybruecke.

The chains get corners [(station, station, m to the left)], and, one value a sample: tilt (whether the cross slope is an unknown there), bank0 (what it is measured from: the
road's own superelevation, grading.bank), leans (the most it may be, inf where the surface it is on decides), ease (the most
it changes a metre to the next sample), lane (its lanes' half width); and must, the stations its curve has breakpoints at."""
from types import SimpleNamespace

import numpy as np

import grading as _grading

FREE_KNOTS = 2              # breakpoints in the link after a join: its height and tangent there and its bend are its own
FOLD_M = 0.5                # m of road from a corner to where its inside edge stops being over itself, at least: less is no step
FOLD_STEP_M = 0.25          # m: what that is read to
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


def edges(xa, i, wa, xb, sb, j, t, d, wb, own=False):
    """The "edges" of the module's docstring: of the line xa at its sample i, wa m wide either side, on the line xb (its stations sb),
    wb m either side, where the foot of i is d m to its left, at t between its samples j and j + 1. None between those two, b's
    heights being read at its samples, but where a's own cross slope is not b's surface's already (own)."""
    from .problem import MERGE_DEG
    if len(xa) < 2 or len(xb) < 2:
        return ()
    u, v = _unit(xa, i - 1, i + 1), _unit(xb, j, j + 1)
    n, cos = np.array([-u[1], u[0]]), float(u @ v)
    if abs(cos) > np.cos(np.radians(MERGE_DEG)):
        return ()
    lo, hi = -wa, wa
    if abs(cos) > 1e-9:
        lo, hi = max(lo, min((-wb - d) / cos, (wb - d) / cos)), min(hi, max((-wb - d) / cos, (wb - d) / cos))
    elif abs(d) > wb:
        return ()
    if lo >= hi:
        return ()
    at = sb[j] + t * (sb[min(j + 1, len(sb) - 1)] - sb[j])
    k0 = max(0, int(np.searchsorted(sb, at - 2.0 * wa)) - 1)
    k1 = min(len(sb), int(np.searchsorted(sb, at + 2.0 * wa)) + 2)
    out = []
    for e in (lo, hi):
        foot = _foot(xb[k0:k1], xa[i] + e * n)
        if foot is not None and (own or foot[0] + k0 != j):
            k, r = foot[0] + k0, foot[1]
            w = _unit(xb, k, k + 1)
            out.append((float(e), k - j, r, float((xa[i] + e * n - xb[k] - r * (xb[k + 1] - xb[k])) @ np.array([-w[1], w[0]]))))
    return tuple(out)


def _beside(xy, j, t, q):
    """Whether the point q is beside the line xy at t of the way from its sample j to the next: the line goes on no nearer to q either way
    from there (at the outside of a bend its corner is the nearest). Past the line's end it does, up to that end, which is no place
    beside it (samples.shared_ground): the overbridge at Orte falls 0.11 m a metre to the street it ends in, and that street, 2.6 m
    past its end, was held 1 m up at the height it has 3.4 m before it (#959)."""
    from .samples import EVENT_MERGE_M
    k = max(0, j - 1)
    a, ab = xy[k:j + 2], np.diff(xy[k:j + 3], axis=0)
    a = a[:len(ab)]
    r = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
    return float(np.hypot(*(a + r[:, None] * ab - q).T).min()) > float(np.hypot(*(xy[j] + t * (xy[j + 1] - xy[j]) - q))) - EVENT_MERGE_M


def _by_height(network, samples, chains, held, rank, on, road, paint):
    """The rows of the roads whose carriageways overlap on the ground at two heights the laws may not bring together (samples.loose): as
    lay's, all of them "edges", which give way (solve._edge_rows): a's own line and either side of the pavement they share. Where a is
    beside b: its foot is on b's line, not past its end (_beside)."""
    best = {}
    for pa, ia, pb, jb, t, _d, _c in samples.loose:
        if rank[pb] > rank[pa] or ia in on.get(pa, ()) or (pa, ia, pb) in held or (pb, jb, pa) in held or \
                (t > 0 and (pb, jb + 1, pa) in held):
            continue
        if len(chains[pb]["s"]) < 2:
            continue
        j, r = (jb, float(t)) if jb + 1 < len(chains[pb]["s"]) else (jb - 1, 1.0)
        if _beside(samples.xy[samples.of(pb)], j, r, samples.xy[samples.of(pa)][ia]) and \
                ((pa, ia) not in best or rank[pb] < rank[best[pa, ia][0]]):
            best[pa, ia] = pb, j, r
    out = []
    for (pa, i), (pb, j, t) in sorted(best.items()):
        xa, xb = samples.xy[samples.of(pa)], samples.xy[samples.of(pb)]
        v = _unit(xb, j, j + 1)
        d = float((xa[i] - xb[j] - t * (xb[j + 1] - xb[j])) @ np.array([-v[1], v[0]]))
        cos = float(_unit(xa, i - 1, i + 1) @ v)
        kinds = samples.member[[int(samples.off[pa]) + i, int(samples.off[pb]) + j, int(samples.off[pb]) + j + 1]]
        if road[kinds].all() and abs(d) < paint[kinds[1]] + paint[kinds[0]] * abs(cos):
            over = edges(xa, i, paint[kinds[0]], xb, np.asarray(chains[pb]["s"], np.float64), j, t, d, paint[kinds[1]], True)
            earth = road[samples.member[samples.of(pb)]]
            over = tuple(e for e in over if earth[[j + e[1], j + e[1] + 1]].all())
            out.append((pa, i, pb, j, "on", d, t, None, False, False, ((0.0, 0, t, d), *over)))
    return out


def lay(network, samples, chains, held):
    """The module's docstring. held: the pairs a clearance holds or a wall parts, (path, sample, other path)."""
    road = np.array([m.kind == "ground" for m in network.members])
    lane = np.array([float(m.lane) for m in network.members])
    paint = np.array([float(m.lane if m.paint is None else m.paint) for m in network.members])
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
            level = pb in joined.get((pa, i), ()) and abs(d) < 0.01       # (the map's own join holds the two at one height)
            a, b = (int(samples.member[int(samples.off[p]) + k]) for p, k in ((pa, i), (pb, j)))
            sb = np.asarray(chains[pb]["s"], np.float64)
            over = edges(xa, i, paint[a], xb, sb, j, float(t), d, paint[b]) if road[a] and road[b] else ()
            earth = road[samples.member[samples.of(pb)]]
            over = tuple(e for e in over if earth[[j + e[1], j + e[1] + 1]].all())
            # (where the pavement over it ends b's own curve goes on)
            chains[pb]["must"] = np.union1d(chains[pb]["must"], sb[[j + k + int(r > 0.5) for _e, k, r, _d in over]])
            out.append((pa, i, pb, j, "on", d, float(t), (float(u @ v), float(u[0] * v[1] - u[1] * v[0])), not level,
                        i in tangent, over))
    out += _by_height(network, samples, chains, held, rank, on, road, paint)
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
