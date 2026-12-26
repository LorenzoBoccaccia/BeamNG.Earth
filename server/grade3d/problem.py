"""Step 6 of the 3D solve: the problem, its chains (one per path: its law and its earthwork) and its couplings (the joins
and the clearances), every coupling a constraint.

    pose(network, samples, laws) -> Problem

- A join holds the two paths at one height: a road meeting another in the map is continuous.
- A clearance (step 2) holds the upper path over the lower by its need, wherever the lower runs under the upper's
  carriageway (the lower's samples within the upper's half width and CLEAR_PAD_M of the crossing, across the angle they
  cross at) and the upper over the lower's (over). A road crossing over itself (a car park's helix, #226) is held over
  its other pass where they stand over each other, never over a stretch of itself just before or after the crossing.
  A road at its ground under it (one nothing holds off it: starts) keeps its ground there: its chain's
  "road" samples, held by solve's "under" rows (AGENTS.md 3: it is not dug under its ground to make room for another
  structure; the upper's approaches rise from their landings instead, AGENTS.md 5; the coordinator, #716).
- Where the volumes of two paths at two levels intersect (samples.volumes, #155): the upper over the lower by its need
  at every pair of the intersection ("clear", ("volume", a, b) of members a and b: one group, named as a clearance).
- Where one road's lanes are inside another's pavement they are one surface, kind "on" (surfaces). Side by side into a join
  with no room for a wall between their lanes, their heights differ by the lean at most, kind "lean" (pavement). A pair a
  clearance holds is neither.
- A road going on into another at a join (an end of one meets the other's line within MERGE_DEG of straight on: a ramp
  leaving or entering a road) has one grade there too: the first's grade is the cosine of their angle times the
  other's (kind "grade").
- A path shorter than MIN_STEP_M a step (a stub of a few cm between two members) has no vertical curve nor drive law:
  its samples are too close for one.

Each chain carries its height's curve (curves.Curve, from curves.knots_of) and tau, the curve's control heights that
fit its terrain (curves.fit): what the solve is made of; and ref, what a height that costs no earthwork is measured from
(reference, #941)."""
from dataclasses import dataclass, field
import heapq

import numpy as np

import grading as _grading

from . import curves as _curves, landings as _landings, network as _network, surfaces as _surfaces

CLEAR_PAD_M = 1.5           # m past the upper's half width the lower is held under it (a shoulder, a parapet)
MIN_STEP_M = 0.5            # m: a path whose step is shorter has no vertical curve
MIN_SIN = 0.25              # the sine of the angle two paths cross at, at least (a crossing at 15 deg reaches 4x as far)
FIT_M = 2.0 ** -20           # m: what a control height of a line a road is weighed against is given to
TAU_SMOOTH = 1.0e-3         # the terrain's curve's straightness across a stretch with no ground of the road's own (curves.fit)
SHARED_EPS_M = 0.05         # m: two carriageways' heights apart where they overlap, at most (one surface; #502)
JUNCTION_GRADE = 0.04       # the lean of a junction's ground between two of its roads, at most (a road eased onto its
                            # neighbour's ground across the strip between their lanes)
MERGE_DEG = 30.0          # a join whose end meets the other's line this near straight on is one road going on


@dataclass
class Problem:
    """chains: [dict] one per path (laws.chain, and curve, tau, ref, ground, starts, mouths); couplings: [(chain a, sample i, chain b,
    sample j, kind, value)], kind "eq" (z_a = z_b), "ge" (z_a - z_b >= value) or "grade" (the grade of a at its sample is
    value times b's: a road going on into another); off: (N,) bool, the samples held off their ground (starts); under:
    (len(couplings),) bool, the clearances of a bridge over a road at its ground; along: (len(couplings),) bool, those of two
    roads that run along each other there (parallels); why: [(what, index)] one per coupling: ("join", k) of
    samples.joins, ("clear", k) of samples.crossings, ("clear", ("volume", a, b)) of samples.volumes' members a and b;
    names: one per path, what it is made of (a contradiction is named by them)."""
    chains: list
    couplings: list = field(default_factory=list)
    why: list = field(default_factory=list)
    names: list = field(default_factory=list)
    off: np.ndarray = None
    under: np.ndarray = None
    along: np.ndarray = None

    def summary(self):
        kinds = {}
        for w, _k in self.why:
            kinds[w] = kinds.get(w, 0) + 1
        return dict(chains=len(self.chains), samples=sum(len(c["t"]) for c in self.chains),
                    controls=sum(c["curve"].n_control for c in self.chains), **kinds)


def tangent(samples, p, i):
    """The unit direction of path p at its sample i ((0, 0) for a path of one point)."""
    xy = samples.xy[samples.of(p)]
    if len(xy) < 2:
        return np.zeros(2)
    a, b = xy[max(0, i - 1)], xy[min(len(xy) - 1, i + 1)]
    d = b - a
    n = float(np.hypot(*d))
    return d / n if n > 0 else np.zeros(2)


def _reach(samples, p, i, other, k_other, half):
    """The samples of path p within half (m, across the angle) of the other path's line at its sample k_other."""
    t1, t2 = tangent(samples, p, i), tangent(samples, other, k_other)
    sin = max(MIN_SIN, abs(float(t1[0] * t2[1] - t1[1] * t2[0])))
    h = float(samples.h[p])
    n = samples.of(p).stop - samples.of(p).start
    if h <= 0:
        return [i]
    k = int(np.ceil(half / sin / h))
    return list(range(max(0, i - k), min(n - 1, i + k) + 1))


def _off_line(pts, line):
    """Each point's plan distance (m) from a polyline (line: (k, 2), k >= 1)."""
    line = np.asarray(line, np.float64)[:, :2]
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(line) < 2:
        return np.hypot(*(pts - line[0]).T)
    a, ab = line[:-1], np.diff(line, axis=0)
    t = np.clip(((pts[:, None, :] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    return np.hypot(*(a + ab * t[..., None] - pts[:, None, :]).transpose(2, 0, 1)).min(axis=1)


def _soil(network, samples, pu, iu, mu, pl, il, ml):
    """m of soil a crossing's clearance keeps on top of its need: decks.SOIL_M where a road on the ground crosses over a
    tube whose portals lie past decks.MOUTH_M of its carriageway, else 0. The tube is closed under the road's whole
    carriageway and the road is its cover: the line in the tube yields (invariant 1: as little as the laws need), the
    road on the ground keeps its ground (invariants 3 and 4). Held to the clearance alone, the solve made the road a
    deck over the tube wherever its soil came short (decks.find), the builder opened the tube under that deck as its
    roof, and the road stood on a deck the map does not have with a cut beside it: secondary 707 over the old
    Fujisaki road's 37 m tube near Fuji, its portals 16-20 m away, 4.4-4.8 m over its floor (#526). Near a portal the
    road still becomes a deck over the mouth (decks.find)."""
    from . import decks as _decks
    if network.members[mu].kind not in _decks.UPPER or not _decks._in_tube(network.members[ml]):
        return 0.0
    t1, t2 = tangent(samples, pu, iu), tangent(samples, pl, il)
    sin = max(MIN_SIN, abs(float(t1[0] * t2[1] - t1[1] * t2[0])))
    gap = min(_decks._to_portals(network, samples, pl, il)) - float(network.members[mu].half) / sin
    return _decks.SOIL_M if gap >= _decks.MOUTH_M else 0.0


def _in_footprint(d, half):
    """bool per sample of a window (consecutive samples of a path, d: each one's plan distance from the other road's
    line): within half of it, or next to one that is (the step between them crosses the footprint's edge, and the curve
    between two samples is held at both)."""
    on = np.asarray(d, np.float64) <= half
    return on | np.r_[on[1:], False] | np.r_[False, on[:-1]]


def over(network, samples, pu, iu, mu, pl, il, ml, half_u, half_l):
    """The clearance pairs {(upper sample, lower sample)} of a crossing of member mu (path pu, its sample iu) over
    member ml (path pl, sample il). The windows round it (_reach) extend the crossing across the angle as if both were
    straight there.

    Two roads (pu != pl): each window sample with the crossing's other sample (the lower's under the upper's crossing
    sample, the upper's over the lower's): each road continuous along its own window. A window sample is paired only
    where it stands in the other's footprint (within its half of the other path's line, _in_footprint): the window
    assumes both lines straight, and a road turning there leaves it beside the other, not over it. Beside, the two are
    side by side with a wall between, not stacked (the coordinator, #803 comment 7851526584): Compiegne's car park ramp
    turning onto the car park's ring 5 m beside the mouth of its aisle's tunnel, which the ring crosses 4 m in, was asked
    2.6 m over the tunnel there, and its block had no answer (#723). The window's samples beside the other (beside) are
    no pavement with it either: a wall stands between (pavement).

    (pairs, beside): sets of (upper sample, lower sample).

    A road crossing over itself (pu == pl: a car park's helix): the two windows run toward each other along the one
    road, so a window sample paired with the crossing's other sample was a stretch of that same road just before or
    after it, nearer along it than the crossing's two samples: a 5 m clearance between samples 20 m apart on it, which
    no grade holds, where the two passes stand a whole turn (36 m) apart (#226, Casagranda's helix: the blocks round it
    with no answer, every road tile there failed). Its two passes are paired where they stand over each other: each
    window keeps the samples nearer, along the road, to its own crossing sample than to the other's (its pass) and not
    on the member it crosses; each of them within the other road (half: its half width and CLEAR_PAD_M of the other
    member's line) with the other pass's sample nearest it in plan; and the crossing's own two samples."""
    if pu != pl:
        lw, uw = _reach(samples, pl, il, pu, iu, half_u), _reach(samples, pu, iu, pl, il, half_l)
        line_l, line_u = samples.xy[samples.of(pl)], samples.xy[samples.of(pu)]
        pairs, beside = {(iu, il)}, set()
        for j, on in zip(lw, _in_footprint(_off_line(line_l[lw], line_u), half_u)):
            (pairs if on else beside).add((iu, j))
        for j, on in zip(uw, _in_footprint(_off_line(line_u[uw], line_l), half_l)):
            (pairs if on else beside).add((j, il))
        return pairs, beside - pairs
    s = samples.s[samples.of(pu)]
    mem = samples.member[samples.of(pu)]
    su, sl = float(s[iu]), float(s[il])
    uw = [j for j in _reach(samples, pu, iu, pl, il, half_l) if mem[j] != ml and abs(s[j] - su) < abs(s[j] - sl)]
    lw = [j for j in _reach(samples, pl, il, pu, iu, half_u) if mem[j] != mu and abs(s[j] - sl) < abs(s[j] - su)]
    pairs = {(iu, il)}
    if not uw or not lw:
        return pairs, set()
    xu, xl = samples.xy[samples.of(pu)][uw], samples.xy[samples.of(pl)][lw]
    lines = network.net.lines
    d = np.hypot(*(xu[:, None, :] - xl[None, :, :]).transpose(2, 0, 1))      # (upper, lower) plan distances
    for a in np.flatnonzero(_off_line(xu, lines[ml]) <= half_l):
        pairs.add((uw[a], lw[int(np.argmin(d[a]))]))
    for b in np.flatnonzero(_off_line(xl, lines[mu]) <= half_u):
        pairs.add((uw[int(np.argmin(d[:, b]))], lw[b]))
    return pairs, set()


def name(network, path):
    """What a path is made of: its members' keys, kinds, classes and levels."""
    out = []
    for i in path.members():
        m = network.members[i]
        k = m.key if not isinstance(m.key, tuple) else m.key[2] if m.key[0] == "rail" else m.key[0]
        s = "%s %s %s level %g" % (k, m.kind, m.cls, m.level)
        if s not in out:
            out.append(s)
    return "; ".join(out)


def reference(network, samples, p, ch, lines):
    """(k,) per sample of path p (its chain ch), the heights a height costing no earthwork is measured from (solve's
    TIE_FREE, #941): a road on the ground's its terrain, always (AGENTS.md 3), an approach that may rise at no cost
    (laws.yields) too; a deck's or a tunnel's its landing line (lines: landings.Map). None where all of it costs earthwork,
    and where a structure of it lands nowhere: then the curve of its own terrain."""
    if (np.asarray(ch["w"], np.float64) > 0).all():
        return None
    y = np.array(ch["t"], np.float64)
    member, xy = samples.member[samples.of(p)], samples.xy[samples.of(p)]
    for k in np.unique(member[~ch["ground"]]).tolist():
        z = lines.heights(network.members[k], xy[member == k])
        if z is None:
            return None
        y[member == k] = _network.placed(z)
    return y


def _fitted(curves, s, t):
    """curves.fit_all of the lines the roads are weighed against, each to FIT_M: a road's is the same to the last bit whatever
    roads are fitted with it."""
    return [np.round(c / FIT_M) * FIT_M for c in _curves.fit_all(curves, s, t, smooth=TAU_SMOOTH)]


def shape(chains):
    """Each chain's "curve" (curves.Curve on curves.knots_many's breakpoints), "tau" and "ref", in place. tau: the terrain's
    own curve, fitted to where the road costs earthwork, the ground it is on; a tunnel's or a deck's stretch between is the
    line between, and a path with no such ground is fitted to its terrain whole. ref: tau where a control carries earthwork,
    elsewhere the curve through the chain's "line" (reference): tau goes on over a deck at the slope of the road's last
    metres on the ground, 72 m up at the Nanpu Bridge. A road at its ground is one piece under a bridge
    (its "bridged" samples), whatever the heightmap reads there: often the bridge or its bank (Tamar)."""
    events, earth = [], []
    for ch in chains:
        s, ev, on, by = np.asarray(ch["s"], np.float64), np.asarray(ch["events"], np.float64), np.array(ch["ground"], bool), ch["bridged"]
        edge = np.flatnonzero(np.diff(np.r_[0, np.asarray(by, np.int8), 0]))
        for a, b in zip(edge[::2], edge[1::2] - 1):
            ev = np.r_[ev[(ev <= s[a]) | (ev >= s[b])], s[a], s[b]]
            on[a:b + 1] = False
        events.append(np.sort(ev))
        earth.append(on)
    knots = _curves.knots_many(events, [np.asarray(ch["s"], np.float64) for ch in chains], earth, [ch["t"] for ch in chains],
                               [ch["must"] for ch in chains])
    for ch, k in zip(chains, knots):
        ch["curve"] = _curves.Curve(k)
    on = [np.asarray(ch["w"]) > 0 for ch in chains]
    on = [o if o.any() else np.ones(len(o), bool) for o in on]
    taus = _fitted([ch["curve"] for ch in chains], [ch["s"][o] for ch, o in zip(chains, on)], [ch["t"][o] for ch, o in zip(chains, on)])
    for ch, tau in zip(chains, taus):
        ch["tau"] = ch["ref"] = tau
    free = [ch for ch in chains if ch["line"] is not None and (np.asarray(ch["w"]) <= 0).any()]
    refs = _fitted([ch["curve"] for ch in free], [ch["s"] for ch in free], [ch["line"] for ch in free])
    for ch, ref in zip(free, refs):
        costs = np.asarray(_curves.basis(ch["curve"], ch["s"]).T @ np.asarray(ch["w"], np.float64)).ravel() > 0
        ch["ref"] = np.where(costs, ch["tau"], ref)


def part(ch, i0, i1):
    """The chain of samples i0..i1 of chain ch alone, its arc lengths from its own first sample (shape makes its curve)."""
    s = np.asarray(ch["s"], np.float64)
    out = {k: v[i0:i1 + 1] for k, v in ch.items() if k in ("t", "w", "xy", "R", "drive", "v", "kmh", "lo", "most", "tube", "land", "way", "ground",
                                                           "road", "beside", "bridged", "lane", "tilt", "bank0", "leans", "ease")
           and v is not None}
    out.update(s=s[i0:i1 + 1] - s[i0], ds=ch["ds"][i0:i1], glim=ch["glim"][i0:i1], step=ch["step"],
               line=None if ch["line"] is None else ch["line"][i0:i1 + 1])
    out["corners"] = [(a - s[i0], b - s[i0], d) for a, b, d in ch["corners"] if a >= s[i0] and b <= s[i1]]
    for k in ("starts", "mouths", "events", "must"):
        v = np.asarray(ch[k], np.float64)
        out[k] = v[(v >= s[i0]) & (v <= s[i1])] - s[i0]
    return out


def turned(ch):
    """The chain ch (part's, with what junctions gives it) read from its other end."""
    s = np.asarray(ch["s"], np.float64)
    S, n, out = float(s[-1]), len(s), dict(ch)
    for k, v in ch.items():
        if k in ("s", "starts", "mouths", "events", "must"):
            out[k] = S - np.asarray(v, np.float64)[::-1]
        elif k == "bank0":                  # (toward its left)
            out[k] = 0.0 - v[::-1]
        elif isinstance(v, np.ndarray):
            out[k] = v[::-1]
    out["corners"] = [(S - b, S - a, -d) for a, b, d in ch["corners"][::-1]]
    if "own" in ch:
        (u, v), (x, y) = ch["own"], ch["kept"]
        out.update(own=(n - 1 - v, n - 1 - u), kept=(S - y, S - x), aim=[(S - at, z, -g, m) for at, z, g, m in ch["aim"][::-1]])
    if "held" in ch:
        out["held"] = [(S - at, 1 - end, (z, -g, 0.0 - lean)) for at, end, (z, g, lean) in ch["held"][::-1]]
    if "near" in ch:
        out["near"] = [(*turned_foot(n, j, t), 0.0 - d, z, most) for j, t, d, z, most in ch["near"]]
    return out


def turned_foot(n, j, t):
    """The place t of the way from a chain's sample j (of n) to the next, read from its other end."""
    return (n - 2 - j, 1.0 - t) if t > 0 and j < n - 1 else (n - 1 - j, 0.0)


def turned_tie(c, na, nb):
    """The coupling c, its road a read from its other end (na: its samples; None: as it is) and b (nb)."""
    a, i, b, j, kind, *v = c
    way = -1.0 if (na is None) != (nb is None) else 1.0
    i = i if na is None else na - 1 - i
    if kind == "on":
        d, t, (cos, sin), *on = v
        j, t = (j, t) if nb is None else turned_foot(nb, j, t)
        return (a, i, b, j, kind, d if nb is None else 0.0 - d, t, (way * cos, way * sin), *on)
    if kind == "lean":
        j, t = (j, v[1]) if nb is None else turned_foot(nb, j, v[1])
        return a, i, b, j, kind, v[0], t
    return (a, i, b, j if nb is None else nb - 1 - j, kind, way * v[0] if kind == "grade" else v[0], *v[1:])


def _need(D, g, R):
    """m of climb (grade x length) a road takes to change its height by D (m), level to level, on its vertical curves."""
    if D <= 0:
        return 0.0
    return D + g * g * R if D >= g * g * R else 2.0 * g * float(np.sqrt(D * R))


def starts(samples, chains, couplings, under):
    """(off (N,) bool, start (N,), base (N,)). base: each sample's ground; a bridge's or a tunnel's its landing line. start: the
    height it starts from: the roads really stacked there, each its clearance over the one under it, and on from there as
    near its base as the roads' grades leave it (the user, 2026-12-24: "an approximate initial head based on level x bridge
    clearance"; a map's layer only orders the roads at a place, so the roads are counted). off: the samples but tunnels' that
    are held off their ground (a bridge's off its landing line): up from the least
    height a clearance leaves each upper, down from the most it and the ground over it leave each tunnel, and at a bridge's
    height where the map joins a road to its span; from there along the roads and through the map's joins, until a road at its
    grade has come back to its ground on its vertical curves. A height goes on over another road once a pair of roads: a road
    under itself and then over would lift itself for ever. So it is read off the crossings and the slopes, never off how
    far the road runs to its next join or bridge. under (one a coupling): the clearances that lift a bridge's own line, as its
    landings do, and hold nothing off it."""
    off, n = np.asarray(samples.off, np.int64), len(samples)
    line = np.concatenate([np.asarray(c["t"] if c["line"] is None else np.where(c["ground"], c["t"], c["line"]), np.float64)
                           for c in chains])
    base = line.copy()
    s = np.concatenate([np.asarray(c["s"], np.float64) for c in chains])
    most = np.concatenate([np.asarray(c["most"], np.float64) for c in chains])
    ground = np.concatenate([np.asarray(c["ground"], bool) for c in chains])
    tube = np.concatenate([np.asarray(c["tube"], bool) for c in chains])

    def per(c, v):                          # (a segment's value as one a sample, the segment after it)
        v = np.asarray(v, np.float64)
        return np.r_[v, np.repeat(v[-1:] if len(v) else 0.0, max(0, len(c["t"]) - len(v)))][:len(c["t"])]
    g = np.concatenate([per(c, c["glim"]) for c in chains])
    g[g <= 0] = max(float(g.max(initial=0.0)), 0.01)
    R = np.concatenate([np.maximum(np.asarray(c["R"], np.float64), np.asarray(c["drive"], np.float64)) for c in chains])
    pid = np.repeat(np.arange(len(chains)), np.diff(off))

    def flat(p, i):
        return int(off[p]) + int(i) % int(off[p + 1] - off[p])
    ends = [(flat(c[0], c[1]), flat(c[2], c[3])) for c in couplings]
    for c, (a, b), f in zip(couplings, ends, under):
        if f:
            line[a] = max(line[a], line[b] + float(c[5]))
    joins, ges, spans = {}, [], []
    for c, (a, b), f in zip(couplings, ends, under):
        if f:
            continue
        if c[4] == "eq":
            joins.setdefault(a, []).append(b)
            joins.setdefault(b, []).append(a)
            for u, w in ((a, b), (b, a)):   # (u in its bridge's span: its neighbours on its path are the bridge's too)
                if not ground[u] and not tube[u] and ground[w] and off[pid[u]] < u < off[pid[u] + 1] - 1 and not ground[u - 1:u + 2].any():
                    spans.append((w, float(line[u])))
        elif c[4] == "ge":
            ges.append((a, b, float(c[5])))
    out, start = np.zeros(n, bool), line.copy()
    for sign in (1.0, -1.0):
        best, heap, over = np.full(n, -np.inf), [], {}

        def push(v, H, U, by):              # (H: its height where it is held, U: the climb since; both up along sign; by:
            if H - U > best[v] + 0.01:      # the pairs of roads whose clearances it came over)
                best[v] = H - U
                heapq.heappush(heap, (-(H - U), v, H, U, by))
        for w, z in spans:
            push(w, sign * z, 0.0, ())
        for u, lo, need in ges:
            if sign > 0:
                if tube[lo] and not tube[u]:
                    continue                # (the tunnel gives way)
                push(u, line[lo] + need, 0.0, ((pid[u], pid[lo]),))
                over.setdefault(lo, []).append((u, need))
            elif tube[lo]:
                push(lo, -(line[u] - need), 0.0, ((pid[lo], pid[u]),))
                if tube[u]:
                    over.setdefault(u, []).append((lo, need))
        if sign < 0:                        # (a tunnel under the ground over it)
            for v in np.flatnonzero(tube & np.isfinite(most)).tolist():
                push(v, -most[v], 0.0, ())
        while heap:
            h, v, H, U, by = heapq.heappop(heap)
            if -h < best[v] - 1e-9:
                continue
            if not tube[v]:
                if U >= _need(H - sign * line[v], g[v], R[v]):
                    continue                # (it is back on its ground)
                out[v] = True
            p = pid[v]
            for u, need in over.get(v, ()):
                if (pid[u], p) not in by:
                    push(u, H - U + need, 0.0, by + ((pid[u], p),))
            for w in joins.get(v, ()):
                push(w, H, U, by)
            if v + 1 < off[p + 1]:
                push(v + 1, H, U + g[v] * (s[v + 1] - s[v]), by)
            if v > off[p]:
                push(v - 1, H, U + g[v - 1] * (s[v] - s[v - 1]), by)
        if sign > 0:
            start = np.maximum(start, best)
        else:                               # (a road held up over another isn't held down too)
            start = np.where((-best < line) & (tube | (start <= line)), -best, start)
    return out, start, base


def pose(network, samples, laws, lines=None):
    """The Problem of the network (step 1) on its samples (step 3) at its laws (step 5); lines: the map's landing lines
    (landings.Map; None: the network is the whole map, its ground its samples')."""
    import re
    way = {}
    for m in network.members:           # (a member's OSM way: its key up to a section's or lane run's suffix)
        way.setdefault(re.split(r"[.#~]", str(m.key), maxsplit=1)[0], len(way))
    of_way = np.array([way[re.split(r"[.#~]", str(m.key), maxsplit=1)[0]] for m in network.members], np.int64)
    chains = []
    ground = np.array([m.kind in ("ground", "rail") for m in network.members])
    road = np.array([m.kind == "ground" for m in network.members])
    tied = {p for j in samples.joins for p in (j[0], j[2])}
    for p in range(len(network.paths)):
        ch = laws.chain(samples, p)
        ch["way"] = of_way[samples.member[samples.of(p)]]
        if samples.h[p] < MIN_STEP_M:
            ch["R"] = np.zeros(len(ch["t"]))
            ch["drive"] = np.zeros(len(ch["t"]))
        ch["ground"] = ground[samples.member[samples.of(p)]]
        ch["starts"] = np.asarray(network.paths[p].start[1:], np.float64)
        # (a tunnel the map joins to nothing: both its ends are entrances, no approach in its path to read them from)
        ends = network.open_ends.get(p, ())
        ch["mouths"] = np.asarray(ends if len(ends) == 2 and p not in tied and np.asarray(ch["tube"]).all() else (), np.float64)
        chains.append(ch)
    pr = Problem(chains, names=[name(network, path) for path in network.paths])

    def add(c, why):
        pr.couplings.append(c)
        pr.why.append(why)
    for k, (pa, ia, pb, ib) in enumerate(samples.joins):
        add((pa, ia, pb, ib, "eq", 0.0), ("join", k))
        for (p, i, q, j) in ((pa, ia, pb, ib), (pb, ib, pa, ia)):
            n = samples.of(p).stop - samples.of(p).start
            if i % n in (0, n - 1) and n > 1:
                # (an end of p onto q: one road going on into the other where their lines run within MERGE_DEG of each
                # other's; the grade along p is then the cosine of the angle times the grade along q)
                cos = float(np.dot(tangent(samples, p, i % n), tangent(samples, q, j % (samples.of(q).stop - samples.of(q).start))))
                if abs(cos) >= np.cos(np.radians(MERGE_DEG)):
                    add((p, i, q, j, "grade", cos), ("join", k))
                    break               # (one row a join: two ends going on into each other say it once)
    clears = {}                 # ((upper path, sample, lower path, sample): (need, why)), in the order first asked
    beside = set()              # (upper path, sample, lower path, sample): a crossing's window samples beside the other

    def clear(pu, iu, pl, il, need, why):
        # (one clearance a pair of samples, the greatest any crossing or volume over them needs: asked by both, Popoli's
        # programs gave 252 of their rows twice, #558)
        got = clears.get((pu, iu, pl, il))
        if got is None or need > got[0]:
            clears[(pu, iu, pl, il)] = (need, why)
    for k, (pa, ia, pb, ib, lay) in enumerate(samples.crossings):
        if lay.upper is None:
            continue
        (pu, iu, mu), (pl, il, ml) = ((pa, ia, lay.a), (pb, ib, lay.b)) if lay.upper == "a" else \
            ((pb, ib, lay.b), (pa, ia, lay.a))
        half_u = float(network.members[mu].half) + CLEAR_PAD_M
        half_l = float(network.members[ml].half) + CLEAR_PAD_M
        need = float(lay.need) + _soil(network, samples, pu, iu, mu, pl, il, ml)
        pairs, by = over(network, samples, pu, iu, mu, pl, il, ml, half_u, half_l)
        for ju, jl in sorted(pairs):
            clear(pu, ju, pl, jl, need, ("clear", k))
        beside.update((pu, ju, pl, jl) for ju, jl in by)
    for _pu, _ju, pl, jl in beside:     # (the lower's samples beside the structure keep their ground: solve._under)
        chains[pl].setdefault("beside", np.zeros(len(chains[pl]["t"]), bool))[jl % len(chains[pl]["t"])] = True
    for pa, ia, pb, ib, lay in samples.volumes:
        if lay.upper is None:
            continue
        (pu, iu), (pl, il) = ((pa, ia), (pb, ib)) if lay.upper == "a" else ((pb, ib), (pa, ia))
        clear(pu, iu, pl, il, float(lay.need), ("clear", ("volume",) + tuple(sorted((lay.a, lay.b)))))
    for (pu, iu, pl, il), (need, why) in clears.items():
        add((pu, iu, pl, il, "ge", need), why)
    held = set()
    for pu, iu, pl, il in set(clears) | beside:
        held.update(((pu, iu, pl), (pl, il, pu)))
    for c in _surfaces.lay(network, samples, chains, held):
        add(c, ("on", (c[0], c[2])))
    pavement(network, samples, held, add, chains)
    if lines is None:
        lines = _landings.Map(lambda _line: (0,), lambda _cell: network.members,
                              lambda xy: laws.t[np.argmin(np.hypot(*(samples.xy - xy).T))])
    for p, ch in enumerate(chains):
        ch["events"] = _curves._events(network, samples, p)
        ch["line"] = reference(network, samples, p, ch, lines)
    at = [(int(samples.off[a]) + i % len(chains[a]["t"]), int(samples.off[b]) + j % len(chains[b]["t"])) for a, i, b, j, *_v in pr.couplings]
    earth = np.concatenate([ch["ground"] for ch in chains]) if chains else np.zeros(0, bool)
    deck = ~earth & ~np.concatenate([np.asarray(ch["tube"], bool) for ch in chains]) if chains else earth
    bridged = np.array([c[4] == "ge" and deck[a] and earth[b] for c, (a, b) in zip(pr.couplings, at)], bool)
    held = starts(samples, chains, pr.couplings, bridged)[0]
    pr.under = np.array([f and not held[b] for f, (_a, b) in zip(bridged, at)], bool)
    pr.off, start, base = starts(samples, chains, pr.couplings, pr.under)
    pr.along = parallels(samples, pr.couplings, at)
    bridged = np.zeros(len(samples), bool)  # (where a bridge crosses it: along under a viaduct a street has its own curve)
    bridged[[b for (_a, b), f, x in zip(at, pr.under, pr.along) if f and not x]] = True
    for p, ch in enumerate(chains):
        # (a road at its ground: under another's clearance it keeps it, solve's "under" rows, #716)
        ch["road"] = road[samples.member[samples.of(p)]] & ~pr.off[samples.of(p)]
        ch["bridged"] = bridged[samples.of(p)]
        ch["start"], ch["base"] = start[samples.of(p)], base[samples.of(p)]
    shape(chains)
    return pr


def parallels(samples, couplings, at):
    """(len(couplings),) bool: those between two roads within MERGE_DEG of each other's direction at their samples at: a street
    under a viaduct, two carriageways side by side. They are one connecting road (the user, 2026-12-26), no intersection."""
    way = np.zeros((len(samples), 2))
    for a, b in zip(samples.off[:-1], samples.off[1:]):
        if b - a > 1:
            way[a:b] = np.gradient(samples.xy[a:b], axis=0)
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    least = np.cos(np.radians(MERGE_DEG))
    return np.array([c[4] in ("ge", "on", "lean") and c[0] != c[2] and abs(float(way[a] @ way[b])) > least
                     for c, (a, b) in zip(couplings, at)], bool)


def pavement(network, samples, held, add, chains):
    """The roads side by side into a join with no room for a wall between their lanes (samples.shared, #230): each sample of one
    with the other's line where it is nearest (between that path's samples j and j + 1, at t of the way) a "lean" coupling
    (pa, ia, pb, j, "lean", value, t): |z_a - z_b there| <= value: the larger of lean and the terrain's own difference between
    the two lines at the foot (the coordinator, #690, #707: the rule keeps roads that share asphalt from parting, it does not
    flatten a hillside). Where their lanes overlap they are one surface (surfaces). A pair a clearance holds or a wall
    parts (held: (path, sample, other path)) is none."""
    posed = set()
    for pa, ia, pb, jb, t, d, c in samples.shared:
        la, lb = float(chains[pa]["lane"][ia]), float(chains[pb]["lane"][jb + (t > 0.5)])
        if d <= la + lb or (pa, ia, pb) in held or (pb, jb, pa) in held or (t > 0 and (pb, jb + 1, pa) in held):
            continue
        # (a lean whose foot is the other path's sample is a law of two samples, the same from either: posed once)
        if t == 0.0:
            key = frozenset(((pa, ia), (pb, jb)))
            if key in posed:
                continue
            posed.add(key)
        ta, tb = np.asarray(chains[pa]["t"], np.float64), np.asarray(chains[pb]["t"], np.float64)
        hill = abs(float(ta[ia]) - float(tb[jb] + t * (tb[min(jb + 1, len(tb) - 1)] - tb[jb])))
        add((pa, ia, pb, jb, "lean", float(_network.placed(max(lean(d, la, lb), hill))), float(t)), ("ground", c))


def lean(d, la, lb):
    """m: how far apart in height two roads of one pavement (samples.shared) stand at most, their lines d m apart, their lanes'
    half widths la and lb, before their terrain: where their lanes overlap, what the one surface leans across them; side by
    side, the strip between their lanes leaning JUNCTION_GRADE. layers.Reach reads it as the tie's climb (samples.ties)."""
    if d <= la + lb:
        return SHARED_EPS_M + _grading.BANK_E_MAX * d
    return SHARED_EPS_M + JUNCTION_GRADE * (d - la - lb)
