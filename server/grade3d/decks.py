"""Step 8 of the 3D solve: a road on the ground over a tube, a tunnel or a deck (#119, the user 2026-11-27).

    find(network, samples, problem, z) -> [(fid, xy_a (2,), xy_b (2,))]

Where a road the map has on the ground crosses over a road or track the map puts in a tunnel, the tube is a tunnel by
default: the ground over it is the upper road's lid, the tube's hole cut through it. Where the terrain has no room to
model that, the upper road is a deck over the tube instead, the ground under it cut to the tube's floor:
- the tube's opening within MOUTH_M of the upper road's edge (along the lower road, across the angle they cross at):
  the terrain cannot hold the opening between them. The A23's residential street crosses Erzherzog-Karl-Strasse 5.9 m
  inside its tunnel: the mouth graded the ground to the floor 4 m in from the portal, under the street's half, and the
  street stood 0.5-2 m over its own ground, a 3.7 m step.
- the cover over the tube's vault thinner than SOIL_M: the solve's upper less its lower less the clearance it needs.
One decision per crossing of an upper road over a tube, taken on the least cover over the clearance's reach. The deck
spans the lower road's half width and CLEAR_PAD_M either side, across the angle, and its ends are square: at a skewed
crossing an end whose acute corner lies beside the lower road where it is out of its tube is made longer, until the
whole of that end lies that far from the lower road's line (the upper's half width, or its core where that is wider,
times the angle's cotangent more: the user, #187, "real world deck can be slanted maybe beamng cant so just make the
bridge longer under the slanted decks"; reaching only the lower road's half and pad along its centre line, the SR17's
deck at Popoli, 39 degrees over Via Aldo Moro by its portal, had a corner of an end 2.4 m inside its open lanes and the
approach's ground a 5 m cliff there). An end whose corner lies over the tube stands on its roof as it is: made longer
too, the decks over the Vienna lids' tubes, 20 to 140 m from their openings, ran 20 to 40 m on into the streets and
junctions round them. A longer end goes on only as far as the upper road runs alone: it stops where another road's band
at its level begins (_alone; the user, #187, "Stop at other roads": the junction there sets the heights), never short
of the lower road's half and pad. Lengthened 12 m on, the S1's deck at Rautenweg ran into the 19 m wide road beside it
and stood 0.4-0.5 m under that road's surface, a 2.5 g crest at its end. One road's decks within
MOUTH_M of each other are one (a strip of ground that short between two decks is no more modelled than the opening). A
crossing without heights in z (another solve's) has none.

A crossing's approach (#319): where a road on the ground crosses over another at a shallow angle, the two run beside
each other on the way in, the upper climbing to its clearance, with less room between their travel lanes than the
wall's band between two roads at other levels (shoulders.wall_band): no wall stands there but in their lanes. That stretch is the crossing's structure: the upper road is a deck
there, the crossing's own extended back along it over the pair's shortfalls that run on unbroken from the crossing's
clearance (approaches: the ends are the samples where the room's rule is met again), the ground under it the lower
road's. A crossing at an angle has none (the shortfalls are of roads beside each other)."""
import itertools

import numpy as np
from scipy.spatial import cKDTree

from . import problem as _problem

MOUTH_M = 4.0               # m: grading.MOUTH_PLAN_M, the mouth's own grading into the tube
COVER_TOL_M = 1.0e-4        # m: the solve holds the cover to the clearance's rows (SOIL_M on top of the need) to its LP's tolerance
SOIL_M = 0.7              # m: roads.BORE_FIT_M, the soil kept between a tube's vault and a road over it
ROOM_TOL_M = 0.01           # m of a wall's room short that is none
BESIDE_SIN = _problem.MIN_SIN   # the sine of the angle two roads beside each other run at, at most (a crossing beyond)
UPPER = ("ground",)         # the upper member's kinds: a road on the ground (a track's beds are the railways')


def _in_tube(m):
    return m.kind == "tunnel" or (m.kind == "rail" and float(m.level) < 0)


def _to_portals(net, sm, p, i):
    """(back, ahead): m along path p from its sample i to where the tube it is in opens (its member no longer in a
    tunnel), back along the path and ahead along it; inf a way the path ends inside the tube (it goes on in another
    path: no opening there)."""
    sl = sm.of(p)
    mem, s = sm.member[sl], sm.s[sl]
    out = []
    for step in (-1, 1):
        j = i
        while 0 <= j + step < len(mem) and _in_tube(net.members[int(mem[j + step])]):
            j += step
        if not 0 <= j + step < len(mem):
            out.append(np.inf)
            continue
        lo, hi = sorted((float(s[j]), float(s[j + step])))
        mouth = min((float(x) for x in net.paths[p].start if lo - 1e-6 <= x <= hi + 1e-6), key=lambda x: abs(x - float(s[j])))
        out.append(abs(mouth - float(s[i])))
    return out[0], out[1]


ALONE_STEP_M = 0.25          # m between the points of a longer end a band is looked for at


def _bands(net, sm):
    """(a (n, 2), b (n, 2), half (n,), path (n,), level (n,)) of every path's line out of a tube, segment by segment
    between its samples: the band each road's carriageway covers."""
    tube = np.array([_in_tube(m) for m in net.members], bool)
    half = np.array([float(m.half) for m in net.members], np.float64)
    level = np.array([float(m.level) for m in net.members], np.float64)
    path = np.repeat(np.arange(len(sm.off) - 1), np.diff(sm.off))
    i = np.flatnonzero(path[:-1] == path[1:])
    i = i[~tube[np.asarray(sm.member, np.int64)[i]]]
    mem = np.asarray(sm.member, np.int64)[i]
    return sm.xy[i], sm.xy[i + 1], half[mem], path[i], level[mem]


def _alone(bands, sm, pu, pl, level, s0, side, upto, wide):
    """m along path pu from its arc s0, toward side (-1 back, +1 ahead), up to upto, that its carriageway (wide each side
    of its line) runs clear of every other road's band at its level (bands: _bands), the lower road's path pl left out:
    the first point within wide plus that road's half of its line, else upto."""
    a_, b_, half, path, lvl = bands
    sl = sm.of(pu)
    s, xy = sm.s[sl], sm.xy[sl]
    arcs = np.arange(0.0, upto + ALONE_STEP_M, ALONE_STEP_M)
    at = np.clip(s0 + side * arcs, s[0], s[-1])
    q = np.stack([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])], axis=1)
    reach = upto + wide + half + np.hypot(*(b_ - a_).T)
    near = (path != pu) & (path != pl) & (lvl == level) & (np.minimum(np.hypot(*(a_ - q[0]).T),
                                                                       np.hypot(*(b_ - q[0]).T)) <= reach)
    if not near.any():
        return upto
    a_, b_, half = a_[near], b_[near], half[near]
    d = b_ - a_
    ll = np.maximum((d * d).sum(1), 1e-12)
    t = np.clip(((q[:, None, :] - a_[None]) * d[None]).sum(2) / ll[None], 0.0, 1.0)
    gap = np.hypot(*(q[:, None, :] - a_[None] - t[..., None] * d[None]).transpose(2, 0, 1)) - half[None]
    hit = np.flatnonzero((gap < wide).any(1))
    return float(arcs[hit[0]]) if len(hit) else upto


def _at(sm, p, s0):
    """The point of path p at arc s0 (clipped to the path)."""
    sl = sm.of(p)
    s, xy = sm.s[sl], sm.xy[sl]
    s0 = float(np.clip(s0, s[0], s[-1]))
    return np.array([np.interp(s0, s, xy[:, 0]), np.interp(s0, s, xy[:, 1])])


def find(net, sm, pr, z):
    """[(fid, xy_a, xy_b)] of the decks: the upper road's span over each tube it has no room to be a tunnel over."""
    out = []
    for (p, fid), merged in sorted(spans(net, sm, pr, z).items(), key=lambda kv: (kv[0][0], kv[0][1])):
        for a, b in merged:
            out.append((fid, _at(sm, p, a), _at(sm, p, b)))
    return out


def spans(net, sm, pr, z):
    """{(path, fid): [(s_a, s_b)]} of find's decks, as arcs along the upper road's path (merged, in order)."""
    from . import outputs
    spans = {}                  # (path, fid) -> [(s_a, s_b)]
    bands = None                # (_bands, made when an end is made longer)
    for pa, ia, pb, ib, lay in sm.crossings:
        if lay.upper is None:
            continue
        (pu, iu, mu), (pl, il, ml) = ((pa, ia, lay.a), (pb, ib, lay.b)) if lay.upper == "a" else \
            ((pb, ib, lay.b), (pa, ia, lay.a))
        mU, mL = net.members[mu], net.members[ml]
        if mU.kind not in UPPER or not _in_tube(mL):
            continue
        if not np.isfinite(z[[sm.off[pu] + iu, sm.off[pl] + il]]).all():
            continue
        t1, t2 = _problem.tangent(sm, pu, iu), _problem.tangent(sm, pl, il)
        sin = max(_problem.MIN_SIN, abs(float(t1[0] * t2[1] - t1[1] * t2[0])))
        ou, ol = sm.off[pu], sm.off[pl]
        # (the least cover over the pairs the solve held apart there, problem.over's: the tube beside the road's
        # footprint is beside it, behind a wall, and no cover of it)
        held, _beside = _problem.over(net, sm, pu, iu, mu, pl, il, ml, float(mU.half) + _problem.CLEAR_PAD_M,
                                      float(mL.half) + _problem.CLEAR_PAD_M)
        cover = min(float(z[ou + a] - z[ol + b]) for a, b in held) - float(lay.need)
        portals = _to_portals(net, sm, pl, il)
        gap = min(portals) - float(mU.half) / sin
        if gap >= MOUTH_M and cover >= SOIL_M - COVER_TOL_M:
            continue
        # (square ends: each end's acute corner, at the upper's half width or its wider core, lies |cos| r + |sin| w
        # along the lower road from the crossing, its way along it the end's times the sign of the cosine; where the
        # lower road is out of its tube there (its opening that way no farther), its open lanes are cleared: that end
        # reaches the cotangent times w further, as far as the upper road runs alone (_alone). Over the tube the corner
        # stands on its roof)
        H = float(mL.half) + _problem.CLEAR_PAD_M
        wide = max(float(mU.half), float(mU.core) if mU.core is not None else 0.0)
        cos = np.sqrt(1.0 - sin * sin)
        sgn = 1.0 if float(t1[0] * t2[0] + t1[1] * t2[1]) >= 0.0 else -1.0
        corner = H / sin * cos + wide * sin
        r = [H / sin, H / sin]
        s0 = float(sm.s[ou + iu])
        for e, side in ((0, -1.0), (1, 1.0)):
            if corner >= portals[1 if side * sgn > 0 else 0]:
                if bands is None:
                    bands = _bands(net, sm)
                far = _alone(bands, sm, pu, pl, float(mU.level), s0, side, (H + wide * cos) / sin, wide)
                r[e] = max(r[e], far)
        spans.setdefault((pu, outputs.fid_of(mU)), []).append((s0 - r[0], s0 + r[1]))
    for pu, _pl, sa, sb, iu in approaches(net, sm, pr, z):     # (each crossing's approach: the module's doc)
        if not np.isfinite(z[sm.off[pu] + iu]):
            continue
        path = net.paths[pu]
        for k, (i, _fw) in enumerate(path.parts):     # (each road of the path the stretch runs on: its own deck)
            a, b = max(sa, float(path.start[k])), min(sb, float(path.start[k] + net.net.L[i]))
            if b - a > 1e-6 and net.members[i].kind in UPPER:
                spans.setdefault((pu, outputs.fid_of(net.members[i])), []).append((a, b))
    out = {}
    for key, ss in spans.items():
        ss.sort()
        merged = [list(ss[0])]
        for a, b in ss[1:]:
            if a - merged[-1][1] < MOUTH_M:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out[key] = [(a, b) for a, b in merged]
    return out


def _stacked(problem, samples):
    """{(path a, its sample, path b)}: the samples a clearance holds over or under the other path (problem's "clear")."""
    out = set()
    for cp, (what, _k) in zip(problem.couplings, problem.why):
        if what == "clear":
            pa, ia, pb, ib = cp[:4]
            out.add((pa, ia % (samples.of(pa).stop - samples.of(pa).start), pb))
            out.add((pb, ib % (samples.of(pb).stop - samples.of(pb).start), pa))
    return out


def approaches(network, samples, problem, z):
    """[(upper path, lower path, s_a, s_b, crossing sample)]: each crossing's approach (decks' doc, #319): of two roads
    crossing at levels (problem's "clear" couplings, the upper the higher path, a road on the ground), the stretch of
    the upper's path the pair's shortfalls (shortfalls: both on the ground beside each other, the wall's room short
    between their lanes at the heights z) run on over unbroken from the samples
    the clearance holds, sample after sample on the upper's path; its ends the samples next past them, where the
    room's rule is met again. The lower road: its path and the paths it goes on in where it ends (the map's joins at
    its path's ends: Marseille by the Vieux-Port, the service road out of its tube under the trunk, ending at a node of
    the street the trunk then runs beside, a clearance over the one and a shortfall beside the other), and the paths on
    one pavement with it (#691, one surface there: Marseille's trunk_link 4b64606a over af944fc4's tube, beside the
    trunk_link 8628106f that shares af944fc4's pavement past its own portal). One entry per lower path the stretch is
    measured against. None where no shortfall of the pair touches the clearance."""
    kept = problem.__dict__.setdefault("deck_approaches", [])
    for k_net, k_sm, k_z, got in kept:      # (find and ceilings ask the same crossings of one solve)
        if k_net is network and k_sm is samples and np.array_equal(k_z, z, equal_nan=True):
            return got
    got = _approaches(network, samples, problem, z)
    kept.append((network, samples, np.array(z, np.float64), got))
    return got


def _approaches(network, samples, problem, z):
    from . import outputs, shoulders
    pcs = outputs.pieces_on_paths(network, samples, z)
    if not pcs:
        return []
    c = shoulders.contacts(network, pcs, None)
    rows = shortfalls(samples, problem, c)
    if not rows:
        return []
    clear = {}                      # (upper path, lower path) -> {upper sample: the crossing's sample there}
    for cp, (what, _k) in zip(problem.couplings, problem.why):
        if what == "clear" and cp[0] != cp[2]:
            pu, iu, pl = cp[0], cp[1] % (samples.of(cp[0]).stop - samples.of(cp[0]).start), cp[2]
            if network.members[int(samples.member[samples.of(pu).start + iu])].kind in UPPER:
                clear.setdefault((pu, pl), set()).add(iu)
    def end(p, i):
        n = samples.of(p).stop - samples.of(p).start
        return i % n in (0, n - 1)
    tied = {}                       # path -> the paths it goes on in at its ends
    for pa, ia, pb, ib in samples.joins:
        if pa != pb:
            if end(pa, ia):
                tied.setdefault(pa, set()).add(pb)
            if end(pb, ib):
                tied.setdefault(pb, set()).add(pa)
    for cp, (what, _k) in zip(problem.couplings, problem.why):     # (one pavement, #691: the two one surface there)
        if cp[4] in ("lean", "on") and cp[0] != cp[2]:
            tied.setdefault(cp[0], set()).add(cp[2])
            tied.setdefault(cp[2], set()).add(cp[0])
    uppers = {pu for pu, _pl in clear}
    on = {}                         # (upper path, other path) -> {upper sample the pair is short at}
    for k, a, b, t in rows:
        pk, po = int(c.PA[k]), int(c.PA[a])
        for (pu, pl), s_at in (((pk, po), float(c.S[k])), ((po, pk), float(c.S[a] + (c.S[b] - c.S[a]) * t))):
            if pu in uppers:
                ss = samples.s[samples.of(pu)]
                i = int(np.clip(np.searchsorted(ss, s_at), 0, len(ss) - 1))
                on.setdefault((pu, pl), set()).update({max(i - 1, 0), i})
    out = []
    for (pu, pl), held in sorted(clear.items()):
        lower = sorted(({pl} | tied.get(pl, set())) - {pu})
        short = set().union(*(on.get((pu, p), set()) for p in lower))
        ss = samples.s[samples.of(pu)]
        idx = np.array(sorted(held))
        close = np.logical_or.reduce([_close(network, samples, pu, p, c.wall) for p in lower])
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):    # (each crossing of the two: its own)
            ends = []
            for step, edge in ((-1, int(run[0])), (1, int(run[-1]))):
                j, last = edge, edge
                while 0 <= j + step < len(ss) and (j + step in short or close[j + step]):
                    j += step
                    if j in short:
                        last = j
                ends.append(int(np.clip(last + step, 0, len(ss) - 1)) if last != edge or edge + step in short
                            else edge)
            if ends[0] < int(run[0]) or ends[1] > int(run[-1]):
                out.extend((pu, p, float(ss[ends[0]]), float(ss[ends[1]]), int(run[len(run) // 2])) for p in lower)
    return out


def _close(network, samples, pu, pl, band):
    """(n,) bool per sample of path pu: its travel lanes within band of path pl's (to pl's nearest point): the two
    still touching between a crossing's clearance and the shortfalls beside it (approaches)."""
    xu, xl = samples.xy[samples.of(pu)], samples.xy[samples.of(pl)]
    if len(xl) < 2:
        return np.zeros(len(xu), bool)
    lane = np.array([float(m.lane if m.lane is not None else m.half) for m in network.members])
    lu = lane[samples.member[samples.of(pu)]]
    ll = lane[samples.member[samples.of(pl)]]
    d = np.diff(xl, axis=0)
    L2 = np.maximum((d * d).sum(1), 1e-12)
    # (each sample's nearest segment of pl, the first of the least distance: asked only of the segments that can be
    # nearest, those whose middle is within the nearest point's distance and half the longest segment)
    ub = cKDTree(xl).query(xu)[0]
    hits = cKDTree((xl[:-1] + xl[1:]) / 2).query_ball_point(xu, ub + np.sqrt(L2.max()) / 2 + 1e-6)
    n = np.fromiter(map(len, hits), np.int64, len(hits))
    r = np.repeat(np.arange(len(xu)), n)
    j = np.fromiter(itertools.chain.from_iterable(hits), np.int64, int(n.sum()))
    t = np.clip(((xu[r] - xl[j]) * d[j]).sum(1) / L2[j], 0.0, 1.0)
    dist = np.hypot(*(xl[j] + t[:, None] * d[j] - xu[r]).T)
    start = np.r_[0, np.cumsum(n)[:-1]]
    least = np.minimum.reduceat(dist, start)
    first = np.flatnonzero(dist == least[r])
    first = first[np.r_[True, r[first][1:] != r[first][:-1]]]     # (r rises, j rises within it: argmin's first)
    k, t, dist = j[first], t[first], dist[first]
    return dist - lu - (ll[k] + (ll[k + 1] - ll[k]) * t) < band


def shortfalls(samples, problem, c):
    """[(point k, the other's segment's points a, b, t along it)]: where two roads on the ground beside each other at other
    levels have less room than the wall's band between their travel lanes (contacts c)."""
    stacked = _stacked(problem, samples)
    cos_beside = float(np.sqrt(1.0 - BESIDE_SIN ** 2))
    out = []
    for h in c.sides:
        m = h.walled & (c.wall - h.gap > ROOM_TOL_M)
        m &= np.abs((c.N[h.k] * c.N[h.a]).sum(1)) >= cos_beside
        for n in np.flatnonzero(m):
            k = int(h.k[n])
            pa, pb = int(c.PA[k]), int(c.PA[h.a[n]])
            ss = samples.s[samples.of(pa)]
            ia = int(np.clip(np.searchsorted(ss, c.S[k]), 0, len(ss) - 1))
            if (pa, ia, pb) in stacked or (pa, max(ia - 1, 0), pb) in stacked:
                continue
            out.append((k, int(h.a[n]), int(h.b[n]), float(h.t[n])))
    return out
