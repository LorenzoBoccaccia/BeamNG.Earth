"""Step 6 of the 3D solve: the problem, its chains (one per path: its law and its earthwork) and its couplings (the joins
and the clearances), every coupling a constraint.

    pose(network, samples, laws) -> Problem

- A join holds the two paths at one height: a road meeting another in the map is continuous.
- A clearance (step 2) holds the upper path over the lower by its need, wherever the lower runs under the upper's
  carriageway (the lower's samples within the upper's half width and CLEAR_PAD_M of the crossing, across the angle they
  cross at) and the upper over the lower's (over). A road crossing over itself (a car park's helix, #226) is held over
  its other pass where they stand over each other, never over a stretch of itself just before or after the crossing.
  A road on the ground under it (not a structure's approach: samples.approaches) keeps its ground there: its chain's
  "road" samples, held by solve's "under" rows (AGENTS.md 3: it is not dug under its ground to make room for another
  structure; the upper's approaches rise from their landings instead, AGENTS.md 5; the coordinator, #716).
- Where the volumes of two paths at two levels intersect (samples.volumes, #155): the upper over the lower by its need
  at every pair of the intersection ("clear", ("volume", a, b) of members a and b: one group, named as a clearance).
- Two roads on the ground that overlap, or that run side by side into a join with no room for a wall between their lanes,
  are one pavement (pavement, from samples.shared): their heights differ by the lean at most, kind "lean". A pair a
  clearance holds is none.
- A road going on into another at a join (an end of one meets the other's line within MERGE_DEG of straight on: a ramp
  leaving or entering a road) has one grade there too: the first's grade is the cosine of their angle times the
  other's (kind "grade").
- A path shorter than MIN_STEP_M a step (a stub of a few cm between two members) has no vertical curve nor drive law:
  its samples are too close for one.

Each chain carries its height's curve (curves.Curve, from curves.knots_of) and tau, the curve's control heights that
fit its terrain (curves.fit): what the solve is made of."""
from dataclasses import dataclass, field

import numpy as np

import grading as _grading

CLEAR_PAD_M = 1.5           # m past the upper's half width the lower is held under it (a shoulder, a parapet)
MIN_STEP_M = 0.5            # m: a path whose step is shorter has no vertical curve
MIN_SIN = 0.25              # the sine of the angle two paths cross at, at least (a crossing at 15 deg reaches 4x as far)
TAU_SMOOTH = 1.0e-3         # the terrain's curve's straightness across a stretch with no ground of the road's own (curves.fit)
SHARED_EPS_M = 0.05         # m: two carriageways' heights apart where they overlap, at most (one surface; #502)
JUNCTION_GRADE = 0.04       # the lean of a junction's ground between two of its roads, at most (a road eased onto its
                            # neighbour's ground across the strip between their lanes)
MERGE_DEG = 30.0          # a join whose end meets the other's line this near straight on is one road going on


@dataclass
class Problem:
    """chains: [dict] one per path (laws.chain, and curve, tau, ground, starts); couplings: [(chain a, sample i, chain b,
    sample j, kind, value)], kind "eq" (z_a = z_b), "ge" (z_a - z_b >= value) or "grade" (the grade of a at its sample is
    value times b's: a road going on into another); why: [(what, index)] one per coupling: ("join", k) of
    samples.joins, ("clear", k) of samples.crossings, ("clear", ("volume", a, b)) of samples.volumes' members a and b;
    names: one per path, what it is made of (a contradiction is named by them)."""
    chains: list
    couplings: list = field(default_factory=list)
    why: list = field(default_factory=list)
    names: list = field(default_factory=list)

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


def over(network, samples, pu, iu, mu, pl, il, ml, half_u, half_l):
    """The clearance pairs {(upper sample, lower sample)} of a crossing of member mu (path pu, its sample iu) over
    member ml (path pl, sample il). The windows round it (_reach) extend the crossing across the angle as if both were
    straight there.

    Two roads (pu != pl): each window sample with the crossing's other sample (the lower's under the upper's crossing
    sample, the upper's over the lower's): each road continuous along its own window.

    A road crossing over itself (pu == pl: a car park's helix): the two windows run toward each other along the one
    road, so a window sample paired with the crossing's other sample was a stretch of that same road just before or
    after it, nearer along it than the crossing's two samples: a 5 m clearance between samples 20 m apart on it, which
    no grade holds, where the two passes stand a whole turn (36 m) apart (#226, Casagranda's helix: the blocks round it
    with no answer, every road tile there failed). Its two passes are paired where they stand over each other: each
    window keeps the samples nearer, along the road, to its own crossing sample than to the other's (its pass) and not
    on the member it crosses; each of them within the other road (half: its half width and CLEAR_PAD_M of the other
    member's line) with the other pass's sample nearest it in plan; and the crossing's own two samples."""
    if pu != pl:
        pairs = {(iu, j) for j in _reach(samples, pl, il, pu, iu, half_u)}
        return pairs | {(j, il) for j in _reach(samples, pu, iu, pl, il, half_l)}
    s = samples.s[samples.of(pu)]
    mem = samples.member[samples.of(pu)]
    su, sl = float(s[iu]), float(s[il])
    uw = [j for j in _reach(samples, pu, iu, pl, il, half_l) if mem[j] != ml and abs(s[j] - su) < abs(s[j] - sl)]
    lw = [j for j in _reach(samples, pl, il, pu, iu, half_u) if mem[j] != mu and abs(s[j] - sl) < abs(s[j] - su)]
    pairs = {(iu, il)}
    if not uw or not lw:
        return pairs
    xu, xl = samples.xy[samples.of(pu)][uw], samples.xy[samples.of(pl)][lw]
    lines = network.net.lines
    d = np.hypot(*(xu[:, None, :] - xl[None, :, :]).transpose(2, 0, 1))      # (upper, lower) plan distances
    for a in np.flatnonzero(_off_line(xu, lines[ml]) <= half_l):
        pairs.add((uw[a], lw[int(np.argmin(d[a]))]))
    for b in np.flatnonzero(_off_line(xl, lines[mu]) <= half_u):
        pairs.add((uw[int(np.argmin(d[:, b]))], lw[b]))
    return pairs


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


def pose(network, samples, laws):
    """The Problem of the network (step 1) on its samples (step 3) at its laws (step 5)."""
    import re
    way = {}
    for m in network.members:           # (a member's OSM way: its key up to a section's or lane run's suffix)
        way.setdefault(re.split(r"[.#~]", str(m.key), maxsplit=1)[0], len(way))
    of_way = np.array([way[re.split(r"[.#~]", str(m.key), maxsplit=1)[0]] for m in network.members], np.int64)
    from . import curves
    chains = []
    ground = np.array([m.kind in ("ground", "rail") for m in network.members])
    road = np.array([m.kind == "ground" for m in network.members])
    from . import samples as _samples
    approach = _samples.approaches(network, samples)
    for p in range(len(network.paths)):
        ch = laws.chain(samples, p)
        ch["way"] = of_way[samples.member[samples.of(p)]]
        if samples.h[p] < MIN_STEP_M:
            ch["R"] = np.zeros(len(ch["t"]))
            ch["drive"] = np.zeros(len(ch["t"]))
        ch["ground"] = ground[samples.member[samples.of(p)]]
        # (a road on the ground, not on a structure's approach: under another's clearance it keeps its ground, solve's
        # "under" rows, #716)
        ch["road"] = road[samples.member[samples.of(p)]] & ~approach[samples.of(p)]
        ch["starts"] = np.asarray(network.paths[p].start[1:], np.float64)
        chains.append(ch)
    for ch, knots in zip(chains, curves.knots_all(network, samples, range(len(chains)), [ch["t"] for ch in chains])):
        ch["curve"] = curves.Curve(knots)
    # (the terrain's own curve: fitted to where the road costs earthwork, the ground it is on; a tunnel's or a deck's
    # stretch between is the line between, and a path with no such ground is fitted to its terrain whole)
    on = [np.asarray(ch["w"]) > 0 for ch in chains]
    on = [o if o.any() else np.ones(len(o), bool) for o in on]
    taus = curves.fit_all([ch["curve"] for ch in chains], [ch["s"][o] for ch, o in zip(chains, on)],
                          [ch["t"][o] for ch, o in zip(chains, on)], smooth=TAU_SMOOTH)
    for ch, tau in zip(chains, taus):
        ch["tau"] = tau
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
        for ju, jl in sorted(over(network, samples, pu, iu, mu, pl, il, ml, half_u, half_l)):
            clear(pu, ju, pl, jl, need, ("clear", k))
    for pa, ia, pb, ib, lay in samples.volumes:
        if lay.upper is None:
            continue
        (pu, iu), (pl, il) = ((pa, ia), (pb, ib)) if lay.upper == "a" else ((pb, ib), (pa, ia))
        clear(pu, iu, pl, il, float(lay.need), ("clear", ("volume",) + tuple(sorted((lay.a, lay.b)))))
    for (pu, iu, pl, il), (need, why) in clears.items():
        add((pu, iu, pl, il, "ge", need), why)
    pavement(network, samples, clears, add, chains)
    return pr


def pavement(network, samples, clears, add, chains):
    """The roads on the ground that are one pavement (samples.shared, #230): each sample of one with the other's line where
    it is nearest (between that path's samples j and j + 1, at t of the way) a "lean" coupling (pa, ia, pb, j, "lean",
    value, t): |z_a - z_b there| <= value: where their carriageways overlap, one surface that may bank: SHARED_EPS_M plus
    grading.BANK_E_MAX (the camber limit of invariant 1) times the distance between their lines; side by side, their lanes
    apart, the larger of SHARED_EPS_M plus JUNCTION_GRADE times the ground between their lanes (how far a pavement between
    two roads leans) and the terrain's own difference between the two lines at the foot (the coordinator, #690, #707: the
    rule keeps roads that share asphalt from parting, it does not flatten a hillside). The two roads' heights
    are the pair's own alone: a pair a clearance holds (one passes over the other there: the clearance is its law) is no
    pavement.

    Where the grader lays one of them over the other (grading.laid_over: on its painted carriageway, the one road of the
    highest rank there), the pavement there is the laid road's surface: its centre line's height at the foot plus its
    bank across (grading.bank) at the other's offset, and the other's sample is on it within SHARED_EPS_M, a lean of
    (pa, ia, pb, j, "lean", SHARED_EPS_M, t, offset): |z_a - z_b there - offset| <= SHARED_EPS_M (#772: the lean
    of the camber limit let a minor road stand 0.2-0.4 m off the motorway's surface laid over it, a kink where the
    overlap ends). A sample on its own road's laid carriageway is that road's surface: the other's samples on it are
    held to it. Where two of the highest rank are laid there, the grader blends them, and so do the leans. A sample on
    the laid surface is that road's, not its own: its chain's "laid" (n,) bool, where none of its own laws is posed
    (solve: they start at the laid carriageway's edge, the turn from the laid road's crossfall into its own profile its
    vertical curve past the edge; the coordinator's ruling on #772)."""
    held = set()
    for pu, iu, pl, il in clears:
        held.add((pu, iu, pl))
        held.add((pl, il, pu))
    lays = {}

    def lay(p):
        if p not in lays:
            lays[p] = _lay(network, samples, p)
        return lays[p]

    rows = []
    for pa, ia, pb, jb, t, d, c in samples.shared:
        if (pa, ia, pb) in held or (pb, jb, pa) in held or (t > 0 and (pb, jb + 1, pa) in held):
            continue
        sa, sb = samples.of(pa), samples.of(pb)
        la = float(network.members[samples.member[sa][ia]].lane)
        lb = float(network.members[samples.member[sb][jb]].lane)
        rows.append((pa, ia, pb, jb, t, d, c, la, lb))
    # (the roads laid over each sample: on whose painted carriageway it lies, of a rank laid over its own)
    over = {}
    for pa, ia, pb, jb, t, d, c, la, lb in rows:
        if d > la + lb:
            continue
        ra, rb = lay(pa)[0][ia], lay(pb)[0][_near(jb, t, lay(pb)[0])]
        if d <= lay(pb)[1][_near(jb, t, lay(pb)[1])] and _grading.laid_over(rb, ra):
            over.setdefault((pa, ia), []).append(rb)
    posed = set()
    out = []
    for pa, ia, pb, jb, t, d, c, la, lb in rows:
        ta, tb = np.asarray(chains[pa]["t"], np.float64), np.asarray(chains[pb]["t"], np.float64)
        v0 = v = lean(d, la, lb)
        off, first = 0.0, False
        if d > la + lb:         # (side by side, their lanes apart: the strip between them lies as the terrain does)
            hill = abs(float(ta[ia % len(ta)]) - float(tb[jb % len(tb)] + t * (tb[min(jb + 1, len(tb) - 1)] - tb[jb % len(tb)])))
            v = max(v, hill)
        else:
            ranks, paint, bank = lay(pb)
            k = _near(jb, t, ranks)
            on = over.get((pa, ia), ())
            if on and ranks[k] == max(on) and on.count(max(on)) == 1 and d <= paint[k] \
                    and _grading.laid_over(ranks[k], lay(pa)[0][ia]):
                v, off, first = SHARED_EPS_M, _offset(samples, pa, ia, pb, jb, t, bank, paint[k]), True
            elif _grading.laid_over(lay(pa)[0][ia], ranks[k]) and d <= lay(pa)[1][ia] and not on:
                continue        # (a's own carriageway, laid: b's samples on it are held to it)
        out.append((not first, pa, ia, pb, jb, t, c, v, off, v0))
    # (a road the map joins to the laid one where it meets its carriageway: the join holds the two at one height and
    # grade there, and a's laws hold up to it; the edge hold is a road's meeting the laid carriageway from the side
    # alone, the coordinator's ruling on #772. A laid stretch of a with a join of the pair in it, or at its ends, is no
    # laid stretch: its pairs lean as two roads of one pavement)
    joined = set()
    for qa, ia_, qb, ib_ in samples.joins:
        joined.add((qa, ia_ % len(chains[qa]["s"]), qb))
        joined.add((qb, ib_ % len(chains[qb]["s"]), qa))
    cand = {}
    for loose, pa, ia, pb, *_r in out:
        if not loose:
            cand.setdefault((pa, pb), set()).add(ia % len(chains[pa]["s"]))
    free = set()
    for (pa, pb), idx in cand.items():
        for run in _runs(sorted(idx)):
            if any((pa, i, pb) in joined for i in range(run[0] - 1, run[-1] + 2)):
                free.update((pa, i, pb) for i in run)
    out = [(True, pa, ia, pb, jb, t, c, v0, 0.0, v0) if (pa, ia % len(chains[pa]["s"]), pb) in free
           else (loose, pa, ia, pb, jb, t, c, v, off, v0) for loose, pa, ia, pb, jb, t, c, v, off, v0 in out]
    # (a's sample is the laid road's surface: none of a's own laws there, solve._laid)
    for loose, pa, ia, *_r in out:
        if not loose:
            n = len(chains[pa]["s"])
            chains[pa].setdefault("laid", np.zeros(n, bool))[ia % n] = True
    # (a lean whose foot is the other path's sample is a law of two samples, the same from either: posed once, the laid
    # surface's first. On the laid surface, a's height there is not what is built (the grader lays the other's): it is
    # held to it at its laid stretch's edge, the edge's sample and the one inside it, so the edge has the laid surface's
    # height and its slope along a (C1), where a's own laws begin; the coordinator's ruling on #772)
    held_at = {}
    for loose, pa, ia, pb, jb, t, c, v, off, _v0 in sorted(out, key=lambda r: r[0]):
        if not loose and not _edge(chains[pa]["laid"], ia):
            continue
        if not loose:
            held_at.setdefault(pa, {})[ia % len(chains[pa]["s"])] = off
        foot = jb if t == 0.0 else jb + 1 if t == 1.0 else None
        if foot is not None:
            key = frozenset(((pa, ia), (pb, foot)))
            if key in posed:
                continue
            posed.add(key)
        add((pa, ia, pb, jb, "lean", v, float(t), off), ("ground", c))
    for pa, at in held_at.items():
        _junction_turn(chains[pa], at)


def _junction_turn(ch, at):
    """Past each edge of chain ch's laid stretches, its turn from the laid road's crossfall into its own profile is a
    junction's: driven at roadlaws.JUNCTION_KMH, its vertical curve and drive law that speed's radius R_j, over R_j
    times the change of grade the crossfall gives it there (dg: its held offsets' change over the edge's two samples,
    at: {sample: offset}), then its class's law (the coordinator's ruling on #772: a turning junction is taken slowly; at
    a diverge the angle, and so dg, is small)."""
    import roadlaws
    from types import SimpleNamespace
    rj = float(roadlaws.laws(SimpleNamespace(cls="road", kmh=roadlaws.JUNCTION_KMH))[1])
    laid = ch["laid"]
    s = np.asarray(ch["s"], np.float64)
    n = len(s)
    for i in range(n):
        for out in (i + 1, i - 1):
            inner = 2 * i - out
            if not (0 <= out < n and 0 <= inner < n) or not laid[i] or laid[out] or not laid[inner]:
                continue
            if i not in at or inner not in at:
                continue
            dg = abs(at[i] - at[inner]) / max(abs(s[i] - s[inner]), 1e-9)
            reach = rj * dg
            if reach <= 0.0:
                continue
            for key in ("R", "drive"):
                ch[key] = np.array(ch[key], np.float64)
            k = out
            while 0 <= k < n and not laid[k] and abs(s[k] - s[i]) <= reach + float(ch["step"]):
                for key in ("R", "drive"):
                    if ch[key][k] > rj:
                        ch[key][k] = rj
                k += out - i


def _runs(idx):
    """[[i, i + 1, ...]]: the sorted sample indices idx in runs of consecutive ones."""
    out = []
    for i in idx:
        if out and i == out[-1][-1] + 1:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _edge(laid, i, reach=2):
    """Whether sample i of a path is within reach samples of one of its samples not on a laid surface (laid: (n,) bool):
    its laid stretch's edge sample or the one inside it."""
    n = len(laid)
    i %= n
    return not laid[max(0, i - reach):min(n, i + reach + 1)].all()


def _near(j, t, a):
    """The index of the nearer of a path's samples j and j + 1 (a foot t of the way between them) in its array a."""
    n = len(a)
    return min(j + 1, n - 1) if t > 0.5 else j % n


def _lay(network, samples, p):
    """((n,) grade ranks, (n,) painted half widths, (n,) banks) of path p's samples, n its samples: how the grader lays
    each one's road (gradeshapes.Member rank, paint, banked; a structure's sample or one not known: None, 0 and 0).
    The bank is grading.bank's along the path's line over each run of one banked road on the ground, faded at a deck or a
    tunnel (a deck is level across) and carried on past the path's ends (the grader's banking context, the roads it goes
    on into)."""
    from types import SimpleNamespace
    sl = samples.of(p)
    xy = np.asarray(samples.xy[sl], np.float64)
    ms = [network.members[int(m)] for m in samples.member[sl]]
    n = len(ms)
    ranks = [m.rank if m.kind == "ground" else None for m in ms]
    paint = np.array([float(m.paint or 0.0) if m.kind == "ground" else 0.0 for m in ms])
    bank = np.zeros(n)
    i = 0
    while i < n:
        m = ms[i]
        if not (m.kind == "ground" and m.banked):
            i += 1
            continue
        j = i
        while j + 1 < n and ms[j + 1].kind == "ground" and ms[j + 1].banked and ms[j + 1].cls == m.cls:
            j += 1
        if j - i + 1 >= 3:
            cls = str(m.cls)
            spec = SimpleNamespace(kind="paved", cls=cls.removesuffix("_link"), link=cls.endswith("_link"))
            abut = (i > 0 and ms[i - 1].kind != "ground", j + 1 < n and ms[j + 1].kind != "ground")
            b = _grading.bank(xy[i:j + 1], spec, abut, (1, 1))
            if b is not None:
                bank[i:j + 1] = b
        i = j + 1
    return ranks, paint, bank


def _offset(samples, pa, ia, pb, jb, t, bank, paint):
    """m: the laid road b's surface at a's sample over its centre line's height at the foot (between b's samples jb and
    jb + 1, t of the way): its bank there times a's offset toward b's left, at most its painted half width (as
    grade_points tilts its carriageway)."""
    xb = np.asarray(samples.xy[samples.of(pb)], np.float64)
    n = len(xb)
    j0, j1 = (jb % n, jb % n + 1) if jb % n + 1 < n else (n - 2, n - 1)
    foot = (1.0 - t) * xb[jb % n] + t * xb[min(jb + 1, n - 1)]
    u = xb[j1] - xb[j0]
    q = np.asarray(samples.xy[samples.of(pa)], np.float64)[ia % len(samples.xy[samples.of(pa)])] - foot
    left = float(u[0] * q[1] - u[1] * q[0]) / max(float(np.hypot(*u)), 1e-9)
    e = (1.0 - t) * float(bank[jb % n]) + t * float(bank[min(jb + 1, n - 1)])
    return e * float(np.clip(left, -paint, paint))


def lean(d, la, lb):
    """m: how far apart in height two roads of one pavement (samples.shared) stand, their lines d m apart, their lanes'
    half widths la and lb, before their terrain: where their carriageways overlap one surface, banked within the grading
    limit (SHARED_EPS_M plus grading.BANK_E_MAX across the lines' distance); side by side, their lanes apart, the strip
    between them leaning JUNCTION_GRADE at most. The pavement's rows add the terrain's own difference to the second
    (pavement); layers.Reach reads it as the tie's climb (samples.ties)."""
    if d <= la + lb:
        return SHARED_EPS_M + _grading.BANK_E_MAX * d
    return SHARED_EPS_M + JUNCTION_GRADE * (d - la - lb)

