"""Step 8 of the 3D solve: the heights as the build reads them.

    profiles(network, samples, z) -> {fid: [(xy (k, 2), z (k,), mode)]}

The grader's _Planner._shape_region form, read by every consumer of the interchange solve today (_shape_at): the decks
(roads.DECK_Z_HOOK), the tunnels' floors (roads.TUNNEL_Z_HOOK), the tracks' beds (railways.TRACK_Z_HOOK), the road plans
and through them the terrain's fills and cuts (grading._apply_shapes). One piece per member, from its own start to its
own end (the path's samples on it, its two ends' heights interpolated along the path: _shape_at drops a point more than
0.5 m past a piece's end):

- a deck: "deck" under its road's feature id;
- a tunnel: "cut" (the tube's floor);
- a road on the ground: "set" (the plan takes the solve's height: the solve is the road's profile, its fill and cut);
- a track and a track's deck: "track" under "rail:<way>", the bed the railways draw on.

The heights are the solve's, in the frame the ground was read in (the planner's)."""
import numpy as np

from . import network as _network

MODE = {"deck": "deck", "tunnel": "cut", "ground": "set", "rail": "track", "rail_deck": "track"}


def fid_of(m):
    """The feature id the build asks member m's heights under: a road's (its lane section's) id, "rail:<way>" for a
    track."""
    fam, way = _network.way_of(m)
    if fam == "rail":
        return "rail:" + way
    return str(m.key[0] if isinstance(m.key, tuple) else m.key)


def pieces(network, samples, z):
    """[(member, xy (k, 2), z (k,))]: each member's stretch of its path, its own ends included, in its own direction."""
    return [(i, xy, zz) for i, xy, zz, _p, _s in pieces_on_paths(network, samples, z)]


def pieces_on_paths(network, samples, z):
    """pieces' [(member, xy, z, path, s (k,))]: with the path each is on and its points' arc lengths along it."""
    out = []
    net = network.net
    for p, path in enumerate(network.paths):
        sl = samples.of(p)
        s, zp, xyp = samples.s[sl], np.asarray(z[sl], np.float64), samples.xy[sl]
        for k, (i, forward) in enumerate(path.parts):
            line = net.lines[i]
            if len(line) < 2:
                continue
            a, b = float(path.start[k]), float(path.start[k] + net.L[i])
            inner = (s > a + 1e-6) & (s < b - 1e-6)
            ends = (line[0], line[-1]) if forward else (line[-1], line[0])
            xy = np.concatenate([ends[0][None], xyp[inner], ends[1][None]])
            zz = np.concatenate([[np.interp(a, s, zp)], zp[inner], [np.interp(b, s, zp)]])
            ss = np.concatenate([[a], s[inner], [b]])
            if not forward:
                xy, zz, ss = xy[::-1], zz[::-1], ss[::-1]
            out.append((i, np.ascontiguousarray(xy), np.ascontiguousarray(zz), p, np.ascontiguousarray(ss)))
    return out


def profiles(network, samples, z):
    """{fid: [(xy, z, mode)]} of the solve's heights z (step 7's, per sample)."""
    prof = {}
    for i, xy, zz in pieces(network, samples, z):
        m = network.members[i]
        prof.setdefault(fid_of(m), []).append((xy, zz, MODE[m.kind]))
    return prof


def mouths(network, samples, z):
    """(N,) the solve's heights z as the build lays them where a road on the ground ends at another it meets on its way
    (a join at one of its own ends and not at one of the other's: a side street's mouth, a slip road's start), the other
    the road that keeps its profile there (_keeps; the lower ending in a higher's core, never the other way): inside the
    other's core it is that road's surface (the other's height where its line is nearest); where it leaves that core it
    eases from the other's height and grade at the core's edge to its own line's height and grade, a cubic over the
    length its own class's laws need (_ease_length, laws.member_law: its grade and its vertical curve), never past its
    next join. Not where its carriageway still lies on the other's as it leaves the other's core (_alongside: a merge or
    a split, the two carriageways overlapping alongside, which lane_surface's depth blend lays). The solve lets the two part by the banking limit across their lines (problem.lean), and
    the build laid the other's core at the other's height up to its edge and the mouth's own line from there: a ledge
    of that difference (#719: 0.355 m on Riva's Via Gardesana side street 8f4408c1, Vicarage Gardens off Normandy Hill
    at the Tamar Bridge). Pure."""
    from . import laws as _laws
    z = np.array(z, np.float64)
    ground = np.array([m.kind == "ground" for m in network.members])
    ends = {}
    for pa, ia, pb, ib in samples.joins:
        for p, i in ((pa, ia), (pb, ib)):
            n = int(samples.off[p + 1] - samples.off[p])
            ends.setdefault(p, set()).add(int(i) % n)
    for pa, ia, pb, ib in sorted(set((int(a), int(b), int(c), int(d)) for a, b, c, d in samples.joins)):
        for p, i, q, j in ((pa, ia, pb, ib), (pb, ib, pa, ia)):
            sp, sq = samples.of(p), samples.of(q)
            n, nq = sp.stop - sp.start, sq.stop - sq.start
            i, j = int(i) % n, int(j) % nq
            if p == q or n < 2 or nq < 2 or i not in (0, n - 1) or j in (0, nq - 1):
                continue
            if not (ground[samples.member[sp]].all() and ground[samples.member[sq][j]]):
                continue
            if _keeps(network.members[samples.member[sp][i]]) >= _keeps(network.members[samples.member[sq][j]]):
                continue
            _ease(network, samples, z, sp, sq, i, ends.get(p, set()), _laws)
    return z


def _keeps(m):
    """Which of two roads keeps its surface where one ends in the other's core: the one that keeps its profile at a
    junction (grading.road_rank: by class, a link just under it), then the wider core, then the feature id."""
    import grading
    return grading.road_rank(m), round(float(m.half), 3), str(fid_of(m))


def _ease(network, samples, z, sp, sq, i, joined, laws_):
    """mouths' rule for path slice sp's end sample i (0 or its last) at path slice sq, in place on z."""
    xy, s, zp = samples.xy[sp], samples.s[sp], z[sp]
    qxy, zq = samples.xy[sq], z[sq]
    ok = np.isfinite(zq[:-1]) & np.isfinite(zq[1:])      # (a block's heights: NaN past where it uses them)
    if not ok.any() or not np.isfinite(zp[i]):
        return
    a, b = qxy[:-1], qxy[1:]
    ab = b - a
    ll = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
    half = np.array([float(network.members[m].half) for m in samples.member[sq]])

    def foot(pt):
        t = np.clip(np.einsum("ij,ij->i", pt - a, ab) / ll, 0.0, 1.0)
        d = np.where(ok, np.hypot(*(a + t[:, None] * ab - pt).T), np.inf)
        k = int(np.argmin(d))
        return float(d[k]), float(zq[k] + t[k] * (zq[k + 1] - zq[k])), float(half[k] + t[k] * (half[k + 1] - half[k]))
    step = 1 if i == 0 else -1
    k, inside = i, []
    while 0 <= k < len(xy) and np.isfinite(zp[k]):
        d, zf, h = foot(xy[k])
        if d > h:
            break
        inside.append((k, zf, d, h))
        k += step
    if not inside or not (0 <= k < len(xy)) or k in joined or not np.isfinite(zp[k]):
        return
    ki, zfi, di, hi = inside[-1]
    do, zfo, ho = foot(xy[k])
    u = (hi - di) / max((do - ho) + (hi - di), 1e-9)                # (where the line crosses the core's edge)
    se = s[ki] + u * (s[k] - s[ki])
    if _alongside(network, samples, sp, sq, xy[ki], xy[k], qxy, ok, hi + u * (ho - hi)):
        return
    run = max(abs(s[k] - s[ki]), 1e-9)
    dz = (zfi + u * (zfo - zfi)) - (zp[ki] + u * (zp[k] - zp[ki]))  # (the other's surface less its own line there)
    dg = ((zfo - zfi) - (zp[k] - zp[ki])) / run                      # (... and their grades along its way out)
    for kk, zf, _d, _h in inside:
        zp[kk] = zf
    if abs(dz) < 1e-6 and abs(dg) < 1e-6:
        z[sp] = zp
        return
    g, r, _kmh = laws_.member_law(network.members[samples.member[sp][k]])
    length = _ease_length(abs(dz), abs(dg), g, r)
    stop = [j for j in joined if (j - k) * step >= 0]
    if stop:
        length = min(length, abs(s[min(stop, key=lambda j: (j - k) * step)] - se))
    while 0 <= k < len(xy) and k not in joined and np.isfinite(zp[k]):
        w = abs(s[k] - se) / max(length, 1e-9)
        if w >= 1.0:
            break
        # (a cubic from the other's height and grade at the core's edge to its own line's at the ease's end: the
        # difference and its slope there, both to nothing)
        zp[k] += dz * (2.0 * w ** 3 - 3.0 * w * w + 1.0) + dg * length * (w ** 3 - 2.0 * w * w + w)
        k += step
    z[sp] = zp


def _ease_length(dz, dg, g, r):
    """m: the shortest run over which mouths' cubic takes away a height difference dz and a grade difference dg with
    its added grade within g (1.5 dz / L + dg) and its added curvature within 1 / r (6 dz / L^2 + 4 dg / L)."""
    curve = 2.0 * dg * r + np.sqrt(4.0 * dg * dg * r * r + 6.0 * dz * r)
    room = max(g - dg, 1e-3)
    return max(curve, 1.5 * dz / room)


def _alongside(network, samples, sp, sq, a_in, a_out, qxy, ok, h):
    """Whether path slice sp, leaving sq's core between its points a_in and a_out (the core's half h there), still has
    its carriageway overlapping sq's there, by samples.shared_ground's test (their lines nearer than their lanes' halves
    together): then the two carriageways overlap alongside, a merge or a split, and lane_surface's depth blend lays them;
    else its line crosses sq's core beyond the carriageways' overlap, a mouth."""
    mp = network.members[samples.member[sp][0]]
    lp = float(mp.lane if mp.lane is not None else mp.half)
    mid = 0.5 * (np.asarray(a_in, np.float64) + np.asarray(a_out, np.float64))
    a, b = qxy[:-1], qxy[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", mid - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
    d = np.where(ok, np.hypot(*(a + t[:, None] * ab - mid).T), np.inf)
    k = int(np.argmin(d))
    mq = network.members[samples.member[sq][k]]
    lq = float(mq.lane if mq.lane is not None else mq.half)
    return h <= lp + lq


def ceilings(network, samples, problem, z):
    """{fid: [(xy (k, 2), ceiling (k,), "ceil")]} of every road tunnel member a deck or a track passes over: per point
    of its piece (pieces'), the underside of the deck or track the solve holds over it there, the lowest (its road or
    bed less its own structure, gradeshapes.structure_depth: a deck's for its span, a track's rail deck's, a road's
    COVER_M where the solve makes it a deck over the tube, decks.spans); NaN where none is. A road on the ground over a
    tube is the tube's lid, not its roof: the tube is fitted under it as under the ground (roads.TunnelProfiles'
    bore fits), and it gives none. The clearances' own pairs ("ge" couplings of problem: each upper sample over its
    lower one), so what the builder lays under the deck or track (roads.TUNNEL_CEIL_HOOK: the tube's vault fitted under
    it, or the stretch left open with it as the roof) is where the solve made room for it: a tube sized from the ground
    roads alone stood through the decks and tracks over it, Suedtiroler Platz's Guertel tube 0.7 m up into a bridge's
    girders, the A25's low boxes at Popoli into the girders of the street deck the solve made over them (#269, #266).
    And in mode "carry" the underside of the tracks on the ground alone: a track at grade rests on the tube's cover (a
    deck is its roof, the stretch under it open under the bridge), roads.TUNNEL_CARRY_HOOK."""
    import gradeshapes as _gsh
    from . import decks as _decks
    net = network.net
    on_deck = np.zeros(len(samples), bool)       # (the ground roads' samples on a deck the solve makes)
    for (p, _fid), arcs in _decks.spans(network, samples, problem, z).items():
        sl = samples.of(p)
        s = samples.s[sl]
        for a, b in arcs:
            on_deck[np.flatnonzero((s >= a - 1e-6) & (s <= b + 1e-6)) + int(samples.off[p])] = True
    low = np.full(len(samples), np.inf)
    track = np.full(len(samples), np.inf)
    for (pu, iu, pl, il, kind, *_v), (what, _k) in zip(problem.couplings, problem.why):
        if kind != "ge" or what != "clear":
            continue
        u, l = int(samples.off[pu]) + iu, int(samples.off[pl]) + il
        if network.members[int(samples.member[l])].kind != "tunnel" or not np.isfinite(z[u]):
            continue
        mu = network.members[int(samples.member[u])]
        if not (mu.kind in ("deck",) + _gsh.RAILS or (mu.kind == "ground" and on_deck[u])):
            continue
        under = float(z[u]) - _gsh.structure_depth(net, int(samples.member[u]))
        low[l] = min(low[l], under)
        if mu.kind == "rail":
            track[l] = min(track[l], under)
    prof = {}
    for mode, got in (("ceil", low), ("carry", track)):
        if np.isfinite(got).any():
            _on_tunnels(network, samples, np.where(np.isfinite(got), got, np.nan), mode, prof)
    return prof


def _on_tunnels(network, samples, ceil, mode, prof):
    """prof with ceil (per sample, NaN where none) on the tunnel members' pieces as (xy, values, mode) (ceilings')."""
    for i, xy, _zz, p, ss in pieces_on_paths(network, samples, ceil):
        m = network.members[i]
        if m.kind != "tunnel":
            continue
        # (the piece's points: its path's samples on it and its two ends. Each run of points under an upper reaches one
        # point on either side (an end of the piece too), at its end's ceiling, never one interpolated over a gap: the
        # solve couples the samples within the upper's reach, and read between them (segments join finite points only)
        # the footprint of a track over the tube fell short of it, the tube's vault on under the Rome-Pescara line's
        # second track at Popoli, through its span, #269)
        sl = samples.of(p)
        s, c = samples.s[sl], ceil[sl]
        k = np.clip(np.searchsorted(s, ss), 0, len(s) - 1)
        k = np.where((k > 0) & (np.abs(s[np.maximum(k - 1, 0)] - ss) < np.abs(s[k] - ss)), k - 1, k)
        cz = _reach_one(np.where(np.abs(s[k] - ss) <= 1e-6, c[k], np.nan))
        if np.isfinite(cz).any():
            prof.setdefault(fid_of(m), []).append((xy, cz, mode))


def _reach_one(c):
    """c (a path's per-sample ceilings, NaN where none) with every NaN sample beside a finite one given its finite
    neighbour's (the lower of two). Pure."""
    c = np.asarray(c, np.float64)
    out = c.copy()
    fin = np.isfinite(c)
    left = np.r_[False, fin[:-1]]
    right = np.r_[fin[1:], False]
    nb = np.fmin(np.r_[np.nan, c[:-1]], np.r_[c[1:], np.nan])
    fill = ~fin & (left | right)
    out[fill] = nb[fill]
    return out


def summary(prof):
    """Counts of the profiles by mode, and their points."""
    out = {}
    for lst in prof.values():
        for xy, _z, mode in lst:
            out[mode] = out.get(mode, 0) + 1
            out["points"] = out.get("points", 0) + len(xy)
    out["fids"] = len(prof)
    return out
