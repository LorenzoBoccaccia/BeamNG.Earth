"""Step 4 of the 3D solve: the ground under every sample, read once and smoothed along its path.

    read(elev, samples) -> raw (N,)       the elevation at every sample, in one call (NaN filled along the path)
    under_decks(network, samples, raw)    a road's or a track's ground where a deck crosses over it, read beside the deck
    over_cuttings(network, samples, elev, raw, covered)   a road's or a track's ground over a tunnel, where the elevation reads its cutting
    over_tunnels(network, samples, elev, ground) -> over (N,)   the ground over each sample of a tunnel, inf elsewhere
    smooth(samples, raw) -> ground (N,)   each path's running median over MEDIAN_M, then a Gaussian of SIGMA_M

The median takes out what a road is not laid on (a wall, a tree, a car on the DEM: narrower than MEDIAN_M / 2), the
Gaussian the DEM's steps; the solve then lays each path to it at its laws, the cost of each metre off it the laws step's.
The smoothing is the road plans' own (grading._ground_line: median 12 m, sigma 6 m), per path, its ends kept (so paths
meeting at a fork read one height there).

elev(xy (k, 2)) -> z (k,): planner_elev(planner) is the build's (the planning frame's DEM, the bridges it holds under
mapped decks taken out)."""
import numpy as np

import grading as _grading

MEDIAN_M = 12.0
SIGMA_M = 6.0
FACE_M = 10.0               # m before a tunnel's mouth where the heightmap may read the hillside: of 109 mouths at 7 sites a quarter
                            # stand over 0.5 m above their approach's line at the mouth, 8 % of them 12 m out (#791)


def planner_elev(planner):
    """elev(xy) of a road planner: its elevation (with the decks taken out) at frame points."""
    def elev(xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if not len(xy):
            return np.zeros(0)
        la, lo, _ = planner.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
        return np.asarray(planner.elev(np.asarray(la, np.float64), np.asarray(lo, np.float64)), np.float64).ravel()
    return elev


def read(elev, samples):
    """The elevation at every sample (one call of elev); a sample with none takes its path's next ones' (linear), a
    path with none 0."""
    raw = np.asarray(elev(samples.xy), np.float64).ravel().copy()
    if raw.shape != (len(samples),):
        raise ValueError("elev gave %s heights for %d samples" % (raw.shape, len(samples)))
    bad = ~np.isfinite(raw)
    if bad.any():
        for p in range(len(samples.h)):
            sl = samples.of(p)
            z, ok = raw[sl], ~bad[sl]
            if ok.all():
                continue
            raw[sl] = np.interp(np.arange(len(z)), np.flatnonzero(ok), z[ok]) if ok.any() else 0.0
    return raw


def under_decks(network, samples, raw):
    """raw with the ground of every road and track on the ground (laws.EARTH_KINDS) capped where a deck or a rail deck
    of the network crosses over it, as the build's plan reads it (grading.deck_capped, UNDER_DECK_*: at most the
    straight line between its ground UNDER_DECK_SIDE_M past the deck's sides; never raised). The elevation can hold a
    short deck as ground (Assaku's Tartu mnt over Jarve tee, a 6 m hump in the road under it, #685): a road under a
    deck keeps its ground (AGENTS.md 3) and the deck yields to clear it (laws.yields), so the ground it keeps is the
    one beside the deck, not the deck. Read from the elevation, the street under a 20 m deck on its embankment kept the
    embankment's top and the deck rose 3.7 m to clear it (test_under_deck)."""
    from . import laws as _laws
    if not _grading.UNDER_DECK_ON or not len(samples):
        return raw
    decks = [(np.asarray(m.line, np.float64)[:, :2], float(m.half)) for m in network.members
             if m.kind in ("deck", "rail_deck") and len(m.line) >= 2]
    if not decks:
        return raw
    decks = _grading._Decks(decks)      # (their boxes and segments made once; deck_capped tests each road's boxes natively)
    earth = np.isin(np.array([m.kind for m in network.members], dtype=object), _laws.EARTH_KINDS)
    out = np.asarray(raw, np.float64).copy()
    for p in range(len(samples.h)):
        sl = samples.of(p)
        on = earth[samples.member[sl]]
        if sl.stop - sl.start < 2 or not on.any():
            continue
        z = out[sl].copy()
        capped = np.asarray(_grading.deck_capped(samples.xy[sl], z, decks), np.float64)
        out[sl] = np.where(on, np.minimum(capped, z), z)
    return out


BESIDE_M = (2.0, 5.0, 10.0, 15.0)   # m past a tunnel's edge, either side, where the ground over it is read, and along it: the
                            # cut slope over a mouth (1 in 2.5) rises the depth of a tube and its roof within the last


COVERED_REACH_M = 60.0      # m from a road's samples the tunnels Earth does not build are looked for (region.REACH_M)
NEAR_N = 16                 # places along a tunnel looked at in one go (over_cuttings: as many as keep to a few tunnels)


def over_cuttings(network, samples, elev, raw, covered=None):
    """raw with the ground of every road and track on the ground (laws.EARTH_KINDS) over a tunnel the map has under the ground
    (Member.under) raised to the ground beside the tunnel's cutting; never lowered. The elevation may read the cutting, its
    lid taken off: the streets over Vienna's S1 at Rautenweg read 153.8 m, the motorway's own floor, with 160.5 m on
    either side of it. A road on the ground keeps its ground (AGENTS.md 3), not the floor of the tunnel under it (#957).

    A sample is raised to the lower of two levels:
        across: the ground BESIDE_M's farthest past the tunnel on either side, square to it (tunnels less than that apart
            are one footprint);
        along: the road's own ground, the lower of its highest before and after the sample, over its samples in a row over
            tunnels and the next one at each end. Where that next one is not on the ground there is none: an approach to
            the road's own tunnel keeps its ground (AGENTS.md 1). Where the road ends, it is the roads' it joins there.
    So a slope a tunnel runs along or into is left as it is (0.3 m at most at Goeschenen), and no road is raised over
    what lies beside the tunnel.

    covered (covered.Covered): the tunnels Earth does not build, a river's or the subway's (#993). They are part of the footprint, and a road
    over one is raised as over a road's tunnel where the ground at the tunnel is its cutting (Covered.cutting)."""
    from scipy.spatial import cKDTree

    from . import covered as _covered
    from . import laws as _laws
    raw, members, at = np.asarray(raw, np.float64), network.members, network.at
    tube = np.array([m.kind == "tunnel" and bool(m.under) for m in members], bool)
    earth = np.isin(np.array([m.kind for m in members], dtype=object), _laws.EARTH_KINDS)
    over = [x[4].over() for x in samples.crossings + samples.volumes]
    pairs = sorted({(at[o[2]][0], at[o[0]][0]) for o in over if o is not None and earth[o[0]] and tube[o[2]]})
    if not pairs and covered is None:
        return raw
    lines = [np.asarray(members[i].line, np.float64)[:, :2] for i in np.flatnonzero(tube)]
    lines = [np.repeat(v, 2, axis=0) if len(v) < 2 else v for v in lines]
    seg, run = (np.concatenate([np.zeros((0, 2))] + v) for v in ([v[:-1] for v in lines], [np.diff(v, axis=0) for v in lines]))
    wide = np.repeat(np.array([float(members[i].half) for i in np.flatnonzero(tube)]), np.array([len(v) - 1 for v in lines], np.int64))
    long2 = np.maximum((run * run).sum(-1), 1e-12)
    least, most = np.minimum(seg, seg + run) - wide[:, None], np.maximum(seg, seg + run) + wide[:, None]
    far, steps = BESIDE_M[-1], np.arange(1.0, BESIDE_M[-1] + 0.5)

    def inside(pts):
        """Which of the points (k, 2) are in a tunnel's footprint."""
        near = np.flatnonzero((least <= pts.max(0)).all(1) & (most >= pts.min(0)).all(1))
        d = pts[:, None] - seg[near]
        t = np.clip((d * run[near]).sum(-1) / long2[near], 0.0, 1.0)
        got = (np.hypot(*(seg[near] + run[near] * t[..., None] - pts[:, None]).transpose(2, 0, 1)) <= wide[near]).any(1)
        return got if covered is None else got | covered.inside(pts)

    def past(c, side, edge):
        """(k,) m from each c along its side to BESIDE_M's farthest past the tunnels there, from the edge of c's own on."""
        edge, left = np.array(edge, np.float64), np.arange(len(c))
        while len(left):
            # (a few places in a row at a time: only the tunnels round them)
            hit = np.concatenate([inside((c[k, None] + (edge[k, None] + steps)[..., None] * side[k, None]).reshape(-1, 2)).reshape(len(k), -1)
                                  for k in np.split(left, range(NEAR_N, len(left), NEAR_N))])
            left, hit = left[hit.any(1)], hit[hit.any(1)]
            edge[left] += np.where(hit, steps, 0.0).max(1)
        return edge + far
    on, tube = earth[samples.member], tube[samples.member]
    half = np.array([float(m.half) for m in members])[samples.member]
    bank = np.full(len(samples), -np.inf)

    def over_line(i, xy, inner, h):
        """(i, their nearest point k of the line xy, m they are to its left, its left side (n, 2)) of the samples i over the line's points
        inner (h m between them): not past an end of it."""
        t = np.gradient(xy, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        side = np.c_[-t[:, 1], t[:, 0]]
        d, k = cKDTree(xy).query(samples.xy[i], k=2)        # (of two as near, the first along the line)
        k = np.where(d[:, 0] == d[:, 1], k.min(1), k[:, 0])
        d = samples.xy[i] - xy[k]
        ok = inner[k] & (np.abs((d * t[k]).sum(1)) <= h)
        return i[ok], k[ok], (d * side[k]).sum(1)[ok], side

    def raise_(i, k, u, side, xy, half, cutting=None):
        """The banks of the samples i, over the points k of a tunnel's line xy, u m to its left (over_line); where cutting (points, their
        banks) says so, if given."""
        i, k, u = (v[low[i]] for v in (i, k, u))
        q, back = np.unique(k, return_inverse=True)
        if not len(q):
            return
        lo, hi = -past(xy[q], -side[q], half[q]), past(xy[q], side[q], half[q])
        z = np.asarray(elev(np.concatenate([xy[q] + e[:, None] * side[q] for e in (lo, hi)])), np.float64).reshape(2, -1).min(0)
        near = (lo[back] < u) & (u < hi[back]) & np.isfinite(z[back])
        if cutting is not None and near.any():
            asked = np.unique(back[near])
            near &= np.isin(back, asked[cutting(q[asked], z[asked])])
        bank[i[near]] = np.maximum(bank[i[near]], z[back][near])
    joined = {}                 # ({a sample: the samples of the roads joining it})
    for pa, ia, pb, ib in samples.joins:
        m, n = (int(samples.off[p]) + i % int(samples.off[p + 1] - samples.off[p]) for p, i in ((pa, ia), (pb, ib)))
        joined.setdefault(m, []).append(n)
        joined.setdefault(n, []).append(m)

    def raised(bank):
        """raw raised to the lower of bank (-inf: not over a tunnel) and the road's own ground along it."""
        def end(i, inside, was):
            """The level beyond a row's end: the road's next sample i, or, i past the road, what joins its last (inside)."""
            if samples.off[p] <= i < samples.off[p + 1]:
                return raw[i] if on[i] else -np.inf
            return max((was[n] for n in joined.get(inside, ()) if on[n]), default=-np.inf)
        out, over = raw.copy(), bank > -np.inf
        while True:             # (a street that ends over the tunnel on another goes on at that one's: until none rises)
            was = out.copy()
            for p in np.unique(np.searchsorted(samples.off, np.flatnonzero(over), "right") - 1).tolist():
                sl = samples.of(p)
                rows = np.flatnonzero(np.diff(np.r_[False, over[sl], False])) + sl.start
                for i, j in zip(rows[::2].tolist(), rows[1::2].tolist()):
                    z = raw[i:j]
                    before = np.maximum(np.maximum.accumulate(z), end(i - 1, i, was))
                    after = np.maximum(np.maximum.accumulate(z[::-1])[::-1], end(j, j - 1, was))
                    out[i:j] = np.maximum(z, np.minimum(np.minimum(before, after), bank[i:j]))
            if np.array_equal(out, was):
                return out
    # (a sample its own road has nothing higher on both sides of is raised by no bank, nor does it part a row that is: not looked at)
    low = raised(np.where(on, np.inf, -np.inf)) > raw
    for b, a in pairs:
        sb, sa = samples.of(b), samples.of(a)
        xy, i = samples.xy[sb], np.flatnonzero(on[sa]) + sa.start
        if a == b or len(xy) < 2 or not len(i):
            continue
        i, k, u, side = over_line(i, xy, tube[sb], samples.h[b])
        raise_(i, k, u, side, xy, half[sb])
    for a in range(len(samples.h)) if covered is not None else ():
        i = np.flatnonzero(on[samples.of(a)]) + samples.of(a).start
        got = {}
        for id_, cell, n in covered.near(samples.xy[i], COVERED_REACH_M) if len(i) else ():
            v = cell.lines[n]
            j = i[((samples.xy[i] >= v.xy.min(0) - COVERED_REACH_M) & (samples.xy[i] <= v.xy.max(0) + COVERED_REACH_M)).all(1)]
            if len(j):
                got.setdefault(id_, []).append((cell, n, v, *over_line(j, v.xy, v.own, _covered.STEP_M)))
        for lines in got.values():      # (each sample's from the cell its nearest point is in; the road over the tunnel in any of them)
            if any((np.abs(u) <= v.half + half[j]).any() for _c, _n, v, j, _k, u, _s in lines):
                for cell, n, v, j, k, u, side in lines:
                    raise_(j, k, u, side, v.xy, np.full(len(v.xy), v.half),
                           lambda q, z: np.array([covered.cutting(cell, n, x, y) for x, y in zip(q.tolist(), z.tolist())], bool))
    return raised(bank)


def over_tunnels(network, samples, elev, ground):
    """(N,) the ground over each sample of a tunnel the map has under the ground (Member.under), inf elsewhere: what its
    roof stays under (laws.under_ground).

    It is the highest within BESIDE_M of the tube, on either side or along it. The heightmap over the
    line itself may read the tunnel's own cutting, its lid taken off (Vienna's Suedtiroler Platz: 5.5 m short over the line,
    0.8 m to spare beside it), and at a mouth in a hillside the ground has not risen yet."""
    over = np.full(len(samples), np.inf)
    on = np.array([m.kind == "tunnel" and m.under for m in network.members], bool)[samples.member]
    if not on.any():
        return over
    half = np.array([float(m.half) for m in network.members])[samples.member]
    for p in range(len(samples.h)):
        sl = samples.of(p)
        i = np.flatnonzero(on[sl])
        if not len(i):
            continue
        xy, s = samples.xy[sl], samples.s[sl]
        t = np.gradient(xy, axis=0) if len(xy) > 1 else np.zeros((1, 2))
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        side = np.c_[-t[:, 1], t[:, 0]][i]
        at = np.concatenate([xy[i] + sign * (half[sl][i] + d)[:, None] * side for sign in (-1.0, 1.0) for d in BESIDE_M])
        z = np.nanmax(np.vstack([np.asarray(elev(at), np.float64).reshape(-1, len(i)), ground[sl][i]]), axis=0)
        for run in np.split(np.arange(len(i)), np.flatnonzero(np.diff(i) > 1) + 1):
            sr = s[i[run]]
            a, b = np.searchsorted(sr, sr - BESIDE_M[-1] - 1e-9), np.searchsorted(sr, sr + BESIDE_M[-1] + 1e-9)
            over[sl.start + i[run]] = [z[run][j:k].max() for j, k in zip(a.tolist(), b.tolist())]
    return over


def smooth(samples, raw, off=None, median_m=MEDIAN_M, sigma_m=SIGMA_M):
    """Each path's raw ground, its running median over median_m, then a Gaussian of sigma_m (paths of fewer than 5
    samples as they are). off (N,) bool: the samples not on their ground (in a tunnel). A road's ground is smoothed with
    its own alone, straight on over them; within FACE_M of them it is no higher than that line from farther out (AGENTS.md
    1: the approach's line, not the hillside the portal is cut into)."""
    raw = np.asarray(raw, np.float64)
    out = raw.copy()

    def smoothed(v, h):
        return _grading.smooth_profile(_grading.median_profile(v, h, median_m), h, sigma_m)
    for p, h in enumerate(samples.h):
        sl = samples.of(p)
        if sl.stop - sl.start >= 5 and h > 0:
            out[sl] = smoothed(raw[sl], h)
            on = np.zeros(0, bool) if off is None else ~off[sl]
            if on.any() and not on.all():
                s, z = samples.s[sl], raw[sl]
                edge = np.flatnonzero(on[1:] != on[:-1])
                mouth = np.where(on[edge], s[edge], s[edge + 1])
                far = on & (np.abs(s[:, None] - mouth).min(1) > FACE_M)
                if far.any():
                    z = np.where(on & ~far, np.minimum(z, np.interp(s, s[far], z[far])), z)
                out[sl] = np.where(on, smoothed(np.interp(s, s[on], z[on]), h), out[sl])
    return out
