"""Step 8 of the 3D solve: the heights as the build reads them.

    profiles(network, samples, z) -> {fid: [(xy (k, 2), z (k,), mode)]}
    ribbons(network, samples, chains, z, grade, lean) -> [Strip]    the same heights as whole roads, for one surface (ribbons.Surface)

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
from dataclasses import dataclass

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


def road_of(fid):
    """The road a feature id is of: its own, or the one its lane section is cut from."""
    return str(fid).partition("~lanes")[0]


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
        ends_s = [float(x) for x in path.start[1:]] + [float(path.length)]
        for k, (i, forward) in enumerate(path.parts):
            line = net.lines[i]
            if len(line) < 2:
                continue
            a, b = float(path.start[k]), ends_s[k]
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


X, Y, S, Z, GRADE, LEAN, HALF = range(7)       # a Strip's columns


@dataclass
class Strip:
    """A stretch of one road as it was solved, over its bridges and through its tunnels: what a ribbons.Ribbon is made of.
    at (k, 7): each sample's place (m), its station from the first, the height, the grade along the road, the cross slope toward its left
    (m per m) and its lanes' half width. The solve's curve has its breakpoints at samples, so between two of them it is the one cubic
    with their heights and grades. parts [(feature id, mode, first sample)]: each to the next one's first; where the strip ends at a
    change of its parts, both. rank (km/h, half width, length): surfaces.order's, of the whole path."""
    at: np.ndarray
    parts: list
    rank: tuple

    def back(self):
        """The strip from its other end."""
        at = self.at[::-1].copy()
        at[:, S] = at[0, S] - at[:, S]
        at[:, [GRADE, LEAN]] *= -1.0
        return Strip(at, [(f, m, len(at) - 1 - e) for (f, m, _i), e in zip(self.parts[::-1], self.to()[::-1])], self.rank)

    def cut(self, a, b):
        """The strip from its sample a to its sample b, one that ends where its parts change with both of them."""
        at = self.at[a:b + 1].copy()
        at[:, S] -= at[0, S]
        return Strip(at, [(f, m, max(i - a, 0)) for (f, m, i), e in zip(self.parts, self.to()) if i <= b and e >= a], self.rank)

    def to(self):
        """Each part's last sample."""
        return [i for _f, _m, i in self.parts[1:]] + [len(self.at) - 1]

    def ways(self, end):
        """{(road, mode)} the strip is at its first sample (end 0) or its last (1): a road by the id its lane sections share."""
        return {(road_of(f), m) for (f, m, a), b in zip(self.parts, self.to()) if (b == len(self.at) - 1 if end else a == 0)}


def ribbons(network, samples, chains, z, grade, lean):
    """[Strip] of the roads' stretches with a height z (NaN: none), their grade and cross slope (all per sample, along each path);
    chains: the problem's, a path each."""
    out = []
    road = np.array([_network.family(m.kind) == "road" for m in network.members], bool)
    half = np.array([float(m.lane) for m in network.members])
    for p, c in enumerate(chains):
        sl = samples.of(p)
        s, member = samples.s[sl], samples.member[sl]
        on = np.flatnonzero(np.isfinite(z[sl]) & road[member])
        rank = float(np.max(c["kmh"], initial=0.0)), float(np.max(c["lane"], initial=0.0)), float(s[-1])
        for k in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1):
            if len(k) < 2:
                continue
            a, b = int(k[0]), int(k[-1])
            new = [i for i in range(max(a, 1), b + 1) if member[i] != member[i - 1]]
            first = member[a - 1] if a in new else member[a]        # (it starts where its road changes: what that comes from too)
            parts = [(fid_of(network.members[m]), MODE[network.members[m].kind], i)
                     for m, i in [(first, 0)] + [(member[i], i - a) for i in new] if road[m]]
            out.append(Strip(np.c_[samples.xy[sl][k], s[k] - s[a], z[sl][k], grade[sl][k], lean[sl][k], half[member[k]]], parts, rank))
    return out


def joined(strips, near=0.1):
    """The strips with those that go on into each other made one: a road solved in two askings ends in the one where it starts in the
    other (within near m). The same strips whichever was solved first, and whichever way each was read. Their parts are those with a length."""
    from scipy.spatial import cKDTree
    if not strips:
        return []
    ends = [(i, e) for i in range(len(strips)) for e in (0, 1)]
    xy = np.array([strips[i].at[-e, :2] for i, e in ends])
    way = np.array([(st.at[1 - 3 * e, :2] - st.at[-e, :2]) for i, e in ends for st in (strips[i],)])
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]             # (into the strip)
    is_ = [strips[i].ways(e) for i, e in ends]
    goes = {}
    pairs = [(float(np.hypot(*(xy[u] - xy[v]))), *sorted((u, v), key=lambda w: xy[w].tolist())) for u, v in cKDTree(xy).query_pairs(near)]
    for _d, u, v in sorted(pairs, key=lambda q: (q[0], xy[q[1]].tolist(), sorted(is_[q[1]] & is_[q[2]]))):      # (the nearest first)
        if u // 2 != v // 2 and u not in goes and v not in goes and is_[u] & is_[v] and float(way[u] @ way[v]) < -0.5:
            goes[u], goes[v] = v, u
    out, seen = [], set()
    # (from the ends that go on nowhere, then the rings; each road from the end of the lesser place)
    for u in sorted(range(len(ends)), key=lambda w: (w in goes, xy[w].tolist())):
        if u // 2 in seen:
            continue
        got = []
        while u is not None and u // 2 not in seen:
            seen.add(u // 2)
            got.append(strips[u // 2].back() if u % 2 else strips[u // 2])
            u = goes.get(u ^ 1)
        at, parts, n, m = [got[0].at[:1]], [], 0, 0.0
        for st in got:
            at.append(st.at[1:] + np.eye(7)[S] * m)
            for (f, mode, a), b in zip(st.parts, st.to()):
                if a < b and (not parts or (road_of(f), mode) != (road_of(parts[-1][0]), parts[-1][1])):
                    parts.append((f, mode, a + n))
            n, m = n + len(st.at) - 1, m + float(st.at[-1, S])
        out.append(Strip(np.concatenate(at), parts, tuple(max(v) for v in zip(*(st.rank for st in got)))))
    return out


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
        under = float(z[u]) - _gsh.structure_depth(net, int(samples.member[u]), int(samples.member[l]))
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
