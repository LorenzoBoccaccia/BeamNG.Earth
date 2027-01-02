"""Step 9 of the 3D solve: the solve in the build, what _Planner._shape_region gives a map cell.

    cell_profiles(planner, home) -> {fid: [(xy, z, mode, narrow[, deck, on])]}  a cell's heights (outputs' form), and what
                                                                    its sides are narrowed by (shoulders)
    solved(planner, cells) -> [Part]                            what has been solved, the cells' roads in it
    solved_at(planner, pts) -> [Part]                           what has been solved, the roads at the points in it
    ribbons(planner, home) -> [outputs.Strip]                   the map cell's own pieces of its roads, each with its whole curve

A cell's roads are solved with every junction they are in or run between (junctions), each junction whole and once a run. The
tiles of the map read are the cell's and then those these junctions and the roads between them run into, until they are
inside what is read (_solve, _needs). What is solved is kept as a Part; a cell asked for later takes the roads in it as they are
(junctions' given heights) and solves the rest. Where a height is known it is one height: every reader's is read off the
same pieces.

A cell's heights: its members (over the cell and CELL_PAD_M round it) as pieces (outputs.pieces of its own sampling),
each point's height read off the solved piece of the same feature and mode running the same way (DIR_COS) within NEAR_M.
Each piece then has what each side's band is narrowed by (narrow (k, 2): left, right of its own direction), the band less
what fits there at those heights (shoulders.narrowing, #161)."""
from dataclasses import dataclass, field
import hashlib
import itertools
import logging
import threading
import time

import numpy as np

import cornerspeed as _corner
import gradeshapes as _gsh
import linenet as _linenet
import mapcells
from . import decks, ground, junctions, landings, laws, layers, network, outputs, problem, samples, shoulders

log = logging.getLogger("earthd.grading")

CELL_PAD_M = 150.0          # m round a cell whose members are its pieces (a plan reaches past its cell's edge)
REACH_M = 60.0              # m from a road within which another can be tied to it (two carriageways and a wall's room)
NEAR_M = 3.0                # m: a solved piece this near a point gives its height there (grading.SHAPES_NEAR_M)
END_M = 0.1                 # m: a sample this near the end a junction solved left its road with is that end (Part.ends)
POINT_M = 1.0e-6            # m: a point this near one a solved piece has is that one
DIR_COS = 0.5               # ... running within 60 deg of the point's line (a road over itself is not its own height)
TILE_BITS = 3               # a map cell is read in 2^TILE_BITS tiles a side (150 to 300 m): the roads prepared are those over a tile read
SLOW_S = 60.0               # s: a cell's solve this long is logged as a warning, its stacks dumped while it still runs


@dataclass
class Part:
    """What one asking had solved: asked {what was asked (_ask's key): None, or why it has no answer}; prof {(fid, mode): (a (m, 2),
    b (m, 2), za (m,), zb (m,))} the segments of its pieces; seconds; diagnostics; decks [(fid, xy_a, xy_b)] the roads on
    the ground it makes decks over the tubes under them (decks.find)."""
    asked: dict
    prof: dict
    seconds: float
    diagnostics: dict
    decks: list = ()
    leans: dict = field(default_factory=dict)       # {(fid, mode): (a, b, va (m, 3), vb (m, 3))}: the cross slope of the roads on the
                                                    # ground at their segments' ends (m per m toward the left), and the way of the line (2)
    ends: dict = field(default_factory=dict)        # {(fid, mode): (k, 7)}: x, y, the way of the line (2), and the height, the grade along
                                                    # it and the cross slope toward its left a junction solved leaves the road with there
    strips: list = field(default_factory=list)      # [outputs.Strip]: the roads' stretches solved, with their grades
    index: dict = field(default_factory=dict, repr=False, compare=False)     # (fid, mode): _Segments, made once (z_at)


class _Parts:
    """A planner's parts: in the order they were solved (the shared cache's, plancache.part_*), and what was asked."""

    def __init__(self):
        self.lock, self.parts, self.asked = threading.RLock(), [], {}
        self.tested = {}                    # (junctions.Junctions.tested)
        self.area = None                    # (_posed's last: the next asking is mostly round the same roads)

    def add(self, part):
        self.parts.append(part)
        self.asked.update(part.asked)


def touches(line, lo, hi):
    """Whether a segment of line (k, 2) has its box over the box lo..hi."""
    line = np.asarray(line, np.float64)[:, :2]
    if len(line) == 1:
        return bool(((line[0] >= lo) & (line[0] <= hi)).all())
    a, b = line[:-1], line[1:]
    return bool(((np.minimum(a, b) <= hi) & (np.maximum(a, b) >= lo)).all(1).any())


def members_in(planner, lo, hi):
    """The members over the box lo..hi (frame m): the map cells' there, each key's longest line (ix.s1_paths.load), those
    with a segment over the box, a road's lane sections in place of its unsplit copy (gradeshapes.one_road)."""
    from ix import s1_paths
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    byk, loaded = {}, set()
    s1_paths.load(planner, lo, hi, byk, loaded)
    return _gsh.one_road([byk[q] for q in sorted(byk, key=str) if touches(byk[q].line, lo, hi)])


def _segments(pcs_prof):
    """{(fid, mode): (a, b, za, zb)} of {fid: [(xy, z, mode)]}, the segments of the finite points only (z (k,), or
    (k, n): a value of n per point, a cross slope's)."""
    acc = {}
    for fid, lst in pcs_prof.items():
        for xy, z, mode in lst:
            ok = np.isfinite(z) if z.ndim == 1 else np.isfinite(z).all(1)
            seg = ok[:-1] & ok[1:]
            if not seg.any():
                continue
            k = np.flatnonzero(seg)
            acc.setdefault((fid, mode), []).append((xy[k], xy[k + 1], z[k], z[k + 1]))
    return {key: tuple(np.concatenate(c) for c in zip(*v)) for key, v in acc.items()}


def _leans(net, sm, z, lean):
    """Part.leans of the cross slopes lean (N,) (toward each path's left) where z has a height: each kept as it is, with the
    way its path runs there."""
    tan = np.concatenate([_tangents(sm.xy[sm.of(p)]) for p in range(len(net.paths))])
    cols = [outputs.pieces(net, sm, np.where(np.isfinite(z), v, np.nan)) for v in (lean, tan[:, 0], tan[:, 1])]
    got = {}
    for (i, xy, v), (_i, _xy, tx), (_j, _yx, ty) in zip(*cols):
        m = net.members[i]
        if m.kind == "ground":
            got.setdefault(outputs.fid_of(m), []).append((xy, np.c_[v, tx, ty], outputs.MODE[m.kind]))
    return _segments(got)


def _cuts(planner, sm):
    """(N,) bool: the samples where a road goes from one quarter of a map cell into another (about 1 km), on the side of the
    lower one: junctions cuts a road there that meets nothing near it. The same whichever way the road runs and however
    much of the map is read."""
    out = np.zeros(len(sm), bool)
    if not len(sm):
        return out
    z, up = mapcells.ZOOM + TILE_BITS, TILE_BITS - 1
    at = _tiles(planner, sm.xy)
    at = (at >> z >> up << z) + ((at & ((1 << z) - 1)) >> up)
    v = np.flatnonzero(at[1:] != at[:-1])
    v = v[~np.isin(v + 1, np.asarray(sm.off))]
    out[np.where(at[v] < at[v + 1], v, v + 1)] = True
    return out


def _ends(net, sm, js):
    """Part.ends of the junctions js solved: each under the features the road is there."""
    got, last = {}, np.asarray(sm.off[1:], np.int64) - 1
    for (q, end), left in js.ends.items():
        p, a, b = js.cores[q]
        o = int(js.off[p])
        i = b if end else a
        row = np.r_[sm.xy[o + i], _tangents(sm.xy[sm.of(p)])[i], left]
        for m in {int(sm.member[v]) for v in range(max(o + i - 1, o), min(o + i + 1, int(last[p])) + 1)}:
            got.setdefault((outputs.fid_of(net.members[m]), outputs.MODE[net.members[m].kind]), []).append(row)
    return {k: np.array(v) for k, v in got.items()}


def lean_at(planner, homes, fid, xy):
    """(k,) the cross slope (m per m toward its left) of road fid's line xy (k, 2) as solved in the map cells homes; NaN where
    no part has it."""
    return _lean(solved(planner, homes), fid, np.asarray(xy, np.float64)[:, :2])


def _lean(parts, fid, xy, tan=None):
    """lean_at, of the parts; tan (k, 2): heights'."""
    tan = _tangents(xy) if tan is None else tan
    out = _nearest(parts, "leans", fid, outputs.MODE["ground"], xy, tan, np.full((len(xy), 3), np.nan))
    return out[:, 0] * np.sign((out[:, 1:] * tan).sum(1))


def shore(planner, net, sm, g):
    """(N,) bool: the samples of lines on the ground that lie by the sea (seatiles.near_sea, the sea read as the sea
    tiles read it: the planner's water, seacarve.SeaCarver.water), of those whose ground is under the sea's surface
    plus seatiles.LOW_ROAD_RAW_M (the points seatiles looks at); None where the planner reads no water."""
    water = getattr(planner, "water", None)
    if water is None or not len(sm):
        return None
    import seacarve
    import seatiles
    kind = np.array([m.kind for m in net.members], dtype=object)[sm.member]
    look = np.flatnonzero(np.isin(kind, laws.EARTH_KINDS)
                          & (np.asarray(g, np.float64) < seatiles.SEA_E + seatiles.LOW_ROAD_RAW_M))
    out = np.zeros(len(sm), bool)
    if len(look):
        out[look] = seatiles.near_sea(planner.frame, sm.xy[look], lambda la, lo: seacarve.sea_of(*water(la, lo)))
    return out


def _tiles(planner, xy):
    """(k,) int64: the tile each of the points xy (k, 2) is in, as x * 2^(ZOOM + TILE_BITS) + y; its map cell's CellKey is
    _cell_of's."""
    la, lo, _ = planner.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
    x, y = mapcells.cells_xy(la, lo, mapcells.ZOOM + TILE_BITS)
    return (np.asarray(x, np.int64) << (mapcells.ZOOM + TILE_BITS)) + np.asarray(y, np.int64)


def _cell_of(tile):
    z = mapcells.ZOOM + TILE_BITS
    return mapcells.CellKey(mapcells.ZOOM, int(tile) >> z >> TILE_BITS, (int(tile) & ((1 << z) - 1)) >> TILE_BITS)


def _tiles_round(planner, xy, reach):
    """{tile}: those within reach (m, one or one a point) of the points xy (k, 2) along the frame's axes."""
    out = set()
    reach = np.broadcast_to(np.asarray(reach, np.float64), (len(xy),))
    for m in np.unique(reach):
        n = int(np.ceil(m / REACH_M))
        side = np.arange(-n, n + 1) * (m / n)               # (a tile is wider than REACH_M: none between two of these)
        q = xy[reach == m][:, None] + np.array([(a, b) for a in side for b in side])
        out.update(np.unique(_tiles(planner, q.reshape(-1, 2))).tolist())
    return out


def _spread(tiles, n, cells):
    """The tiles of the map cells that are n or fewer from one of tiles along both axes."""
    from scipy.spatial import cKDTree
    z, side = mapcells.ZOOM + TILE_BITS, np.arange(1 << TILE_BITS)
    at = np.fromiter(tiles, np.int64, len(tiles))
    x, y = (np.array([v for v in c], np.int64)[:, None, None] << TILE_BITS for c in zip(*((c.x, c.y) for c in cells)))
    x, y = (np.broadcast_to(v, (len(cells), len(side), len(side))).ravel() for v in (x + side[:, None], y + side))
    near = cKDTree(np.c_[at >> z, at & ((1 << z) - 1)]).query(np.c_[x, y], p=np.inf, distance_upper_bound=n + 0.5)[0]
    return set(((x << z) + y)[np.isfinite(near)].tolist())


def _members(planner, tiles):
    """The members over the tiles (_tiles'): each key's longest line in their map cells, a road's lane sections in place of
    its unsplit copy (gradeshapes.one_road). A road with a part over them is there whole: its sections are one line in the
    network (one_way), as wide and as fast as the longest of them, which is another with only some of them read (#999). What of it
    is not over them is left out there (network.build's box)."""
    byk = {}
    for c in sorted({_cell_of(x) for x in tiles}):
        for m in planner._shape_members(c):
            old = byk.get(m.key)
            if old is None or len(m.line) > len(old.line):
                byk[m.key] = m
    ms = _gsh.one_road([byk[k] for k in sorted(byk, key=str)])
    if not ms:
        return ms
    pts = [_along(m.line, REACH_M / 4) for m in ms]
    on = np.isin(_tiles(planner, np.concatenate(pts)), np.fromiter(tiles, np.int64, len(tiles)))
    at = np.cumsum([0] + [len(q) for q in pts])
    ways = {_gsh.way_of(m) for m, a, b in zip(ms, at, at[1:]) if on[a:b].any()}
    return [m for m in ms if _gsh.way_of(m) in ways]


def _needs(net, sm, ask):
    """(points (k, 2), m round each (k,)): what the samples ask (N,) read of the map: REACH_M round them; round a track what
    says whether it is in a city (laws.URBAN_R_M); and round their roads on past them, as far as a corner slows a car from
    (cornerspeed.SLOW_M)."""
    rail = np.array([network.family(m.kind) == "rail" for m in net.members], bool)[sm.member]
    near = np.zeros(len(sm), bool)
    for p in range(len(net.paths)):
        sl = sm.of(p)
        on = ask[sl]
        if on.any() and not on.all():
            s = sm.s[sl]
            k = np.searchsorted(s[on], s)
            at = s[on]
            near[sl] = np.minimum(np.abs(s - at[np.maximum(k - 1, 0)]), np.abs(at[np.minimum(k, len(at) - 1)] - s)) <= _corner.SLOW_M
    near = (near | ask) & (ask | ~rail)
    return sm.xy[near], np.where(rail[near], laws.URBAN_R_M, REACH_M)


def _along(line, step):
    """Points of line (k, 2) at most step apart, its own among them."""
    line = np.asarray(line, np.float64)[:, :2]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    at = np.unique(np.r_[s, np.arange(0.0, s[-1], step)])
    return np.c_[np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])]


def _posed(planner, read):
    """(read, network, samples, problem): the roads over the tiles read, posed."""
    area = np.array(sorted(read), np.int64)
    net = network.build(_members(planner, read), _linenet.Network(), lambda q: np.isin(_tiles(planner, q), area))
    elev = ground.planner_elev(planner)
    laws.racks(net, elev)
    sm = samples.sample(net, layers.order(net))
    off = np.array([m.kind == "tunnel" for m in net.members], bool)[sm.member]
    g = ground.smooth(sm, ground.under_decks(net, sm, ground.read(elev, sm)), off)
    lw = laws.lay(net, sm, g, shore(planner, net, sm, g), ground.over_tunnels(net, sm, elev, g))
    pr = problem.pose(net, sm, lw, landings.of_planner(planner))
    return read, net, sm, pr


def _solve(planner, key, pts, got):
    """The Part of the roads at the points pts (k, 2), of those that got's parts do not hold, each junction whole; key: what
    is asked, pts' name."""
    from scipy.spatial import cKDTree
    t0 = time.perf_counter()
    tree = cKDTree(pts)
    read = _tiles_round(planner, pts, REACH_M)
    if got.area is not None and read <= got.area[0]:
        read = got.area[0]
    rounds, posing = [], 0.0            # (the samples of each posing, and their seconds)
    while True:
        posed = got.area
        if posed is None or posed[0] != read:
            t = time.perf_counter()
            got.area, posed = None, _posed(planner, read)
            rounds.append(len(posed[2]))
            posing += time.perf_counter() - t
        _read, net, sm, pr = posed
        want = np.isfinite(tree.query(sm.xy, distance_upper_bound=NEAR_M)[0])
        known = (*_given(net, sm, got.parts), _cuts(planner, sm))
        js = junctions.Junctions(net, sm, pr, *known, tested=got.tested)
        beyond = lambda out: _tiles_round(planner, *_needs(net, sm, out)) - read
        more = beyond(js.extent(want))
        if not more:                    # (the junctions next to those asked for are read: which of them are one)
            more = beyond(js.settle(lambda out: not beyond(out)))
        if not more:
            got.area = posed
            break
        # (twice as far each round, a road of many km in few; another map cell only where a road asks for it)
        cells = {_cell_of(x) for x in read | more}
        read = read | more | _spread(more, 2 ** max(len(rounds) - 1, 0) - 1, sorted(cells))
    z = js.place()
    new = np.isfinite(z)
    asked = {key: None}
    for at, why in js.failed:
        if want[at].any():
            asked[key] = "%s: %s" % (where(planner, pts), why)
    prof = outputs.profiles(net, sm, z)
    dk = []
    if new.any():
        for fid, lst in outputs.ceilings(net, sm, pr, z).items():
            prof.setdefault(fid, []).extend(lst)
        dk = decks.find(net, sm, pr, z)
    diag = {"members": len(net.members), "samples": len(sm), "solved": int(new.sum()), "given": int(np.isfinite(known[0]).sum()),
            "cells": len({_cell_of(x) for x in read}), "tiles": len(read), "reads": len(rounds), "rounds": rounds, "posing": posing, "junctions": len(js.log), "largest": max([d["samples"] for d in js.log], default=0),
            "connectors": len(js.links), "past": js.past, "gave": js.gave, "parted": js.parted, "joined": max(js.joined, default=0.0),
            "joins": len(js.joined)}
    return Part(asked, _segments(prof), time.perf_counter() - t0, diag, dk, _leans(net, sm, z, js.lean), _ends(net, sm, js),
                outputs.ribbons(net, sm, pr.chains, z, js.slope, js.lean))


def _known(planner, pts, parts):
    """Whether the parts have the heights of every road within NEAR_M of the points pts."""
    from scipy.spatial import cKDTree
    if not len(pts):
        return True
    tree = cKDTree(pts)
    for m in network.solved(_members(planner, set(_tiles(planner, pts).tolist()))):
        q = _along(m.line, NEAR_M)
        near = np.isfinite(tree.query(q, distance_upper_bound=NEAR_M)[0])
        # (read along its whole line: a single point near has no direction to be read by)
        if near.any() and np.isnan(heights(parts, outputs.fid_of(m), outputs.MODE[m.kind], q)[near]).any():
            return False
    return True


def _given(net, sm, parts):
    """(N,) x 3: the samples' heights in the parts, their cross slopes (toward their paths' left), and their grades where a
    junction solved leaves its road (Part.ends); NaN where none has one. A height with none next to it is in no segment of
    a part: a junction's one sample on a road was lost, and the road's connector had no end to start from."""
    out, lean, grade = (np.full(len(sm), np.nan) for _ in range(3))
    ends = {}
    for part in parts:
        for (f, mode), rows in part.ends.items():
            ends.setdefault((str(f).partition("~lanes")[0], mode), []).append(rows)
    ends = {k: np.concatenate(v) for k, v in ends.items()}
    tan = np.concatenate([_tangents(sm.xy[sm.of(p)]) for p in range(len(net.paths))]) if parts and len(sm) else None
    have = {(str(f).partition("~lanes")[0], mode) for part in parts for f, mode in part.prof}
    for i, m in enumerate(net.members):
        fid, mode = outputs.fid_of(m), outputs.MODE[m.kind]
        if (fid.partition("~lanes")[0], mode) in have:
            at = np.flatnonzero(sm.member == i)
            if len(at):
                way = tan[at] if len(at) == 1 else None         # (one sample has no line of its own: its road's)
                out[at] = heights(parts, fid, mode, sm.xy[at], way)
                if m.kind == "ground":
                    lean[at] = _lean(parts, fid, sm.xy[at], way)
        for v in np.flatnonzero(sm.member == i) if (e := ends.get((fid.partition("~lanes")[0], mode))) is not None else ():
            cos = e[:, 2:4] @ tan[v]
            d = np.where(np.abs(cos) >= DIR_COS, np.hypot(*(e[:, :2] - sm.xy[v]).T), np.inf)
            k = int(d.argmin())
            if d[k] <= END_M:
                way = np.sign(cos[k])
                out[v], grade[v], lean[v] = e[k, 4], way * e[k, 5], way * e[k, 6]
    return out, lean, grade


def where(planner, pts):
    """The points pts (k, 2) as a NotSolved names them: their region and their middle (lat, lon)."""
    c = 0.5 * (pts.min(0) + pts.max(0))
    la, lo, _ = planner.frame.enu_to_geodetic(c[:1], c[1:], 0.0)
    return "the roads round %.5f, %.5f of region (%d, %d)" % (float(np.ravel(la)[0]), float(np.ravel(lo)[0]),
                                                              int(planner.region[0]), int(planner.region[1]))


def solved(planner, cells):
    """The planner's Parts, every road of the map cells in them. NotSolved, its message naming the place and what
    contradicts, for a cell with a road that has no answer."""
    def points(home):
        lo, hi = cell_box(planner, home)
        ms = members_in(planner, lo - CELL_PAD_M, hi + CELL_PAD_M)
        return np.concatenate([_along(m.line, NEAR_M) for m in ms]) if ms else np.zeros((0, 2))
    got = None
    for home in cells:
        got = _ask(planner, str(home), lambda home=home: points(home))
    return got or []


def ribbons(planner, home):
    """[outputs.Strip] the map cell home's own pieces of its roads, solved if they are not yet: every step of a road, from one of its
    samples to the next, is the cell's its middle is in, whatever was solved before. Two cells' pieces of a road meet at a sample
    (outputs.joined makes them one)."""
    home = home if isinstance(home, mapcells.CellKey) else mapcells.parse(str(home))
    lo, hi = cell_box(planner, home)
    out = []
    for st in (st for part in solved(planner, [home]) for st in part.strips if touches(st.at, lo, hi)):
        tile = _tiles(planner, 0.5 * (st.at[1:, :2] + st.at[:-1, :2]))
        there, which = np.unique(tile, return_inverse=True)
        on = np.flatnonzero(np.array([_cell_of(t) == home for t in there])[which.ravel()])
        for k in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if len(on) else ():
            out.append(st.cut(int(k[0]), int(k[-1]) + 1))
    # (a road solved in two askings may change from the one to the other inside the cell)
    out = [st if st.at[0].tolist() <= st.at[-1].tolist() else st.back() for st in outputs.joined(out)]
    return sorted(out, key=lambda st: (st.at[0].tolist(), st.at[-1].tolist(), st.parts))


def solved_at(planner, pts):
    """The planner's Parts, the roads within NEAR_M of the points pts (n, 2) in them; NotSolved as solved."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return _ask(planner, "at " + hashlib.blake2b(np.round(pts, 1).tobytes(), digest_size=16).hexdigest(), lambda: pts)


def _ask(planner, key, points):
    """The planner's Parts with what is asked (key; points() its points) in them. Solved here if it is not yet, by one
    thread of one process of the run at a time (plancache.part_claim; without a shared cache, of this process), the others
    waiting for it."""
    from .solve import NotSolved
    with planner.lock:
        got = planner.__dict__.setdefault("_grade3d_parts", _Parts())
    with got.lock:
        if key not in got.asked:
            _claimed(planner, key, points, got)
        if got.asked[key] is not None:
            raise NotSolved(got.asked[key])
        return list(got.parts)


def _claimed(planner, key, points, got):
    import roads as _roads
    import stackdump
    import xproc
    xproc.check_cancel()        # (what a place a teleport left asks is not solved for it: given up before it is claimed)
    shared = planner.shared
    tag = None if shared is None else "%d_%d" % tuple(planner.region)

    def ready():                # (what the other processes have solved since)
        while (part := shared.part_load(tag, len(got.parts))) is not None:
            got.add(part)
        return True if key in got.asked else None
    done, mine = shared.part_claim(tag, ready) if shared is not None else (None, False)
    if done:
        return
    try:
        with _roads.map_only():         # (the decks it finds are the build's, never its own input)
            pts = points()
            if _known(planner, pts, got.parts):
                got.asked[key] = None
                return
            at = where(planner, pts) if len(pts) else "no roads"
            watch = stackdump.watch(SLOW_S, "3D solve of %s (%s) still running after %.0f s" % (at, key, SLOW_S))
            try:
                part = _solve(planner, key, pts, got)
            except Exception as e:
                log.error("grading: 3D solve of %s (%s): %s: %s", at, key, type(e).__name__, e)
                raise
            finally:
                watch.cancel()
        d = part.diagnostics
        log.log(logging.WARNING if part.seconds > SLOW_S else logging.INFO,
                "grading: 3D solve of %s (%s): %.1f s, %s junctions (the largest of %s samples), %s of %s samples solved, %s "
                "known, %s cells read, posed in %s rounds of %s samples in %.1f s, %d decks", at, key, part.seconds, d.get("junctions"), d.get("largest"),
                d.get("solved"), d.get("samples"), d.get("given"), d.get("cells"), d.get("reads"),
                "+".join(map(str, d.get("rounds", ()))) or "no", d.get("posing", 0.0), len(part.decks))
        if part.asked[key] is not None:
            log.error("grading: 3D solve: %s", part.asked[key])
        if mine and not shared.part_store(tag, len(got.parts), part):
            log.warning("grading: 3D solve of %s (%s) not written to the shared cache: the run's other processes solve it "
                        "again", at, key)
        got.add(part)
    finally:
        if mine:
            shared.part_release(tag)


class _Segments:
    """A part's piece of one feature and mode, indexed once (z_at): its segments a (m, 2), ab, za, zb (m,), each one's
    direction, and a tree of their midpoints. Searched within NEAR_M plus the longest half segment of their midpoints, a
    point meets only the segments that can lie within NEAR_M of it (a cell's every point against every segment of its road:
    12.8 million distances for one cell at Compiègne, #206)."""

    def __init__(self, a, b, za, zb):
        from scipy.spatial import cKDTree
        self.a, self.za, self.zb = a, za, zb
        self.ab = b - a
        self.L2 = np.maximum((self.ab * self.ab).sum(1), 1e-12)
        self.u = self.ab / np.sqrt(self.L2)[:, None]
        self.tree = cKDTree(0.5 * (a + b))
        self.r = NEAR_M + 0.5 * float(np.sqrt(self.L2).max())


def _segments_of(part, key, store="prof"):
    got = part.index.get((store,) + key)
    if got is None:
        got = part.index.setdefault((store,) + key, _Segments(*getattr(part, store)[key]))
    return got


def z_at(part, fid, mode, pts, tan):
    """The height of a part's piece of road fid's (mode) at the points pts (n, 2) whose line runs along tan (n, 2):
    its segment nearest each within NEAR_M running the same way (of those as near, the first; fid's own id first);
    NaN where none is. The road's family, as the build reads it (grading._shape_pick): a part keeps whichever copy
    one_road kept of the cells it read, the road's lane section "<road>~lanes<a>-<b>" or the road itself, and a cell's
    region another where it reads other cells. Read by its own id alone, the A25's ground west of its viaduct at Popoli had
    no height in the cell, and the cell's plans could not be made (SolveMissing)."""
    return _value_at(part, "prof", fid, mode, pts, tan, np.full(len(pts), np.nan))[0]


def _value_at(part, store, fid, mode, pts, tan, out):
    """(out, how far the piece read is, inf where none is): z_at's reading of a part's store ("prof": heights, "leans": cross
    slopes) into out, where it gives one."""
    have = getattr(part, store)
    road = str(fid).partition("~lanes")[0]
    keys = sorted((k for k in have if k[1] == mode and str(k[0]).partition("~lanes")[0] == road),
                  key=lambda k: (k[0] != fid, str(k[0])))
    best = np.full(len(pts), np.inf)
    if not keys or not len(pts):
        return out, best
    for key in keys:
        v, d = _z_near(_segments_of(part, key, store), pts, tan)
        take = d < best
        out[take], best[take] = v[take], d[take]
    return out, best


def _z_near(sg, pts, tan):
    """(value, d) of z_at on one piece's segments sg: per point the value (a height, or a cross slope (2,)) on its nearest
    segment within NEAR_M running its way and that distance; NaN and inf where none is."""
    z_out, d_out = np.full((len(pts),) + sg.za.shape[1:], np.nan), np.full(len(pts), np.inf)
    near = sg.tree.query_ball_point(pts, sg.r)
    cnt = np.fromiter(map(len, near), np.int64, len(near))
    if not cnt.any():
        return z_out, d_out
    qi = np.repeat(np.arange(len(pts)), cnt)
    j = np.fromiter(itertools.chain.from_iterable(near), np.int64, int(cnt.sum()))
    q, a, ab = pts[qi], sg.a[j], sg.ab[j]
    t = np.clip(((q - a) * ab).sum(1) / sg.L2[j], 0.0, 1.0)
    # (a point the piece has: its own value, to the last bit, whichever segment it is read off)
    t = np.where(t * t * sg.L2[j] < POINT_M ** 2, 0.0, np.where((1.0 - t) ** 2 * sg.L2[j] < POINT_M ** 2, 1.0, t))
    d = np.hypot(*(a + t[:, None] * ab - q).T)
    ok = (np.abs((tan[qi] * sg.u[j]).sum(1)) >= DIR_COS) & (d <= NEAR_M)
    qi, j, t, d = qi[ok], j[ok], t[ok], d[ok]
    if not len(qi):
        return z_out, d_out
    order = np.lexsort((j, d, qi))
    first = order[np.r_[True, qi[order][1:] != qi[order][:-1]]]
    jj = j[first]
    tt = t[first] if sg.za.ndim == 1 else t[first][:, None]
    z_out[qi[first]] = (1.0 - tt) * sg.za[jj] + tt * sg.zb[jj]
    d_out[qi[first]] = d[first]
    return z_out, d_out


def _tangents(xy):
    if len(xy) < 2:
        return np.zeros_like(xy)
    d = np.gradient(xy, axis=0)
    n = np.hypot(*d.T)
    return d / np.where(n > 0, n, 1.0)[:, None]


def decks_at(planner, fid, pts):
    """[(xy_a, xy_b)] of road fid's decks (decks.find) at the points pts (n, 2: where it crosses a tube), solved there if they
    are not yet."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if not len(pts):
        return []
    return [(a, b) for part in solved_at(planner, pts) for f, a, b in part.decks if _gsh.road_name(f) == _gsh.road_name(fid)]


def heights(parts, fid, mode, xy, tan=None):
    """z (k,) of a road's points xy (k, 2) of feature fid and mode, read off the parts' pieces of it (z_at); NaN where none
    has one there. tan (k, 2): the way the road runs at them, where that is not the points' own line's."""
    xy = np.asarray(xy, np.float64)
    return _nearest(parts, "prof", fid, mode, xy, _tangents(xy) if tan is None else tan, np.full(len(xy), np.nan))


def _nearest(parts, store, fid, mode, xy, tan, out):
    """_value_at of the part whose piece is nearest each point, the earlier of two as near. A piece gives its end's value NEAR_M
    past its end: read off the first part alone, the road from one part's end into the next's stood level there and then stepped
    (Popoli's primary by a junction solved before its connector, 0.29 m)."""
    best = np.full(len(xy), np.inf)
    for part in parts:
        on = np.flatnonzero(best > 1e-6)
        if not len(on):
            break
        v, d = _value_at(part, store, fid, mode, xy[on], tan[on], np.full((len(on),) + out.shape[1:], np.nan))
        take = d < best[on] - 1e-6
        out[on[take]], best[on[take]] = v[take], d[take]
    return out


def cell_box(planner, home):
    """(lo, hi) of map cell home in the planner's frame."""
    w, s, e, n = (home if isinstance(home, mapcells.CellKey) else mapcells.parse(str(home))).bounds()
    x, y, _ = planner.frame.geodetic_to_enu(np.array([s, s, n, n], np.float64), np.array([w, e, w, e], np.float64), 0.0)
    xy = np.stack([np.asarray(x, np.float64), np.asarray(y, np.float64)], axis=1)
    return xy.min(0), xy.max(0)


DECK_ON_LINE_M = 3.0        # m: a deck's end lies on its road's line (decks.find puts it there); farther, the line's end


def _span_arcs(xy, spans):
    """(s (k,), [(lo, hi)]): the arc length of a road's line xy (k, 2) at each point, and of each deck of spans [(xy_a,
    xy_b)] (decks.find's ends) the arcs along the line between its two ends' places on it. An end off the line (the
    line cut short of it) is the line's end that way; both off it, the deck is not on this line."""
    xy = np.asarray(xy, np.float64)
    if len(xy) < 2:
        return np.zeros(len(xy)), []
    d = np.diff(xy, axis=0)
    L = np.hypot(d[:, 0], d[:, 1])
    s = np.r_[0.0, np.cumsum(L)]
    out = []
    for a, b in spans or ():
        at = []
        for q in (a, b):
            w = np.asarray(q, np.float64) - xy[:-1]
            t = np.clip((w * d).sum(1) / np.maximum(L * L, 1e-12), 0.0, 1.0)
            gap = np.hypot(*(w - t[:, None] * d).T)
            j = int(np.argmin(gap))
            at.append((float(s[j] + t[j] * L[j]), float(gap[j])))
        if min(at[0][1], at[1][1]) > DECK_ON_LINE_M:
            continue
        lo, hi = sorted((at[0][0], at[1][0]))
        if hi - lo > 0.0:
            out.append((lo, hi))
    return s, out


def _on_decks(xy, spans):
    """(k,) bool: the points of a road's line xy (k, 2) on one of its decks spans [(xy_a, xy_b)] (decks.find's ends):
    between the two ends' places along the line (_span_arcs)."""
    s, arcs = _span_arcs(xy, spans)
    on = np.zeros(len(s), bool)
    for lo, hi in arcs:
        on |= (s >= lo) & (s <= hi)
    return on


def deck_lines(xy, z, spans):
    """[(xy (k, 2), z (k,))] of the decks spans [(xy_a, xy_b)] (decks.find's ends) along a road's line xy (k, 2) with
    its heights z (k,): each from its one end to its other (_span_arcs: their places on the line, interpolated with
    their heights), the line's own points between. The deck as the build draws it (grading's _solved_decks: the same
    ends), not the line's points on it alone: those start up to a step inside its ends, and the ground there was held
    to nothing (Porte Maillot's lid deck 3f87a954 began 3.8 m after the road it comes off ended, that road's ground
    over the deck there, #439)."""
    xy = np.asarray(xy, np.float64)
    z = np.asarray(z, np.float64)
    s, arcs = _span_arcs(xy, spans)
    out = []
    for lo, hi in arcs:
        ss = np.r_[lo, s[(s > lo) & (s < hi)], hi]
        out.append((np.c_[np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])], np.interp(ss, s, z)))
    return out


def cell_prepare(planner, home):
    """(net, pcs) of map cell home: its members' network and its pieces; None where it has none. Solves nothing."""
    import roads as _roads
    lo, hi = cell_box(planner, home)
    with _roads.map_only():
        ms = members_in(planner, lo - CELL_PAD_M, hi + CELL_PAD_M)
    if not ms:
        return None
    net = network.build(ms, _linenet.Network())
    sm = samples.sample(net)
    pcs = outputs.pieces_on_paths(net, sm, np.zeros(len(sm)))
    return (net, pcs) if pcs else None


def cell_profiles(planner, home, prepared=None):
    """{fid: [(xy, z, mode, narrow[, deck, on])]} of map cell home: its members' pieces, their heights
    (solved, heights), and what the band on its left and right is narrowed by there (shoulders.narrowing); a road on the ground the
    solve makes a deck of also what that deck's is (deck (k, 2): its deck's points', each other point its nearest's along
    the piece), its narrow then the road's on the ground all along, and which of its points are on the deck (on (k,)
    bool, _on_decks of the solve's decks: the one answer to where the solve made a deck of it). The members as the solve has them, the
    map's own ranges (a deck the solve made is still its road's "set" piece: grading's deck heights read it there).
    prepared: cell_prepare(planner, home) already made, not made again."""
    if prepared is None:
        prepared = cell_prepare(planner, home)
    if prepared is None:
        return {}
    net, pcs = prepared
    got = solved(planner, [home])
    placed = []
    for i, xy, _z, p, ss in pcs:
        m = net.members[i]
        z = heights(got, outputs.fid_of(m), outputs.MODE[m.kind], xy)
        ok = np.isfinite(z)
        if ok.any() and not ok.all():   # (a point no part has a height for: its piece's neighbours', along it)
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
            z = np.interp(s, s[ok], z[ok])
        placed.append((i, xy, z, p, ss))
    # (step 10: what each side's band is narrowed by, at the heights: the shoulders that fit, #161; a road's points
    # the solve makes a deck of over a tube, step 8, are that deck there)
    spans = [(f, a, b) for part in got for f, a, b in part.decks]
    lids = [_on_decks(xy, [(a, b) for f, a, b in spans if _gsh.road_name(f) == _gsh.road_name(outputs.fid_of(net.members[i]))])
            if net.members[i].kind == "ground" else np.zeros(len(xy), bool) for i, xy, _z, _p, _s in placed]
    fitted = shoulders.narrowing(net, placed, lids)
    # (such a road is built twice at its deck's ends: the deck, and the road on the ground that leads onto it, its
    # abutment's. Each reads its own there, never the two blended along the line: the deck its deck's all along it,
    # the road on the ground what it is fitted as on the ground at the deck's points too. Blended, the deck's ends
    # tapered to the road's wall, and the road's asphalt at the abutment went 0.5 m out onto the trench's wall: Paris,
    # Rue du General Anselin over Voie AX, a 7.3 m step under its left wheels)
    grounded = shoulders.narrowing(net, placed) if any(v.any() for v in lids) else fitted
    prof = {}
    for n, ((i, xy, z, _p, s), (left, right)) in enumerate(zip(placed, fitted)):
        if not np.isfinite(z).any():
            continue
        m = net.members[i]
        narrow = np.stack([left, right], axis=1)
        item = (xy, z, outputs.MODE[m.kind], narrow)
        if lids[n].any():
            on = np.flatnonzero(lids[n])
            s = np.asarray(s, np.float64)
            near = on[np.abs(s[:, None] - s[on][None]).argmin(1)]
            item = (xy, z, outputs.MODE[m.kind], np.where(lids[n][:, None], np.stack(grounded[n], axis=1), narrow),
                    narrow[near], lids[n].copy())
        prof.setdefault(outputs.fid_of(m), []).append(item)
    for fid in sorted({outputs.fid_of(net.members[i]) for i, *_r in placed if net.members[i].kind == "tunnel"}):
        if fid in prof:         # (its ceiling and the tracks it carries, outputs.ceilings: none where no part has one)
            for mode in ("ceil", "carry"):
                prof[fid].extend(_ceilings_held(got, fid, mode))
    return prof


def _ceilings_held(parts, fid, mode="ceil"):
    """[(xy (2, 2), z (2,), mode, narrow)] of tunnel fid's ceiling (outputs.ceilings' mode "ceil", or "carry"): the parts'
    segments as they have them. Never resampled at other points: a run of the ceiling read at the cell's points and again at
    the tube's lost its ends at each, and the footprint of a track at a run's end with them (#269)."""
    return [(np.stack([a, b]), np.array([za, zb]), mode, np.zeros((2, 2)))
            for part in parts for a, b, za, zb in zip(*part.prof.get((fid, mode), ((), (), (), ())))]
