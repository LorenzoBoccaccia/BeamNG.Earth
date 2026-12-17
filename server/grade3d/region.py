"""Step 9 of the 3D solve: the solve in the build, what _Planner._shape_region gives a map cell.

    cell_profiles(planner, home) -> {fid: [(xy, z, mode, narrow[, deck, on])]}  a cell's heights (outputs' form), from the
                                                                    cells' solutions, and what its sides are narrowed by
    cell(planner, cx, cy) -> Cell                               one map cell (z14), solved once

Each map cell is solved once (#698): one LP over the paths it owns, a path (road or track chained from members, cut at the
cell edges where nothing is near, network.cut_at_edges) being owned by the cell its arc-length midpoint is in, so each
path is solved by one cell and by nobody else. The cell reads the members over itself and as far round as its own paths
and their partners go (a partner: a path that joins or crosses one of its own), solves that, and keeps the heights of
its own paths (as outputs' pieces), the decks of its crossings (the later of two owners' cell makes each: it has both
final) and the pushes in plan of its own pieces.

A partner owned by an earlier cell (rank: the class (x mod 2, y mod 2) of the cell, then y, x: a cell waits on the
adjacent cells of lower class only, none of the same class beside it) is held at that cell's heights (its curve's controls
fitted to them; problem.restrict: pins); a partner owned by a later cell is solved free and its answer dropped (the later
cell will hold the paths of this one as its pins). Nothing is blended: a point's height is the first finite one over the
3 x 3 cells round the cell it is in (read), a path being in one cell's answer only.

A cell's heights for the build: its members (over the cell and CELL_PAD_M round it) as pieces (outputs.pieces of its own
sampling), each point's height the cells' (read: a cell's piece of the same feature and mode running the same way
(DIR_COS) within NEAR_M). Each piece then has what each side's band is narrowed by (narrow (k, 2): left, right of its
own direction), the band less what fits there at those heights (shoulders.narrowing, #161)."""
import dataclasses
from dataclasses import dataclass, field
import itertools
import logging
import threading
import time

import numpy as np

import gradeshapes as _gsh
import linenet as _linenet
from . import decks, ground, laws, layers, network, outputs, plan, problem, samples, shoulders, solve

log = logging.getLogger("earthd.grading")

WORKERS = 6                 # cells solved at once at most
READ_PAD_M = 300.0          # m of members read round the cell to begin with (and past an open end of a path to be whole)
GROW_MAX = 8                # reads at most, each past the open ends the one before found
CELL_PAD_M = 150.0          # m round a cell whose members are its pieces (a plan reaches past its cell's edge)
NEAR_M = 3.0                # m: a cell's piece this near a point gives its height there (grading.SHAPES_NEAR_M)
DIR_COS = 0.5               # ... running within 60 deg of the point's line (a road over itself is not its own height)
KEPT = 128                  # cells a planner keeps
CELL_SLOW_S = 60.0          # s: a cell solve this long is logged as a warning, its stacks dumped while it still runs
BUILD_SLOW_S = 20.0         # s: a cell's network build this long is logged as a warning


@dataclass
class Cell:
    """A solved map cell: core (lo, hi) its box in the planning frame; prof {(fid, mode): (a (m, 2), b (m, 2), za (m,), zb
    (m,))} the segments of the pieces of the paths it owns (and of the ceilings of its crossings); seconds; diagnostics
    (the solve's); decks [(fid, xy_a, xy_b)] the roads on the ground it makes decks over the tubes under them
    (decks.find), of the crossings it owns; moves {(fid, mode): (a, b, va (m, 2), vb (m, 2))} the segments of its own
    pieces it pushes aside in plan, each end's move (plan.moves, #319; the build reads them, grading.planned_roads);
    curves {path_key: (knots, controls)} the curve of each path it owns (along path_key's direction), what a later cell
    whose paths meet it holds them at."""
    core: tuple
    prof: dict
    seconds: float
    diagnostics: dict
    decks: list = ()
    moves: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)
    index: dict = field(default_factory=dict, repr=False, compare=False)     # (fid, mode): _Segments, made once (z_at)


def cell_id(x, y):
    """One int for the map cell (x, y)."""
    return (int(x) << 32) | int(y)


def cell_of_id(v):
    """(x, y) of cell_id's int."""
    v = int(v)
    return v >> 32, v & 0xFFFFFFFF


def rank(x, y):
    """The order cells are solved in: the class (x mod 2, y mod 2), then y, x. Two cells beside each other (the 3 x 3
    round a cell) are of different classes, so a cell waits on the cells of lower class round it, and on none of its
    own."""
    return ((int(x) & 1) * 2 + (int(y) & 1), int(y), int(x))


def neighbourhood(x, y):
    """[(x, y)] of the 3 x 3 cells round (x, y), it first."""
    return [(x, y)] + [(x + dx, y + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx, dy) != (0, 0)]


def cells_xy(planner):
    """Points (k, 2) in the planner's frame -> (k, 2) the (x, y) of the map cell each is in (mapcells.cells_xy, the build's
    own reading of which cell a point is in)."""
    import mapcells

    def xy_of(xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if not len(xy):
            return np.zeros((0, 2), np.int64)
        la, lo, _ = planner.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
        x, y = mapcells.cells_xy(np.asarray(la, np.float64), np.asarray(lo, np.float64))
        return np.stack([np.asarray(x, np.int64), np.asarray(y, np.int64)], axis=1)
    return xy_of


def cell_ids(planner):
    """Points (k, 2) in the planner's frame -> (k,) the cell_id of the map cell each is in."""
    xy_of = cells_xy(planner)

    def ids(xy):
        c = xy_of(xy)
        return (c[:, 0] << 32) | c[:, 1]
    return ids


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
    (k, n): a value of n per point, a move's)."""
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


def _moves(net, sm, pr, z, dk, where_, held, mine):
    """Cell.moves of a solved cell: plan.moves of the pieces of its paths and their partners (held) at their heights (its
    decks over tubes lids), the shortfalls of its own paths alone (plan.moves' own), the pieces with a move whole."""
    pcs = [pc for pc in outputs.pieces_on_paths(net, sm, z) if pc[3] in held]
    lids = [_on_decks(xy, [(a, b) for f, a, b in dk if f == outputs.fid_of(net.members[i])])
            if net.members[i].kind == "ground" else np.zeros(len(xy), bool) for i, xy, _z, _p, _s in pcs]
    mv = plan.moves(net, sm, pr, pcs, lids, where_, z, own=mine)
    got = {}
    for (i, xy, _z, p, _s), v in zip(pcs, mv):
        if p in mine and np.abs(v).max(initial=0.0) > 0.0:
            m = net.members[i]
            got.setdefault(outputs.fid_of(m), []).append((xy, v, outputs.MODE[m.kind]))
    return _segments(got)


def _path_line(net, p):
    """(k, 2) path p's line, its members' end to end in the path's direction."""
    parts = []
    for i, forward in net.paths[p].parts:
        ln = np.asarray(net.net.lines[i], np.float64)[:, :2]
        parts.append(ln if forward else ln[::-1])
    return np.concatenate(parts)


def _lines(net):
    """[(k, 2)] each path's line."""
    return [_path_line(net, p) for p in range(len(net.paths))]


def has_data(planner, cid, memo=None):
    """Whether map cell cid (a cell_id) holds any members: a cell with none has no solve (the edge of the map as it is
    held, a captured area's)."""
    import mapcells
    memo = {} if memo is None else memo
    if cid not in memo:
        x, y = cell_of_id(cid)
        memo[cid] = bool(planner._shape_members(mapcells.CellKey(mapcells.ZOOM, x, y)))
    return memo[cid]


def _owner(planner, line, ids, memo=None):
    """The cell_id of the cell that owns a path: the one at the middle of its line's arc length, or where that cell holds
    no map data (it has no solve), the nearest to the middle along the arc that does; -1 where none does (a stretch of a
    line past the edge of the map as it is held: no cell solves it, and no cell holds a partner to it). A fact of the path
    and the map alone: every cell that reads the path finds the same."""
    d = network._dense(line)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(d, axis=0).T))]
    h = 0.5 * float(s[-1])
    mid = int(ids(np.array([[np.interp(h, s, d[:, 0]), np.interp(h, s, d[:, 1])]]))[0])
    if has_data(planner, mid, memo):
        return mid
    cid = np.asarray(ids(d), np.int64)
    for q in np.argsort(np.abs(s - h), kind="stable").tolist():
        if has_data(planner, int(cid[q]), memo):
            return int(cid[q])
    return -1


class _Area:
    """What the cells of one build read, built once (#698): the members over the 3 x 3 cells round each of its solves
    (READ_PAD_M more), their network (network.build: the members cut at the cell edges where nothing is near, chained into
    paths), the paths' owners and every solve's own paths and partners (mine, ring); and, posed once (pose), the network's
    samples, ground and problem. A cell's solve takes its slice of them: its own paths and their partners, whole. Whole
    because each path's cuts are decided with what is round its own crossings (network.edge_cuts), read here round every
    cell it can reach: so every area that holds a cell's 3 x 3 cells makes of a path of that cell the same path
    (path_key)."""

    def __init__(self, planner, solves):
        self.solves = frozenset((int(x), int(y)) for x, y in solves)
        self.lock = threading.RLock()
        self.ready = False
        self.posed = None
        self.planner = planner

    def _box(self):
        xs, ys = [x for x, _y in self.solves], [y for _x, y in self.solves]
        boxes = [cell_box(self.planner, (x, y)) for x in (min(xs) - 1, max(xs) + 1) for y in (min(ys) - 1, max(ys) + 1)]
        return (np.min([b[0] for b in boxes], axis=0) - READ_PAD_M, np.max([b[1] for b in boxes], axis=0) + READ_PAD_M)

    def build(self):
        """The members, network, owners and each solve's mine and ring, then past the open ends (an end outside the box may
        go on to what was not read) of every path that touches a solve and of every partner of its own, until each is
        whole: so each one's owner (its arc midpoint's cell) is the one every other area reading it finds."""
        from scipy.spatial import cKDTree
        with self.lock:
            if self.ready:
                return self
            planner = self.planner
            ids = cell_ids(planner)
            box = self._box()
            for turn in range(GROW_MAX):
                ms = members_in(planner, *box)
                if not ms:
                    self.box, self.ms, self.net, self.owner, self.sets = box, ms, None, None, {}
                    break
                net = network.build(ms, _linenet.Network(), box, cell_of=cells_xy(planner))
                lines = _lines(net)
                memo = {}
                owner = np.array([_owner(planner, ln, ids, memo) for ln in lines], np.int64)
                dense = [network._dense(ln) for ln in lines]
                pts = np.concatenate(dense)
                pid = np.concatenate([np.full(len(d), p, np.int64) for p, d in enumerate(dense)])
                cid = np.asarray(ids(pts), np.int64)
                reach = 2.0 * max(max(float(m.lane), float(m.half)) for m in net.members) + samples.STEP_M \
                    + problem.CLEAR_PAD_M
                tree = cKDTree(pts)
                touched = {}                    # (cell_id: the paths with a point in it)
                for c, p in set(zip(cid.tolist(), pid.tolist())):
                    touched.setdefault(c, set()).add(p)
                sets, need = {}, set()
                for x, y in sorted(self.solves):
                    touch = touched.get(cell_id(x, y), set())
                    mine = {p for p in touch if owner[p] == cell_id(x, y)}
                    ring = set()
                    if mine:
                        own = np.isin(pid, np.fromiter(mine, np.int64, len(mine)))
                        hit = cKDTree(pts[own]).query_ball_tree(tree, reach)
                        ring = {int(q) for near in hit for q in pid[near]} - mine
                        ring = {p for p in ring if owner[p] >= 0}
                    sets[(x, y)] = (mine, ring)
                    need |= touch | ring

                def open_ends(p):
                    ln = lines[p]
                    if net.paths[p].closed:
                        return []
                    return [e for e in (ln[0], ln[-1]) if not (np.all(e >= box[0]) and np.all(e <= box[1]))]
                ends = [e for p in sorted(need) for e in open_ends(p)]
                self.box, self.ms, self.net, self.owner, self.sets = box, ms, net, owner, sets
                if not ends:
                    break
                ends = np.array(ends)
                box = (np.minimum(box[0], ends.min(0) - READ_PAD_M), np.maximum(box[1], ends.max(0) + READ_PAD_M))
            else:
                log.warning("grading: 3D area of cells %s of region %s: paths still open after %d reads",
                            sorted(self.solves), planner.region, GROW_MAX)
            self.ready = True
            return self

    def read(self, cx, cy):
        """(box, members, network, owner (P,) cell_id per path, mine {paths the cell owns}, ring {its partners})."""
        self.build()
        mine, ring = self.sets.get((int(cx), int(cy)), (set(), set()))
        return self.box, self.ms, self.net, self.owner, mine, ring

    def pose(self):
        """(samples, ground, problem) of the whole network, made once."""
        self.build()
        with self.lock:
            if self.posed is None:
                planner, net = self.planner, self.net
                t1 = time.perf_counter()
                sm = samples.sample(net, layers.order(net))
                g = ground.smooth(sm, ground.under_decks(net, sm, ground.read(ground.planner_elev(planner), sm)))
                pr = problem.pose(net, sm, laws.lay(net, sm, g, shore(planner, net, sm, g)))
                if time.perf_counter() - t1 > BUILD_SLOW_S:
                    log.warning("grading: 3D area of cells %s of region %s: its %d paths took %.1f s to pose",
                                sorted(self.solves), planner.region, len(net.paths), time.perf_counter() - t1)
                self.posed = (sm, g, pr)
            return self.posed


AREAS_KEPT = 4              # areas a planner keeps (each holds its network, samples and problem)


def register(planner, keys):
    """One area for the cells of keys not in an area of the planner's yet: built when a cell of it is solved (a cell already
    solved never reads one). Its reads are the 3 x 3 cells round each cell."""
    keys = {(int(x), int(y)) for x, y in keys}
    with planner.lock:
        areas = planner.__dict__.setdefault("_grade3d_areas", [])
        left = {k for k in keys if not any(k in a.solves for a in areas)}
        if left:
            areas.append(_Area(planner, left))
            del areas[:-AREAS_KEPT]


def _area_of(planner, cx, cy):
    """The area that holds cell (cx, cy)'s solve: the one a build registered for it (solved_cells), or the 3 x 3 cells round
    it."""
    key = (int(cx), int(cy))
    with planner.lock:
        areas = planner.__dict__.setdefault("_grade3d_areas", [])
        for a in reversed(areas):
            if key in a.solves:
                return a
    register(planner, [key])
    return _area_of(planner, cx, cy)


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


def where(planner, cx, cy):
    """Cell (cx, cy) as a NotSolved names it: the cell, its region and the place of its centre (lat, lon), the general
    area a player is in for the test and eval side to search (conflict, server/evals/block_conflict.py)."""
    import mapcells
    la, lo = mapcells.CellKey(mapcells.ZOOM, int(cx), int(cy)).center()
    return "cell (%d, %d) of region (%d, %d) at %.5f, %.5f" % (cx, cy, int(planner.region[0]), int(planner.region[1]),
                                                               float(la), float(lo))


_WHERE_RE = None


def where_of(text):
    """[(region (rx, ry), cell (x, y), (lat, lon))] of every cell a text (a NotSolved, a log) names as where() does, each
    once, in order."""
    global _WHERE_RE
    import re
    if _WHERE_RE is None:
        _WHERE_RE = re.compile(r"cell \((-?\d+), (-?\d+)\) of region \((-?\d+), (-?\d+)\) at (-?[\d.]+), (-?[\d.]+)")
    out = []
    for m in _WHERE_RE.finditer(text):
        got = ((int(m[3]), int(m[4])), (int(m[1]), int(m[2])), (float(m[5]), float(m[6])))
        if got not in out:
            out.append(got)
    return out


KEY_M = 0.01                # m: the places a path is known by (path_key) are read to this


def path_key(net, p):
    """(key, reversed): what path p is, the same in every cell that reads it, and whether the path runs the other way along
    it than the key does. The key is the path's places, its two ends' and its middle's (by arc length), to KEY_M: the
    members' own keys are the read's (the copies one_way numbers, a cut's pieces), the line is the map's. The key's way is
    the one that begins at the lesser end."""
    ln = _path_line(net, p)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(ln, axis=0).T))]
    mid = np.array([np.interp(0.5 * s[-1], s, ln[:, 0]), np.interp(0.5 * s[-1], s, ln[:, 1])])
    q = [tuple(np.round(np.asarray(v, np.float64) / KEY_M).astype(np.int64).tolist()) for v in (ln[0], mid, ln[-1])]
    back = q[2] < q[0]
    if back:
        q = q[::-1]
    return "%d,%d|%d,%d|%d,%d" % tuple(v for pt in q for v in pt), bool(back)


def _turned(knots, controls):
    """The curve (knots, controls) read the other way along its path."""
    return float(knots[-1]) - np.asarray(knots, np.float64)[::-1], np.asarray(controls, np.float64)[::-1]


PIN_M = network.OVERLAP_M   # m: a path is its owner's (a curve of Cell.curves) where its three places lie this near that one's:
                            # as the network reads two copies of a line (a cut lands a step or two apart in another read)


def _path_places(net, p):
    """(3, 2) path p's start, its middle (by arc length) and its end."""
    ln = _path_line(net, p)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(ln, axis=0).T))]
    mid = np.array([np.interp(0.5 * s[-1], s, ln[:, 0]), np.interp(0.5 * s[-1], s, ln[:, 1])])
    return np.array([ln[0], mid, ln[-1]])


def _pin_of(net, pr, p, blk, where_):
    """(knots, controls) of path p held at the curve its owner cell blk solved it at (Cell.curves), turned about where the
    two cells read the path the other way along. The curve is the one whose key's places (path_key) lie within PIN_M of the
    path's own: the same road is read from the cells' lane sections in one area and from its unsplit copy in another
    (gradeshapes.one_road), its line and its cuts a metre or so apart. NotSolved where the cell has no such path."""
    from .solve import NotSolved
    here = _path_places(net, p)
    for key in sorted(blk.curves):
        there = np.array([int(v) for v in key.replace("|", ",").split(",")], np.float64).reshape(3, 2) * KEY_M
        for back, mine in ((False, here), (True, here[::-1])):
            if float(np.abs(there - mine).max()) <= PIN_M:
                got = blk.curves[key]
                return _turned(*got) if back else got
    raise NotSolved("grade3d: %s: %s is held at its owner cell's curve, which the cell does not have (%s; the cell has "
                    "%d)" % (where_, pr.names[p], path_key(net, p)[0], len(blk.curves)))

def _posed(planner, cx, cy):
    """What cell (cx, cy)'s solve is made of, a dict: box, members ms, the network net of everything it read (its paths
    whole), samples sm and problem pr posed on all of it once, mine {its paths}, ring {its partners'}, owner (path ->
    cell_id), pins {path: (knots, controls)} of the ring's paths an earlier cell owns, keep (its paths and its ring's, in
    pr) and sub (their problem, the LP's: problem.restrict); sub None where no path is its own."""
    area = _area_of(planner, cx, cy)
    box, ms, net, owner, mine, ring = area.read(cx, cy)
    if not ms or not mine:
        return dict(box=box, ms=ms, net=None, mine=set(), ring=set(), owner=owner, pins={}, sub=None, keep=[])
    sm, _g, pr = area.pose()
    mine_rank = rank(cx, cy)
    earlier = {}
    for q in sorted(ring):
        who = cell_of_id(owner[q])
        if rank(*who) < mine_rank:
            earlier.setdefault(who, []).append(q)
    got = solved_cells(planner, sorted(earlier), threads=True)
    where_ = where(planner, cx, cy)
    # (a path's identity across cells is its places, path_key: the pin identity, by ruling on #698)
    pins = {q: _pin_of(net, pr, q, got[who], where_) for who, qs in earlier.items() for q in qs}
    keep = sorted(mine | ring)
    return dict(box=box, ms=ms, net=net, sm=sm, pr=pr, mine=mine, ring=ring, owner=owner, pins=pins, keep=keep,
                sub=problem.restrict(pr, keep, mine, pins))


def conflict(planner, cx, cy):
    """What contradicts in cell (cx, cy) when it has no answer (solve.conflict: each law and clearance by its place and
    its paths; [] when it has one). The test and eval side's search: it solves the cell many times, minutes on a city's
    cell, so no player waits for it (#210)."""
    import roads as _roads
    with _roads.map_only():
        ctx = _posed(planner, cx, cy)
    return [] if ctx["sub"] is None else solve.conflict(ctx["sub"])


def solve_cell(planner, cx, cy):
    """Cell (cx, cy) of the planner's frame, solved (not kept: cell() keeps it). The solve reads the map's own ranges
    (roads.map_only): the decks it finds are the build's, never its own input."""
    import roads as _roads
    with _roads.map_only():
        return _solve_cell(planner, cx, cy)


def _solve_cell(planner, cx, cy):
    t0 = time.perf_counter()
    lo, hi = cell_box(planner, (cx, cy))
    ctx = _posed(planner, cx, cy)
    if ctx["sub"] is None:
        return Cell((lo, hi), {}, time.perf_counter() - t0, {"members": len(ctx["ms"])})
    net, sm, pr, mine, keep = ctx["net"], ctx["sm"], ctx["pr"], ctx["mine"], ctx["keep"]
    where_ = where(planner, cx, cy)
    sol = solve.solve(ctx["sub"], where_)
    d = sol.diagnostics
    held = set(keep)
    pr = dataclasses.replace(pr, paths=held)        # (the plan reads the cell's paths and its ring's alone; the area's is shared)
    z = np.full(len(sm), np.nan)                    # (NaN where no path of the cell's or its ring's: not in its solve)
    at = 0
    for p in keep:
        n = len(pr.chains[p]["t"])
        z[sm.of(p)] = sol.z[at:at + n]
        at += n
    rk = [rank(*cell_of_id(v)) for v in ctx["owner"]]
    mine_rank = rank(cx, cy)

    def own(a, b):                  # (the crossings of this cell: the later of its two paths' owners, who has both final)
        return a in held and b in held and max(rk[a], rk[b]) == mine_rank
    zown = np.full(len(sm), np.nan)                 # (what the cell keeps: its own paths' heights)
    for p in mine:
        zown[sm.of(p)] = z[sm.of(p)]
    prof = outputs.profiles(net, sm, zown)
    for fid, lst in outputs.ceilings(net, sm, pr, z, own).items():
        prof.setdefault(fid, []).extend(lst)
    dk = decks.find(net, sm, pr, z, own)
    mv = _moves(net, sm, pr, z, dk, where_, held, mine)
    diag = {"status": d.get("status"), "rows": d.get("rows"), "unknowns": d.get("unknowns"), "controls": d.get("controls"),
            "members": len(ctx["ms"]), "samples": len(sm), "lp": d.get("lp"), "owned": len(mine), "ring": len(ctx["ring"]),
            "pinned": len(ctx["pins"])}
    coff = np.r_[0, np.cumsum([c["curve"].n_control for c in ctx["sub"].chains])].astype(np.int64)
    curves_out = {}
    for p in sorted(mine):
        key, back = path_key(net, p)
        k = keep.index(p)
        got = (np.asarray(pr.chains[p]["curve"].knots, np.float64), np.asarray(sol.c[coff[k]:coff[k + 1]], np.float64))
        curves_out[key] = _turned(*got) if back else got
    return Cell((lo, hi), _segments(prof), time.perf_counter() - t0, diag, dk, mv, curves_out)


def solved_cells(planner, keys, threads=False):
    """{(x, y): Cell} of the cells keys, each solved if it is not yet (the ones no cell has asked for yet side by side: the
    kernel releases the GIL)."""
    keys = list(keys)
    register(planner, keys)
    if threads and len(keys) > 1:
        from concurrent.futures import ThreadPoolExecutor
        import xproc
        check = xproc.thread_cancel()

        def one(k):             # (the asking thread's cancel check: a place a teleport left gives up its cells here too)
            xproc.set_thread_cancel(check)
            return cell(planner, *k)
        with ThreadPoolExecutor(min(len(keys), WORKERS)) as ex:
            return dict(zip(keys, ex.map(one, keys)))
    return {k: cell(planner, *k) for k in keys}


def cell(planner, cx, cy):
    """Cell (cx, cy), solved once a run: the first asking thread of the first asking process solves it, the others wait
    for it and read it (the shared plan cache's cells, plancache.cell_*; a process without one: once per planner). A cell
    with no answer is solved once too: its NotSolved is kept (plancache.cell_none) and raised to every later asker."""
    from .solve import NotSolved
    key = (int(cx), int(cy))
    with planner.lock:
        memo = planner.__dict__.setdefault("_grade3d_cells", {})
        locks = planner.__dict__.setdefault("_grade3d_cell_locks", {})
        got = memo.get(key)
        if got is not None:
            return _kept(got)
        lk = locks.setdefault(key, threading.RLock())
    with lk:
        with planner.lock:
            got = memo.get(key)
        if got is not None:
            return _kept(got)
        import xproc
        xproc.check_cancel()    # (a cell of a place a teleport left is not solved for it: given up before it is claimed)
        shared = planner.shared
        tag = None if shared is None else "%d_%d" % tuple(planner.region)
        got, mine = shared.cell_claim(tag, *key) if shared is not None else (None, False)
        try:
            if got is None:
                import stackdump    # (a cell still solving after CELL_SLOW_S: which one, and where it is, while it is)
                what = "3D cell (%d, %d) of region %s still solving after %.0f s" % (key + (planner.region, CELL_SLOW_S))
                watch = stackdump.watch(CELL_SLOW_S, what)
                try:
                    got = solve_cell(planner, *key)
                except NotSolved as e:
                    log.error("grading: 3D cell (%d, %d) of region %s: %s: %s", key[0], key[1], planner.region,
                              type(e).__name__, e)
                    if mine:
                        shared.cell_none(tag, *key, e)
                    with planner.lock:
                        if len(memo) >= KEPT:
                            memo.clear()
                        memo[key] = e
                    raise
                except Exception as e:
                    log.error("grading: 3D cell (%d, %d) of region %s: %s: %s", key[0], key[1], planner.region,
                              type(e).__name__, e)
                    raise
                finally:
                    watch.cancel()
                dg = got.diagnostics
                log.log(logging.WARNING if got.seconds > CELL_SLOW_S else logging.INFO,
                        "grading: 3D solve cell (%d, %d) of region %s: %.1f s, %s (%s members, %s samples, %s rows, "
                        "%d decks; %s owned paths, %s in its ring, %s held; %s controls, %s unknowns; LP %s)", key[0],
                        key[1], planner.region, got.seconds, dg.get("status"), dg.get("members"), dg.get("samples"),
                        dg.get("rows"), len(got.decks), dg.get("owned"), dg.get("ring"), dg.get("pinned"),
                        dg.get("controls"), dg.get("unknowns"), dg.get("lp"))
                if dg.get("owned") and dg.get("status") != "Solved":
                    log.warning("grading: 3D cell (%d, %d) of region %s: its paths have no solved heights (%s)",
                                key[0], key[1], planner.region, dg)
                if mine and not shared.cell_store(tag, *key, got):
                    log.warning("grading: 3D cell (%d, %d) of region %s not written to the shared cache: the run's "
                                "other processes solve it again", key[0], key[1], planner.region)
        finally:
            if mine:
                shared.cell_release(tag, *key)
        with planner.lock:
            if len(memo) >= KEPT:
                memo.clear()
            memo[key] = got
        return _kept(got)


def _kept(got):
    """A kept cell, or its kept NotSolved raised again (a new one of its message: one exception object raised from
    several threads would chain their tracebacks)."""
    from .solve import NotSolved
    if isinstance(got, NotSolved):
        raise NotSolved(str(got))
    return got


class _Segments:
    """A cell's piece of one feature and mode, indexed once (z_at): its segments a (m, 2), ab, za, zb (m,), each one's
    direction, and a tree of their midpoints. A cell's every point was measured against every segment of its road's
    piece in every cell it reaches: 12.8 million distances for one cell at CompiÃ¨gne, 0.9 s each time a process asked,
    the far tiles' largest cost (#206). Searched within NEAR_M plus the longest half segment of their midpoints, a point
    meets only the segments that can lie within NEAR_M of it."""

    def __init__(self, a, b, za, zb):
        from scipy.spatial import cKDTree
        self.a, self.za, self.zb = a, za, zb
        self.ab = b - a
        self.L2 = np.maximum((self.ab * self.ab).sum(1), 1e-12)
        self.u = self.ab / np.sqrt(self.L2)[:, None]
        self.tree = cKDTree(0.5 * (a + b))
        self.r = NEAR_M + 0.5 * float(np.sqrt(self.L2).max())


def _segments_of(blk, key, store="prof"):
    got = blk.index.get((store,) + key)
    if got is None:
        got = blk.index.setdefault((store,) + key, _Segments(*getattr(blk, store)[key]))
    return got


def z_at(blk, fid, mode, pts, tan):
    """The height of cell blk's piece of road fid's (mode) at the points pts (n, 2) whose line runs along tan (n, 2):
    its segment nearest each within NEAR_M running the same way (of those as near, the first; fid's own id first);
    NaN where none is. The road's family, as the build reads it (grading._shape_pick): a cell keeps whichever copy
    one_road kept of the cells it reads, the road's lane section "<road>~lanes<a>-<b>" or the road itself, and a cell's
    region another where it reads other cells. Read by its own id alone, the A25's ground west of its viaduct at Popoli,
    solved by its cell under the road's own id and asked for as its lane section, had no height in the cell, and the
    cell's plans could not be made (SolveMissing)."""
    return _value_at(blk, "prof", fid, mode, pts, tan, np.full(len(pts), np.nan))


def move_at(blk, fid, mode, pts, tan):
    """(n, 2): cell blk's move in plan (Cell.moves) of road fid's piece (mode) at the points pts (n, 2) whose line
    runs along tan (n, 2), read as z_at reads a height (the road's family); 0 where it moves none."""
    return _value_at(blk, "moves", fid, mode, pts, tan, np.zeros((len(pts), 2)))


def _value_at(blk, store, fid, mode, pts, tan, out):
    """z_at's reading of cell blk's store ("prof": heights, "moves": moves in plan) into out, where it gives one."""
    have = getattr(blk, store)
    road = str(fid).partition("~lanes")[0]
    keys = sorted((k for k in have if k[1] == mode and str(k[0]).partition("~lanes")[0] == road),
                  key=lambda k: (k[0] != fid, str(k[0])))
    if not keys or not len(pts):
        return out
    best = np.full(len(pts), np.inf)
    for key in keys:
        v, d = _z_near(_segments_of(blk, key, store), pts, tan)
        take = d < best
        out[take], best[take] = v[take], d[take]
    return out


def _z_near(sg, pts, tan):
    """(value, d) of z_at on one piece's segments sg: per point the value (a height, or a move (2,)) on its nearest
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
    d = np.hypot(*(a + t[:, None] * ab - q).T)
    ok = (np.abs((tan[qi] * sg.u[j]).sum(1)) >= DIR_COS) & (d <= NEAR_M)
    qi, j, t, d = qi[ok], j[ok], t[ok], d[ok]
    if not len(qi):
        return z_out, d_out
    order = np.lexsort((j, d, qi))
    first = order[np.r_[True, qi[order][1:] != qi[order][:-1]]]
    jj = j[first]
    tt = t[first] if sg.za.ndim == 1 else t[first][:, None]
    z_out[qi[first]] = sg.za[jj] + (sg.zb[jj] - sg.za[jj]) * tt
    d_out[qi[first]] = d[first]
    return z_out, d_out


def _tangents(xy):
    if len(xy) < 2:
        return np.zeros_like(xy)
    d = np.gradient(xy, axis=0)
    n = np.hypot(*d.T)
    return d / np.where(n > 0, n, 1.0)[:, None]


def decks_at(planner, fid, pts):
    """[(xy_a, xy_b)] of road fid's decks (decks.find) the cells hold around the points pts (n, 2: where it crosses a
    tube), each cell solved if it is not yet: the cells of the 3 x 3 round each point's (the later of a crossing's two
    owners is within one cell of it), each crossing's deck from the cell that owns it."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if not len(pts):
        return []
    ids = cell_ids(planner)(pts)
    need = sorted({k for v in np.unique(ids).tolist() for k in neighbourhood(*cell_of_id(v))})
    out = []
    for blk in solved_cells(planner, need, threads=True).values():
        for f, a, b in blk.decks:
            if f == fid and not any(np.allclose(a, a2) and np.allclose(b, b2) for a2, b2 in out):
                out.append((a, b))
    return out


def read(cells, fid, mode, xy):
    """(z (k,), move (k, 2)) of a road's points xy (k, 2) of feature fid and mode: each point's the first finite height of
    the cells (its own cell's first: neighbourhood), read off the cell's piece of the same feature and mode running the
    same way within NEAR_M (z_at, move_at); no blend, a path being in one cell's answer. z NaN where no cell gives one;
    the move of the cell that gave the height (0 where it moves none). One reading for the heights and the moves:
    cell_profiles' pieces and the build's roads layer (grading's plan hook) put a road's every point in one place."""
    xy = np.asarray(xy, np.float64)
    z = np.full(len(xy), np.nan)
    v = np.zeros((len(xy), 2))
    if not len(xy):
        return z, v
    tan = _tangents(xy)
    for blk in cells:
        todo = np.flatnonzero(~np.isfinite(z))
        if not len(todo):
            break
        zb = z_at(blk, fid, mode, xy[todo], tan[todo])
        ok = np.isfinite(zb)
        if not ok.any():
            continue
        z[todo[ok]] = zb[ok]
        if blk.moves:
            v[todo[ok]] = move_at(blk, fid, mode, xy[todo[ok]], tan[todo[ok]])
    return z, v


def cell_box(planner, home):
    """(lo, hi) of map cell home (a CellKey, its text, or (x, y)) in the planner's frame."""
    import mapcells
    if not isinstance(home, mapcells.CellKey) and isinstance(home, tuple):
        home = mapcells.CellKey(mapcells.ZOOM, int(home[0]), int(home[1]))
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


def cell_profiles(planner, home):
    """{fid: [(xy, z, mode, narrow[, deck, on])]} of map cell home: its members' pieces, their heights the cells' (read),
    and what the band on its left and right is narrowed by there (shoulders.narrowing); a road on the ground the cells
    make a deck of also what that deck's is (deck (k, 2): its deck's points', each other point its nearest's along the
    piece), its narrow then the road's on the ground all along, and which of its points are on the deck (on (k,) bool,
    _on_decks of the cells' decks: the one answer to where the solve made a deck of it). The members as the solve has
    them, the map's own ranges (a deck the solve made is still its road's "set" piece: grading's deck heights read it
    there)."""
    import mapcells
    import roads as _roads
    home = home if isinstance(home, mapcells.CellKey) else mapcells.parse(str(home))
    lo, hi = cell_box(planner, home)
    with _roads.map_only():
        ms = members_in(planner, lo - CELL_PAD_M, hi + CELL_PAD_M)
    if not ms:
        return {}
    net = network.build(ms, _linenet.Network())
    sm = samples.sample(net)
    pcs = outputs.pieces_on_paths(net, sm, np.zeros(len(sm)))
    if not pcs:
        return {}
    got = solved_cells(planner, neighbourhood(home.x, home.y), threads=True)     # (the home cell's first, then the ring's)
    solved, moved = [], []
    for i, xy, _z, p, ss in pcs:
        m = net.members[i]
        z, v = read(got.values(), outputs.fid_of(m), outputs.MODE[m.kind], xy)
        ok = np.isfinite(z)
        if ok.any() and not ok.all():   # (a point no cell gave a height: its piece's neighbours', along it)
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
            z = np.interp(s, s[ok], z[ok])
        solved.append((i, xy, z, p, ss))
        moved.append((i, xy + v, z, p, ss))
    # (step 10: what each side's band is narrowed by, at the heights: the shoulders that fit, #161; a road's points
    # the cells make a deck of over a tube, step 8, are that deck there. Each road where the cells put it in plan,
    # step 11: the band and the wall between two roads pushed apart fit outside both, #319)
    spans = [(f, a, b) for blk in got.values() for f, a, b in blk.decks]
    lids = [_on_decks(xy, [(a, b) for f, a, b in spans if f == outputs.fid_of(net.members[i])])
            if net.members[i].kind == "ground" else np.zeros(len(xy), bool) for i, xy, _z, _p, _s in solved]
    solved = moved
    fitted = shoulders.narrowing(net, solved, lids)
    # (such a road is built twice at its deck's ends: the deck, and the road on the ground that leads onto it, its
    # abutment's. Each reads its own there, never the two blended along the line: the deck its deck's all along it,
    # the road on the ground what it is fitted as on the ground at the deck's points too. Blended, the deck's ends
    # tapered to the road's wall, and the road's asphalt at the abutment went 0.5 m out onto the trench's wall: Paris,
    # Rue du General Anselin over Voie AX, a 7.3 m step under its left wheels)
    grounded = shoulders.narrowing(net, solved) if any(v.any() for v in lids) else fitted
    prof = {}
    for n, ((i, xy, z, _p, s), (left, right)) in enumerate(zip(solved, fitted)):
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
    for fid in sorted({outputs.fid_of(net.members[i]) for i, *_r in solved if net.members[i].kind == "tunnel"}):
        if fid in prof:         # (its ceiling and the tracks it carries, outputs.ceilings: none where no cell has one)
            for mode in ("ceil", "carry"):
                prof[fid].extend(_ceilings_held(got, fid, mode))
    return prof


def _ceilings_held(got, fid, mode="ceil"):
    """[(xy (2, 2), z (2,), mode, narrow)] of tunnel fid's ceiling (outputs.ceilings' mode "ceil", or "carry"): each
    cell's segments as it has them (a cell makes those of the crossings it owns: decks_at takes a deck from the cell that
    owns the crossing). Never resampled at other points: a run of the ceiling read at the cell's points and again at the
    tube's lost its ends at each, and the footprint of a track at a run's end with them (#269)."""
    out = []
    for blk in got.values():
        seg = blk.prof.get((fid, mode))
        if seg is None:
            continue
        a, b, za, zb = seg
        for k in range(len(a)):
            out.append((np.stack([a[k], b[k]]), np.array([za[k], zb[k]]), mode, np.zeros((2, 2))))
    return out
