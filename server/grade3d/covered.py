"""The tunnels under the ground that Earth does not build, for the ground over them (ground.over_cuttings, #993): a river's or a
stream's (riverlines.underground), and those of the railways it does not draw (the subway's: railways.drawn). The elevation may
read their cutting, the lid taken off, as it does a road tunnel's: Vienna's Kennedybruecke over the river Wien and the U4, read
at 185 to 188 m with the square on either side at 193.5 m.

    of_planner(planner) -> Covered, or None     a planner's, made once
    Covered.inside(pts) -> (k,) bool            the points in the footprint of one of these tunnels
    Covered.near(xy, reach) -> [(id, _Cell, Line)]   the tunnels round a road's points
    Covered.cutting(cell, line, i, bank) -> bool     whether the ground at a tunnel's point i is its cutting

A tunnel's ground is its cutting where the tunnel runs on under it to an open end no higher than that: walked along the tunnel, an
open end is reached before the ground is halfway from the tunnel's own there to the bank. Under a street at its own ground a
subway climbs out first (Porte Maillot's line 1: 5 m, to the height of the bank), and the road over it is where the map has it.

Each point of a tunnel is read from the map cell it lies in, and an end is open where that cell's own copy of it ends with no
other going on from there. So the cells read follow from the tunnel, and the answer is the same whichever cell or order asks; an
end in a cell without the tunnel is not known to be open."""
import heapq
from typing import NamedTuple

import numpy as np

STEP_M = 4.0                # m between a tunnel's points at the most
JOIN_M = 2.5                # m: a tunnel within this of another's end goes on from it
SAME_M = 0.05               # m: one point of a tunnel in two cells' copies of it
RAIL_HALF_M = 1.6           # m: a covered track's half width


class Line(NamedTuple):
    """A tunnel as one cell has it: id (its feature, its stretch of it), what it carries, half (m), xy (k, 2) at most STEP_M
    apart, own (k,) bool: the points in the cell."""
    id: tuple
    kind: str
    half: float
    xy: np.ndarray
    own: np.ndarray


class _Cell:
    """A map cell's tunnels: lines; at (m, 2) their (line, point) in the cell, and by kind a tree of those."""

    def __init__(self, lines):
        from scipy.spatial import cKDTree
        self.lines = lines
        self.ground = [None] * len(lines)
        self.trees = {}
        for kind in sorted({v.kind for v in lines}):
            at = np.array([(n, i) for n, v in enumerate(lines) if v.kind == kind for i in np.flatnonzero(v.own).tolist()], np.int64).reshape(-1, 2)
            if len(at):
                self.trees[kind] = at, cKDTree(np.array([lines[n].xy[i] for n, i in at.tolist()]))
        seg = [(v.xy[:-1][on], np.diff(v.xy, axis=0)[on], np.full(int(on.sum()), v.half)) for v in lines for on in [v.own[1:] | v.own[:-1]]]
        self.a, self.run, self.half = (np.concatenate(c) if seg else np.zeros(s) for c, s in zip(zip(*seg) if seg else ((),) * 3, ((0, 2), (0, 2), 0)))


def _points(xy):
    """The line xy (k, 2) with points put in, at most STEP_M apart: each segment's by itself, so that every copy of it has the same."""
    out = [xy[:1]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / STEP_M)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def _stretches(tab, i):
    """[(a, b)] the shares of feature i under the ground or covered (its flags' ranges), those that touch as one."""
    got = sorted((float(tab.start[r]), float(tab.end[r])) for r in tab.rows(i) if any(v in str(tab.value[r]) for v in ("is_tunnel", "is_covered")))
    out = []
    for a, b in got:
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(b, out[-1][1])
        elif b > a:
            out.append([a, b])
    return out


def _part(xy, a, b):
    """The share a .. b of the line xy (k, 2)."""
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    a, b = a * s[-1], b * s[-1]
    at = np.r_[a, s[(s > a) & (s < b)], b]
    return np.c_[np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])]


def _read(planner, key):
    """[(id, kind, half, xy)] the tunnels of a map cell, in the planner's frame."""
    import railways
    import riverlines
    got = planner.md.cell(key, layers=("roads", "water"), kind="demand").layers
    out = []

    def line(f, i):
        r = int(f.ring_off[f.part_off[i]])
        ll = np.asarray(f.lonlat[int(f.coord_off[r]):int(f.coord_off[r + 1])], np.float64)
        e, n, _ = planner.frame.geodetic_to_enu(ll[:, 1], ll[:, 0], 0.0)
        return np.stack([np.asarray(e, np.float64), np.asarray(n, np.float64)], axis=1)
    f = got.get("water")
    for i in np.flatnonzero(np.asarray(f.kind) == 2).tolist() if f is not None and len(f) else ():
        if riverlines.underground(f, i):
            half = riverlines.WIDTH_M[riverlines._kind(str(f.attrs["subtype"][i]), str(f.attrs["class"][i])) or "stream"] / 2.0
            out.append(((str(f.ids[i]), 0), "water", half, line(f, i)))
    f = got.get("roads")
    tab = f.rules.get("flags") if f is not None and len(f) else None
    for i in np.flatnonzero(np.asarray(f.attrs["subtype"]).astype(str) == "rail").tolist() if tab is not None else ():
        parts = _stretches(tab, i)
        if parts and railways.drawn(f, i) is None:
            xy = line(f, i)
            out += [((str(f.ids[i]), n), "rail", RAIL_HALF_M, _part(xy, a, b)) for n, (a, b) in enumerate(parts)]
    return [v for v in out if len(v[3]) >= 2]


def of_planner(planner):
    """The planner's Covered, made once; None where it reads no map (a test's)."""
    if getattr(planner, "md", None) is None:
        return None
    from . import ground
    with planner.lock:
        got = planner.__dict__.get("_grade3d_covered")
        if got is None:
            got = planner.__dict__["_grade3d_covered"] = Covered(planner.frame, lambda key: _read(planner, key), ground.planner_elev(planner))
    return got


class Covered:
    """read(map cell) -> [(id, kind, half, xy)], elev(xy (k, 2)) -> z (k,)."""

    def __init__(self, frame, read, elev):
        self.frame, self.read, self.elev, self.cells = frame, read, elev, {}

    def _keys(self, xy):
        import mapcells
        la, lo, _ = self.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
        return np.stack(mapcells.cells_xy(la, lo), axis=1)

    def _cell(self, key):
        got = self.cells.get(key)
        if got is None:
            import mapcells
            lines = []
            for id_, kind, half, xy in sorted(self.read(mapcells.CellKey(mapcells.ZOOM, *key)), key=lambda v: v[0]):
                pts = _points(np.asarray(xy, np.float64)[:, :2])
                lines.append(Line(id_, kind, half, pts, (self._keys(pts) == key).all(1)))
            got = self.cells[key] = _Cell([v for v in lines if v.own.any()])
        return got

    def _round(self, xy, reach):
        """The cells with a point within reach of one of xy (k, 2) along the frame's axes."""
        q = np.concatenate([xy + np.array(d) for d in ((0.0, 0.0), (-reach, -reach), (-reach, reach), (reach, -reach), (reach, reach))])
        x, y = self._keys(q).T
        return [self._cell((int(v) >> 32, int(v) & 0xFFFFFFFF)) for v in np.unique((x.astype(np.int64) << 32) + y).tolist()]

    def inside(self, pts):
        """(k,) bool: which of the points pts (k, 2) are in a tunnel's footprint."""
        out = np.zeros(len(pts), bool)
        lo, hi = pts.min(0), pts.max(0)
        for c in self._round(pts, JOIN_M + STEP_M + 6.0):       # (a segment is in the cells of its points: half a river's width past them)
            near = np.flatnonzero(((np.minimum(c.a, c.a + c.run) - c.half[:, None] <= hi) & (np.maximum(c.a, c.a + c.run) + c.half[:, None] >= lo)).all(1))
            if len(near):
                a, run = c.a[near], c.run[near]
                d = pts[:, None] - a
                t = np.clip((d * run).sum(-1) / np.maximum((run * run).sum(-1), 1e-12), 0.0, 1.0)
                out |= (np.hypot(*(d - run * t[..., None]).transpose(2, 0, 1)) <= c.half[near]).any(1)
        return out

    def near(self, xy, reach):
        """[(id, _Cell, its line's index)] of the tunnels with a point in the cells within reach of the points xy (k, 2)."""
        return [(v.id, c, n) for c in self._round(xy, reach) for n, v in enumerate(c.lines)]

    def _height(self, c, n, i):
        if c.ground[n] is None:
            v = c.lines[n]
            z = np.full(len(v.xy), np.inf)
            z[v.own] = np.nan_to_num(np.asarray(self.elev(v.xy[v.own]), np.float64), nan=np.inf)
            c.ground[n] = z
        return float(c.ground[n][i])

    def _on(self, c, n, i):
        """(the places next to point i of line n of cell c [(cell, line, point)], whether the tunnel is open there)."""
        v, out = c.lines[n], []
        for j in (i - 1, i + 1):
            if not 0 <= j < len(v.xy):
                continue
            if v.own[j]:
                out.append((c, n, j))
                continue
            d = self._cell(tuple(self._keys(v.xy[j:j + 1])[0].tolist()))        # (the next cell's own copy of it)
            at, tree = d.trees.get(v.kind, (None, None))
            out += [(d, *q) for q in (at[tree.query_ball_point(v.xy[j], SAME_M)].tolist() if tree is not None else ()) if d.lines[q[0]].id == v.id]
        if 0 < i < len(v.xy) - 1:
            return out, False
        more = []
        for d in self._round(v.xy[i:i + 1], JOIN_M):
            at, tree = d.trees.get(v.kind, (None, None))
            more += [(d, *q) for q in (at[tree.query_ball_point(v.xy[i], JOIN_M)].tolist() if tree is not None else ()) if d.lines[q[0]].id != v.id]
        return out + more, not more

    def cutting(self, c, n, i, bank):
        """Whether the ground at point i of line n of cell c is the tunnel's cutting, bank (m) the ground beside it."""
        most = 0.5 * (self._height(c, n, i) + bank)
        name = lambda d, m, j: (d.lines[m].id, tuple(d.lines[m].xy[j].tolist()))
        todo, seen = [(self._height(c, n, i), name(c, n, i), 0)], {name(c, n, i)}
        at = [(c, n, i)]
        while todo:
            z, _name, k = heapq.heappop(todo)
            if not z < most:
                return False
            places, is_open = self._on(*at[k])
            if is_open:
                return True
            for q in places:
                if name(*q) not in seen:
                    seen.add(name(*q))
                    heapq.heappush(todo, (max(z, self._height(*q)), name(*q), len(at)))
                    at.append(q)
        return False
