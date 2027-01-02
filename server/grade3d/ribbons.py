"""The road's surface: each road a ribbon S(s, u), and one smooth (C1) surface where ribbons meet (#1100).

    Ribbon(xy, s, height, lean, half)     one path, on the ground, a deck and a tunnel's floor alike
    Surface(ribbons, rank)                the ribbons of an area as one surface
        .at(xy, of=None) -> At            height, gradient, owner and distance to the pavement's edge at points
        .on(i, s, u)                      the places (s, u) of ribbon i
        .edge(i, side, step)              an edge of ribbon i's carriageway
    surface(strips) -> Surface            of the solve's roads (outputs.Strip)
    ground(strips, plans) -> Surface      of what of them lies on the ground, as wide as built

A ribbon's height at s m along and u m to the left of its line is z(s) + lean(s) u: z the solve's own curve, the
cubics with its heights and grades at the stations; lean and the carriageway's half widths (its left's and its right's) C1 cubics through
theirs. Its line is the
natural cubic spline through the path's points, so that s and u are smooth in x and y. A spline as tight as the road is wide
would fold, so the line is cut at such a corner into legs, each running straight on past its ends, and the legs meet as two
roads do. A leg leans into its corner so that both lie on the one plane that has the road's grade along each of them. Where the
line steps aside (its lanes change, and with them the middle of its carriageway) it is cut into two legs side by side.

Where ribbons meet, the surface is a blend with smooth weights of compact support. With b_i(x, y) = (1 - (r / R)^2)^2 the band of
ribbon i (r: m from its line; R: BAND_M past its carriageway) and the ribbons in the order of their rank,

    w_i = b_i prod_{j before i} (1 - b_j),        S = sum w_i S_i / sum w_i.

- Each b_i is C1 and reaches 0 with slope 0 at its band's edge. So S is C1 wherever any ribbon is, and outside the others' bands it
  is S_i itself: every ribbon is trimmed where another's band begins, and both the height and the slope match there.
- sum w_i = 1 - prod (1 - b_i) is over 0 on every carriageway, for any number of roads at any angles: no case of a merge, a
  fork or a crossing is told apart, no outline is traced and nothing is solved.
- On the line of the first in rank b = 1, so its solved height is kept there exactly.
- Where two ribbons differ by d and that hardly changes, the blend adds at most 8 |d| / R^2 to the second derivative.

Two roads at two levels are two surfaces: seen from ribbon i (of), another takes part whole within LEVEL_M / 2 of its height and
not at all from LEVEL_M, C1 between. The query is earthfast.RoadSurface (roadsurface.rs); the tables are made here. Pure: nothing
in the build lays its ground on this yet."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator

import dnp
import fast
import grading as _grading
import roads as _roads

from . import outputs as _outputs
from . import surfaces as _surfaces

BAND_M = 2.0            # m past its carriageway's edge a ribbon's weight reaches
EDGE_M = 0.05           # ... and at least, where its ground ends at its carriageway's edge
BEND = 0.85             # ... at most this share of the line's radius, so a point of the band has one foot on the line
CORNER = 1.25           # a line of a radius under this many half widths is cut there into two legs
TURN = np.pi / 2        # the most a stretch of a leg turns: its two ends are never beside each other
ASIDE = 1.5             # a line whose points are this many times as far apart as their stations steps aside there
LEVEL_M = 1.0           # m between two ribbons over one point from which they are two surfaces
SPREAD_M = 0.5          # m: a line's spline is this near its chords at most (the search for a point's stretches)
NEAR_M = 0.5            # m: two of a road's plans this near along it go on into each other
JUMP_M = 0.5            # m along a road over which its edge goes from one wall's line to the next one's
CELL_M = 16.0           # m: the side of the grid that pairs points and chords
X, Y, Z, LEAN, HALF, BAND = 0, 1, 2, 3, 4, 6       # a table's channels: HALF and BAND the left's, then the right's
CHANNELS = 8


def _cubic(f, at):
    """(4, len(at)) the powers' coefficients (highest first) of the piecewise cubic f from each of the breakpoints at."""
    return np.stack([f(at, 3) / 6.0, f(at, 2) / 2.0, f(at, 1), f(at)])


def _smooth(s, v):
    """The C1 cubic through v at stations s, monotone between them; a constant where v is a number or has one station."""
    v = np.asarray(v, np.float64)
    if v.ndim == 0 or len(v) == 1:
        v = np.full(len(s), float(v.ravel()[0]))
    return PchipInterpolator(s, v)


class Ribbon:
    """One path's surface: its points xy (n, 2) at stations s (ascending from 0), height: (the heights at s, the
    grades there); lean: its cross slope at s (m per m toward its left); half: its carriageway's half width: one, one at each s, or
    (stations, (k, 4) there: left, right, and how far from the line its band reaches on the left, on the right). reach: m the surface goes on past its first and its last point (as far as its band: inf).
    yields: a road at another level over it has the point."""

    def __init__(self, xy, s, height, lean=0.0, half=3.0, reach=(np.inf, np.inf), yields=False):
        s, xy = np.asarray(s, np.float64), np.asarray(xy, np.float64)[:, :2]
        keep = np.r_[True, np.diff(s) > 1e-6]
        self.s, self.xy = s[keep], xy[keep]
        if len(self.s) < 2:
            raise ValueError("a ribbon has two points at least")
        self.z = CubicHermiteSpline(self.s, *(np.broadcast_to(np.asarray(v, np.float64), s.shape)[keep] for v in height))
        self.lean = _smooth(self.s, lean if np.ndim(lean) == 0 else np.asarray(lean)[keep])
        self.reach, self.yields = reach, bool(yields)
        if isinstance(half, tuple):
            self.wide = np.asarray(half[0], np.float64), np.asarray(half[1], np.float64)
        else:
            v = np.broadcast_to(np.asarray(half, np.float64), s.shape)[keep]
            self.wide = self.s, np.c_[v, v, v + BAND_M, v + BAND_M]
        self.sides = _smooth(self.wide[0], self.wide[1][:, :2])
        self.legs = self._legs()

    def half(self, s):
        """The half width of its carriageway's wider side at the stations s."""
        return self.sides(s).max(-1)

    @property
    def length(self):
        return float(self.s[-1])

    def _legs(self):
        """[(first, last sample, the line's spline)]: the line cut at its corners. A cut takes the tightest place of each bend too
        tight, and the legs are read again: a spline runs on past a corner in ripples of its own."""
        aside = np.flatnonzero(dnp.hypot(*np.diff(self.xy, axis=0).T) > ASIDE * np.diff(self.s) + 0.01)
        half, out = self.half(self.s), []
        todo = [(a, b) for a, b in zip(np.r_[0, aside + 1].tolist(), np.r_[aside, len(self.s) - 1].tolist()) if b > a]
        while todo:
            a, b = todo.pop()
            line = CubicSpline(self.s[a:b + 1], self.xy[a:b + 1], bc_type="natural")
            bend = _bend(line, self.s[a:b + 1]) * half[a:b + 1] * CORNER
            tight = np.flatnonzero(bend[1:-1] > 1.0) + 1
            if len(tight):
                k = a + int(tight[np.argmax(bend[tight])])
                todo += [(k, b), (a, k)]
            else:
                out.append((a, b, line))
        return sorted(out, key=lambda leg: leg[0])

    def _way(self, s, step):
        """The unit direction from the line's place s to the one step m on (or back)."""
        d = np.array([np.interp(s + step, self.s, v) - np.interp(s, self.s, v) for v in self.xy.T]) * np.sign(step)
        return d / max(float(dnp.hypot(*d)), 1e-9)

    def _corner(self, k):
        """The slope (2,) of the one plane that has the road's grade both along its way to the corner at sample k and from it."""
        s, w = self.s[k], float(self.half(self.s[k])) + BAND_M
        a, b = self._way(s, -w), self._way(s, w)
        return float(self.z(s, 1)) * (a + b) / max(1.0 + float(a @ b), 1e-9)

    def tables(self):
        """[(breakpoints (m + 1,), coefficients (4, m, CHANNELS), core (2,), whether each of its ends is a corner)] of the legs,
        each going straight on past its ends as far as its band reaches."""
        out = []
        corners = {a for a, _b, _l in self.legs} & {b for _a, b, _l in self.legs}
        for a, b, line in self.legs:
            s = self.s[a:b + 1]
            s0, s1 = s[0], s[-1]
            # (the leg's own widths: past a step aside the carriageway may be another width)
            ws, wv = self.wide
            at = np.unique(np.r_[s0, s1, s, ws[(ws > s0) & (ws < s1)]])
            most = BEND / np.maximum(_bend(line, at), 1e-9)
            left, right, *band = (np.interp(at, ws, v) for v in wv.T)
            wide = _smooth(at, np.stack([left, right, *(np.minimum(v, most) for v in band)], axis=1))       # (HALF's and BAND's channels)
            ease = []                           # (the corners' leans: (where, what is added there, over how far))
            for k, at in ((a, s0), (b, s1)):
                if k in corners:
                    t = line(at, 1)
                    want = float(self._corner(k) @ np.array([-t[1], t[0]])) / max(float(dnp.hypot(*t)), 1e-9)
                    add = float(np.clip(want, -_surfaces.STEEPEST, _surfaces.STEEPEST)) - float(self.lean(at))
                    # (1.5: a smoothstep's steepest slope over its mean one; the edge's climb by the slowest road's rate)
                    far = max(1.5 * abs(add) * float(self.half(at)) / _surfaces.EASE_GRADE[0], 2.0 * float(wide(at)[2:].max()))
                    ease.append((at, add, min(far, s1 - s0)))
            cut = [c for at, _d, far in ease for c in (at - far, at + far)]
            brk = np.unique(np.r_[wide.x, cut])
            brk = brk[(brk >= s0) & (brk <= s1)]
            brk = brk[np.r_[True, np.diff(brk) > 1e-9]]
            brk[-1] = s1
            left = brk[:-1]
            C = np.empty((4, len(left), CHANNELS))
            C[:, :, X:Z] = _cubic(line, left)
            C[:, :, Z], C[:, :, LEAN], C[:, :, HALF:] = _cubic(self.z, left), _cubic(self.lean, left), _cubic(wide, left)
            for at, add, far in ease:           # (add (1 - 3 v^2 + 2 v^3), v = |s - at| / far)
                on = np.abs((left + brk[1:]) / 2.0 - at) < far
                v, dv = np.abs(left[on] - at) / far, np.where(left[on] >= at, 1.0, -1.0) / far
                C[:, on, LEAN] += add * np.stack([2.0 * dv ** 3, (6.0 * v - 3.0) * dv ** 2, (6.0 * v * v - 6.0 * v) * dv,
                                                  1.0 - 3.0 * v * v + 2.0 * v ** 3])
            # (straight on past either end: its place and its slope there; the widths as they are)
            on = float((wide.c[3][:, 2:].max(0) + wide(s1)[2:]).max()) + 1.0
            d = brk[-1] - brk[-2]
            c3, c2, c1, c0 = C[:, -1]
            end = np.stack([0 * c0, 0 * c0, ((3 * c3 * d) + 2 * c2) * d + c1, ((c3 * d + c2) * d + c1) * d + c0])
            pre = np.stack([0 * c0, 0 * c0, C[2, 0], C[3, 0] - on * C[2, 0]])
            for row, v0 in ((pre, C[3, 0]), (end, end[3].copy())):
                row[2, HALF:], row[3, HALF:] = 0.0, v0[HALF:]
            out.append((np.r_[s0 - on, brk, s1 + on], np.concatenate([pre[:, None], C, end[:, None]], axis=1), (s0, s1),
                        (a > 0, b < len(self.s) - 1)))
        return out


def _bend(line, s):
    """The curvature (1/m) of the plan spline line at its stations s."""
    d, c = line(s, 1), line(s, 2)
    return np.abs(d[:, 0] * c[:, 1] - d[:, 1] * c[:, 0]) / np.maximum((d * d).sum(1), 1e-9) ** 1.5


@dataclass
class At:
    """The surface at points: z (n,) and its gradient (n, 2), nan where no band reaches; own (n,): the ribbon the point is on (-1:
    none); out (n,): m past the nearest carriageway's edge, 0 or less on one; share (n,): how much of the ground there is the roads',
    1 on a carriageway, falling to 0 with slope 0 at its band's edge; count (n,): the stretches that took part."""
    z: np.ndarray
    grad: np.ndarray
    own: np.ndarray
    out: np.ndarray
    share: np.ndarray
    count: np.ndarray


class Surface:
    """The ribbons as one surface; rank (k,): each one's place in the order of the roads (surfaces.order), their own order where None."""

    def __init__(self, ribbons, rank=None):
        self.ribbons = list(ribbons)
        self.kernel = None                      # (no ribbon: no point has a surface)
        if not self.ribbons:
            return
        rank = np.arange(len(self.ribbons)) if rank is None else np.asarray(rank)
        brk, coef, seg, pieces, at, rows = [], [], [], [], 0.0, 0
        self.leg0 = []                          # (each ribbon's legs: (core, what is added to a station in the tables))
        for r, rib in enumerate(self.ribbons):
            mine = []
            for (a, b, line), (g, c, core, open_) in zip(rib.legs, rib.tables()):
                move = at - g[0]
                at += g[-1] - g[0] + 1.0
                brk.append(g + move)
                coef.append(np.concatenate([c, np.zeros((4, 1, CHANNELS))], axis=1))       # (the gap to the next leg's: never read)
                mine.append((*core, move, g[0], g[-1]))
                s, xy = rib.s[a:b + 1], rib.xy[a:b + 1]
                turn = np.r_[0.0, np.cumsum(np.abs(_turns(line(s, 1))))]
                part = np.minimum((turn[:-1] / TURN).astype(np.int64), int(turn[-1] / TURN)) if len(s) > 2 else np.zeros(1, np.int64)
                far = float(np.max(c[3, :, BAND:])) + SPREAD_M
                # (m it reaches past its road's ends: a leg cut at a corner runs on past it, and no further past the road's end than the road)
                past = lambda from_, to: (rib.reach[0] + from_ - rib.s[0], rib.reach[1] + rib.s[-1] - to)
                for q in np.unique(part):
                    k = np.flatnonzero(part == q)
                    pieces.append((r, s[k[0]] + move, s[k[-1] + 1] + move, open_[0] if k[0] == 0 else True,
                                   open_[1] if k[-1] == len(s) - 2 else True, g[0] + move, g[-1] + move,
                                   *past(s[k[0]], s[k[-1] + 1]), rib.yields))
                    seg.append(np.c_[xy[k], xy[k + 1], s[k] + move, s[k + 1] + move, np.full(len(k), len(pieces) - 1), np.full(len(k), far)])
            self.leg0.append(np.array(mine))
        coef = np.concatenate(coef, axis=1)
        self.brk, self.line = np.concatenate(brk), coef[:, :, X:Z]
        self.seg, self.piece = np.concatenate(seg), np.array(pieces, np.float64)
        self.rib = self.piece[:, 0].astype(np.int64)
        # (a ribbon's own stretches: the longest first, so that a sliver between two corners bends nothing)
        self.order = np.empty(len(pieces), np.int64)
        self.order[np.lexsort((self.piece[:, 1] - self.piece[:, 2], rank[self.rib]))] = np.arange(len(pieces))
        fast.require(715, "RoadSurface")
        c, p, i32 = np.ascontiguousarray, self.piece, np.int32
        self.kernel = fast._ef.RoadSurface(
            self.brk, c(coef.transpose(1, 2, 0)), c(self.seg[:, [0, 1, 2, 3, 4, 5, 7]]), self.seg[:, 6].astype(i32), c(p[:, [1, 2, 5, 6, 7, 8]]),
            (p[:, [3, 4, 9]] > 0) @ np.array([1, 2, 4], np.uint8), self.rib.astype(i32), self.order.astype(i32), CELL_M, LEVEL_M)

    def at(self, xy, of=None):
        """The surface at the points xy (n, 2) (At): of the road whose carriageway each is deepest in or nearest to, or as ribbon of (one, or one a
        point) has it: nan where that ribbon's own band does not reach."""
        x, y = np.asarray(xy, np.float64).reshape(-1, 2).T
        if self.kernel is None:
            n = len(x)
            return At(np.full(n, np.nan), np.full((n, 2), np.nan), np.full(n, -1, np.int32), np.full(n, np.inf), np.zeros(n), np.zeros(n, np.int32))
        z, gx, gy, out, share, own, count = self.kernel.at(x, y, None if of is None else np.atleast_1d(np.asarray(of)).astype(np.int32))
        return At(z, np.c_[gx, gy], own, out, share, count)

    def on(self, i, s, u=0.0):
        """(k, 2) the places s m along ribbon i and u m to its left (at a corner, on the leg the station is on)."""
        s = np.atleast_1d(np.asarray(s, np.float64))
        legs = self.leg0[i]
        k = np.clip(np.searchsorted(legs[:, 0], s, side="right") - 1, 0, len(legs) - 1)
        s = np.clip(s, legs[k, 3], legs[k, 4]) + legs[k, 2]
        i = np.clip(np.searchsorted(self.brk, s, side="right") - 1, 0, len(self.brk) - 1)
        t, (c3, c2, c1, c0) = (s - self.brk[i])[:, None], self.line[:, i]
        d = (3.0 * c3 * t + 2.0 * c2) * t + c1
        d = d / np.maximum(dnp.hypot(d[:, X], d[:, Y]), 1e-9)[:, None]
        return ((c3 * t + c2) * t + c1) * t + c0 + np.reshape(np.broadcast_to(u, s.shape), (-1, 1)) * np.c_[-d[:, 1], d[:, 0]]

    def end(self, i, xy):
        """(n, 2) of the two ends of ribbon i (n,), the nearer to each point xy (n, 2)."""
        i, xy = np.asarray(i), np.asarray(xy, np.float64)
        ends = np.array([(r.xy[0], r.xy[-1]) for r in self.ribbons])[i]
        far = dnp.hypot(ends[..., 0] - xy[:, None, 0], ends[..., 1] - xy[:, None, 1])
        return ends[np.arange(len(xy)), far.argmin(1)]

    def ahead(self, i, xy, out):
        """(n,) whether each point xy (n, 2), out m from the carriageway of ribbon i (n,), lies ahead of an end of it, not along its side."""
        r = np.array([(r.xy[0], r.xy[-1], r.xy[1], r.xy[-2], r.half(r.s[[0, -1]])) for r in self.ribbons])[np.asarray(i)]
        ends, way, half = r[:, :2], r[:, :2] - r[:, 2:4], r[:, 4]
        to = np.asarray(xy, np.float64)[:, None] - ends
        return (((to * way).sum(2) > 0.0) & (dnp.hypot(to[..., 0], to[..., 1]) <= np.asarray(out)[:, None] + half)).any(1)

    def edge(self, i, side, step=1.0):
        """((k, 3), s) the edge of ribbon i's carriageway (side 1 its left, -1 its right) on the surface, every step m, and the
        stations. Inside a corner the two legs' edges cross: a place on the other leg's pavement is left out."""
        rib = self.ribbons[i]
        s = np.linspace(0.0, rib.length, max(int(np.ceil(rib.length / step)), 1) + 1)
        xy = self.on(i, s, side * rib.sides(s)[:, 0 if side > 0 else 1])
        got = self.at(xy, i)
        keep = got.out >= -0.05
        return np.c_[xy, got.z][keep], s[keep]


def surface(strips):
    """The Surface of the roads strips (outputs.Strip), in the solve's order of them (surfaces.order)."""
    o = _outputs
    ribs = [Ribbon(st.at[:, [o.X, o.Y]], st.at[:, o.S], (st.at[:, o.Z], st.at[:, o.GRADE]), st.at[:, o.LEAN], st.at[:, o.HALF]) for st in strips]
    rank = np.empty(len(ribs), np.int64)
    rank[sorted(range(len(ribs)), key=lambda i: ([-v for v in strips[i].rank], strips[i].at[0].tolist()))] = np.arange(len(ribs))
    return Surface(ribs, rank)


def deck_lean(strips, surf, fid, xy, half):
    """(k,) the cross slope (m per m toward its left) of the slab of road fid's deck along its line xy (k, 2), half m wide on each side:
    between its two edges on surf, the Surface of strips (outputs.Strip), so its own lean and, where another road lies over it, the one
    surface of both. 0 where the solve has no deck of that road; its edges are read no farther out than its lanes."""
    o, xy = _outputs, np.asarray(xy, np.float64)[:, :2]
    d = np.gradient(xy, axis=0)
    left = np.c_[-d[:, 1], d[:, 0]] / np.maximum(dnp.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    out = np.full(len(xy), np.nan)
    for i, st in enumerate(strips):
        if any(m in ("deck", "set") and o.road_of(f) == o.road_of(fid) for f, m, _a in st.parts):
            w = min(float(half), float(st.at[:, o.HALF].min()))
            a, b = (surf.at(xy + u * left, i).z for u in (w, -w))
            out = np.where(np.isfinite(out), out, (a - b) / (2.0 * w))
    return np.nan_to_num(out)


class Ground(Surface):
    """The Surface of the roads on the ground, ribbons, each place as high as the one surface of them and the decks at their level there
    (a deck ends at its joint: what climbs on past it is no road's ground)."""

    def __init__(self, ribbons, decks=(), rank=None):
        super().__init__(ribbons)
        self.whole = Surface([*ribbons, *decks], rank) if len(ribbons) and len(decks) else None

    def at(self, xy, of=None):
        got = super().at(xy, of)
        on = np.flatnonzero(got.share > 0.0)
        if self.whole is not None and len(on):
            both = self.whole.at(np.asarray(xy, np.float64).reshape(-1, 2)[on], got.own[on])
            got.z[on], got.grad[on] = both.z, both.grad
        return got


def ground(strips, plans):
    """The Ground of what of the roads strips lies on the ground: where a plan of plans [(feature id, grading.Plan)] is of that road and
    along it, as wide on each side as the plan is built. It goes on past the end of such a stretch, round it as far as its band is from
    its line (the first metres of the deck it goes on into), at a tunnel's cover by the joint alone: the plan of a tunnel's mouth, which goes in under the cover, is no road's ground. A
    tunnel's open section yields to a road at another level, and goes on past its ends by the joint alone."""
    by = {}
    for fid, p in plans:
        if str(fid).endswith(tuple(_grading.TUNNEL_TAG + m for m in _grading.MOUTHS)):
            continue
        by.setdefault(_outputs.road_of(_grading._tunnel_feature(str(fid))), []).append(p)
    out, decks, o = [], [], _outputs
    for st in strips:
        roads = {o.road_of(f) for f, _m, _a in st.parts}
        got = [g for road in sorted(roads) for p in by.get(road, ()) for g in _along(st, p, road)]
        mine = _stretches(st, got)
        for a, b in _off_ground(st, mine):
            cut = _between(st.at, a, b)
            decks.append((([-v for v in st.rank], st.at[0].tolist(), a),
                          Ribbon(cut[:, [o.X, o.Y]], cut[:, o.S] - a, (cut[:, o.Z], cut[:, o.GRADE]), cut[:, o.LEAN], cut[:, o.HALF],
                                 [_roads.PORTAL_JOIN_M] * 2)))
        for a, b, trench, at, wide in mine:
            cut = _between(st.at, a, b)
            tube = [trench or _covered(st, v) for v in (a, b)]
            rib = Ribbon(cut[:, [o.X, o.Y]], cut[:, o.S] - a, (cut[:, o.Z], cut[:, o.GRADE]), cut[:, o.LEAN], (at - a, wide),
                         [_roads.PORTAL_JOIN_M if t else np.inf for t in tube], trench)
            out.append((([-v for v in st.rank], st.at[0].tolist(), a), rib))
    out.sort(key=lambda q: q[0])
    rank = np.empty(len(out) + len(decks), np.int64)
    rank[sorted(range(len(rank)), key=lambda i: (out + decks)[i][0])] = np.arange(len(rank))
    return Ground([r for _k, r in out], [r for _k, r in decks], rank)


def _off_ground(st, mine):
    """[(first station, last)] of the strip st's stretches neither on the ground (_stretches' mine) nor in a tunnel: its decks,
    each one from end to end, whatever parts the map has it in."""
    s, out, a = st.at[:, _outputs.S], [], 0.0
    tubes = [(s[first], s[last]) for (_f, m, first), last in zip(st.parts, st.to()) if m == "cut"]
    for first, last in sorted([(g[0], g[1]) for g in mine] + tubes) + [(s[-1], s[-1])]:
        out.append((a, first))
        a = max(a, last)
    return [(a, b) for a, b in out if b - a > JUMP_M]


def _between(at, a, b):
    """The strip's samples at between the stations a and b, with one of its own at each of the two: on its solved curve."""
    o, s = _outputs, at[:, _outputs.S]
    ends = np.array([a, b])
    row = np.stack([np.interp(ends, s, v) for v in at.T], axis=1)
    z = CubicHermiteSpline(s, at[:, o.Z], at[:, o.GRADE])
    row[:, o.Z], row[:, o.GRADE] = z(ends), z(ends, 1)
    mid = (s > a + NEAR_M) & (s < b - NEAR_M)
    return np.concatenate([row[:1], at[mid], row[1:]])


def _covered(st, s):
    """Is the station s of the strip st in a tunnel, or at its entrance?"""
    v = st.at[:, _outputs.S]
    return any(m == "cut" and v[a] - NEAR_M <= s <= v[b] + NEAR_M for (_f, m, a), b in zip(st.parts, st.to()))


def _along(st, p, road):
    """[(stations (k,), widths (k, 4) as Ribbon's half, trench)] of the stretches where the plan p of the road runs along the strip st,
    ascending: a road that leaves the strip by more than its own core and comes back to it is not along it between. Only where
    the strip is that road: one that comes back to its own start has two stations there."""
    o, xy = _outputs, np.asarray(p.xy, np.float64)[:, :2]
    line = st.at[:, [o.X, o.Y]]
    lo, hi = np.minimum(line[:-1], line[1:]), np.maximum(line[:-1], line[1:])
    mine = np.zeros(len(lo), bool)
    for (f, _m, first), last in zip(st.parts, st.to()):
        if o.road_of(f) == road:                    # (a part's first sample may lie past the node its road starts at)
            mine[max(first - 1, 0):last + 1] = True
    near = np.flatnonzero(mine & ((hi >= xy.min(0) - NEAR_M) & (lo <= xy.max(0) + NEAR_M)).all(1))
    if not len(near):
        return []
    a, d = line[near], line[near + 1] - line[near]
    q = xy[:, None] - a[None]
    t = np.clip((q * d).sum(2) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
    r = dnp.hypot(q[..., 0] - t * d[:, 0], q[..., 1] - t * d[:, 1])
    k = r.argmin(1)
    i = np.arange(len(xy))
    g = near[k]
    s = st.at[g, o.S] + t[i, k] * (st.at[g + 1, o.S] - st.at[g, o.S])
    # (the solve moves a road's end to its junction, and its samples cut a sharp corner: the plan is along the road while it is on its
    # core)
    on = r[i, k] <= max(p.half, p.road_half, NEAR_M)
    if on.sum() < 2:
        return []
    more = 0.0 if p.widen is None else np.asarray(p.widen, np.float64)
    less = np.zeros((len(xy), 2))
    if p.cut is not None and p.cut.shape[1] >= 12:
        c = np.nan_to_num(np.asarray(p.cut, np.float64)[:, 8:12])
        less = np.c_[np.r_[c[:, 0], c[-1, 1]], np.r_[c[:, 2], c[-1, 3]]]
    wide = np.minimum(np.reshape(p.road_half + more, (-1, 1)), np.maximum(np.reshape(p.half + more, (-1, 1)) - less, 0.0))
    # (its band ends with its core, and where the grading ends its ground on that side: a wall, the edge of the road beside it)
    band = np.broadcast_to(np.reshape(np.maximum(p.half, p.road_half) + more, (-1, 1)), less.shape)
    wall = np.full((len(xy) - 1, 2), np.inf)
    if p.cut is not None:
        wall = np.asarray(p.cut, np.float64)[:, [0, 3]]
        wall = np.where(np.isfinite(wall), wall, np.inf)
    # (its edges where the plan has them, which may run beside the solve's line)
    ways, u = np.sign(s[-1] - s[0]) or 1.0, (d[k, 0] * q[i, k, 1] - d[k, 1] * q[i, k, 0]) / np.maximum(dnp.hypot(d[k, 0], d[k, 1]), 1e-9)

    def built(wall):
        b = np.minimum(band, wall)
        w = np.minimum(wide, b)
        return np.maximum(np.c_[w, np.clip(b, w + EDGE_M, w + BAND_M)] + (ways * u)[:, None] * np.array([1.0, -1.0, 1.0, -1.0]), 0.0)
    # (a wall's line is a segment's: at a point between two the road has the width of the one before it and that of the one after)
    pre, post = built(np.r_[wall[:1], wall]), built(np.r_[wall, wall[-1:]])
    step, went = dnp.hypot(*np.diff(xy, axis=0).T), np.abs(np.diff(s))
    goes = on[1:] & on[:-1] & (went <= step + 2.0 * max(p.road_half, NEAR_M))
    out = []
    for run in np.split(np.arange(len(xy)), np.flatnonzero(~goes) + 1):
        if len(run) < 2:
            continue
        gap = np.diff(s[run])
        far = np.minimum(np.abs(np.r_[0.0, gap]), np.abs(np.r_[gap, 0.0])) / 3.0
        far = np.where((pre[run] != post[run]).any(1), np.minimum(far, JUMP_M / 2.0), 0.0) * (np.sign(s[run[-1]] - s[run[0]]) or 1.0)
        v = np.c_[s[run] - far, s[run] + far].ravel()[1:-1]
        w = np.stack([pre[run], post[run]], axis=1).reshape(-1, 4)[1:-1]
        if v[-1] < v[0]:
            v, w = v[::-1], w[::-1][:, [1, 0, 3, 2]]
        keep = np.r_[True, np.diff(np.maximum.accumulate(v)) > 1e-3]
        if keep.sum() >= 2:
            out.append((v[keep], w[keep], bool(p.open_tunnel or p.tunnel_section)))
    return out


def _stretches(st, plans):
    """[(first station, last, trench, stations (k,), widths (k, 4))] of the strip st's stretches with a plan (_along's plans): the
    cells' copies of one plan are one, and a trench is a stretch of its own."""
    out = []
    for trench in (False, True):
        mine = sorted((p for p in plans if p[2] == trench), key=lambda p: (p[0][0], -p[0][-1]))
        runs = []
        for at, wide, _t in mine:
            if runs and at[0] <= runs[-1][0][-1] + NEAR_M:
                new = at > runs[-1][0][-1] + 1e-3
                s, w = runs[-1]
                if at[0] >= s[-1] - NEAR_M:         # (one plan's end is the next's start: as wide there as the wider)
                    w = np.r_[w[:-1], [np.maximum(w[-1], wide[0])]]
                runs[-1] = np.r_[s, at[new]], np.r_[w, wide[new]]
            else:
                runs.append((at, wide))
        for at, wide in runs:
            if at[-1] - at[0] > NEAR_M:
                out.append((float(at[0]), float(at[-1]), trench, at, wide))
    return sorted(out, key=lambda q: q[0])


def _turns(d):
    a, b = d[:-1], d[1:]
    return dnp.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
