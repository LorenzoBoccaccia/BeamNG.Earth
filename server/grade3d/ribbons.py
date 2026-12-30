"""The road's surface: each road a ribbon S(s, u), and one smooth (C1) surface where ribbons meet (#1100).

    Ribbon(xy, s, height, lean, half)     one path, on the ground, a deck and a tunnel's floor alike
    Surface(ribbons, rank)                the ribbons of an area as one surface
        .at(xy, of=None) -> At            height, gradient, owner and distance to the pavement's edge at points
        .on(i, s, u)                      the places (s, u) of ribbon i
        .edge(i, side, step)              an edge of ribbon i's carriageway
    surface(strips) -> Surface            of the solve's roads (outputs.Strip)

A ribbon's height at s m along and u m to the left of its line is z(s) + lean(s) u: z the solve's own curve, the
cubics with its heights and grades at the stations; lean and half (the carriageway's half width) C1 cubics through theirs. Its line is the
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
not at all from LEVEL_M, C1 between. Pure: nothing in the build lays its ground on this yet."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator

import grading as _grading

from . import outputs as _outputs
from . import surfaces as _surfaces

BAND_M = 2.0            # m past its carriageway's edge a ribbon's weight reaches
BEND = 0.85             # ... at most this share of the line's radius, so a point of the band has one foot on the line
CORNER = 1.25           # a line of a radius under this many half widths is cut there into two legs
TURN = np.pi / 2        # the most a stretch of a leg turns: its two ends are never beside each other
ASIDE = 1.5             # a line whose points are this many times as far apart as their stations steps aside there
LEVEL_M = 1.0           # m between two ribbons over one point from which they are two surfaces
SPREAD_M = 0.5          # m: a line's spline is this near its chords at most (the search for a point's stretches)
NEWTON = 3              # steps from the nearest chord to the foot on the spline (each squares what is left of centimetres)
X, Y, Z, LEAN, HALF, BAND = range(6)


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
    grades there); lean: its cross slope at s (m per m toward its left); half: its carriageway's half width at s, or one."""

    def __init__(self, xy, s, height, lean=0.0, half=3.0):
        s, xy = np.asarray(s, np.float64), np.asarray(xy, np.float64)[:, :2]
        keep = np.r_[True, np.diff(s) > 1e-6]
        self.s, self.xy = s[keep], xy[keep]
        if len(self.s) < 2:
            raise ValueError("a ribbon has two points at least")
        self.z = CubicHermiteSpline(self.s, *(np.broadcast_to(np.asarray(v, np.float64), s.shape)[keep] for v in height))
        self.lean, self.half = (_smooth(self.s, v if np.ndim(v) == 0 else np.asarray(v)[keep]) for v in (lean, half))
        self.legs = self._legs()

    @property
    def length(self):
        return float(self.s[-1])

    def _legs(self):
        """[(first, last sample, the line's spline)]: the line cut at its corners. A cut takes the tightest place of each bend too
        tight, and the legs are read again: a spline runs on past a corner in ripples of its own."""
        aside = np.flatnonzero(np.hypot(*np.diff(self.xy, axis=0).T) > ASIDE * np.diff(self.s) + 0.01)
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
        return d / max(float(np.hypot(*d)), 1e-9)

    def _corner(self, k):
        """The slope (2,) of the one plane that has the road's grade both along its way to the corner at sample k and from it."""
        s, w = self.s[k], float(self.half(self.s[k])) + BAND_M
        a, b = self._way(s, -w), self._way(s, w)
        return float(self.z(s, 1)) * (a + b) / max(1.0 + float(a @ b), 1e-9)

    def tables(self):
        """[(breakpoints (m + 1,), coefficients (4, m, 6) of X .. BAND, core (2,), whether each of its ends is a corner)] of the legs,
        each going straight on past its ends as far as its band reaches."""
        out = []
        corners = {a for a, _b, _l in self.legs} & {b for _a, b, _l in self.legs}
        for a, b, line in self.legs:
            s = self.s[a:b + 1]
            s0, s1 = s[0], s[-1]
            half = self.half(s)
            wide = _smooth(s, half)             # (the leg's own: past a step aside the carriageway may be another width)
            band = _smooth(s, np.minimum(half + BAND_M, BEND / np.maximum(_bend(line, s), 1e-9)))
            ease = []                           # (the corners' leans: (where, what is added there, over how far))
            for k, at in ((a, s0), (b, s1)):
                if k in corners:
                    t = line(at, 1)
                    want = float(self._corner(k) @ np.array([-t[1], t[0]])) / max(float(np.hypot(*t)), 1e-9)
                    add = float(np.clip(want, -_surfaces.STEEPEST, _surfaces.STEEPEST)) - float(self.lean(at))
                    # (1.5: a smoothstep's steepest slope over its mean one; the edge's climb by the slowest road's rate)
                    far = max(1.5 * abs(add) * float(self.half(at)) / _surfaces.EASE_GRADE[0], 2.0 * float(band(at)))
                    ease.append((at, add, min(far, s1 - s0)))
            cut = [c for at, _d, far in ease for c in (at - far, at + far)]
            brk = np.unique(np.r_[s, cut])
            brk = brk[(brk >= s0) & (brk <= s1)]
            brk = brk[np.r_[True, np.diff(brk) > 1e-9]]
            brk[-1] = s1
            left = brk[:-1]
            C = np.empty((4, len(left), 6))
            C[:, :, X:Z] = _cubic(line, left)
            for ch, f in ((Z, self.z), (LEAN, self.lean), (HALF, wide), (BAND, band)):
                C[:, :, ch] = _cubic(f, left)
            for at, add, far in ease:           # (add (1 - 3 v^2 + 2 v^3), v = |s - at| / far)
                on = np.abs((left + brk[1:]) / 2.0 - at) < far
                v, dv = np.abs(left[on] - at) / far, np.where(left[on] >= at, 1.0, -1.0) / far
                C[:, on, LEAN] += add * np.stack([2.0 * dv ** 3, (6.0 * v - 3.0) * dv ** 2, (6.0 * v * v - 6.0 * v) * dv,
                                                  1.0 - 3.0 * v * v + 2.0 * v ** 3])
            # (straight on past either end: its place and its slope there; the widths as they are)
            on = float(band.c[3].max(initial=0.0) + float(band(s1))) + 1.0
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
    none); out (n,): m past the nearest carriageway's edge, 0 or less on one; count (n,): the stretches that took part."""
    z: np.ndarray
    grad: np.ndarray
    own: np.ndarray
    out: np.ndarray
    count: np.ndarray


class Surface:
    """The ribbons as one surface; rank (k,): each one's place in the order of the roads (surfaces.order), their own order where None."""

    def __init__(self, ribbons, rank=None):
        self.ribbons = list(ribbons)
        rank = np.arange(len(self.ribbons)) if rank is None else np.asarray(rank)
        brk, coef, seg, pieces, at, rows = [], [], [], [], 0.0, 0
        self.leg0 = []                          # (each ribbon's legs: (core, what is added to a station in the tables))
        for r, rib in enumerate(self.ribbons):
            mine = []
            for (a, b, line), (g, c, core, open_) in zip(rib.legs, rib.tables()):
                move = at - g[0]
                at += g[-1] - g[0] + 1.0
                brk.append(g + move)
                coef.append(np.concatenate([c, np.zeros((4, 1, 6))], axis=1))       # (the gap to the next leg's: never read)
                mine.append((*core, move, g[0], g[-1]))
                s, xy = rib.s[a:b + 1], rib.xy[a:b + 1]
                turn = np.r_[0.0, np.cumsum(np.abs(_turns(line(s, 1))))]
                part = np.minimum((turn[:-1] / TURN).astype(np.int64), int(turn[-1] / TURN)) if len(s) > 2 else np.zeros(1, np.int64)
                far = float(np.max(c[3, :, BAND])) + SPREAD_M
                for q in np.unique(part):
                    k = np.flatnonzero(part == q)
                    pieces.append((r, s[k[0]] + move, s[k[-1] + 1] + move, open_[0] if k[0] == 0 else True,
                                   open_[1] if k[-1] == len(s) - 2 else True, g[0] + move, g[-1] + move))
                    seg.append(np.c_[xy[k], xy[k + 1], s[k] + move, s[k + 1] + move, np.full(len(k), len(pieces) - 1), np.full(len(k), far)])
            self.leg0.append(np.array(mine))
        coef = np.concatenate(coef, axis=1)
        self.brk, self.table = np.concatenate(brk), {"all": coef, "line": np.ascontiguousarray(coef[:, :, X:Z])}
        self.seg, self.piece = np.concatenate(seg), np.array(pieces, np.float64)
        self.rib = self.piece[:, 0].astype(np.int64)
        # (a ribbon's own stretches: the longest first, so that a sliver between two corners bends nothing)
        self.order = np.empty(len(pieces), np.int64)
        self.order[np.lexsort((self.piece[:, 1] - self.piece[:, 2], rank[self.rib]))] = np.arange(len(pieces))
        self.index = _grading._lane_index(self.seg[:, 0:2], self.seg[:, 2:4], self.seg[:, 7])

    def _read(self, s, channels="all"):
        """(value, slope, bend) (k, 6) each of the channels at the tables' stations s."""
        i = np.clip(np.searchsorted(self.brk, s, side="right") - 1, 0, len(self.brk) - 1)
        t = (s - self.brk[i])[:, None]
        c3, c2, c1, c0 = self.table[channels][:, i]
        return ((c3 * t + c2) * t + c1) * t + c0, (3.0 * c3 * t + 2.0 * c2) * t + c1, 6.0 * c3 * t + 2.0 * c2

    def _feet(self, x, y):
        """(point, piece, station) of the points and the pieces whose band may reach them, by point and rank: the foot on the
        piece's spline, from the nearest of its chords."""
        S = self.seg
        P, k = _grading._lane_pairs(x, y, S[:, 0:2], S[:, 2:4], S[:, 7], self.index)
        d = S[k, 2:4] - S[k, 0:2]
        qx, qy = x[P] - S[k, 0], y[P] - S[k, 1]
        L2 = np.maximum((d * d).sum(1), 1e-12)
        t = (qx * d[:, 0] + qy * d[:, 1]) / L2
        tc = np.clip(t, 0.0, 1.0)
        r2 = (qx - tc * d[:, 0]) ** 2 + (qy - tc * d[:, 1]) ** 2
        on = np.flatnonzero(r2 <= S[k, 7] ** 2)
        P, k, tc, r2 = P[on], k[on], tc[on], r2[on]
        q = S[k, 6].astype(np.int64)
        o = np.lexsort((r2, self.order[q], P))
        P, q, k, tc = P[o], q[o], k[o], tc[o]
        one = np.r_[True, (P[1:] != P[:-1]) | (q[1:] != q[:-1])] if len(P) else np.zeros(0, bool)
        P, q, k, tc = P[one], q[one], k[one], tc[one]
        s = S[k, 4] + tc * (S[k, 5] - S[k, 4])
        lo, hi, px, py = self.piece[q, 5], self.piece[q, 6], x[P], y[P]
        for _ in range(NEWTON):
            v, d1, d2 = self._read(s, "line")
            ex, ey = px - v[:, X], py - v[:, Y]
            f = ex * d1[:, X] + ey * d1[:, Y]
            slope = d1[:, X] ** 2 + d1[:, Y] ** 2 - ex * d2[:, X] - ey * d2[:, Y]
            s = np.clip(s + f / np.maximum(slope, 0.05), lo, hi)
        return P, q, s

    def at(self, xy, of=None):
        """The surface at the points xy (n, 2) (At): of the road whose band each is deepest in, or as ribbon of (one, or one a
        point) has it: nan where that ribbon's own band does not reach."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        n = len(xy)
        out = At(np.full(n, np.nan), np.full((n, 2), np.nan), np.full(n, -1, np.int64), np.full(n, np.inf), np.zeros(n, np.int64))
        if not n:
            return out
        P, q, s = self._feet(xy[:, 0], xy[:, 1])
        v, d1, d2 = self._read(s)
        ex, ey = xy[P, 0] - v[:, X], xy[P, 1] - v[:, Y]
        speed = np.maximum(np.hypot(d1[:, X], d1[:, Y]), 1e-9)
        tx, ty = d1[:, X] / speed, d1[:, Y] / speed
        u = ey * tx - ex * ty
        ds = d1[:, X:Z] / np.maximum(speed ** 2 - ex * d2[:, X] - ey * d2[:, Y], 0.05)[:, None]        # (the station's gradient)
        du = np.c_[-ty, tx]
        z = v[:, Z] + v[:, LEAN] * u
        dz = (d1[:, Z] + d1[:, LEAN] * u)[:, None] * ds + v[:, LEAN, None] * du
        over = np.where(s < self.piece[q, 1], s - self.piece[q, 1], np.maximum(s - self.piece[q, 2], 0.0))
        R2 = v[:, BAND] ** 2
        rho = (u * u + over * over) / R2
        b = np.square(np.maximum(1.0 - rho, 0.0))
        drho = (2.0 * u[:, None] * du + (2.0 * over - rho * 2.0 * v[:, BAND] * d1[:, BAND])[:, None] * ds) / R2[:, None]
        db = -2.0 * np.maximum(1.0 - rho, 0.0)[:, None] * drho
        # (how far past the carriageway: past a road's own end from the end's line, past a corner round it)
        corner = np.where(over < 0.0, self.piece[q, 3], self.piece[q, 4]) > 0
        side = np.abs(u) - v[:, HALF]
        past = np.where(corner & (over != 0.0), np.hypot(u, over) - v[:, HALF],
                        np.where(over != 0.0, np.hypot(np.maximum(side, 0.0), over), side))
        # (the ribbon each point is seen from: its deepest there)
        r = self.rib[q]
        ok = b > 0.0
        if of is not None:
            ok &= r == np.broadcast_to(np.asarray(of), (n,))[P]
        k = np.flatnonzero(ok)
        if not len(k):
            return out
        k = k[np.lexsort((-b[k], P[k]))]
        k = k[np.r_[True, P[k][1:] != P[k][:-1]]]
        ref, dref = np.full(n, np.nan), np.zeros((n, 2))
        ref[P[k]], dref[P[k]], out.own[P[k]] = z[k], dz[k], r[k]
        # (another level takes no part)
        off = z - ref[P]
        g = np.clip((np.abs(off) - LEVEL_M / 2.0) / (LEVEL_M / 2.0), 0.0, 1.0)
        near = 1.0 - g * g * (3.0 - 2.0 * g)
        dnear = (-6.0 * g * (1.0 - g) * np.sign(off) / (LEVEL_M / 2.0))[:, None] * (dz - dref[P])
        w, dw = b * near, db * near[:, None] + b[:, None] * dnear
        keep = np.isfinite(off) & (w > 0.0)
        P, z, dz, w, dw, past = P[keep], z[keep], dz[keep], w[keep], dw[keep], past[keep]
        np.minimum.at(out.out, P, past)
        out.count[:] = np.bincount(P, minlength=n)
        # (the ribbons' own order, one place of it at a time: left = the product of (1 - w) so far)
        left, dleft, num, dnum = np.ones(n), np.zeros((n, 2)), np.zeros(n), np.zeros((n, 2))
        first = np.r_[0, np.cumsum(out.count)[:-1]]
        place = np.arange(len(P)) - first[P]
        for m in range(int(out.count.max(initial=0))):
            i = np.flatnonzero(place == m)
            p, wi = P[i], w[i]
            share, dshare = left[p] * wi, dleft[p] * wi[:, None] + left[p][:, None] * dw[i]
            num[p] += share * z[i]
            dnum[p] += dshare * z[i][:, None] + share[:, None] * dz[i]
            left[p], dleft[p] = left[p] * (1.0 - wi), dleft[p] * (1.0 - wi)[:, None] - left[p][:, None] * dw[i]
        p = np.flatnonzero(out.count > 0)
        den = 1.0 - left[p]
        good = den > 1e-12
        p, den = p[good], den[good]
        out.z[p] = num[p] / den
        out.grad[p] = (dnum[p] + out.z[p][:, None] * dleft[p]) / den[:, None]
        return out

    def on(self, i, s, u=0.0):
        """(k, 2) the places s m along ribbon i and u m to its left (at a corner, on the leg the station is on)."""
        s = np.atleast_1d(np.asarray(s, np.float64))
        legs = self.leg0[i]
        k = np.clip(np.searchsorted(legs[:, 0], s, side="right") - 1, 0, len(legs) - 1)
        v, d, _dd = self._read(np.clip(s, legs[k, 3], legs[k, 4]) + legs[k, 2])
        d = d[:, X:Z] / np.maximum(np.hypot(d[:, X], d[:, Y]), 1e-9)[:, None]
        return v[:, X:Z] + np.reshape(np.broadcast_to(u, s.shape), (-1, 1)) * np.c_[-d[:, 1], d[:, 0]]

    def edge(self, i, side, step=1.0):
        """((k, 3), s) the edge of ribbon i's carriageway (side 1 its left, -1 its right) on the surface, every step m, and the
        stations. Inside a corner the two legs' edges cross: a place on the other leg's pavement is left out."""
        rib = self.ribbons[i]
        s = np.linspace(0.0, rib.length, max(int(np.ceil(rib.length / step)), 1) + 1)
        xy = self.on(i, s, side * rib.half(s))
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


def _turns(d):
    a, b = d[:-1], d[1:]
    return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
