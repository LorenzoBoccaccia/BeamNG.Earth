"""The speed a corner lets a car go: the least of what its shape on the map gives at every place of a road.

    caps(lines, half, joins) -> cap(i, s) -> m/s at arc lengths s of line i (inf: no bend near)

A road's posted (or typical) speed can be missing or too high for a corner; the corner's shape on the map is the real one
(the user, 2026-12-23, #791: "the 2d shape of the corner from the map is the real world so we need to accept it"). The g
of a grade or a curve is read at the lower of the two, by the solve (grade3d.laws) and the drivability measure alike.

- The radius at a place is that of the circle a car's straightest way through it lies on: the chord centred on the place
  that first cuts across the road by its whole width w, its half length c, is a circle's of radius (c^2 + w^2) / (2 w).
  A bend drawn with one vertex or with ten is the same bend, a vertex a few degrees off straight is none, and a
  straight beside a corner is no part of it.
- A road ending at another goes on into it the way that turns least (the map's joins), so a street's end is the turn a
  car makes there, a slip road's is nearly straight, and a road through a crossing keeps its speed.
- The speed is sqrt(CURVE_ACCEL radius), MIN_MS at least, and rises away from the bend at BRAKE_ACCEL. Pure."""
import numpy as np

import dnp

CURVE_ACCEL = 2.0           # m/s^2: comfortable lateral acceleration (AASHTO's 100 km/h: 0.12 friction, 0.08 bank)
BRAKE_ACCEL = 2.5           # m/s^2: a comfortable stop, a bend's speed spread back along its approaches
MIN_MS = 10 / 3.6           # m/s: a car creeping round the tightest corner
TOP_MS = 36.0               # m/s: the fastest a road is read at (a motorway's, drivability.SPEED_MS)
REACH_M = TOP_MS * TOP_MS / (2 * BRAKE_ACCEL)       # m along the road a corner can slow a car from
STEP_M = 2.0                # m between the places along a road its radius is read at
END_M = 0.6                 # m: a join this near a line's end is at it
HEAD_M = 8.0                # m of a line its heading at a join is read over


def corner_speed2(radius):
    """(m/s)^2 a car takes a bend of the radius (m) at."""
    return np.maximum(dnp.sq(MIN_MS), CURVE_ACCEL * np.asarray(radius, np.float64))


def radii(xy, half):
    """(arc (n,), radius (n,)): the stations read along the polyline xy (its vertices, and every STEP_M) and the radius (m)
    a car drives at each on a road 2 half wide; inf where the line does not cut across it, or ends first."""
    s = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))]
    at = np.unique(np.r_[s, np.arange(0.0, s[-1], STEP_M)])
    w = 2.0 * half
    r = np.full(len(at), np.inf)
    if len(xy) < 3:
        return at, r

    def on(q):
        return np.stack([dnp.interp(q.ravel(), s, xy[:, k]).reshape(q.shape) for k in (0, 1)], axis=-1)
    here = on(at)
    todo = np.arange(len(at))
    most = np.sqrt(2.0 * TOP_MS * TOP_MS / CURVE_ACCEL * w)         # (the chord of a bend taken at the top speed)
    for L in np.arange(1.0, most + 1.0, 1.0):
        todo = todo[(at[todo] >= L) & (at[todo] <= s[-1] - L)]
        if not len(todo):
            break
        a, b = on(at[todo] - L), on(at[todo] + L)
        chord = b - a
        c = dnp.hypot(chord[:, 0], chord[:, 1])
        off = here[todo] - a
        d = np.where(c > 1e-6, np.abs(chord[:, 0] * off[:, 1] - chord[:, 1] * off[:, 0]) / np.maximum(c, 1e-6),
                     dnp.hypot(off[:, 0], off[:, 1]))
        cut = d >= w
        r[todo[cut]] = (dnp.sq(c[cut] / 2.0) + dnp.sq(d[cut])) / (2.0 * d[cut])
        todo = todo[~cut]
    return at, r


def _clean(xy):
    xy = np.asarray(xy, np.float64)[:, :2]
    keep = np.r_[True, dnp.hypot(*np.diff(xy, axis=0).T) > 1e-3]
    return xy[keep]


class caps:
    """lines [(k, 2)], half [m] of the roads driven, joins [(i, s on i, j, s on j)] the map makes between them, each once."""

    def __init__(self, lines, half, joins):
        self.half = [float(h) for h in half]
        self.xy = [_clean(line) for line in lines]
        self.s = [np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(x, axis=0).T))] for x in self.xy]
        self.joins = {}
        for i, si, j, sj in joins:
            self.joins.setdefault(i, []).append((float(si), j, float(sj)))
            self.joins.setdefault(j, []).append((float(sj), i, float(si)))
        self.made = {}

    def _at(self, i, s):
        return np.array([dnp.interp(s, self.s[i], self.xy[i][:, k]) for k in (0, 1)], np.float64).reshape(2)

    def _onward(self, i, end):
        """The points a car goes on over past line i's end (0 its start, 1 its end), REACH_M of them at most."""
        # (two roads' lines can stand a metre or two apart where they meet, each on its own lanes: the next is read along
        # its own line, moved to go on from this one's end)
        out, left, fwd, moved = [], REACH_M, bool(end), np.zeros(2)
        while left > 0:
            L = float(self.s[i][-1])
            e = L if fwd else 0.0
            here = self._at(i, e)
            back = here - self._at(i, max(e - HEAD_M, 0.0) if fwd else min(e + HEAD_M, L))
            best = None
            for si, j, sj in self.joins.get(i, ()):
                if abs(si - e) > END_M or len(self.xy[j]) < 2:
                    continue
                Lj = float(self.s[j][-1])
                for go, room in ((True, Lj - sj), (False, sj)):
                    if room <= END_M or (j == i and go != fwd):
                        continue
                    d = self._at(j, min(sj + HEAD_M, Lj) if go else max(sj - HEAD_M, 0.0)) - self._at(j, sj)
                    n = float(dnp.norm(d) * dnp.norm(back))
                    key = (-float(dnp.dot(d, back)) / n if n > 0 else 1.0, j, not go)
                    if best is None or key < best[0]:
                        best = key, j, sj, go
            if best is None:
                break
            _key, i, sj, fwd = best
            moved = moved + here - self._at(i, sj)
            s = self.s[i]
            on = (s > sj + 1e-3) & (s - sj < left) if fwd else (s < sj - 1e-3) & (sj - s < left)
            pts = self.xy[i][on] if fwd else self.xy[i][on][::-1]
            room = (float(s[-1]) - sj) if fwd else sj
            out.append(pts + moved)
            if room >= left:
                out.append(self._at(i, sj + left if fwd else sj - left)[None] + moved)
            left -= room
        return np.concatenate(out) if out else np.zeros((0, 2))

    def __call__(self, i, s):
        got = self.made.get(i)
        if got is None:
            line = self.xy[i]
            if len(line) < 2:
                return np.full(len(s), np.inf)
            before, after = self._onward(i, 0)[::-1], self._onward(i, 1)
            xy = np.concatenate([before, line, after])
            zero = len(before)
            keep = np.r_[True, dnp.hypot(*np.diff(xy, axis=0).T) > 1e-3]
            zero = int(keep[:zero + 1].sum()) - 1
            xy = xy[keep]
            arc, r = radii(xy, self.half[i])
            zero = float(np.sum(dnp.hypot(*np.diff(xy[:zero + 1], axis=0).T))) if zero else 0.0
            bend = np.isfinite(r)
            arc, v2 = arc[bend] - zero, corner_speed2(r[bend])
            # (the least, at each, of every bend's speed spread along the road: from those before it, from those after)
            up = np.minimum.accumulate(v2 - 2 * BRAKE_ACCEL * arc)
            down = np.minimum.accumulate((v2 + 2 * BRAKE_ACCEL * arc)[::-1])[::-1]
            got = self.made[i] = arc, np.r_[np.inf, up], np.r_[down, np.inf]
        arc, up, down = got
        s = np.asarray(s, np.float64)
        v2 = np.minimum(up[np.searchsorted(arc, s + 1e-6, "right")] + 2 * BRAKE_ACCEL * s,
                        down[np.searchsorted(arc, s - 1e-6, "left")] - 2 * BRAKE_ACCEL * s)
        return np.sqrt(np.maximum(v2, 0.0))
