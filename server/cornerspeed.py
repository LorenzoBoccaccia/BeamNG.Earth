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
SLOW_M = TOP_MS * TOP_MS / (2 * BRAKE_ACCEL)        # m along the road a corner can slow a car from
STEP_M = 2.0                # m between the places along a road its radius is read at
ARC_M = 2.0 ** -20           # m: the step arc lengths are read to in radii, a millionth of a metre
END_M = 0.6                 # m: a join this near a line's end is at it
HEAD_M = 8.0                # m of a line its heading at a join is read over


def corner_speed2(radius):
    """(m/s)^2 a car takes a bend of the radius (m) at."""
    return np.maximum(dnp.sq(MIN_MS), CURVE_ACCEL * np.asarray(radius, np.float64))


def _longest(w):
    """m: half the chord across a road w wide of a bend taken at TOP_MS."""
    return np.sqrt(2.0 * TOP_MS * TOP_MS / CURVE_ACCEL * w) + 1.0


def _whole(s):
    """Arc lengths s to the nearest ARC_M."""
    return np.round(s / ARC_M) * ARC_M


def radii(lines, spans, width):
    """[(arc (n,), radius (n,))] of each polyline (k, 2): the stations of its span (from, to: arc lengths m), its vertices
    there and every STEP_M, and the radius (m) a car drives at each on a road width (m) wide; inf where the line does not
    cut across it, or ends first. Read together: one pass over the chord's lengths for them all, and a line's the same to
    the bit whichever lines are read with it."""
    S = [_whole(np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(x, axis=0).T))]) for x in lines]
    at = [np.unique(np.r_[a, s[(s > a) & (s < b)], np.arange(a, b, STEP_M), b])
          for s, (a, b) in zip(S, _whole(np.array(spans, np.float64).reshape(-1, 2)).tolist())]
    n = [len(x) for x in at]
    if not n:
        return []
    # (the lines end to end on one arc, 1 m between them: a chord stays on its own line. Every length on it is a whole
    # number of ARC_M's and every line starts at a whole metre: sums without rounding, wherever a line lies on it)
    off = np.r_[0.0, np.cumsum([np.ceil(s[-1]) + 1.0 for s in S])]
    s, xy = np.concatenate([a + o for a, o in zip(S, off)]), np.concatenate(lines)
    q = np.concatenate([a + o for a, o in zip(at, off)])
    lo, hi, w = (np.repeat(v, n) for v in (off[:-1], off[:-1] + [a[-1] for a in S], np.asarray(width, np.float64)))
    r, most = np.full(len(q), np.inf), np.minimum(np.minimum(q - lo, hi - q), _longest(w))

    def on(v):
        return dnp.interp(v, s, xy[:, 0]), dnp.interp(v, s, xy[:, 1])
    x, y = on(q)
    todo, L = np.arange(len(q)), 0.0
    while True:
        L += 1.0
        todo = todo[most[todo] >= L]
        if not len(todo):
            break
        (ax, ay), (bx, by) = on(q[todo] - L), on(q[todo] + L)
        cx, cy, ox, oy = bx - ax, by - ay, x[todo] - ax, y[todo] - ay
        c = dnp.hypot(cx, cy)
        d = np.where(c > 1e-6, np.abs(cx * oy - cy * ox) / np.maximum(c, 1e-6), dnp.hypot(ox, oy))
        cut = d >= w[todo]
        r[todo[cut]] = (dnp.sq(c[cut] / 2.0) + dnp.sq(d[cut])) / (2.0 * d[cut])
        todo = todo[~cut]
    k = np.cumsum(n)[:-1]
    return list(zip(at, np.split(r, k)))


KEPT_LINES = 40000          # lines whose radii are kept: a map read of Dallas's stack has 7,600 roads
_KEPT = {}


def _kept_radii(lines, spans, width):
    """radii, each line's kept from one map read to the next: a wider read has the same roads and more."""
    keys = [(x.tobytes(), a, b, w) for x, (a, b), w in zip(lines, spans, width)]
    new = {k: i for i, k in enumerate(keys) if k not in _KEPT}
    at = list(new.values())
    got = dict(zip(new, radii([lines[i] for i in at], [spans[i] for i in at], [width[i] for i in at])))
    out = [got[k] if k in got else _KEPT[k] for k in keys]
    if len(_KEPT) + len(got) > KEPT_LINES:
        _KEPT.clear()
    _KEPT.update(got)
    return out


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
        self.next = {(i, end): self._goes(i, end) for i in range(len(self.xy)) if len(self.xy[i]) > 1 for end in (0, 1)}
        self._read()

    def _at(self, i, s):
        return np.array([dnp.interp(s, self.s[i], self.xy[i][:, k]) for k in (0, 1)], np.float64).reshape(2)

    def _goes(self, i, end):
        """(j, arc length on j, whether along j's own direction) of the road a car goes on into past line i's end (0 its
        start, 1 its end): the way that turns least of those the map joins there; None: none. Each line's heading is read
        along itself: two roads' lines can stand a metre or two apart where they meet, each on its own lanes."""
        L = float(self.s[i][-1])
        e = L if end else 0.0
        back = self._at(i, e) - self._at(i, max(e - HEAD_M, 0.0) if end else min(e + HEAD_M, L))
        best = None
        for si, j, sj in self.joins.get(i, ()):
            if abs(si - e) > END_M or len(self.xy[j]) < 2:
                continue
            Lj = float(self.s[j][-1])
            for go, room in ((True, Lj - sj), (False, sj)):
                if room <= END_M:
                    continue
                d = self._at(j, min(sj + HEAD_M, Lj) if go else max(sj - HEAD_M, 0.0)) - self._at(j, sj)
                n = float(dnp.norm(d) * dnp.norm(back))
                key = (-float(dnp.dot(d, back)) / n if n > 0 else 1.0, j, not go)
                if best is None or key < best[0]:
                    best = key, (j, sj, go)
        return best and best[1]

    def _onward(self, i, end, left):
        """The points a car goes on over past line i's end, left m of them at most, moved to go on from it."""
        out, moved, at = [np.zeros((0, 2))], np.zeros(2), (i, end)
        while left > 0 and self.next[at] is not None:
            here = self._at(at[0], float(self.s[at[0]][-1]) if at[1] else 0.0)
            j, sj, go = self.next[at]
            moved = moved + here - self._at(j, sj)
            s = self.s[j]
            on = (s > sj + 1e-3) & (s - sj < left) if go else (s < sj - 1e-3) & (sj - s < left)
            out.append((self.xy[j][on] if go else self.xy[j][on][::-1]) + moved)
            room = (float(s[-1]) - sj) if go else sj
            if room >= left:
                out.append(self._at(j, sj + left if go else sj - left)[None] + moved)
            left -= room
            at = (j, int(go))
        return np.concatenate(out)

    def _read(self):
        """bends: each line's (arc, (m/s)^2 less and plus the braking along it from each bend on); past: {(line, end):
        the (m/s)^2 the bends past that end allow at it}."""
        ids = [i for i in range(len(self.xy)) if len(self.xy[i]) > 1]
        lines, spans, starts = [], [], []
        for i in ids:
            far = float(_longest(2.0 * self.half[i])) + 1.0
            before = self._onward(i, 0, far)[::-1]
            lines.append(np.concatenate([before, self.xy[i], self._onward(i, 1, far)]))
            zero = float(np.sum(dnp.hypot(*np.diff(lines[-1][:len(before) + 1], axis=0).T)))
            # (a road's width past its ends too: the turn onto the next road is there as much as here)
            end, w = zero + float(self.s[i][-1]), 2.0 * self.half[i]
            starts.append(zero)
            spans.append((max(zero - w, 0.0), min(end + w, float(np.sum(dnp.hypot(*np.diff(lines[-1], axis=0).T))))))
        self.bends, k = {}, 2 * BRAKE_ACCEL
        for i, zero, (arc, r) in zip(ids, starts, _kept_radii(lines, spans, [2.0 * self.half[i] for i in ids])):
            on = np.isfinite(r)
            arc, v2 = arc[on] - zero, corner_speed2(r[on])
            # (the least, at each, of every bend's speed spread along the road: from those before it, from those after)
            self.bends[i] = arc, np.r_[np.inf, np.minimum.accumulate(v2 - k * arc)], \
                np.r_[np.minimum.accumulate((v2 + k * arc)[::-1])[::-1], np.inf]
        # (past an end: the bends of the road it goes on into, ahead of where it joins it, and those past that one's end)
        self.past, step = {}, {}
        for at, to in self.next.items():
            self.past[at] = np.inf
            if to is not None:
                j, sj, go = to
                arc, up, down = self.bends[j]
                self.past[at] = down[np.searchsorted(arc, sj - 1e-6, "left")] - k * sj if go else \
                    up[np.searchsorted(arc, sj + 1e-6, "right")] + k * sj
                step[at] = (j, int(go)), k * ((float(self.s[j][-1]) - sj) if go else sj)
        more = True
        while more:
            more = False
            for at, (to, rise) in step.items():
                v2 = self.past[to] + rise
                if v2 < self.past[at] - 1e-9:
                    self.past[at], more = v2, True

    def __call__(self, i, s):
        s = np.asarray(s, np.float64)
        if i not in self.bends:
            return np.full(len(s), np.inf)
        arc, up, down = self.bends[i]
        k = 2 * BRAKE_ACCEL
        v2 = np.minimum(up[np.searchsorted(arc, s + 1e-6, "right")] + k * s, down[np.searchsorted(arc, s - 1e-6, "left")] - k * s)
        v2 = np.minimum(v2, np.minimum(self.past[i, 0] + k * s, self.past[i, 1] + k * (float(self.s[i][-1]) - s)))
        return np.sqrt(np.maximum(v2, 0.0))
