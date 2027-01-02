"""Step 7 of the 3D solve: each intersection solved by itself, then the road between two laid to meet them (#791).

    Junctions(network, samples, problem, given, leans, grades, cuts)      the area's junctions and the roads between them (no
                                                    solve yet); given, leans, grades (N,): the heights and cross slopes already
                                                    solved and the grades where a junction solved leaves a road, NaN at the
                                                    others; cuts (N,) bool: where a road on the ground may be cut
    Junctions.extent(want (N,) bool) -> (N,) bool   the samples that answering the wanted ones takes, before any are joined
    Junctions.settle(read) -> (N,) bool             the same, once the junctions that cannot be solved apart are one
    Junctions.place() -> z                          their heights; NaN elsewhere, and where there is no answer (self.failed)

The user, 2026-12-24: "by construction we solve the intersection - we solve intersection tilt + ground connectors to other
intersection - non ground connector are adapted to where they should join there is no space for jumps anywhere"; "We end a
junction when it hits ground or when the road reach 500m from the last intersection ... intersection here means passing over
or under ... the split over or underpass is just smoothed in whichever way needed"; "You can attempt shorter"; and on two
sides at two levels: "a large jump to join unless we get them an approximate initial head based on level x bridge clearance".

- An intersection is what the couplings of the problem tie: a join, one road over or under another, one pavement, the room of
  a wall. On each road it is a core, a stretch of its samples. Bridges side by side that cross nothing of each other are not
  one.
- Roads that run along each other (problem.parallels: a street under a viaduct, two carriageways) are one connecting road,
  no intersection (the user, 2026-12-26: "handle parallels as a single connecting road"). Where one of them meets another
  road, all of the pavement does, cut square (_across). The connectors along each other are solved as one piece, and what
  holds one to a road that has its heights already is a law of that one alone (_known). Yan'an's street, kilometres under
  the elevated road, made one junction of 5.7 km.
- A connector (Link) is the road between two cores next to each other on it: on the ground, in the air or in a tunnel. Its
  junctions are one only where it has no room (_room): in the air or in a tunnel, to go from its one side's starting height
  (problem.starts: the roads really stacked there, each its clearance over the one under it) to its other's; with ground on
  the way, to come to its ground from the one and to leave it for the other; level at both ends, within its grade and its
  vertical curve. It is read off the map alone, so no junction waits for another or grows by what another's solve is.
- A road on the ground with no intersection within FAR_M of a place is cut there too: a core of its own, tied to nothing. The
  places are the map's own (region._cuts), so they are the same however much of it is read. Without them a railway that
  crosses nothing was one piece to its far end: Compiegne's read 17 km of it, over 73 map cells, for a roundabout.
- The junctions either side of a connector meet at a place about half way along it (_place; FAR_M from each where it is longer than
  that both ways), where the road is easiest on its class's laws: its height, its grade and its bend there are those of the connector's own line, solved with nothing at its ends and
  with the roads along it (_lines), so they are read off the map alone and are within its laws. A junction's program (solve.program) holds its cores and
  each connector as far as that place, and is held to it there. So the connector has a curve within its laws whatever the two
  junctions do: the one's half and the other's. Each only aiming at the next one's end, Compiegne's fork and overpass left
  15 m of road 1.4 m to climb, 1.3 g past the drive law (#1097).
- Where a junction cannot hold such a place within its drive and grade laws (_apart), it and the junction the connector goes to are
  one, and so is the road between (settle). Each is tested by itself, as if no other were joined, and once: whether two are one hangs on the
  map alone, never on what else is asked or on the heights a junction was solved to. So the junctions next to those asked for are
  tested too, but a cut's: a road there meets nothing, and is on its own line.
- Then each connector is one curve of its own, from the height, the grade and the cross slope the one junction leaves it with
  to the other's. The connectors the junctions were solved with are nobody's answer: each core's end has one height and grade.
- A junction solved before stays as it is: a connector asked later starts from the height, grade and cross slope it was left
  with, where its heights end (more of the map read may have its core longer or shorter: _known_ends)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import gradeshapes as _gsh
from . import curves as _curves, problem as _problem, solve as _solve

KNOT_M = _curves.MIN_KNOT_M             # m: the shortest piece of a curve
ROOM_M = 4.0 * KNOT_M                   # m: the shortest connector but a street's on its ground: four pieces of a curve, so it has
                                        # control heights of its own between the heights and grades of its two ends
MEET_M = 1.0e-3                         # m: a road this near its meeting place is there
APART_FIRST = 0.3                       # m of a tunnel entrance's offset a m a road's last control heights are off its meeting place costs where a
                                        # junction is asked whether it can be apart (_missed): an entrance stays (AGENTS.md 1), and the two are one
FAR_M = 500.0                           # m: a road on the ground is cut where nothing meets it this far either way (the user's 500 m)
DIVISION = "cuts", "along", "level", "runs", "cores", "of_path", "all", "core", "link", "home", "of", "had", "beside", "one"   # (Junctions._cores')


class Link:
    """The connector between the cores a and b next to each other on path: from its sample i, a's last, to j, b's first; air: no
    ground on the way."""

    def __init__(self, path, i, j, a, b, air):
        self.path, self.i, self.j, self.a, self.b, self.air = path, i, j, a, b, air


class _Program:
    """One piece's part of a program of several: cols (its columns in it), n control heights the first of them, and its
    cost, quad, A, bounds, groups, first and held (solve.LP's); chains: its chains."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _length(D, q0, q1, g, R):
    """m of road that takes a road D (m) up from a grade of q0 to one of q1, its grade g at most and its vertical curves'
    radius R at least."""
    if R <= 0:
        return abs(D) / g
    up = 1.0 if D >= (q1 * q1 - q0 * q0) / 2.0 * R * np.sign(q1 - q0) else -1.0
    D, q0, q1 = up * D, up * q0, up * q1
    top = float(np.sqrt(max(D / R + (q0 * q0 + q1 * q1) / 2.0, 0.0)))
    if top <= g:
        return max(2.0 * top - q0 - q1, 0.0) * R
    return (2.0 * g - q0 - q1) * R + (D - (g * g - (q0 * q0 + q1 * q1) / 2.0) * R) / g


def _pieces(s, a, b):
    """The core a .. b of a road's samples at s, its ends breakpoints of the road's curve: to the road's end where that is
    nearer than a piece, and a point or a piece long at least."""
    last = len(s) - 1
    a = 0 if s[a] < KNOT_M else a
    b = last if s[last] - s[b] < KNOT_M else b
    if 0.0 < s[b] - s[a] < KNOT_M:
        b = min(last, int(np.searchsorted(s, s[a] + KNOT_M)))
        b = last if s[last] - s[b] < KNOT_M else b
        if s[b] - s[a] < KNOT_M:
            a = max(0, int(np.searchsorted(s, s[b] - KNOT_M, side="right")) - 1)
            a = 0 if s[a] < KNOT_M else a
    return a, b


def _slope(ch, x):
    """The grade at each sample of the chain ch solved to the unknowns x."""
    return np.asarray(_curves.basis(ch["curve"], ch["s"], 1) @ x[:ch["curve"].n_control]).ravel()


def _digest(v, h):
    """The content of v (numbers, names, arrays, None, and lists and dicts of them) into the hash h."""
    if isinstance(v, np.ndarray):
        h.update(repr((v.dtype.str, v.shape)).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    elif isinstance(v, dict):
        _digest([x for kv in sorted(v.items()) for x in kv], h)
    elif isinstance(v, (list, tuple)):
        h.update(b"[%d" % len(v))
        for x in v:
            _digest(x, h)
    elif v is None or isinstance(v, (str, bool, int, float, np.generic)):
        h.update((repr(v) + ";").encode())
    else:
        raise TypeError("no digest of a %s" % type(v).__name__)


def _why(r):
    """The groups of the rows that contradict each other in a program with no answer, the heaviest first."""
    y = np.abs(r.ray) if r.ray is not None else np.zeros(0)
    at = np.argsort(-y, kind="stable")
    return [g for g in (r.groups[i] for i in at[y[at] > 1e-9 * y.max(initial=0.0)]) if g is not None]


class Junctions:
    def __init__(self, network, samples, problem, given=None, leans=None, grades=None, cuts=None, tested=None):
        n = len(samples)
        self.net, self.sm, self.pr = network, samples, problem
        self.given = np.full(n, np.nan) if given is None else np.asarray(given, np.float64)
        self.cuts = np.zeros(n, bool) if cuts is None else np.array(cuts, bool)      # (its own: _cores drops some)
        self.grades = np.full(n, np.nan) if grades is None else np.asarray(grades, np.float64)
        self.off = np.asarray(samples.off, np.int64)
        self.pid = np.repeat(np.arange(len(self.off) - 1), np.diff(self.off))
        self.z = np.full(n, np.nan)
        self.lean = np.concatenate([np.asarray(c["bank0"], np.float64) for c in problem.chains] or [np.zeros(0)])   # (the cross slopes)
        if leans is not None:
            self.lean = np.where(np.isfinite(leans), leans, self.lean)
        self.joined = []                    # ((m, m/m): how far each joining road is off the surface it joins)
        self.log = []                       # ([dict] one per junction solved)
        self.links = []                     # ([dict] one per connector laid)
        self.past, self.parted = [], []     # (solve.past, solve.parted of what was solved)
        self.failed = []                    # ((samples (k,), why) of each junction, connector and lone road with no answer)
        self.slope = np.full(n, np.nan)     # (the grade along its path of what was solved, at each sample: with the heights the whole curve)
        self.want = np.zeros(n, bool)
        kind = np.array([m.kind for m in network.members], dtype=object)[samples.member]
        self.deck = np.isin(kind, _gsh.STRUCTURES)
        self.own = {}                       # (_lines)
        self.one = set()                    # ({(sample, sample)}: the ends of the connectors whose two junctions are one, settle)
        self.tested = {} if tested is None else tested      # (_apart's, of this area and of the others solved before)
        self.settled = False
        self.ends = {}                      # ({(core, which end): (height, grade, cross slope)} where a junction solved leaves a
                                            # road to a connector)
        self._cores()

    # ---- the junctions and the connectors ----

    def _flat(self, p, i):
        return int(self.off[p]) + int(i) % int(self.off[p + 1] - self.off[p])

    def _cores(self):
        """self.cores [(path, first, last)], self.of (their junctions), self.of_path {path: ([core], [Link])} in order along it,
        self.all [Link], self.core and self.link (N,): the core each sample is in, the connector it is inside of, -1 in none."""
        n, off = len(self.sm), self.off
        ties, hard, along, low = [], [], [], []     # (hard: a road held to another, not over or under it; low: a street at its ground)
        under = np.zeros(len(self.pr.couplings), bool) if self.pr.under is None else np.asarray(self.pr.under, bool)
        self.along = self.pr.along.tolist()
        self.level = np.zeros(n)            # (m: the most a clearance asks at each sample)
        for c in self.pr.couplings:
            if c[4] == "ge":
                for v in (self._flat(c[0], c[1]), self._flat(c[2], c[3])):
                    self.level[v] = max(self.level[v], float(c[5]))
        for c, x, u in zip(self.pr.couplings, self.along, under.tolist()):
            a, b = self._flat(c[0], c[1]), self._flat(c[2], c[3])
            ties.append((a, b))
            if len(c) > 6 and c[6] > 0:     # (a foot between two samples is on both)
                ties.append((a, min(b + 1, int(off[c[2] + 1]) - 1)))
            k = len(ties) - len(hard)
            hard += [c[4] != "ge"] * k
            along += [x] * k
            low += [u] * k
        t, hard, along = np.array(ties, np.int64).reshape(-1, 2), np.array(hard, bool), np.array(along, bool)
        side = t[along & ~np.array(low, bool)]
        t, hard, sides = t[~along], hard[~along], t[along]
        # (a road that ends along another, or goes on into it there, meets it: a core, whatever else it meets. Kept to the roads that
        # meet nothing, the A1's fork at Kempttal was one while a bridge 800 m off was not read, and with it read the fork's
        # roads were the ends of junctions, all of them one, of which a part was solved)
        ends = np.unique(np.r_[off[:-1], off[1:] - 1])
        ends = ends[np.isin(ends, sides)]
        t, hard = np.r_[t, np.c_[ends, ends]], np.r_[hard, np.ones(len(ends), bool)]
        # (the junctions joined are, once each is laid out as it is by itself: tied as the map's roads are, the last sample of a core as
        # long as a piece was a core of its own, and Casagranda's junction was cut in two there)
        one = np.array(sorted(self.one), np.int64).reshape(-1, 2)
        met = np.zeros(len(off) - 1, bool)  # (a road that meets no other and runs along one: a core where that starts)
        met[self.pid[t]] = True
        for v in np.unique(sides).tolist():
            if not met[self.pid[v]]:
                met[self.pid[v]] = True
                t, hard = np.r_[t, [[v, v]]], np.r_[hard, True]
        more = self._across(t, side)        # (an intersection of one road of a pavement is one of all of it there)
        t, hard = np.r_[t, more], np.r_[hard, np.ones(len(more), bool)]
        while True:
            tied, firm = np.zeros(n, bool), np.zeros(n, bool)
            tied[t] = True
            firm[t[hard]] = True
            firm |= tied & (self.pr.off | self.deck)
            step, w = np.zeros(n, bool), len(off)       # (step[v]: v and the next sample of its path are tied to one other road)
            to = np.unique(np.r_[t[:, 0] * w + self.pid[t[:, 1]], t[:, 1] * w + self.pid[t[:, 0]]])
            step[to[np.isin(to + w, to)] // w] = True
            step[off[1:] - 1] = False
            self.runs = []
            for p in range(len(off) - 1):
                o, s = int(off[p]), self.sm.s[self.sm.of(p)]
                last, runs = len(s) - 1, []
                met = np.flatnonzero(tied[o:off[p + 1]])
                cut = np.flatnonzero(self.cuts[o:off[p + 1]] & ~self.pr.off[o:off[p + 1]] & ~self.deck[o:off[p + 1]])
                if len(cut) and len(met):
                    k = np.searchsorted(met, cut)
                    cut = cut[np.minimum(np.abs(s[cut] - s[met[np.maximum(k - 1, 0)]]), np.abs(s[met[np.minimum(k, len(met) - 1)]] - s[cut])) > FAR_M]
                firm[o + cut] = True                            # (a point of the road, not a street's segment under a bridge)
                self.cuts[o:off[p + 1]] = False
                self.cuts[o + cut] = True
                for i in np.union1d(met, cut).tolist():
                    if runs and runs[-1][1] == i - 1 and step[o + i - 1]:
                        runs[-1][1] = i
                    else:
                        runs.append([i, i])
                mine = []
                for a, b in runs:
                    seg = not firm[o + a:o + b + 1].any()       # (a street at its ground under a bridge or over a tunnel)
                    if not seg:
                        a, b = _pieces(s, a, b)
                    else:
                        a, b = 0 if s[a] < KNOT_M else a, last if s[last] - s[b] < KNOT_M else b
                        if a == b and last > 0:                 # (two samples at least: its end has a grade)
                            a, b = (a, b + 1) if b < last else (a - 1, b)
                    if mine and not self._room(p, mine[-1][:2], (a, b), seg or mine[-1][2]):
                        mine[-1] = [mine[-1][0], max(b, mine[-1][1]), seg and mine[-1][2]]
                    else:
                        mine.append([a, b, seg])
                self.runs.append(mine)
            self._group(np.r_[t, sides, one])
            while any(self.of[ln.a] == self.of[ln.b] for ln in self.all):   # (a road between two cores of one junction is in it,
                of = iter(self.of.tolist())                                 # and what it ties is then too)
                for p, mine in enumerate(self.runs):
                    js, out = [next(of) for _r in mine], []
                    for r, k in zip(mine, js):
                        if out and out[-1][3] == k:
                            out[-1][1] = r[1]
                        else:
                            out.append([*r, k])
                    self.runs[p] = [r[:3] for r in out]
                self._group(np.r_[t, sides, one])
            # (its cores are whole pieces of curve now, and those of one junction are one: the pavement beside them too)
            own = np.zeros(n, bool)
            for v, w in self._across(np.flatnonzero(self.home >= 0), side).tolist():
                own[w] |= self.home[w] < 0 and self._far(w) > KNOT_M
            more = np.array([(v, w) for v, w in side.tolist() if own[v] or own[w]], np.int64).reshape(-1, 2)
            more = more[(own | (self.home >= 0))[more].all(1)]
            if not len(more):
                break
            t, hard = np.r_[t, more], np.r_[hard, np.ones(len(more), bool)]
        had = np.isfinite(self.given)
        self.had = {int(self.of[q]) for q, (p, a, b) in enumerate(self.cores) if had[off[p] + a:off[p] + b + 1].any()}
        self._known_ends(had)
        # {connector: ({the connectors along it that have no heights yet}, {the cores along it})}
        self.beside, z = {}, np.isfinite(self.given)
        done = [bool(z[int(off[ln.path]) + ln.i + 1:int(off[ln.path]) + ln.j].all()) for ln in self.all]
        for a, b in sides.tolist():
            for v, w in ((a, b), (b, a)):
                k = int(self.link[v])
                if k >= 0 and k != self.link[w]:
                    mates, homes = self.beside.setdefault(k, (set(), set()))
                    if self.link[w] < 0:
                        homes.add(int(self.home[w]))
                    elif not done[self.link[w]]:
                        mates.add(int(self.link[w]))

    def _known_ends(self, had):
        """The cores of the junctions solved before end where they were left: the road past that is their connectors'. With more of
        the map read a core may be a sample longer than what was solved: it is cut back to its heights. Or it is shorter, as which
        of two roads is laid on the other changes, and with it whose end is a piece long: it goes on over the heights next to it, to
        the last of them with the grade a junction left there (one past that is the end's own, read up to region.NEAR_M past it). A
        ramp's end at Perth, solved as four samples, was then the last of them alone, its grade 12 m before it (#1035)."""
        left = np.isfinite(self.grades)
        for ln in self.all:
            o, i, j = int(self.off[ln.path]), ln.i, ln.j
            new = np.flatnonzero(~had[o + i + 1:o + j])     # (none: the connector has all its heights, and stays one)
            past = (np.flatnonzero(left[o + i + 1:o + i + 1 + int(new[0])]), np.flatnonzero(left[o + i + 2 + int(new[-1]):o + j])) if len(new) else ((), ())
            for q, end in ((ln.a, 1), (ln.b, 0)):
                _p, a, b = self.cores[q]
                on = np.flatnonzero(had[o + a:o + b + 1]) if int(self.of[q]) in self.had else ()
                if not len(on):
                    continue
                a, b = (a, a + int(on[-1])) if end else (a + int(on[0]), b)
                if end and b == i and len(past[0]):
                    b = i + 1 + int(past[0][-1])
                    self.home[o + i:o + b + 1] = q
                elif not end and a == j and len(past[1]):
                    a = i + 2 + int(new[-1]) + int(past[1][0])
                    self.home[o + a:o + j + 1] = q
                self.cores[q] = (ln.path, a, b)
                if end:
                    ln.i = b
                else:
                    ln.j = a
        self.core[:], self.link[:] = -1, -1
        for q, (p, a, b) in enumerate(self.cores):
            self.core[self.off[p] + a:self.off[p] + b + 1] = q
        for k, ln in enumerate(self.all):
            self.link[self.off[ln.path] + ln.i + 1:self.off[ln.path] + ln.j] = k
            ln.air = not self._earth(ln.path, ln.i, ln.j)

    def _far(self, v):
        """m from sample v along its road to the nearest core."""
        ln, p = self.all[self.link[v]], int(self.pid[v])
        s = self.sm.s[self.sm.of(p)]
        i = v - int(self.off[p])
        return float(min(s[i] - s[ln.i], s[ln.j] - s[i]))

    def _across(self, ties, side):
        """(k, 2): of the ties side of roads along each other, those straight across from a sample of ties, from road to road, each
        road once a stretch: a pavement is cut square."""
        n, by, out = len(self.sm), {}, []
        for a, b in side.tolist():
            by.setdefault(a, []).append(b)
            by.setdefault(b, []).append(a)
        at = np.unique(ties)
        for run in np.split(at, np.flatnonzero((np.diff(at) > 1) | (np.diff(self.pid[at]) > 0)) + 1):
            seen, front = {int(self.pid[v]) for v in run[:1]}, run.tolist()
            while front:
                new = [(v, w) for v in front for w in by.get(v, ()) if int(self.pid[w]) not in seen]
                out += new
                front = sorted({w for _v, w in new})
                seen |= {int(self.pid[w]) for w in front}
        return np.array(out, np.int64).reshape(-1, 2)

    def _group(self, ties):
        """self.cores, .of, .of_path, .all, .core and .link of self.runs [[[first, last, street]]] and the ties (k, 2)."""
        n = len(self.sm)
        self.cores, self.of_path, self.all = [], {}, []
        self.core, self.link = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
        for p, mine in enumerate(self.runs):
            o, ids, own = int(self.off[p]), list(range(len(self.cores), len(self.cores) + len(mine))), []
            for q, (a, b, _seg) in zip(ids, mine):
                self.core[o + a:o + b + 1] = q
                self.cores.append((p, a, b))
            for q, (_a, i, _s), (j, _b, _t) in zip(ids, mine, mine[1:]):
                own.append(Link(p, i, j, q, q + 1, not self._earth(p, i, j)))
                self.link[o + i + 1:o + j] = len(self.all)
                self.all.append(own[-1])
            self.of_path[p] = (ids, own)
        self.home = self.core.copy()        # (the core a sample is solved with: its own; past a road's last, that)
        for p, (ids, _own) in self.of_path.items():
            if ids:
                self.home[self.off[p]:self.off[p] + self.cores[ids[0]][1]] = ids[0]
                self.home[self.off[p] + self.cores[ids[-1]][2] + 1:self.off[p + 1]] = ids[-1]
        m, e = len(self.cores), self.home[ties]
        e = e[(e >= 0).all(1)]
        self.of = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(m, m)), directed=False)[1] \
            if m else np.zeros(0, np.int64)

    def _earth(self, p, i, j):
        """Whether path p is on the ground anywhere from its sample i to j."""
        return bool(np.asarray(self.pr.chains[p]["ground"][i:j + 1], bool).any())

    def _climbs(self, p, i, j, level):
        """(m from i, m from j) of road the connector i .. j of path p takes: to its ground from its starting height at either
        end; with no ground on the way, from the one's starting height to the other's, half each, and a level (m) more: each
        intersection solves its own heights, and a road may leave it over or under a level more than it starts with (Boston's
        motorway: 38 m between two that left it 1.5 m apart, 0.7 g)."""
        ch = self.pr.chains[p]
        g = np.asarray(ch["glim"], np.float64)[i:j]
        g = float(g[g > 0].min()) if (g > 0).any() else np.inf
        R = float(max(np.max(ch["R"][i:j + 1]), np.max(ch["drive"][i:j + 1])))
        z, base = ch["start"], ch["base"]
        if self._earth(p, i, j):
            return tuple(_length(abs(float(z[v] - base[v])), 0.0, 0.0, g, R) for v in (i, j))
        return (0.5 * _length(abs(float(z[j] - z[i])) + level, 0.0, 0.0, g, R),) * 2

    def _room(self, p, a, b, street):
        """Whether the road between the cores a and b (first sample, last) of path p is a connector (the module's docstring);
        street: one of them is a street at its ground. The level it may leave them by is the most a clearance in the two asks. The
        most on the whole path changed with how far on the map was read: with a bridge 400 m on, the two tubes at Zurich's
        Brunau and the paths over them were one junction, of which a part was solved (#999)."""
        i, j, o = a[1], b[0], int(self.off[p])
        if j <= i:
            return False
        s = self.sm.s[self.sm.of(p)]
        least = KNOT_M if street and not self.deck[o + i:o + j + 1].any() else ROOM_M
        return s[j] - s[i] >= max(least, sum(self._climbs(p, i, j, max(float(self.level[o + u:o + v + 1].max()) for u, v in (a, b)))))

    def _reach(self, ln):
        """(k, k'): how far along ln the junction at its start goes, and the one at its end, at most: both all of it, or each FAR_M from
        its own core where the connector is longer than twice that."""
        s = self.sm.s[self.sm.of(ln.path)]
        if s[ln.j] - s[ln.i] <= 2.0 * FAR_M:
            return ln.j, ln.i
        return int(np.searchsorted(s, s[ln.i] + FAR_M, side="right")) - 1, int(np.searchsorted(s, s[ln.j] - FAR_M))

    def _stretches(self, p):
        """[(first sample, last sample, core, the connector before it, the one after it)] of path p: each core with its connectors
        as far as it reaches (_reach), and the road past the last of them."""
        ids, links = self.of_path[p]
        last = int(self.off[p + 1] - self.off[p]) - 1
        return [(self._reach(a)[1] if a else 0, self._reach(b)[0] if b else last, q, a, b) for q, a, b in zip(ids, [None] + links, links + [None])]

    def _aim(self, p):
        """(k,): what a height of path p that costs no earthwork is measured from: its starting height; along a connector in the
        air, the line between its two ends'. A road on the ground's is its ground."""
        ch = self.pr.chains[p]
        out, s = np.array(ch["start"], np.float64), self.sm.s[self.sm.of(p)]
        for ln in self.of_path[p][1]:
            if ln.air:
                out[ln.i:ln.j + 1] = np.interp(s[ln.i:ln.j + 1], s[[ln.i, ln.j]], out[[ln.i, ln.j]])
        return np.where(ch["ground"], ch["t"], out)

    def _windows(self, js):
        """{(connector, whether it is the end's, its first sample, its last)}: the stretches whose own lines hold the meeting places of the
        junctions js: each connector of theirs, whole (the end's no more than the start's) or as far as the one reaches (_reach),
        and those of the roads along it."""
        out, todo = set(), [(k, e) for k, ln in enumerate(self.all) for e, q in enumerate((ln.a, ln.b)) if int(self.of[q]) in js]
        while todo:
            k, e = todo.pop()
            ln = self.all[k]
            u, v = self._reach(ln)
            w = (k, False, ln.i, ln.j) if u == ln.j else (k, True, v, ln.j) if e else (k, False, ln.i, u)
            if w not in out:
                out.add(w)
                todo += [(m, x) for m in self.beside.get(k, ((), ()))[0] for x in (0, 1)]
        return out

    def _place(self, ch, x, whole, end):
        """(its sample, (height, grade, bend z'')) of the meeting place on the line x of the connector's chain ch: of the samples in the
        middle half of it (whole), or in the half of it away from its core, at its end or its start, the one where the line is
        the least past its class's grade and vertical curve, whatever its terrain allows it; of those alike, the nearest to
        the middle, or to the far end. On a spike of the heightmap under a railway at Vienna's Kennedybruecke the two junctions were held to 34 %."""
        s, c = np.asarray(ch["s"], np.float64), ch["curve"]
        L = float(s[-1])
        at, lo, hi = (0.5 * L, 0.25 * L, 0.75 * L) if whole else (0.0, 0.0, 0.5 * L) if end else (L, 0.5 * L, L)
        v = np.stack([np.asarray(_curves.basis(c, s, d) @ x[:c.n_control]).ravel() for d in range(3)], axis=1)
        g = np.asarray(ch["glim"], np.float64)
        g = np.minimum(np.r_[g, np.inf], np.r_[np.inf, g])
        past = np.maximum(np.where(g > 0, np.abs(v[:, 1]) / np.maximum(g, 1e-9), 0.0), np.abs(v[:, 2]) * np.asarray(ch["R"], np.float64))
        past = np.round(np.maximum(past - 1.0, 0.0), 2)
        ok = np.flatnonzero((s >= lo - 1e-9) & (s <= hi + 1e-9) & ((s > 0) & (s < L) | (not whole)))
        if not len(ok):                         # (no sample between its ends, or none near the middle)
            ok = np.array([int(np.abs(s - at).argmin())])
        k = int(ok[np.lexsort((np.abs(s[ok] - at), past[ok]))[0]])
        return k, tuple(v[k].tolist())

    def _lines(self, js):
        """self.own {(path, the connector's first sample, its last, end)}: (sample, (height, grade, bend z''))} where the junctions
        js meet the next ones (end 0: a connector's start's place, 1: its end's): of each connector's own line,
        solved with nothing at its ends, the roads along each other together: apart, a viaduct's was lower over its
        street's than the clearance between them. Its terrain may be past its laws; the line is not: they are held, which a road
        with nothing at its ends can always do."""
        wins = [(k, end, a, b) for k, end, a, b in sorted(self._windows(js)) if self._of(self.all[k], int(end)) not in self.own]
        if not wins:
            return
        chains, at = [], {}
        for k, end, a, b in wins:
            ln = self.all[k]
            at.update((int(self.off[ln.path]) + v, (len(chains), v - a)) for v in range(a, b + 1))
            chains.append(self._part(ln.path, a, b, len(chains), beside=None, line_of=(ln, end, (a, b) == (ln.i, ln.j))))
        cps, why, count = self._along(chains, at, np.full(len(self.sm), np.nan))
        for ch, x, _z in self._solved(chains, cps, why, count, "road alone", None, ("drive", "grade", "curve")):
            ln, end, whole = ch["line_of"]
            k, v = self._place(ch, x, whole, end)
            for e in (0, 1) if whole else (int(end),):
                self.own[self._of(ln, e)] = ch["first"] + k, v

    @staticmethod
    def _of(ln, end):
        return ln.path, ln.i, ln.j, end

    # ---- what is asked ----

    def extent(self, want):
        """The module's docstring."""
        self.want = np.asarray(want, bool) & ~np.isfinite(self.given)
        links, js, lone = self._asked()
        return self._samples(links, js | self._next(js), lone)

    def settle(self, read=lambda out: True):
        """The module's docstring; read(samples (N,) bool): whether the map is read as far as they need: where it is not, the
        samples needed so far. Tests the junctions asked for, those they are one with and those next to them (_apart), and joins them.
        self.one, and with it the cores, are the joined ones' after it."""
        self.settled = True
        links, js, lone = self._asked()
        out, own, tested = self._samples(links, js, lone), set(), set()     # (own: the connectors whose two junctions are one)
        apart = {k: getattr(self, k) for k in DIVISION}
        while True:
            while new := (js | self._next(js)) - tested:
                out |= self._samples((), new, ())
                if not read(out):
                    self.settled = False
                    return out
                tested |= new
                own |= self._apart(sorted(new - self._bare()))
                pairs = [{int(self.of[self.all[k].a]), int(self.of[self.all[k].b])} for k in own]
                while any(p & js and p - js for p in pairs):
                    js |= set().union(*(p for p in pairs if p & js))
            if not own:
                return out
            # (joined, the road between them has the pavement along it in it, and the junctions that is of: those are tested in their
            # turn. Left at that, a junction at Suedtiroler was solved smaller than the next asking found it, and half of
            # a track in it had no heights)
            home, of = self.home, self.of
            self.one = {tuple(int(self.off[ln.path]) + v for v in (ln.i, ln.j)) for ln in (self.all[k] for k in own)}
            self.cuts = self.cuts.copy()
            self._cores()
            _links, mine, _lone = self._asked()
            at = np.flatnonzero((self.core >= 0) & (home >= 0))
            within = set(of[home[at[np.isin(self.of[self.core[at]], sorted(mine))]]].tolist()) - self.had
            if within <= js:
                return out | self._samples(*self._asked())
            self.__dict__.update(apart)
            js |= within

    def _next(self, js):
        """{the junctions, not solved before, a connector from one of js goes to, or one of the roads along it}, but a cut's: where two of
        those are one, so is the road along them, and what it is in with it (_cores)."""
        out = set()
        for k, ln in enumerate(self.all):
            if int(self.of[ln.a]) in js or int(self.of[ln.b]) in js:
                mates, homes = self.beside.get(k, ((), ()))
                out |= {int(self.of[q]) for q in (ln.a, ln.b, *homes, *(q for m in mates for q in (self.all[m].a, self.all[m].b)))}
        return out - js - self.had - self._bare()

    def _bare(self):
        """{the junctions that are a cut of a road that meets nothing there}."""
        return {int(self.of[q]) for q, (p, a, b) in enumerate(self.cores) if self.cuts[self.off[p] + a:self.off[p] + b + 1].any()}

    def _samples(self, links, js, lone):
        """(N,) bool: the samples of the connectors links, the junctions js, each with its connectors as far as they are its, and the
        roads lone."""
        out = np.zeros(len(self.sm), bool)
        for ln in links:
            out[self.off[ln.path] + ln.i:self.off[ln.path] + ln.j + 1] = True
        for p in self.of_path:
            for i0, i1, q, _a, _b in self._stretches(p):
                if int(self.of[q]) in js:
                    o, s, (_p, a, b) = int(self.off[p]), self.sm.s[self.sm.of(p)], self.cores[q]
                    out[o + i0:o + i1 + 1] = True
                    if self.cuts[o + a:o + b + 1].any():    # (it is one only while nothing meets the road within FAR_M)
                        out[o:o + len(s)] |= (s >= s[a] - FAR_M) & (s <= s[b] + FAR_M)
        for k, _end, a, b in self._windows(js):
            out[self.off[self.all[k].path] + a:self.off[self.all[k].path] + b + 1] = True
        for p in lone:
            out[self.off[p]:self.off[p + 1]] = True
        return out

    def _asked(self):
        """([connector with a sample wanted], {junction with one, or at such a connector's end, not solved before}, [path with one
        that no road meets])."""
        at = np.flatnonzero(self.want)
        ks, near = {k for k in np.unique(self.link[at]).tolist() if k >= 0}, set()
        more = list(ks)
        while more:                         # (a connector is all the roads along each other in it)
            mates, homes = self.beside.get(more.pop(), ((), ()))
            near |= {int(self.of[q]) for q in homes}
            new = set(mates) - ks
            ks |= new
            more += new
        links = [self.all[k] for k in sorted(ks)]
        js, lone = near | {int(self.of[q]) for ln in links for q in (ln.a, ln.b)}, set()
        for v in at[self.link[at] < 0].tolist():
            p, q = int(self.pid[v]), int(self.core[v])
            ids = self.of_path[p][0]
            if not ids:
                lone.add(p)
                continue
            if q < 0:                       # (the road past its first core or its last)
                q = ids[0] if v - self.off[p] < self.cores[ids[0]][1] else ids[-1]
            js.add(int(self.of[q]))
        return links, js - self.had, sorted(lone)

    # ---- the solve ----

    def place(self):
        """The module's docstring."""
        if not self.settled:
            self.settle()
        links, js, lone = self._asked()
        self._junctions(sorted(js))
        self._connect(links)
        self._lone(lone)
        return self.z

    def _part(self, p, i0, i1, piece, more=(), **kw):
        """The chain of the samples i0 .. i1 of path p, in the program's piece; more: stations its curve has breakpoints at."""
        ch = _problem.part(self.pr.chains[p], i0, i1)
        if (np.asarray(ch["w"]) <= 0).any():
            ch["line"] = self._aim(p)[i0:i1 + 1]
        ch.update(piece=piece, path=p, first=i0, name=self.pr.names[p], **kw)
        if len(more):
            ev = np.asarray(ch["events"], np.float64)
            ch["events"] = np.sort(np.r_[ev[np.abs(ev[:, None] - np.asarray(more)).min(axis=1) >= KNOT_M], more])
        return ch

    def _pose(self, roots):
        """(chains, couplings, their why) of the junctions roots, each one's its number in roots ("piece")."""
        number, chains, where, out = {r: n for n, r in enumerate(roots)}, [], {}, {}
        self._lines(set(roots))
        for p in self.of_path if roots else ():
            s = self.sm.s[self.sm.of(p)]
            for i0, i1, q, a, b in self._stretches(p):
                n = number.get(int(self.of[q]))
                if n is None:
                    continue
                i0 = self.own[self._of(a, 1)][0] if a else i0
                i1 = self.own[self._of(b, 0)][0] if b else i1
                u, v = self.cores[q][1] if a else i0, self.cores[q][2] if b else i1
                where[q] = len(chains), i0
                for i in (*range(i0, u), *range(v + 1, i1 + 1)):        # (its connectors' samples: {sample: {junction: (chain, its sample)}})
                    if self.link[self.off[p] + i] >= 0:
                        out.setdefault(int(self.off[p]) + i, {})[n] = len(chains), i - i0
                L, x, y = (float(s[k] - s[i0]) for k in (i1, u, v))
                meet = [(end, self.own[self._of(ln, 1 - end)][1]) for ln, end in ((a, 0), (b, 1)) if ln]
                # (each connector two pieces of its curve of its own)
                more = ([0.5 * x, x] if x >= 2.0 * KNOT_M else []) + ([y, 0.5 * (y + L)] if L - y >= 2.0 * KNOT_M else [])
                chains.append(self._part(p, i0, i1, n, more, core=q, own=(u - i0, v - i0), left=(a is not None, b is not None),
                                         kept=(x, y), meet=meet))
                # (none of its curve's pieces is a sliver where it is cut: 0.1 m of one at Castlegar left Clarabel "AlmostSolved")
                must = chains[-1]["must"]
                chains[-1]["must"] = must[((must >= KNOT_M) | (a is None)) & ((must <= L - KNOT_M) | (b is None))]
        cps, why, z = [], [], np.where(np.isfinite(self.given), self.given, self.z)
        for c, w, along in zip(self.pr.couplings, self.pr.why, self.along) if chains else ():
            a, b = self._flat(c[0], c[1]), self._flat(c[2], c[3])
            x, y = where.get(int(self.home[a])), where.get(int(self.home[b]))
            if along and (a in out or b in out):    # (the roads along each other go on so past it: it leaves them as they can)
                u = out.get(a) or ({chains[x[0]]["piece"]: (x[0], a - int(self.off[c[0]]) - x[1])} if x else {})
                v = out.get(b) or ({chains[y[0]]["piece"]: (y[0], b - int(self.off[c[2]]) - y[1])} if y else {})
                for n in sorted(u.keys() & v.keys()):
                    cps.append((*u[n], *v[n], *c[4:]))
                    why.append(w)
            elif along and (x is None) != (y is None):
                self._known(chains, z, c, a, b, *((x[0], a - int(self.off[c[0]]) - x[1], None, None) if y is None else
                                               (None, None, y[0], b - int(self.off[c[2]]) - y[1])))
            elif x is not None and y is not None:
                cps.append((x[0], a - int(self.off[c[0]]) - x[1], y[0], b - int(self.off[c[2]]) - y[1]) + tuple(c[4:]))
                why.append(w)
        return chains, cps, why

    def _apart(self, roots):
        """{connector}: those of the junctions roots where one's road is off its meeting place in the first solve of its program: it
        cannot be there within its laws. self.tested {a junction's roads as they are posed (_digest): [(which of them, which end)]}: one
        asked again, by the next map cell, is not solved again."""
        chains, cps, why = self._pose(roots)
        own, at = [[] for _ in roots], []       # (own: each junction's chains; at: a chain's place among its junction's)
        for c, ch in enumerate(chains):
            at.append(len(own[ch["piece"]]))
            own[ch["piece"]].append(c)
        ties = [[] for _ in roots]
        for c in cps:
            ties[chains[c[0]]["piece"]].append((at[c[0]], c[1], at[c[2]], *c[3:]))
        keys = []
        for mine, tie in zip(own, ties):
            h = hashlib.blake2b(digest_size=16)
            _digest([{k: v for k, v in chains[c].items() if k not in ("piece", "path", "first", "name", "core")} for c in mine] + tie, h)
            keys.append(h.digest())
        new = {n: i for i, n in enumerate(n for n, k in enumerate(keys) if k not in self.tested)}
        if new:
            to = {c: i for i, c in enumerate(c for c, ch in enumerate(chains) if ch["piece"] in new)}
            ks = [k for k, c in enumerate(cps) if c[0] in to]
            got = self._missed([{**chains[c], "piece": new[chains[c]["piece"]], "core": c} for c in to],
                               [(to[cps[k][0]], cps[k][1], to[cps[k][2]], *cps[k][3:]) for k in ks], [why[k] for k in ks], len(new))
            for n in new:
                self.tested[keys[n]] = [(at[c], end) for c, end in got if chains[c]["piece"] == n]
        of = {(ln.a, 1): k for k, ln in enumerate(self.all)} | {(ln.b, 0): k for k, ln in enumerate(self.all)}
        out = {of[chains[mine[i]]["core"], end] for mine, k in zip(own, keys) for i, end in self.tested[k]}
        # (one with a junction solved before is not for this one to say: that junction's own test had this one in it)
        return {k for k in out if not {int(self.of[self.all[k].a]), int(self.of[self.all[k].b])} & self.had}

    def _missed(self, chains, cps, why, count):
        """[(the chain's "core", which end)]: the meeting places the roads chains of count junctions miss, _apart's: whatever a
        road is dug to be there. Beside the digging a tunnel's entrance saves (solve.DIG_FIRST), a place a mm off a road's ground was missed,
        and a junction with an entrance was apart from none: 573 roads were one at Zurich's Duttweilerbruecke (#958)."""
        chains, _cps, _why, _problem_, lp, progs = self._programs(chains, cps, why, count)
        first, meets = lp.A.shape[1] - 6 * len(lp.lay["meets"]), lp.lay["meets"]
        dug = lp.lay["N"] + 2 * lp.lay["m"]     # (the columns before it and past the control heights: the earthwork's)

        def missed(g):
            at = np.flatnonzero(g.cols >= first)
            if not len(at):
                return ()
            cost = np.where(g.cols >= first, APART_FIRST, np.where(g.cols < dug, 0.0, g.first))
            r = _solve.highs(_solve.LP(cost, g.A, g.lo, g.hi, g.col_lo, g.col_hi, g.groups))
            if r.status != "Optimal":                   # (it contradicts itself: joined to another it would still)
                return ()
            return {meets[(c - first) % (3 * len(meets)) // 3] for c in g.cols[at[r.x[at] > MEET_M]].tolist()}
        return [(chains[c]["core"], end) for got in _map(missed, progs) for c, end in sorted(got)]

    def _junctions(self, roots):
        """The junctions roots, each a program: the heights of their cores and of the roads' ends past them, and self.ends."""
        chains, cps, why = self._pose(roots)
        for ch, x, z in self._solved(chains, cps, why, len(roots), "junction", self.log):
            u, v = ch["own"]
            o = int(self.off[ch["path"]]) + ch["first"]
            self.z[o + u:o + v + 1], self.slope[o + u:o + v + 1] = z[u:v + 1], _slope(ch, x)[u:v + 1]
            # (only where a connector leaves it: on the other side the junction's own heights go on to the road's end, u or v.
            # That end's height, kept as the core's, was a second height at one place: the S1's tunnel at Rautenweg, solved
            # with the cell after, began 4.1 m over the road it goes on from, at the height that road has 530 m back)
            for end, k in ((e, w) for e, w in enumerate((u, v)) if ch["left"][e]):
                grade = _curves.basis(ch["curve"], [ch["s"][k]], 1) @ x[:ch["curve"].n_control]
                self.ends[ch["core"], end] = float(z[k]), float(grade[0]), float(self.lean[o + k])

    def _known(self, chains, z, c, a, b, ca, i, cb, j):
        """The coupling c of a sample a to b, one of them solved elsewhere, as a law of the other's chain alone (ca, its sample i, or
        cb and j), z the heights so far: the least height that clears the lower road (its ground where it isn't solved yet, solve._under), or the
        height the one surface has there (solve._near_rows)."""
        if c[4] == "ge":
            if ca is not None:
                low = float(z[b] if np.isfinite(z[b]) else self.pr.chains[c[2]]["start"][b - int(self.off[c[2]])])
                lo = np.array(chains[ca]["lo"], np.float64)
                lo[i] = max(lo[i], low + float(c[5]))
                chains[ca]["lo"] = lo
            return
        b1, d, lim = min(b + 1, int(self.off[c[2] + 1]) - 1) if c[6] > 0 else b, 0.0, float(c[5])
        if c[4] == "on":
            d, lim = lim, 0.0
        if ca is not None:
            v = (1.0 - c[6]) * (z[b] + d * self.lean[b]) + c[6] * (z[b1] + d * self.lean[b1])
            row = (i, 0.0, 0.0)
        else:
            v, row = z[a], (j, float(c[6]), d)
        if np.isfinite(v):
            chains[cb if ca is None else ca].setdefault("near", []).append((*row, float(v), lim))

    def _end(self, q, end):
        """(height, grade, cross slope) core q is left with at its first sample (end 0) or its last; None where it has no answer.
        The grade of one solved before is the one it was left with; at a place the road was solved through then, that of the
        cubic through its heights there, those past the core too (a road cut far from any intersection: a core of one sample)."""
        if int(self.of[q]) not in self.had:
            return self.ends.get((q, end))
        p, a, b = self.cores[q]
        o, s = int(self.off[p]), self.sm.s[self.sm.of(p)]
        k = np.arange(b, max(0, b - 3) - 1, -1) if end else np.arange(a, min(len(s) - 1, a + 3) + 1)
        z = self.given[o + k]
        if np.isfinite(z[0] + self.grades[o + k[0]]):
            return float(z[0]), float(self.grades[o + k[0]]), float(self.lean[o + k[0]])
        m = len(k) if np.isfinite(z).all() else int(np.argmin(np.isfinite(z)))
        if m < 2:
            return None
        fit = np.polyfit(s[k[:m]] - s[k[0]], z[:m], m - 1)
        return float(z[0]), float(fit[-2]), float(self.lean[o + k[0]])

    def _connect(self, links):
        """Each connector as one curve from what the one junction leaves it with to what the other does. It crosses nothing: the
        bound of a road's ground beside a structure (solve._under) is its junction's, where the structure could lower it. Held
        on the M1's connector too, whose ends are its junctions', it had no answer by a fraction of a mm."""
        self._lines({int(self.of[q]) for ln in links for q in (ln.a, ln.b)})
        chains, at = [], {}
        for ln in links:
            ends, s = (self._end(ln.a, 1), self._end(ln.b, 0)), self.sm.s[self.sm.of(ln.path)]
            if None in ends:
                o, q = int(self.off[ln.path]), (ln.a, ln.b)[ends.index(None)]
                core = o + self.cores[q][1]
                why = [w for at_, w in self.failed if core in at_][:1]
                self.failed.append((np.arange(o + ln.i + 1, o + ln.j), "the road %s ends at a junction with no answer%s" % (
                    self.pr.names[ln.path], "".join(": " + w for w in why)) if int(self.of[q]) not in self.had else
                    "the road %s ends at a junction solved before, which left it no height and grade at (%.1f, %.1f)" % (
                        self.pr.names[ln.path], *self.sm.xy[o + (ln.j if ends[0] else ln.i)])))
                continue
            L = float(s[ln.j] - s[ln.i])
            at.update((int(self.off[ln.path]) + v, (len(chains), v - ln.i)) for v in range(ln.i, ln.j + 1))
            # (the breakpoints of its two halves, as the junctions had them)
            u, v = (float(s[k] - s[ln.i]) for k in (self.own[self._of(ln, 0)][0], self.own[self._of(ln, 1)][0]))
            chains.append(self._part(ln.path, ln.i, ln.j, len(chains), np.unique([0.5 * u, u, v, 0.5 * (v + L)]) if L >= ROOM_M else (), held=[(0.0, 0, ends[0]), (L, 1, ends[1])],
                                     beside=None))
        cps, why, count = self._along(chains, at, np.where(np.isfinite(self.given), self.given, self.z))
        for ch, x, z in self._solved(chains, cps, why, count, "connector", self.links):
            o = int(self.off[ch["path"]]) + ch["first"]
            # (its ends too: its first and last metres have heights with it. They are what its junctions left, not its curve's
            # there, which is that to the solver's rounding: a road solved after it began elsewhere by it, #1099)
            self.z[o:o + len(z)], self.slope[o:o + len(z)] = z, _slope(ch, x)
            for k, (_at, _end, left) in zip((o, o + len(z) - 1), ch["held"]):
                self.z[k], self.slope[k], self.lean[k] = left

    def _along(self, chains, at, z):
        """(couplings, their why, how many pieces) of the connectors chains, at {sample: (chain, its sample)}: what ties roads along
        each other, those of them that have their heights already (z) as laws of the others alone; each chain's "piece" is set."""
        cps, why = [], []
        for c, w, along in zip(self.pr.couplings, self.pr.why, self.along) if chains else ():
            a, b = self._flat(c[0], c[1]), self._flat(c[2], c[3])
            if not along or self.link[a] < 0 and self.link[b] < 0:
                continue                    # (between two intersections' own samples it is theirs)
            # (a connector's end is its junction's, its height known: a law of the other alone, and the two are not one piece. A
            # foot between two samples is inside where either is)
            in_a, in_b = self.link[a] >= 0, self.link[b] >= 0 or len(c) > 6 and c[6] > 0 and self.link[min(b + 1, int(self.off[c[2] + 1]) - 1)] >= 0
            x, y = at.get(a) if in_a else None, at.get(b) if in_b else None
            if x and y:
                cps.append((*x, *y, *c[4:]))
                why.append(w)
            elif x or y:
                self._known(chains, z, c, a, b, *(x or (None, None)), *(y or (None, None)))
        piece, m = np.zeros(0, np.int64), len(chains)
        if m:                               # (the roads along each other are one connector)
            e = np.array([(c[0], c[2]) for c in cps], np.int64).reshape(-1, 2)
            piece = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(m, m)), directed=False)[1]
        for ch, g in zip(chains, piece.tolist()):
            ch["piece"] = g
        return cps, why, int(piece.max(initial=-1)) + 1

    def _lone(self, paths):
        """The paths no road meets, each alone."""
        chains = [self._part(p, 0, int(self.off[p + 1] - self.off[p]) - 1, n) for n, p in enumerate(paths)]
        for ch, x, z in self._solved(chains, [], [], len(chains), "road alone", []):
            self.z[self.sm.of(ch["path"])], self.slope[self.sm.of(ch["path"])] = z, _slope(ch, x)

    def _solved(self, chains, cps, why, count, what, log, hard=()):
        """[(chain, its unknowns, its heights)] of those with an answer, of count pieces (each chain's "piece") posed as one
        program and solved each by itself. What each is goes to log, self.past, .parted, .joined and .failed, the cross slopes to
        self.lean; nothing where log is None."""
        if not chains:
            return []
        chains, cps, why, problem, lp, progs = self._programs(chains, cps, why, count, hard)

        def run(g):
            t0 = time.perf_counter()
            r = self._run(g)
            return r, dict(samples=sum(len(chains[c]["s"]) for c in g.chains), roads=len(g.chains), controls=g.n, rows=int(g.A.shape[0]),
                           status=r.status, seconds=round(time.perf_counter() - t0, 3))
        whole, done, out = np.zeros(lp.A.shape[1]), np.zeros(count, bool), []
        for n, (g, (r, d)) in enumerate(zip(progs, _map(run, progs))):
            d["at"] = [round(float(v), 1) for v in np.concatenate([chains[c]["xy"] for c in g.chains]).mean(0)]
            done[n] = r.status == "Optimal"
            if log is not None:
                log.append(d)
            if not done[n]:
                if log is None:
                    continue
                at = np.concatenate([int(self.off[chains[c]["path"]]) + chains[c]["first"] + np.arange(len(chains[c]["s"])) for c in g.chains])
                held = list(dict.fromkeys(_why(r)))[:_solve.NAMED_MOST]
                self.failed.append((at, "the %s of %d roads round (%.1f, %.1f) has no answer (%s): %s" % (
                    what, len(g.chains), *d["at"], r.status, "; ".join(_solve._named(chains, cps, why, problem.names, held)))))
                continue
            whole[g.cols] = r.x
            for c in g.chains:
                ch, o = chains[c], int(self.off[chains[c]["path"]]) + chains[c]["first"]
                x = whole[lp.lay["coff"][c]:lp.lay["coff"][c] + _solve.width(ch)]
                on = np.flatnonzero(ch["tilt"])
                if log is not None:         # (a junction's own samples alone, as its heights: its connector reaches the next one's first)
                    u, v = ch.get("own", (0, len(ch["s"]) - 1))
                    mine = (on >= u) & (on <= v)
                    self.lean[o + on[mine]] = np.asarray(ch["bank0"], np.float64)[on[mine]] + x[ch["curve"].n_control:][mine]
                out.append((ch, x, np.asarray(_curves.basis(ch["curve"], ch["s"]) @ x[:ch["curve"].n_control]).ravel()))
        if log is None:
            return out
        got = _solve._surface_rows(problem, lp.lay["off"], lp.lay["coff"], lp.lay["N"], lp.lay["Z"], lp.lay["E"], lp.lay["bank0"])
        if got:
            on = done[lp.lay["piece"][[cps[k][0] for k in got[2]]]]
            self.joined += np.abs(got[0] @ whole[:lp.lay["N"]] - got[1])[on].tolist()
        self.past += _solve.past(problem, lp, whole)
        self.parted += _solve.parted(problem, lp, whole)
        return out

    def _programs(self, chains, cps, why, count, hard=()):
        """(chains, couplings, their why, Problem, LP, [_Program]) of count pieces, the laws hard ("grade", "drive", "curve") never past their limits. They are posed in the order of their own places, and what ties them in theirs: a
        path's number is its members' least key, another where more of the map is read, and a program in another order is
        solved to other last bits."""
        xy = [ch["xy"].tolist() for ch in chains]
        order = sorted(range(len(chains)), key=xy.__getitem__)
        to = {c: n for n, c in enumerate(order)}
        chains = [chains[c] for c in order]
        for ch in chains:
            if "near" in ch:
                ch["near"] = sorted(ch["near"])
        cps = [(to[c[0]], c[1], to[c[2]], *c[3:]) for c in cps]
        rows = sorted(range(len(cps)), key=lambda k: cps[k][:5])
        cps, why = [cps[k] for k in rows], [why[k] for k in rows]
        _problem.shape(chains)
        problem = _problem.Problem(chains, cps, why, [ch["name"] for ch in chains])
        lp, progs = self._split(problem, count)
        if hard:
            on = self._laws(lp, hard)
            held = np.zeros(lp.A.shape[1], bool)
            held[lp.lay["base"]:lp.lay["base"] + len(on)] = on
            for g in progs:
                g.col_hi = np.where(held[g.cols], 0.0, g.col_hi)
        return chains, cps, why, problem, lp, progs

    @staticmethod
    def _laws(lp, names):
        """(4 k,) bool: which of the laws' excess columns (from lp.lay["base"] on) are of the laws names."""
        return np.tile(np.array([g[0] in names for g in lp.lay["laws"]["group"]], bool), 4)

    @staticmethod
    def _split(problem, count):
        """(LP, [_Program]) of the pieces 0 .. count - 1 (each chain's "piece"): one solve.program of them all, and each one's
        part of it."""
        lp = _solve.program(problem)
        A, N, coff = sp.csr_matrix(lp.A), lp.lay["N"], lp.lay["coff"]
        A.sort_indices()
        H = sp.csr_matrix(lp.quad)
        piece = np.array([ch["piece"] for ch in problem.chains], np.int64)
        col = np.full(A.shape[1], count, np.int64)
        col[:N] = np.repeat(piece, np.diff(coff))
        row = col[A.indices[A.indptr[:-1]]]             # (every row holds a control height, its first column)
        at = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
        aux = A.indices >= N
        col[A.indices[aux]] = row[at[aux]]
        co, ro = np.argsort(col, kind="stable"), np.argsort(row, kind="stable")
        B = A[ro][:, co].tocsr()
        cb, rb = np.searchsorted(col[co], np.arange(count + 1)), np.searchsorted(row[ro], np.arange(count + 1))
        by = [[] for _ in range(count)]
        for q, g in enumerate(piece.tolist()):
            by[g].append(q)
        out = []
        for g in range(count):
            cs, rs = co[cb[g]:cb[g + 1]], ro[rb[g]:rb[g + 1]]
            S = B[rb[g]:rb[g + 1]]
            S = sp.csr_matrix((S.data, S.indices - cb[g], S.indptr), shape=(len(rs), len(cs)))
            own = cs[cs < N]
            out.append(_Program(chains=by[g], cols=cs, n=len(own), cost=lp.cost[cs], quad=H[own][:, own], A=S, col_lo=lp.col_lo[cs],
                                col_hi=lp.col_hi[cs], lo=lp.lo[rs], hi=lp.hi[rs], groups=[lp.groups[r] for r in rs],
                                first=None if lp.first is None else lp.first[cs], held=[(h[cs], e) for h, e in lp.held]))
        return lp, out

    @staticmethod
    def _run(g):
        lp = _solve.LP(g.cost, g.A, g.lo, g.hi, g.col_lo, g.col_hi, g.groups, quad=g.quad)
        held = [(h, e) for h, e in g.held if h.any()]
        if held:        # (what it holds first itself: not what another solved with it does)
            lp.first, lp.held = g.first, held
        r = _solve.answer(lp)
        r.groups = g.groups
        return r


def _map(f, items):
    """[f(x)] on as many threads as the solves run on."""
    if len(items) < 2:
        return [f(x) for x in items]
    with ThreadPoolExecutor(_solve.HIGHS_THREADS) as ex:
        return list(ex.map(f, items))
