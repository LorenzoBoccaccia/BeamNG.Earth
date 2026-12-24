"""Step 7 of the 3D solve: each junction shaped by itself, then fitted in between the middles of the roads that feed it (#791).

    Junctions(network, samples, problem, given)     the area's junctions and the roads between them (no solve yet); given
                                                    (N,): the heights already solved, NaN at the others
    Junctions.shape(want (N,) bool, inside)         step 1 of the junctions with a sample wanted and of those a link joins to
                                                    them, ended where they end; whether inside(extent) held all along (not
                                                    held: they reach past the roads read, and nothing can be placed)
    Junctions.extent(want) -> (N,) bool             the samples of those junctions, as they are now
    Junctions.place() -> z                          step 2 of the wanted ones: their heights; NaN elsewhere, and at one
                                                    with no answer (self.failed)

The user, 2026-12-23: "road of a junction are grouped all the way until they touch the ground, converted to bezier, solved as
bezier curves with vertical distance hard constraint, and g force ad earth moved based weighted soft constraints, then the road
between junction is adjusted to meet them, weighted by how much earth would moving the road or tilting the junction move. for
this step the road the road midpoint and it's tangent is the hard constraint, for all road that feed the junction"; "anchoring
the conneting road midpoint and tangent allow to have a hard contour where effect at distance ends".

- A junction is every road tied by a coupling of the problem (a join, a clearance, one pavement, the room of a wall), each
  until it touches the ground: its tunnels and its bridges where they are tied, and its road on the ground as far as it is
  held off its ground (problem.off_ground), and on to where its shape has it back on its ground, height and tangent (_touch).
  On each road it is a core, a stretch of its samples. A bridge or a tunnel nothing ties is a link's: a long tunnel is
  cut between its crossings as a bridge is.
- A road at its ground under a bridge or over a tunnel is no more in the junction than its segment there. The user, 2026-12-24:
  "if a road is ground level, only road segment under the bridge or over a tunnel are part of the intersection".
  Under a bridge (problem's "under"): the samples under it, one piece of curve, solved with the bridge in the junction that
  holds the bridge there, its link's half as well as its core. So the street is cut where the bridge is, one junction's on
  either side, and it never ties one bridge to the next along it. Every bridge over one place of a street is tied there
  where one of them is a junction's (_aligned): cut apart, the street under both would be in both junctions, which are one.
  A bridge no road meets is a junction with the streets under it.
  Over a tunnel: the samples the clearance holds, solved with the tunnel. The rest of the road is its links, never the
  junction's, however near the next one is: a link at a segment is cut (_cut) and held there from step 1 on. Two nearer than
  a piece of a curve (KNOT_M) are one. The segment is no part of the piece step 2 moves: it stays at its ground.
- A link is the road between two cores, on the ground or a bridge. It is cut at its middle, where its height and its tangent
  are its own terrain's (its terrain's curve, fitted to the link alone), or, with a bridge in it or at a segment, those it has
  solved alone:
  nothing on one side of it reaches the other. One too
  short for two halves of two curve pieces each (HALF_M) is inside its junction, and so is one whose road is not back on
  its ground before the middle: the junctions at its ends are one. A junction already solved is not solved again: the
  link to it is held where its heights begin, at them.
  One with a bridge in it is, where a half is shorter than its road needs to get from the core's end to the middle's height
  and tangent on its grade and its vertical curve (_length).
- Step 1, the shape: the junction's roads and its half links, their middles free, one linear program (solve.program): its
  clearances and joins hold, the g past a law and the earth moved are weighed.
- Step 2, the fit: one program of the junction as one rigid piece (its height and two tilts) and the curves of all its half
  links: each meets the middle at its height and tangent, and the junction tangentially (one curve runs through the core's
  end). The earth the junction's move and the half links move and their g are weighed. No entrance goes further off its
  height than step 1 left it (invariant 1); where a middle forces one, it is said (self.log "entrance")."""
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr

import gradeshapes as _gsh
from . import curves as _curves, problem as _problem, solve as _solve

KNOT_M = _curves.MIN_KNOT_M             # m: the shortest piece of a curve
HALF_M = 2.0 * KNOT_M + 0.01            # m: the shortest half link: two pieces, so two control heights are its own, and its
                                        # middle's height and tangent can be met whatever its junction's end is


class Link:
    """The road between cores a and b: path, its samples i and j (the cores' ends), k its middle; at (height, grade along the
    path) at k."""

    def __init__(self, path, i, j, k, a, b):
        self.path, self.i, self.j, self.k, self.a, self.b, self.at, self.deck = path, i, j, k, a, b, None, False
        self.held = False                                       # (step 1 holds its middle: one at a segment)
        self.why = "not back on its ground by the middle"       # (where it is inside a junction)


class _Program:
    """One junction's part of a batch's linear program: cols (its columns in it), n control heights the first of them, and
    its cost, A, bounds, groups, first and held (solve.LP's); portals: its entrances' columns; chains: its chains."""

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


def _middle(s, i, j):
    """The sample nearest the middle of i .. j."""
    d = np.abs(s[i:j + 1] - 0.5 * (s[i] + s[j]))
    return int(np.flatnonzero(d <= d.min() + 0.01)[0]) + i      # (the first of two as near)


def _cut(s, i, j, a, b):
    """The sample a link i .. j is cut at: its middle; one at a segment (a: at i; b: at j) no nearer than HALF_M to the junction
    at its other end, up to the segment itself."""
    k = _middle(s, i, j)
    if a != b:
        far = np.flatnonzero((s[j] - s[i:j + 1] if a else s[i:j + 1] - s[i]) >= HALF_M) + i
        if a:
            k = min(k, int(far[-1])) if len(far) else i
        else:
            k = max(k, int(far[0])) if len(far) else j
    return k


def _halves(s, i, j):
    k = _middle(s, i, j)
    return s[k] - s[i], s[j] - s[k]


def _why(r):
    """The groups of the rows that contradict each other in a program with no answer, the heaviest first."""
    y = np.abs(r.ray) if r.ray is not None else np.zeros(0)
    at = np.argsort(-y, kind="stable")
    return [g for g in (r.groups[i] for i in at[y[at] > 1e-9 * y.max(initial=0.0)]) if g is not None]


def _csr(rows, n):
    """The csr matrix (len(rows), n) of rows [(indices, values)]."""
    if not rows:
        return sp.csr_matrix((0, n))
    return sp.csr_matrix((np.concatenate([v for _i, v in rows]), np.concatenate([i for i, _v in rows]),
                          np.cumsum([0] + [len(i) for i, _v in rows])), shape=(len(rows), n))


class Junctions:
    def __init__(self, network, samples, problem, given=None):
        self.net, self.sm, self.pr = network, samples, problem
        self.given = np.full(len(samples), np.nan) if given is None else np.asarray(given, np.float64)
        self.off = np.asarray(samples.off, np.int64)
        self.z = np.full(len(samples), np.nan)
        self.lean = np.concatenate([np.asarray(c["bank0"], np.float64) for c in problem.chains] or [np.zeros(0)])   # (the cross slopes)
        self.joined = []                    # ((m, m/m): how far each joining road is off the surface it joins)
        self.log = []                       # ([dict] one per junction solved)
        self.past, self.parted = [], []     # (solve.past, solve.parted of the junctions solved)
        self.merged = []                    # ([(road, (x, y), why)] of the links inside a junction)
        self.failed = []                    # ((samples (k,), why) of each junction and lone road with no answer)
        self.cuts = []                      # (m between the two sides' heights at each cut both have)
        self.alone = {}                     # ({(path, i, j): the height and tangent of a link with a bridge in it, _middles})
        self.shaped = {}                    # ({junction (_key): (its batch, its place in it)})
        self.shut = []                      # ([(path, first, last)] of the links inside a junction)
        self.under = np.r_[problem.under, np.zeros(len(problem.couplings) - len(problem.under), bool)]      # (plan.laws adds the room's)
        self.over = np.array([(self._flat(c[0], c[1]), self._flat(c[2], c[3])) for c in problem.couplings], np.int64).reshape(-1, 2)
        k = np.flatnonzero(self.under)
        self._bridged = k[np.argsort(self.over[k, 0], kind="stable")]       # (the clearances over roads at their ground, by the bridge)
        self.pid = np.repeat(np.arange(len(self.off) - 1), np.diff(self.off))
        self._pairs = self._aligned()
        self.want = np.zeros(len(samples), bool)
        self._cores()

    # ---- the junctions and the links ----

    def _flat(self, p, i):
        return int(self.off[p]) + int(i) % int(self.off[p + 1] - self.off[p])

    def _aligned(self):
        """(k, 2): the samples of every two bridges of different roads over one sample of a street."""
        over = {}
        for u, v in self.over[self._bridged].tolist():
            over.setdefault(v, set()).add(u)
        got = {(a, b) for us in over.values() for a in us for b in us if a < b and self.pid[a] != self.pid[b]}
        return np.array(sorted(got), np.int64).reshape(-1, 2)

    def _count(self):
        return int(self.of.max()) + 1 if len(self.of) else 0

    def _cores(self):
        """self.cores [(path, first, last)], self.of (their junctions), self.of_path {path: ([core], [Link])}, in order along
        it, and self.node (_nodes): what the couplings tie but the bridges' over roads at their ground, then those roads'
        segments under them."""
        k = self._bridged
        self._tie(k[:0])
        node = self._nodes()
        lone = node[self.over[k, 0]] >= self._count()       # (a bridge no road meets)
        if lone.any():
            self._tie(k[lone])
            node = self._nodes()
        self._segments(k[~lone], node)
        self.node = self._nodes()

    def _tie(self, lone):
        """self.runs, self.ties and _group's of the couplings, those of the bridges over roads at their ground only where lone;
        and every bridge over a place of a street where one over it is a junction's."""
        on = np.zeros(len(self._pairs), bool)
        while True:
            self._runs(lone, self._pairs[on])
            core = np.zeros(len(self.sm), bool)
            for p, runs in enumerate(self.runs):
                for a, b, _s in runs:
                    core[int(self.off[p]) + a:int(self.off[p]) + b + 1] = True
            new = ~on & core[self._pairs].any(axis=1)
            if not new.any():
                break
            on |= new
        self._group()

    def _runs(self, lone, aligned):
        """self.runs [[[first, last, whether it is a segment]]] of each path's cores and self.ties (k, 2), of the couplings
        (_tie's) and the samples aligned (k, 2)."""
        n, off, pid = len(self.sm), self.off, self.pid
        kind = np.array([m.kind for m in self.net.members], dtype=object)[self.sm.member]
        self.deck = np.isin(kind, _gsh.STRUCTURES)
        self.span = self._spans(self.deck)
        held = self.pr.off.copy()
        level = ~held & ~self.deck          # (a road or a railway at its ground)
        use = ~self.under
        use[lone] = True
        ties, hard = [], []                 # (hard: it holds a whole junction's samples, not a segment's)
        for k in np.flatnonzero(use).tolist():
            c, (a, b) = self.pr.couplings[k], self.over[k].tolist()
            ties.append((a, b))
            if len(c) > 6 and c[6] > 0:     # (a foot between two samples is on both)
                ties.append((a, min(b + 1, int(off[c[2] + 1]) - 1)))
            hard += [c[4] != "ge"] * (len(ties) - len(hard))
        self.ties = t = np.r_[np.array(ties, np.int64).reshape(-1, 2), aligned]
        hard = np.r_[np.array(hard, bool), np.ones(len(aligned), bool)]
        tied, firm = np.zeros(n, bool), held.copy()
        tied[t] = True
        firm[t[hard]] = True
        firm[tied & ~level] = True
        step = np.zeros(n, bool)            # (step[v]: v and the next sample of its path are in one core)
        step[:-1] = held[:-1] | held[1:]
        to = np.unique(np.r_[t[:, 0] * len(off) + pid[t[:, 1]], t[:, 1] * len(off) + pid[t[:, 0]]])
        step[to[np.isin(to + len(off), to)] // len(off)] = True     # (both tied to one other road)
        step[off[1:] - 1] = False
        inside = tied | step
        inside[1:] |= step[:-1]
        self.runs = []
        for p in range(len(off) - 1):
            o, s = int(off[p]), self.sm.s[self.sm.of(p)]
            runs = []
            for i in np.flatnonzero(inside[o:off[p + 1]]).tolist():
                if runs and step[o + i - 1]:
                    runs[-1][1] = i
                else:
                    runs.append([i, i])
            mine = []
            for a, b in runs:
                seg = not firm[o + a:o + b + 1].any()
                if not seg:
                    a, b = _pieces(s, a, b)
                elif s[a] < KNOT_M or s[-1] - s[b] < KNOT_M:    # (no piece of a road is left past it)
                    a, b = 0 if s[a] < KNOT_M else a, len(s) - 1 if s[-1] - s[b] < KNOT_M else b
                if mine and self._one(o, s, mine[-1], a, seg):
                    a, b, seg = mine[-1][0], max(b, mine[-1][1]), seg and mine[-1][2]
                    mine[-1] = [a, b, seg] if seg else [*_pieces(s, a, b), seg]
                else:
                    mine.append([a, b, seg])
            self.runs.append(self._closed(p, mine))

    def _spans(self, deck):
        """(N,) bool: the samples of the bridges and tunnels deck a piece of a curve long at least: a shorter one has no shape
        of its own, and its road's link is as on the ground (the M1's railway at Dundalk: over 60 culverts of 1 to 6 m)."""
        on = deck[1:] & deck[:-1] & (self.pid[1:] == self.pid[:-1])       # (one structure with the next sample)
        first, last = np.flatnonzero(deck & ~np.r_[False, on]), np.flatnonzero(deck & ~np.r_[on, False])
        out = deck.copy()
        for a, b in zip(first.tolist(), last.tolist()):
            if self.sm.s[b] - self.sm.s[a] < KNOT_M:
                out[a:b + 1] = False
        return out

    def _closed(self, p, runs):
        """The runs of path p, those at the ends of a link inside a junction (self.shut) one."""
        for q, i, k in self.shut:
            on = [r for r in runs if q == p and r[1] >= i and r[0] <= k]
            if len(on) > 1:
                at = runs.index(on[0])
                runs[at:at + len(on)] = [[on[0][0], on[-1][1], all(r[2] for r in on)]]
        return runs

    def _segments(self, bridged, node):
        """The roads at their ground under the clearances bridged: each sample is in the junctions that hold its bridges there
        (node), its road cut where those change; into self.runs, self.ties and _group's."""
        over, first = {}, {}
        for q, (p, a, _b) in enumerate(self.cores):
            first.setdefault(int(self.of[q]), int(self.off[p]) + a)
        for u, v in self.over[bridged].tolist():
            over.setdefault(v, set()).add(int(node[u]))
        by = {}
        for v in sorted(over):
            by.setdefault(int(self.pid[v]), []).append(v)
        for p, vs in by.items():
            o, s, runs = int(self.off[p]), self.sm.s[self.sm.of(p)], []
            for v in vs:
                if runs and runs[-1][1] == v - o - 1 and runs[-1][2] & over[v]:
                    runs[-1][1:] = [v - o, runs[-1][2] & over[v]]
                else:
                    runs.append([v - o, v - o, over[v]])
            for x, y in zip(runs, runs[1:]):        # (a piece of road between two junctions')
                while y[0] - x[1] >= 1 and not x[2] & y[2] and s[y[0]] - s[x[1]] < KNOT_M + 0.01 and (x[1] > x[0] or y[1] > y[0]):
                    if x[1] - x[0] >= y[1] - y[0]:
                        x[1] -= 1
                    else:
                        y[0] += 1
            for q, x in enumerate(runs):            # (two samples at least: one cut at itself at both ends has no length)
                if x[0] == x[1] and len(s) > 1:
                    if x[0] > 0 and (q == 0 or runs[q - 1][1] < x[0] - 1):
                        x[0] -= 1
                    elif x[1] < len(s) - 1:
                        x[1] += 1
            mine = []
            for a, b, seg in sorted(self.runs[p] + [[a, b, True] for a, b, _j in runs]):
                if mine and self._one(o, s, mine[-1], a, seg):
                    mine[-1] = [mine[-1][0], max(b, mine[-1][1]), seg and mine[-1][2]]
                else:
                    mine.append([a, b, seg])
            self.runs[p] = self._closed(p, mine)
        ties = [(v, first[j]) for v, js in over.items() for j in js]
        self.ties = np.r_[self.ties, np.array(ties, np.int64).reshape(-1, 2)]
        self._group()

    def _one(self, o, s, last, a, seg):
        """Whether the core last ([first, last, segment]) of a path (its samples from o, at s) and the next, from its sample a,
        are one: no room for a link between them."""
        i = last[1]
        if a <= i:
            return True
        if (seg or last[2]) and not self.span[o + i:o + a + 1].any():
            return s[a] - s[i] < KNOT_M
        return min(_halves(s, i, a)) < HALF_M

    def _group(self):
        """self.cores, self.of and self.of_path of self.runs."""
        n, off, ties = len(self.sm), self.off, self.ties
        self.cores, self.seg, self.of_path, core_of = [], [], {}, np.full(n, -1, np.int64)
        for p, mine in enumerate(self.runs):
            o, s = int(off[p]), self.sm.s[self.sm.of(p)]
            ids = list(range(len(self.cores), len(self.cores) + len(mine)))
            for q, (a, b, seg) in zip(ids, mine):
                core_of[o + a:o + b + 1] = q
                self.cores.append((p, a, b))
                self.seg.append(seg)
            links = []
            for (q, (_a, i, _s)), (r, (j, _b, _t)) in zip(zip(ids, mine), zip(ids[1:], mine[1:])):
                links.append(self._link(p, s, i, j, q, r))
            self.of_path[p] = (ids, links)
        m = len(self.cores)
        had = np.isfinite(self.given)
        ea, eb = core_of[ties[(core_of[ties] >= 0).all(axis=1)]].T      # (a segment's sample may be a link's, at its cut)
        self.of = connected_components(sp.coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(m, m)), directed=False)[1] if m \
            else np.zeros(0, np.int64)
        self.had = {int(self.of[q]) for q, (p, a, b) in enumerate(self.cores) if had[off[p] + a:off[p] + b + 1].any()}

    def _link(self, p, s, i, j, a, b):
        """The Link between samples i and j of path p (s): cut at its middle, or where the heights given on it begin."""
        deck = bool(self.span[self.sm.of(p)][i:j + 1].any())
        held = (self.seg[a] or self.seg[b]) and not deck
        cut = _cut(s, i, j, self.seg[a], self.seg[b]) if held else _middle(s, i, j)
        z = self.given[self.sm.of(p)][i:j + 1]
        on = np.flatnonzero(np.isfinite(z))
        ahead = len(on) > 0 and not np.isfinite(z[0])       # (the solved junction is the one at j)
        k = int(on[0] if ahead else on[-1]) if len(on) else -1
        # (heights that begin at the cut were cut there: it is found as it was then)
        if not len(on) or len(on) == len(z) or i + k == cut:
            ln = Link(p, i, j, cut, a, b)
            ln.deck, ln.held = deck, held
            return ln
        n = int(np.clip(k + (1 if ahead else -1), on[0], on[-1]))
        ln = Link(p, i, j, i + k, a, b)
        if n != k:
            ln.at = float(z[k]), float((z[n] - z[k]) / (s[i + n] - s[i + k]))
        return ln

    def _nodes(self):
        """(N,): each sample's junction, its core's or its half link's; count of junctions + path where no road meets its path."""
        node = self._count() + self.pid
        for p in self.of_path:
            for i0, i1, q, _a, _b in self.stretches(p):
                node[int(self.off[p]) + i0:int(self.off[p]) + i1 + 1] = self.of[q]
        return node

    def _floors(self, p, i0, i1, inside=None):
        """(i1 - i0 + 1,): the least height of the samples i0 .. i1 of path p over the roads at their ground under its bridges, at
        the heights those are given or their ground's; -inf where it has none, and over the roads of the junction inside (its
        program holds those itself)."""
        k, o = self._bridged, int(self.off[p])
        at = self.over[k, 0]
        out = np.full(i1 - i0 + 1, -np.inf)
        for c in k[np.searchsorted(at, o + i0):np.searchsorted(at, o + i1, side="right")].tolist():
            u, v = self.over[c]
            if inside is None or self.node[v] != inside:
                _u, _i, q, _j, _k, need = self.pr.couplings[c][:6]
                z = self.given[v] if np.isfinite(self.given[v]) else self.pr.chains[q]["t"][v - self.off[q]]
                out[u - o - i0] = max(out[u - o - i0], float(z) + float(need))
        return out

    def stretches(self, p):
        """[(first sample, last sample, core, the link before it, the link after it)] of path p: each core with its half
        links."""
        ids, links = self.of_path[p]
        last = int(self.off[p + 1] - self.off[p]) - 1
        return [(a.k if a else 0, b.k if b else last, q, a, b) for q, a, b in zip(ids, [None] + links, links + [None])]

    def _middles(self, links):
        """Each link's height and tangent at its middle: its terrain's own curve there, fitted to the link alone; one with a
        bridge in it, or held there, solved alone (step 1's program: a held middle is its road's however steep the ground), and
        None where it has no answer."""
        links = [ln for ln in links if ln.at is None]
        decks = [ln for ln in links if ln.deck or ln.held]
        todo = list({(ln.path, ln.i, ln.j): ln for ln in decks if (ln.path, ln.i, ln.j) not in self.alone}.values())
        if todo:
            chains = [dict(_problem.part(self.pr.chains[ln.path], ln.i, ln.j), piece=n, floor=self._floors(ln.path, ln.i, ln.j))
                      for n, ln in enumerate(todo)]
            for ln, ch, z in zip(todo, chains, self._alone(chains, [self.pr.names[ln.path] for ln in todo])):
                at = float(ch["s"][ln.k - ln.i])
                self.alone[ln.path, ln.i, ln.j] = None if z is None else \
                    tuple(float((_curves.basis(ch["curve"], [at], d) @ z)[0]) for d in (0, 1))
        for ln in decks:
            ln.at = self.alone[ln.path, ln.i, ln.j]
        links = [ln for ln in links if not (ln.deck or ln.held)]
        chains = [dict(_problem.part(self.pr.chains[ln.path], ln.i, ln.j), line=None) for ln in links]
        if chains:
            _problem.shape(chains)
        for ln, ch in zip(links, chains):
            at = float(ch["s"][ln.k - ln.i])
            ln.at = tuple(float((_curves.basis(ch["curve"], [at], d) @ ch["tau"])[0]) for d in (0, 1))

    # ---- the programs ----

    @staticmethod
    def _split(problem, count):
        """(LP, [_Program]) of the junctions 0 .. count - 1 of a batch (each chain's "piece"): one solve.program of them all,
        and each one's part of it."""
        lp = _solve.program(problem)
        A, N, coff = sp.csr_matrix(lp.A), lp.lay["N"], lp.lay["coff"]
        A.sort_indices()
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
        p0 = N + 2 * lp.lay["m"] + 2 * lp.lay["K"]
        by = [[] for _ in range(count)]
        for q, g in enumerate(piece.tolist()):
            by[g].append(q)
        out = []
        for g in range(count):
            cs, rs = co[cb[g]:cb[g + 1]], ro[rb[g]:rb[g + 1]]
            S = B[rb[g]:rb[g + 1]]
            S = sp.csr_matrix((S.data, S.indices - cb[g], S.indptr), shape=(len(rs), len(cs)))
            out.append(_Program(chains=by[g], cols=cs, n=int((cs < N).sum()), cost=lp.cost[cs], A=S, col_lo=lp.col_lo[cs],
                                col_hi=lp.col_hi[cs], lo=lp.lo[rs], hi=lp.hi[rs], groups=[lp.groups[r] for r in rs],
                                first=None if lp.first is None else lp.first[cs], held=[(h[cs], e) for h, e in lp.held],
                                portals=np.flatnonzero((cs >= p0) & (cs < p0 + 2 * lp.lay["kp"]))))
        return lp, out

    @staticmethod
    def _run(cost, A, lo, hi, col_lo, col_hi, first=None, held=()):
        lp = _solve.LP(cost, A, lo, hi, col_lo, col_hi, [None] * A.shape[0])
        if first is not None and first.any():
            lp.first, lp.held = first, [(h, e) for h, e in held if h.any()]
        return _solve.highs(lp)

    def _batch(self, roots):
        """(chains, couplings, why) of the junctions roots: each chain a core with its half links, its piece (its place in
        roots), path, first sample, core (its first and last samples) and ends (the link it is cut at either way)."""
        number, chains, where = {r: n for n, r in enumerate(roots)}, [], {}
        for p in self.of_path:
            for i0, i1, q, a, b in self.stretches(p):
                n = number.get(int(self.of[q]))
                if n is None:
                    continue
                ch = _problem.part(self.pr.chains[p], i0, i1)
                core = (self.cores[q][1] - i0, self.cores[q][2] - i0)
                s = ch["s"]                 # (each half is two pieces of its curve at least: an event near their ends is there)
                more = ([0.5 * s[core[0]], s[core[0]]] if a else []) + ([s[core[1]], 0.5 * (s[core[1]] + s[-1])] if b else [])
                ev = np.asarray(ch["events"], np.float64)
                more = more if not self.seg[q] else []      # (a segment's curve is its road's own)
                if more:
                    ev = ev[np.abs(ev[:, None] - np.array(more)).min(axis=1) >= KNOT_M]
                ch.update(cut=(a is not None, b is not None), segment=self.seg[q], floor=self._floors(p, i0, i1, int(self.of[q])), piece=n, path=p, first=i0, core=core, ends=(a, b), name=self.pr.names[p],
                          events=np.sort(np.r_[ev, more]))
                where.setdefault(p, []).append((*self.cores[q][1:], i0, i1, len(chains)))
                chains.append(ch)

        def at(p, i, whole):                # (whole: anywhere on the junction's stretch, not on its core alone)
            i = int(i) % int(self.off[p + 1] - self.off[p])
            return next(((c, i - i0) for a, b, i0, i1, c in where.get(p, ())
                         if (i0 <= i <= i1 if whole else a <= i <= b)), None)
        cps, why = [], []
        for c, w, under in zip(self.pr.couplings, self.pr.why, self.under):
            a = at(c[0], c[1], under)
            b = None if a is None else at(c[2], c[3], under)
            if b is not None and not (under and chains[a[0]]["piece"] != chains[b[0]]["piece"]):
                cps.append(a + b + tuple(c[4:]))
                why.append(w)
        return chains, cps, why

    def _rigid(self, prog, chains, coff, joins, core):
        """(n, 2): the plan place of each control height of the cores (0 at the others), about their middle, in units of their
        reach: what a tilt moves each by. Two roads at a join are at one place. A cross slope's is its road's left: the surfaces
        lean with the junction."""
        X = np.zeros((prog.n, 2))
        heights = core & ~self._sloped(prog, chains, coff)
        for c in prog.chains:
            X[coff[c]:coff[c] + len(chains[c]["plan"])] = chains[c]["plan"]
        X -= X[heights].mean(0)
        J = joins[np.asarray(abs(joins) @ (~core).astype(np.float64)).ravel() == 0]
        if J.shape[0]:
            for d in (0, 1):
                X[:, d] -= lsmr(J, J @ X[:, d], atol=1e-14, btol=1e-14, maxiter=4 * J.shape[0] + 100)[0]
        X[~heights] = 0.0
        reach = max(1.0, float(np.abs(X).max()))
        for c in prog.chains:
            ch = chains[c]
            on = np.flatnonzero(ch["tilt"])
            if len(on):
                d = np.gradient(ch["xy"], axis=0)[on]
                X[coff[c] + ch["curve"].n_control + np.arange(len(on))] = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]
        X[~core] = 0.0
        return X / reach

    @staticmethod
    def _sloped(prog, chains, coff):
        """(prog.n,) bool: the columns that are cross slopes, not heights."""
        out = np.zeros(prog.n, bool)
        for c in prog.chains:
            out[coff[c] + chains[c]["curve"].n_control:coff[c] + _solve.width(chains[c])] = True
        return out

    def _core(self, prog, chains, coff):
        """(prog.n,) bool: the control heights the cores are drawn by, and their cross slopes; a segment's are not among them."""
        core = self._sloped(prog, chains, coff)
        for c in prog.chains:
            ch = chains[c]
            if ch["segment"]:
                core[coff[c]:coff[c] + _solve.width(ch)] = False
                continue
            s = np.asarray(ch["s"][ch["core"][0]:ch["core"][1] + 1])
            s = np.unique(np.r_[s, 0.5 * (s[1:] + s[:-1])])
            core[coff[c] + np.unique(sp.csr_matrix(_curves.basis(ch["curve"], s)).indices)] = True
        return core

    @staticmethod
    def _touch(ch, c):
        """[link] whose half the road ch, its control heights c, is not back on its ground in by the middle; at the others its
        core is taken to where it is back, or as near it as leaves the half two control heights of its own (its middle's
        height and tangent take two)."""
        off = c - ch["tau"]
        up = np.abs(np.asarray(_curves.basis(ch["curve"], ch["s"]) @ off).ravel()) <= _curves.FIT_TOL_M
        up &= np.abs(np.asarray(_curves.basis(ch["curve"], ch["s"], 1) @ off).ravel()) * KNOT_M <= _curves.FIT_TOL_M
        core, shut = list(ch["core"]), []
        for end, ln in enumerate(ch["ends"]):
            if ln is None or ln.held:
                continue
            i = core[end]
            if ln.deck:
                at, s = [i, len(up) - 1 if end else 0], ch["s"]
                (z0, z1), (q0, q1) = ((np.asarray(_curves.basis(ch["curve"], s[at], d) @ c)) for d in (0, 1))
                on = slice(min(at), max(at) + 1)
                half = float(abs(s[at[1]] - s[at[0]]))
                need = np.inf if ln.at is None else _length(np.sign(ln.at[0] - z0) * max(abs(ln.at[0] - z0) - _curves.FIT_TOL_M, 0.0), *((q0, ln.at[1]) if end else (-q0, -ln.at[1])),
                                                            float(np.min(ch["glim"][min(at):max(at)])),
                                                            float(max(np.max(ch["R"][on]), np.max(ch["drive"][on]))))
                if need > half:
                    ln.why = "needs %.0f m of its %.0f to rise %.2f m from a grade of %.3f to %.3f" % (
                        need, half, (ln.at or (np.nan,))[0] - z0, q0, (ln.at or (0, np.nan))[1])
                    shut.append(ln)
                continue
            step = 1 if end else -1
            while 0 <= i < len(up) and not up[i]:
                i += step
            if not 0 <= i < len(up):
                shut.append(ln)
                continue
            while i != core[end]:
                at = sp.csr_matrix(_curves.basis(ch["curve"], [ch["s"][i]])).indices
                if (len(c) - 1 - int(at.max()) if end else int(at.min())) >= 2:
                    break
                i -= step
            core[end] = i
        ch["core"] = tuple(core)
        return shut

    def _fit(self, prog, chains, coff, joins, core, x1, move=True):
        """(Result, x, [entrance columns let go]): step 2, from the shape x1. move: the junction may move (False: what its
        move gains is measured against)."""
        n, ncol = prog.n, len(prog.cols)
        heights = core & ~self._sloped(prog, chains, coff)
        move = move and heights.any()                   # (segments alone: nothing to move)
        T = np.c_[heights.astype(np.float64), self._rigid(prog, chains, coff, joins, core)] if move else np.zeros((n, 0))
        k = T.shape[1]
        rest = np.r_[np.flatnonzero(~core), np.arange(n, ncol)]
        base = np.zeros(ncol)
        base[:n][core] = x1[:n][core]
        only = np.asarray(abs(prog.A[:, :n]) @ (~core).astype(np.float64)).ravel() == 0
        law = np.array([g is not None for g in prog.groups], bool)
        alone = np.asarray(abs(prog.A[:, n:]) @ np.ones(ncol - n)).ravel() == 0
        keep = ~(only & law & (prog.lo == prog.hi))     # (a join inside it moves as one, _rigid)
        keep &= np.array([g is None or g[0] != "middle" for g in prog.groups], bool)       # (every middle is held, below)
        at = np.asarray(prog.A @ base).ravel()
        lo, hi = prog.lo - at, prog.hi - at
        inside = only & law & alone                     # (what step 1 holds to its tolerance, it holds)
        lo[inside], hi[inside] = np.minimum(lo[inside], 0.0), np.maximum(hi[inside], 0.0)
        rows, ev, ends = [], [], []
        for c in prog.chains:
            ch = chains[c]
            for end, ln in enumerate(ch["ends"]):
                for d in (0, 1) if ln is not None else ():
                    b = sp.csr_matrix(_curves.basis(ch["curve"], [ch["s"][-1] if end else 0.0], d))
                    rows.append((b.indices + coff[c], b.data))
                    ev.append(ln.at[d])
                    ends.append(("middle", c, "tangent" if d else "height", end))
        E = _csr(rows, ncol)
        ev = np.asarray(ev, np.float64) - np.asarray(E @ base).ravel()
        S = sp.vstack([prog.A[keep], E], format="csr")
        A = sp.hstack([_curves.exact(S[:, :n] @ T) if k else sp.csr_matrix((S.shape[0], 0)), S[:, rest]], format="csr")

        def cols(v):
            return np.r_[np.zeros(k), v[rest]]
        first, held = None, []
        if prog.first is not None:
            first = prog.first.copy()
            first[prog.portals] = 0.0
            first = cols(first)
            held = [(cols(h), e) for h, e in prog.held if not h[prog.portals].any()]

        def run(col_hi):
            return self._run(cols(prog.cost), A, np.r_[lo[keep], ev], np.r_[hi[keep], ev],
                             np.r_[np.full(k, -np.inf), prog.col_lo[rest]], np.r_[np.full(k, np.inf), col_hi[rest]], first, held)
        most = prog.col_hi.copy()                       # (each entrance's distance off its height in step 1, invariant 1)
        most[prog.portals] = x1[prog.portals] + _solve.PORTAL_HOLD_M
        r, gone, x = run(most), [], base
        let = r.status != "Optimal" and len(prog.portals) > 0
        if let:
            r = run(prog.col_hi)
        if r.status == "Optimal":
            x[rest] = r.x[k:]
            x[:n] += T @ r.x[:k]
            gone = [int(q) for q in prog.portals if x[q] > most[q]] if let else []
        r.groups = [prog.groups[q] for q in np.flatnonzero(keep)] + ends
        return r, x, gone

    def _shape(self, prog, chains, coff):
        """(x over its columns, None where it has no answer; [links inside it]; {diagnostics}): step 1."""
        t0 = time.perf_counter()
        r = self._run(prog.cost, prog.A, prog.lo, prog.hi, prog.col_lo, prog.col_hi, prog.first, prog.held)
        d = dict(samples=sum(len(chains[c]["s"]) for c in prog.chains), roads=len(prog.chains), controls=prog.n,
                 rows=int(prog.A.shape[0]), shape=r.status, shape_s=round(time.perf_counter() - t0, 3))
        if r.status != "Optimal":
            r.groups = prog.groups
            d["why"] = _why(r)
            shut = []                       # (a held middle in the contradiction: its half has no room for it)
            for g in d["why"]:
                if g[0] == "middle" and chains[g[1]]["ends"][g[3]] not in shut:
                    shut.append(chains[g[1]]["ends"][g[3]])
                    shut[-1].why = "no room to meet its middle"
            return None, shut, d
        return r.x, [ln for c in prog.chains
                     for ln in self._touch(chains[c], r.x[coff[c]:coff[c] + chains[c]["curve"].n_control])], d

    def _place(self, prog, chains, coff, joins, x1, d):
        """(x, None where it has no answer; d with its diagnostics): step 2."""
        t0 = time.perf_counter()
        r, x, gone = self._fit(prog, chains, coff, joins, self._core(prog, chains, coff), x1)
        km = sum(float(chains[c]["s"][chains[c]["core"][1]] - chains[c]["s"][chains[c]["core"][0]]) for c in prog.chains)
        d.update(core_km=round(km / 1000.0, 2), fit=r.status, fit_s=round(time.perf_counter() - t0, 3),
                 gone=[(int(prog.cols[q]), float(x1[q]), float(x[q])) for q in gone])
        if r.status != "Optimal":
            d["why"] = _why(r)
            return None, d
        d["cost"] = float(r.fun)
        return x, d

    # ---- the solve ----

    def shape(self, want, inside):
        """The module's docstring."""
        while inside(self.extent(want)):
            if not self._shape_all():
                return True
            self._cores()
        return False

    def _shape_all(self):
        """Step 1 of the junctions near those wanted; whether two were found one."""
        js = [x for x in sorted(self._near()) if x < self._count()]
        keys, shut = self._keys(js), set()
        new = [r for r in js if keys[r] not in self.shaped]
        if not new:
            return False
        b = _Batch(self, new)
        self._middles([ln for ch in b.chains for ln in ch["ends"] if ln is not None])
        short = _map(lambda n: self._short(b, n), range(len(new)))
        for n, r in enumerate(new):
            self.shaped[keys[r]] = (b, n)
            links = b.shapes[n][1] + short[n]
            links = [ln for ln in links if not {int(self.of[ln.a]), int(self.of[ln.b])} & self.had]
            self.merged += [(self.pr.names[ln.path], tuple(self.sm.xy[int(self.off[ln.path]) + ln.k].round(0).tolist()), ln.why)
                            for ln in links if (ln.path, ln.i, ln.j) not in shut]
            shut |= {(ln.path, ln.i, ln.j) for ln in links}
        self.shut += sorted(shut)
        return bool(shut)

    def _short(self, b, n):
        """[link] whose half at the junction at place n of the batch b does not meet its middle under what is asked of it on
        the way: the heaviest of those step 2 names where it has no answer. The links' middles are known."""
        prog, (x, links, d) = b.progs[n], b.shapes[n]
        if x is None or links or not any(ln is not None for c in prog.chains for ln in b.chains[c]["ends"]):
            return []
        r, _x, _gone = self._fit(prog, b.chains, b.coffs[n], b.joins[n], self._core(prog, b.chains, b.coffs[n]), x)
        if r.status == "Optimal":
            return []
        named = [b.chains[g[1]]["ends"][g[3]] for g in _why(r) if g[0] == "middle"][:1]
        for ln in named:
            ln.why = "does not meet its middle"
        return named

    def extent(self, want):
        """The module's docstring."""
        self.want = np.asarray(want, bool) & ~np.isfinite(self.given)
        return np.isin(self.node, sorted(self._near()))

    def _wanted(self):
        """{node} with a sample wanted."""
        return set(np.unique(self.node[self.want]).tolist()) - self.had

    def _near(self):
        """{node}: those wanted and those a link joins to one."""
        mine = self._wanted()
        return (mine | {int(self.of[q]) for _ids, lns in self.of_path.values() for ln in lns
                        for q, r in ((ln.a, ln.b), (ln.b, ln.a)) if int(self.of[r]) in mine}) - self.had

    def place(self):
        """The module's docstring."""
        nodes, count = sorted(self._wanted()), self._count()
        self._lone([x - count for x in nodes if x >= count])
        js = [x for x in nodes if x < count]
        todo = {}
        for b, n in map(self.shaped.__getitem__, self._keys(js).values()):
            todo.setdefault(id(b), (b, []))[1].append(n)
        self._middles([ln for b, ns in todo.values() for n in ns for c in b.progs[n].chains for ln in b.chains[c]["ends"]
                       if ln is not None])
        for b, ns in todo.values():
            self._heights(b, ns)
        return self.z

    def _keys(self, junctions):
        """{junction: what it is, its stretches of road}, of junctions."""
        out = {r: [] for r in junctions}
        for p in self.of_path:
            for i0, i1, q, _a, _b in self.stretches(p):
                r = int(self.of[q])
                if r in out:
                    out[r].append((p, i0, i1) + tuple(self.cores[q][1:]))
        return {r: tuple(v) for r, v in out.items()}

    def _heights(self, b, of):
        """Step 2 of the junctions at the places of in the batch b, and their heights."""
        chains, whole = b.chains, np.zeros(b.lp.A.shape[1])
        got_ = _map(lambda n: (None, b.shapes[n][2]) if b.shapes[n][0] is None else
                   self._place(b.progs[n], chains, b.coffs[n], b.joins[n], b.shapes[n][0], b.shapes[n][2]), of)
        for n, (x, d) in zip(of, got_):
            prog, coff = b.progs[n], b.coffs[n]
            d["at"] = [round(float(v), 1) for v in np.concatenate([chains[c]["xy"] for c in prog.chains]).mean(0)]
            held = list(dict.fromkeys(d.pop("why", [])))[:_solve.NAMED_MOST]
            d["entrance"] = [dict(at=self._portal(b.lp, chains, col), was=round(u, 3), now=round(v, 3))
                             for col, u, v in d.pop("gone", [])]
            self.log.append(d)
            if x is None:
                at = np.concatenate([int(self.off[chains[c]["path"]]) + chains[c]["first"] + np.arange(len(chains[c]["s"]))
                                     for c in prog.chains])
                self.failed.append((at, "the junction of %d roads round (%.1f, %.1f) has no answer (step 1 %s, step 2 %s): %s" % (
                    len(prog.chains), *d["at"], d["shape"], d.get("fit"),
                    "; ".join(_solve._named(chains, b.problem.couplings, b.problem.why, b.problem.names, held)))))
                continue
            whole[prog.cols] = x
            for q in prog.chains:
                ch = chains[q]
                o = int(self.off[ch["path"]]) + ch["first"]
                at = slice(o, o + len(ch["s"]))
                z = np.asarray(_curves.basis(ch["curve"], ch["s"]) @ x[coff[q]:coff[q] + ch["curve"].n_control]).ravel()
                for there in (self.z[at], self.given[at]):      # (the cuts' samples: both sides have a height)
                    gap = np.abs(z - there)
                    self.cuts += gap[np.isfinite(gap)].tolist()
                self.z[at] = z
                on = np.flatnonzero(ch["tilt"])
                self.lean[at][on] = np.asarray(ch["bank0"], np.float64)[on] + x[coff[q] + ch["curve"].n_control:coff[q] + _solve.width(ch)]
        got = _solve._surface_rows(b.problem, b.lp.lay["off"], b.lp.lay["coff"], b.lp.lay["N"], b.lp.lay["Z"], b.lp.lay["E"],
                                   b.lp.lay["bank0"])
        if got:
            done = np.isin(b.lp.lay["piece"][[b.problem.couplings[k][0] for k in got[2]]],
                           [n for n, (x, _d) in zip(of, got_) if x is not None])
            self.joined += np.abs(got[0] @ whole[:b.lp.lay["N"]] - got[1])[done].tolist()
        self.past += _solve.past(b.problem, b.lp, whole)
        self.parted += _solve.parted(b.problem, b.lp, whole)

    @staticmethod
    def _portal(lp, chains, col):
        """The place of the entrance whose offset is column col of the batch's program."""
        p, s, _h = lp.lay["portals"][(col - lp.lay["N"] - 2 * lp.lay["m"] - 2 * lp.lay["K"]) % lp.lay["kp"]]
        return [round(float(np.interp(s, chains[p]["s"], chains[p]["xy"][:, d])), 1) for d in (0, 1)]

    @staticmethod
    def _joins(chains, cps, progs, coffs):
        """Per junction the csr rows (over its control heights) of the height of one road less the other's at each join."""
        Z, rows = {}, [[] for _ in progs]
        for pa, ia, pb, ib, kind, *_v in cps:
            if kind != "eq":
                continue
            g, r = chains[pa]["piece"], []
            for c, i, sign in ((pa, ia, 1.0), (pb, ib, -1.0)):
                if c not in Z:
                    Z[c] = sp.csr_matrix(_curves.basis(chains[c]["curve"], chains[c]["s"]))
                b = Z[c][i]
                r.append((b.indices + coffs[g][c], sign * b.data))
            rows[g].append(tuple(np.concatenate(v) for v in zip(*r)))
        return [_csr(rs, prog.n) for rs, prog in zip(rows, progs)]

    def _lone(self, paths):
        """The paths no road meets: each alone, step 1's program, into self.z."""
        if not paths:
            return
        chains = [dict(_problem.part(self.pr.chains[p], 0, int(self.off[p + 1] - self.off[p]) - 1), piece=n, path=p, first=0,
                       floor=self._floors(p, 0, int(self.off[p + 1] - self.off[p]) - 1)) for n, p in enumerate(paths)]
        for p, ch, x in zip(paths, chains, self._alone(chains, [self.pr.names[p] for p in paths])):
            if x is None:
                self.failed.append((np.arange(self.off[p], self.off[p + 1]), "the road %s alone has no answer" % self.pr.names[p]))
            else:
                self.z[self.sm.of(p)] = np.asarray(_curves.basis(ch["curve"], ch["s"]) @ x).ravel()

    def _alone(self, chains, names):
        """Each chain's control heights, solved by itself (its "piece" its place); None where it has no answer. Their curves are
        made here."""
        _problem.shape(chains)
        _lp, progs = self._split(_problem.Problem(chains, names=names), len(chains))
        got = _map(lambda g: self._run(g.cost, g.A, g.lo, g.hi, g.col_lo, g.col_hi, g.first, g.held), progs)
        return [r.x[:ch["curve"].n_control] if r.status == "Optimal" else None for ch, r in zip(chains, got)]


def _map(f, items):
    """[f(x)] on as many threads as HiGHS runs on."""
    if len(items) < 2:
        return [f(x) for x in items]
    with ThreadPoolExecutor(_solve.HIGHS_THREADS) as ex:
        return list(ex.map(f, items))


class _Batch:
    """The junctions roots posed in one program and each shaped (step 1): chains, problem, lp, and in the order of roots
    progs, coffs ({chain: its first control height in the junction's program}), joins and shapes (Junctions._shape's)."""

    def __init__(self, js, roots):
        chains, cps, why = js._batch(roots)
        js._middles([ln for ch in chains for ln in ch["ends"] if ln is not None and (ln.deck or ln.held)])
        for ch in chains:
            ch["held"] = [(float(ch["s"][-1 if end else 0]), end, ln.at) for end, ln in enumerate(ch["ends"]) if ln is not None and ln.held]
        _problem.shape(chains)
        plan = [_curves.fit_all([ch["curve"] for ch in chains], [ch["s"] for ch in chains], [ch["xy"][:, d] for ch in chains],
                                smooth=1e-9) for d in (0, 1)]
        for ch, x, y in zip(chains, *plan):
            ch["plan"] = np.c_[x, y]
        self.chains, self.problem = chains, _problem.Problem(chains, cps, why, [ch["name"] for ch in chains])
        self.lp, self.progs = js._split(self.problem, len(roots))
        self.coffs = [dict(zip(g.chains, np.cumsum([0] + [_solve.width(chains[c]) for c in g.chains]).tolist()))
                      for g in self.progs]
        self.joins = js._joins(chains, cps, self.progs, self.coffs)
        self.shapes = _map(lambda a: js._shape(a[0], chains, a[1]), list(zip(self.progs, self.coffs)))
