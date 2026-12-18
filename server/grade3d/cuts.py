"""Step 0 of the 3D solve: the line network cut into problems, each solved once (#791, #775).

    split(network) -> Split          its intersections, its links, the cuts on its links and the problems they make

The user, 2026-12-18: "everything should use bezier solver and then slightly tilted or moved up down intersection blocks
with the road connecting from one intersection to the next divided in half so that one half interpolate to one
intersection and the other half interpolate to the other".

- **Marks** (on the line network, before any sampling): each join and crossing of two paths, each structure (a deck's or a
  tunnel's member) whole, and each place two paths come near in plan (their lines within their halves and NEAR_PAD_M:
  where the pose finds their volumes, their one pavement or the room's law), PAD_M either side along each path. Marks
  of a path within LINK_MIN_M are one span; spans a mark ties together are one intersection.
- **Links**: what is left of a path between two spans (or a span and the path's end). A link is cut only where the road
  is on its ground: a link that is all structure (a viaduct, a tunnel) joins its two intersections into one.
- **Cuts**, from geometry alone (every block reading a link cuts it at the same place): a link of length L whose ends
  reach D_a and D_b (reach_m: REACH_M, or what its intersection's structures need to climb to and back) is cut once,
  at D_a / (D_a + D_b) of its way, where L <= D_a + D_b (a link between two like intersections: its middle); a longer
  one twice, D_a and D_b from its ends, the stretch between a problem of its own; a dead-end link once, D from its
  intersection.
- A stretch longer than PIECE_MAX_M (between two cuts, a cut and the path's end, or a path with no intersection, on its
  ground all along) is cut into equal pieces under PIECE_MAX_M: a long road far from any other is many small problems,
  each held at its ends to its terrain.
- **Problems**: the network less its cuts falls into pieces; each is one problem (an intersection with its links'
  halves, a stretch, a road with no intersection), keyed by its members and its cuts' stations (key)."""
from dataclasses import dataclass, field

import numpy as np

PAD_M = 5.0             # m along its path either side of a mark that is its intersection's
LINK_MIN_M = 10.0       # m: two marks of a path nearer are one span (a link has room for its two halves)
NEAR_PAD_M = 1.0        # m past two paths' halves together that they are near (a wall's room between them)
DENSE_M = 2.0           # m: a path's line read every this often for the near marks
REACH_M = 60.0          # m: a link's end reaches this far at least (a vertical curve's length: a road eased onto its ground)
CLIMB_M = 7.5           # m: what a structure's intersection asks its links to climb back from (a clearance and a deck)
REACH_MAX_M = 400.0     # m: a link's end reaches this far at most
GRADE_MIN = 0.04        # a link's grade law, at least, as reach_m reads it (a motorway's: the gentlest any road climbs)
PIECE_MAX_M = 500.0     # m: a stretch of road on its ground between held ends is cut into pieces this long at most
SAME_S_M = 30.0         # m: a path near itself this close along it is no mark (its own neighbours)
DECKS = ("deck", "rail_deck")  # the members a link of structure may be cut on (a deck has no ground: _settle's free cuts)
PARALLEL_COS = 0.9      # two lines running within ~25 deg of each other side by side are no mark (each held by its own rule)


@dataclass
class Junction:
    """spans [(path, s0, s1)] (arc lengths, both in); structure: it holds a deck or a tunnel; xy0 (2,) its centre."""
    spans: list
    structure: bool = False
    xy0: np.ndarray = None


@dataclass
class Link:
    """Path p from s0 to s1 between two spans: a, b the junctions at its ends (None: the path's end); ground: all of
    it on its ground (the road's own, not a structure)."""
    p: int
    s0: float
    s1: float
    a: int = None
    b: int = None
    ground: bool = True


@dataclass
class Problem:
    """parts [(path, s0, s1)]: what of each path it solves; cuts [(path, s, end)] its held ends (end 0: the part starts
    there, 1: it ends there); junctions: the junctions it holds; xy0 (2,) its centre (its junctions', else its parts')."""
    parts: list
    cuts: list = field(default_factory=list)
    junctions: list = field(default_factory=list)
    xy0: np.ndarray = None


@dataclass
class Split:
    junctions: list
    links: list
    cuts: list              # [(path, s)]
    problems: list
    ties: object = None     # (the junctions tied through links of structure: _UF, regroup)
    free: set = field(default_factory=set)  # the cuts on decks [(path, s)]: no ground to hold them to


def path_lines(network):
    """[(xy (k, 2), s (k,))] of each path: its members' lines end to end in its direction, its arc lengths."""
    out = []
    lines = network.net.lines
    for path in network.paths:
        pts, ss = [], []
        for k, (i, fwd) in enumerate(path.parts):
            ln = np.asarray(lines[i], np.float64)[:, :2]
            if not fwd:
                ln = ln[::-1]
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(ln, axis=0).T))] + float(path.start[k])
            if pts:
                ln, s = ln[1:], s[1:]
            pts.append(ln)
            ss.append(s)
        out.append((np.concatenate(pts), np.concatenate(ss)) if pts else (np.zeros((0, 2)), np.zeros(0)))
    return out


def _dense(xy, s, step=DENSE_M):
    if len(s) < 2:
        return xy, s
    u = np.unique(np.r_[np.arange(float(s[0]), float(s[-1]), step), s[-1]])
    return np.c_[np.interp(u, s, xy[:, 0]), np.interp(u, s, xy[:, 1])], u


def _member_at(network, p, s):
    """The member of path p at its arc length s."""
    path = network.paths[p]
    k = int(np.clip(np.searchsorted(path.start, s, "right") - 1, 0, len(path.parts) - 1))
    return path.parts[k][0]


class _UF:
    def __init__(self):
        self.p = []

    def new(self):
        self.p.append(len(self.p))
        return len(self.p) - 1

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def marks(network, lines=None):
    """(marks per path [(lo, hi, node, structure)], node count): what each join, crossing, structure and near pair makes an
    intersection of, PAD_M either side along its path; a join's or a pair's two places one node."""
    lines = path_lines(network) if lines is None else lines
    P = len(network.paths)
    out = [[] for _ in range(P)]
    nodes = 0
    ms = network.members
    for i, si, j, sj, *_q in list(network.joins) + list(network.crossings):
        for m, sm_ in ((i, si), (j, sj)):
            p, s = network.path_s(m, float(sm_))
            out[p].append((s - PAD_M, s + PAD_M, nodes, False))
        nodes += 1
    for p, path in enumerate(network.paths):
        prev = None
        for k, (i, _f) in enumerate(path.parts):
            kind = ms[i].kind
            s0 = float(path.start[k])
            s1 = s0 + float(network.net.L[i])
            if kind in DECKS:
                # (a deck run: its ends, where it lands (AGENTS.md 5) or meets another structure; its crossings are
                # marks of their own, and its stretches between links, cut as any)
                if prev not in DECKS:
                    out[p].append((s0 - PAD_M, s0 + PAD_M, nodes, True))
                    nodes += 1
                nxt = ms[path.parts[k + 1][0]].kind if k + 1 < len(path.parts) else None
                if nxt not in DECKS:
                    out[p].append((s1 - PAD_M, s1 + PAD_M, nodes, True))
                    nodes += 1
            elif kind not in ("ground", "rail"):
                # (a tunnel whole: its profile is one curve between its two portals, #412)
                out[p].append((s0 - PAD_M, s1 + PAD_M, nodes, True))
                nodes += 1
            prev = kind
    # (near pairs: two paths' lines within their halves and NEAR_PAD_M, read every DENSE_M)
    xs, pid, ss, half, tan, gr = [], [], [], [], [], []
    mhalf = np.array([float(m.half) for m in ms])
    mground = np.array([m.kind in ("ground", "rail") for m in ms], bool)
    for p, (xy, s) in enumerate(lines):
        d, u = _dense(xy, s)
        xs.append(d)
        pid.append(np.full(len(u), p))
        ss.append(u)
        path = network.paths[p]
        mem = np.array([i for i, _f in path.parts], np.int64)
        k = np.clip(np.searchsorted(np.asarray(path.start, np.float64), u, "right") - 1, 0, len(mem) - 1)
        half.append(mhalf[mem[k]])
        gr.append(mground[mem[k]])
        g = np.gradient(d, axis=0) if len(d) > 1 else np.zeros_like(d)
        tan.append(g / np.maximum(np.hypot(*g.T), 1e-9)[:, None])
    if xs:
        X, pid, ss, half = np.concatenate(xs), np.concatenate(pid), np.concatenate(ss), np.concatenate(half)
        tan, gr = np.concatenate(tan), np.concatenate(gr)
        if len(X) > 1:
            a, b = _near_pairs(X, half)
            if len(a):
                d = np.hypot(*(X[a] - X[b]).T)
                ok = (d <= half[a] + half[b] + NEAR_PAD_M) & ((pid[a] != pid[b]) | (np.abs(ss[a] - ss[b]) > SAME_S_M))
                # (side by side: each held by its own rule, its ground or its deck's cut; a cut across them holds each)
                ok &= ~(np.abs((tan[a] * tan[b]).sum(1)) > PARALLEL_COS)
                a, b = a[ok], b[ok]
                sw = pid[a] > pid[b]                    # (each pair lower path first)
                a, b = np.where(sw, b, a), np.where(sw, a, b)
                # (a run of pairs of the same two paths, each within 2 PAD_M of the last along the first: one mark)
                o = np.lexsort((ss[a], pid[b], pid[a]))
                a, b = a[o], b[o]
                new = np.r_[True, (pid[a][1:] != pid[a][:-1]) | (pid[b][1:] != pid[b][:-1])
                            | (np.diff(ss[a]) > 2.0 * PAD_M)] if len(a) else np.zeros(0, bool)
                at = np.flatnonzero(new)
                for i0, i1 in zip(at.tolist(), at[1:].tolist() + [len(a)]):
                    xa, xb = a[i0:i1], b[i0:i1]
                    out[int(pid[xa[0]])].append((float(ss[xa].min()) - PAD_M, float(ss[xa].max()) + PAD_M, nodes, False))
                    out[int(pid[xb[0]])].append((float(ss[xb].min()) - PAD_M, float(ss[xb].max()) + PAD_M, nodes, False))
                    nodes += 1
    return out, nodes


WIDE_M = 4.0            # m: a line this half wide or more is searched for its near pairs at its own reach (_near_pairs)


def _near_pairs(X, half):
    """(a, b) the index pairs of the points X (k, 2) of halves half (k,) within the reach two such points can be near
    at (their halves and NEAR_PAD_M): the narrow lines among themselves at the narrow reach, the wide against all at
    the wide one, so a city's many narrow streets are not searched at a motorway's width."""
    from scipy.spatial import cKDTree
    wide = half >= WIDE_M
    nw, ww = np.flatnonzero(~wide), np.flatnonzero(wide)
    out = []
    if len(nw) > 1:
        pr = cKDTree(X[nw]).query_pairs(2.0 * float(half[nw].max()) + NEAR_PAD_M, output_type="ndarray")
        out.append(nw[pr])
    if len(ww):
        tw = cKDTree(X[ww])
        r = float(half[ww].max()) + float(half.max()) + NEAR_PAD_M
        if len(ww) > 1:
            out.append(ww[tw.query_pairs(2.0 * float(half[ww].max()) + NEAR_PAD_M, output_type="ndarray")])
        if len(nw):
            m = tw.sparse_distance_matrix(cKDTree(X[nw]), r, output_type="ndarray")
            if len(m):
                out.append(np.c_[ww[m["i"]], nw[m["j"]]])
    out = [x.reshape(-1, 2) for x in out if len(x)]
    if not out:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    pr = np.concatenate(out)
    return pr[:, 0], pr[:, 1]


def reach_m(structure, grade):
    """m a link's end at an intersection reaches along it: REACH_M, and where the intersection holds a structure what a
    road at its grade law takes to climb back CLIMB_M (two vertical curves of REACH_M), at most REACH_MAX_M."""
    if not structure:
        return REACH_M
    return float(min(REACH_MAX_M, CLIMB_M / max(float(grade), GRADE_MIN) + 2.0 * REACH_M))


def split(network, grade_of=None, lines=None):
    """The Split of network (network.build's). grade_of(path, s) -> the grade law of the path there (reach_m; None:
    GRADE_MIN)."""
    lines = path_lines(network) if lines is None else lines
    mk, nodes = marks(network, lines)
    uf = _UF()
    for _ in range(nodes):
        uf.new()
    P = len(network.paths)
    spans = []                              # (p, lo, hi, node, structure)
    for p in range(P):
        L = float(network.paths[p].length)
        cur = None
        for lo, hi, k, st in sorted(mk[p]):
            lo, hi = max(0.0, lo), min(L, hi)
            if cur is not None and lo <= cur[1] + LINK_MIN_M:
                cur[1] = max(cur[1], hi)
                cur[3] = cur[3] or st
                uf.union(cur[2], k)
            else:
                if cur is not None:
                    spans.append((p,) + tuple(cur))
                cur = [lo, hi, k, st]
        if cur is not None:
            # (a gap to the path's end shorter than LINK_MIN_M is the span's: no link of no room)
            spans.append((p,) + tuple(cur))
    fixed = []
    for p, lo, hi, k, st in spans:
        L = float(network.paths[p].length)
        fixed.append((p, 0.0 if lo < LINK_MIN_M else lo, L if L - hi < LINK_MIN_M else hi, k, st))
    roots, junctions, jof = {}, [], []
    for p, lo, hi, k, st in fixed:
        r = uf.find(k)
        if r not in roots:
            roots[r] = len(junctions)
            junctions.append(Junction([]))
        J = junctions[roots[r]]
        J.spans.append((p, lo, hi))
        J.structure = J.structure or st
        jof.append(roots[r])
    by_path = {}
    for (p, lo, hi, _k, _st), j in zip(fixed, jof):
        by_path.setdefault(p, []).append((lo, hi, j))
    links = []
    for p in range(P):
        L = float(network.paths[p].length)
        sps = sorted(by_path.get(p, []))
        bounds = [(None, 0.0)] + [(j, lo) for lo, _hi, j in sps]
        ends = [(j, hi) for _lo, hi, j in sps] + [(None, L)]
        for (ja, s0), (jb, s1) in zip(([(None, 0.0)] + [(j, hi) for _lo, hi, j in sps]),
                                      ([(j, lo) for lo, _hi, j in sps] + [(None, L)])):
            if s1 - s0 > 1e-6:
                links.append(Link(p, s0, s1, ja, jb, _on_ground(network, p, s0, s1)))
        del bounds, ends
    # (a link all structure, or with no room for its cut, ties its two intersections into one)
    juf = _UF()
    for _ in junctions:
        juf.new()
    cuts = []
    free = set()

    def even(p, s0, s1):
        n = int(np.ceil((s1 - s0) / PIECE_MAX_M - 1e-9))
        cuts.extend((p, s0 + (s1 - s0) * k / n) for k in range(1, n))
    for ln in links:
        if ln.a is None and ln.b is None:
            if ln.ground:
                even(ln.p, ln.s0, ln.s1)    # (a path with no intersection: its pieces)
            continue
        g = GRADE_MIN if grade_of is None else grade_of(ln.p, 0.5 * (ln.s0 + ln.s1))
        da = None if ln.a is None else reach_m(junctions[ln.a].structure, g)
        db = None if ln.b is None else reach_m(junctions[ln.b].structure, g)
        L = ln.s1 - ln.s0
        if not ln.ground:
            if ln.a is not None and ln.b is not None:
                if _all_deck(network, ln.p, ln.s0, ln.s1):
                    # (a deck between two intersections: cut once, as a link no longer than its two ends reach is; no
                    # ground holds it, so its cut is free: the two problems either side give its target)
                    c = (ln.p, ln.s0 + L * da / (da + db))
                    cuts.append(c)
                    free.add(c)
                else:
                    juf.union(ln.a, ln.b)
            continue
        if da is None:                      # (a dead end before b: cut db from b, the rest a stretch)
            if L > db:
                cuts.append((ln.p, ln.s1 - db))
                even(ln.p, ln.s0, ln.s1 - db)
        elif db is None:
            if L > da:
                cuts.append((ln.p, ln.s0 + da))
                even(ln.p, ln.s0 + da, ln.s1)
        elif L <= da + db:
            cuts.append((ln.p, ln.s0 + L * da / (da + db)))
        else:
            cuts.append((ln.p, ln.s0 + da))
            cuts.append((ln.p, ln.s1 - db))
            even(ln.p, ln.s0 + da, ln.s1 - db)
    return Split(junctions, links, sorted(cuts), _problems(network, lines, junctions, juf, links, cuts), juf, free)


def regroup(network, lines, spl, dropped):
    """[Problem] of the Split spl less the cuts dropped {(path, s)}: the problems either side of a dropped cut one."""
    keep = [c for c in spl.cuts if c not in dropped]
    return _problems(network, lines, spl.junctions, spl.ties, spl.links, keep)


def _all_deck(network, p, s0, s1):
    """Whether path p is on a deck all along s0 .. s1."""
    path = network.paths[p]
    for k, (i, _f) in enumerate(path.parts):
        a = float(path.start[k])
        b = a + float(network.net.L[i])
        if b > s0 + 1e-6 and a < s1 - 1e-6 and network.members[i].kind not in DECKS:
            return False
    return True


def _on_ground(network, p, s0, s1):
    """Whether path p is on its ground all along s0 .. s1 (no deck's or tunnel's member over it)."""
    path = network.paths[p]
    for k, (i, _f) in enumerate(path.parts):
        a = float(path.start[k])
        b = a + float(network.net.L[i])
        if b > s0 and a < s1 and network.members[i].kind not in ("ground", "rail"):
            return False
    return True


def _problems(network, lines, junctions, juf, links, cuts):
    """[Problem]: the network less its cuts, in pieces (each path cut at its cuts; pieces tied by a junction one problem,
    a junction's tie through a link of structure too)."""
    P = len(network.paths)
    by_path = {}
    for p, s in cuts:
        by_path.setdefault(p, []).append(s)
    pieces = []                             # (p, s0, s1)
    for p in range(P):
        L = float(network.paths[p].length)
        cs = sorted(by_path.get(p, []))
        for s0, s1 in zip([0.0] + cs, cs + [L]):
            pieces.append((p, s0, s1))
    uf = _UF()
    for _ in pieces:
        uf.new()
    # (a piece holding a junction's span is that junction's; a junction's pieces, and junctions tied, one problem)
    spans_of = {}
    for j, J in enumerate(junctions):
        for q, lo, hi in J.spans:
            spans_of.setdefault(q, []).append((lo, hi, j))
    jpiece, pj = {}, [[] for _ in pieces]
    for n, (p, s0, s1) in enumerate(pieces):
        for lo, hi, j in spans_of.get(p, ()):
            if hi >= s0 and lo <= s1:
                pj[n].append(j)
                r = juf.find(j)
                if r in jpiece:
                    uf.union(jpiece[r], n)
                else:
                    jpiece[r] = n
    # (two paths joined end to end in the map are tied by their join's junction already; the joins between pieces
    # of other paths at a cut are none: cuts lie on links, away from every mark)
    groups = {}
    for n in range(len(pieces)):
        groups.setdefault(uf.find(n), []).append(n)
    out = []
    cut_set = {(p, s) for p, s in cuts}
    for ns in groups.values():
        parts = [pieces[n] for n in ns]
        cset = []
        for p, s0, s1 in parts:
            if (p, s0) in cut_set:
                cset.append((p, s0, 0))
            if (p, s1) in cut_set:
                cset.append((p, s1, 1))
        js = sorted({j for n in ns for j in pj[n]})
        pts = [lines[p][0][(lines[p][1] >= s0) & (lines[p][1] <= s1)] for p, s0, s1 in parts]
        if js:
            pts = [np.asarray(lines[q][0][(lines[q][1] >= lo) & (lines[q][1] <= hi)]) for j in js
                   for q, lo, hi in junctions[j].spans]
        pts = [x for x in pts if len(x)]
        xy0 = np.concatenate(pts).mean(axis=0) if pts else None
        out.append(Problem(sorted(parts), sorted(cset), js, xy0))
    return out


def key(network, problem):
    """A problem's key: its parts by their members' keys and its cuts' stations (rounded to the cm), the same whichever
    block's network holds it."""
    def ref(p, s):
        i = _member_at(network, p, s)
        path = network.paths[p]
        k = [m for m, _f in path.parts].index(i)
        fwd = path.parts[k][1]
        L = float(network.net.L[i])
        u = s - float(path.start[k])
        return str(network.members[i].key), round(u if fwd else L - u, 2)
    return tuple(sorted((ref(p, s0), ref(p, s1)) for p, s0, s1 in problem.parts))


def pieces(network, pb):
    """The members of problem pb (network's, one_way's): each part's members, the first and last cut at the part's ends
    where those are cuts (network._split's pieces, keyed by the station of the cut on the member, so every block's
    network names them alike)."""
    from . import network as _network
    out = []
    for p, s0, s1 in pb.parts:
        path = network.paths[p]
        for k, (i, fwd) in enumerate(path.parts):
            a = float(path.start[k])
            L = float(network.net.L[i])
            b = a + L
            if b <= s0 + 1e-9 or a >= s1 - 1e-9:
                continue
            m = network.members[i]
            lo, hi = max(s0, a) - a, min(s1, b) - a           # (along the path, from the member's start on it)
            u0, u1 = (lo, hi) if fwd else (L - hi, L - lo)      # (along the member's own line)
            if u0 <= 1e-9 and u1 >= L - 1e-9:
                out.append(m)
                continue
            marks = [u for u in (u0, u1) if 1e-9 < u < L - 1e-9]
            got = _network._split(m, marks)
            key = m.key if isinstance(m.key, tuple) else (m.key,)
            bounds = np.r_[0.0, marks, L]
            for q, (x, y) in zip(got, zip(bounds[:-1], bounds[1:])):
                if x >= u0 - 1e-9 and y <= u1 + 1e-9:
                    out.append(q._replace(key=key + ("cut", round(float(x), 2))))
    return out
