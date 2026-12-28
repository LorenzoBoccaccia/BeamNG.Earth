"""Step 3 of the 3D solve: every path sampled at an even step, and its joins and crossings located on the samples.

    sample(network, layers) -> Samples

Each part of a path, L m of one member, has the fewest even intervals of STEP_M at most, its samples on that member (a
deck's samples are the deck's) and at the same places of it however much of the map the path is chained over, with a sample
exactly at each join and crossing and at both ends of each fold (folds; grid: the nearest moved there, or one put in; the spacing is uneven, the kernel's ds). A
sample's arc length and its point are placed (network.placed): the same to the last bit whatever else its path runs over. A join or a crossing
is that sample of each path; a crossing's samples carry its Layer. The samples of every path are also one flat array (off[p]: path p's first), as the ground is read for
them in one call.

A road is a volume, not a line (#155, the user: "a volume width as the road tall 4 mt and check on intersection where
the volume is violated that the intersection clear the given max height + deck height"): as wide as what drives on it
(Member.lane: a road's travel lanes, a track's train) and as tall as its headroom. Where the volumes of two paths at
different levels intersect in plan (volumes), each sample there is paired with the other path's sample nearest it, the
pair carrying its two members' Layer at that place (layers.layer, as a crossing's: the upper clears the lower by its
headroom and the upper's structure, unless the map joins the two places too near: "joined", "merge", "open"). Two at
one level are no pair: the map orders only what is at two levels."""
from dataclasses import dataclass, field

import bisect

import numpy as np

import gradeshapes as _gsh
from . import folds as _folds
from .network import placed

STEP_M = _gsh.STEP_M        # m: the target step along a path (a deck's and a dip's, as the interchange solve)
EVENT_MERGE_M = 0.05        # m: a join or crossing this near a sample (or another) is at it
MIN_GAP = 0.25              # of the step: a sample moved to an event keeps this far from its neighbours


@dataclass
class Samples:
    """xy (N, 2) of every path's samples, path after path; off (P + 1,): path p's are off[p]:off[p + 1]; s (N,) each one's
    arc length on its path; h (P,) each path's step (STEP_M, a shorter path's length); member (N,) the member each is on; joins [(path a, sample a, path b,
    sample b)] (the sample indices within their paths); crossings [(path a, sample a, path b, sample b, Layer)];
    volumes [(path a, sample a, path b, sample b, Layer)]: where two paths' volumes at two levels intersect (volumes);
    shared [(path a, sample a, path b, sample j, t, d, stretch)]: where two roads on the ground are one pavement
    (shared_ground)."""
    xy: np.ndarray
    off: np.ndarray
    s: np.ndarray
    h: np.ndarray
    member: np.ndarray
    joins: list
    crossings: list
    volumes: list = field(default_factory=list)
    shared: list = field(default_factory=list)      # (shared_ground: the roads on the ground that are one pavement)
    runs: tuple = None      # (shared_ground's, for unstacked: every overlap of two carriageways, its stretch; the stretches that
                            # run into a join; each sample's level)
    folds: list = field(default_factory=list)       # (folds.read's of each path; one over the place where a loop ends and begins
                                                    # has its first station after its second)
    loops: set = field(default_factory=set)         # (the paths whose line ends on its own first point, joined there)
    even: list = field(default_factory=list)        # (each path's arc lengths at its parts' even steps, no sample moved or put in: grid)
    heading: np.ndarray = None                      # ((N,) rad: the road's own, folds.headings; 0 on a path with no fold)

    def of(self, p):
        """slice of path p's samples in the flat arrays."""
        return slice(int(self.off[p]), int(self.off[p + 1]))

    def __len__(self):
        return len(self.s)


def intervals(length, step=STEP_M):
    """(n intervals, h) of a path of length m, h the target step at most."""
    n = max(1, int(np.ceil(float(length) / step - 1e-6)))
    return n, float(length) / n


def _along(net, path, s):
    """(xy (k, 2), member (k,)) of the path at its arc lengths s (sorted)."""
    xy = np.empty((len(s), 2))
    mem = np.empty(len(s), np.int64)
    k = np.clip(np.searchsorted(path.start, s, side="right") - 1, 0, len(path.parts) - 1)
    for part in np.unique(k):
        sel = k == part
        i, forward = path.parts[part]
        line, cum = net.lines[i], np.asarray(net.s[i], np.float64)
        local = s[sel] - path.start[part]
        if not forward:
            local = float(net.L[i]) - local
        local = np.clip(local, 0.0, float(net.L[i]))
        if len(line) < 2:
            xy[sel] = line[0]
        elif len(local) <= 4 and len(cum) > 8:
            a = int(np.searchsorted(cum, local.min())) - 2
            b = int(np.searchsorted(cum, local.max())) + 2
            a, b = max(0, a), min(len(cum), b)
            if b - a < 2:
                a, b = 0, len(cum)
            xy[sel, 0] = np.interp(local, cum[a:b], line[a:b, 0])
            xy[sel, 1] = np.interp(local, cum[a:b], line[a:b, 1])
        else:
            xy[sel, 0] = np.interp(local, cum, line[:, 0])
            xy[sel, 1] = np.interp(local, cum, line[:, 1])
        mem[sel] = i
    return xy, mem


def line(net, path):
    """(xy (k, 2), s (k,)) of the path's own line: every vertex of its parts' lines and its arc length on the path, placed."""
    at = [np.asarray(net.s[i], np.float64) if forward else (float(net.L[i]) - np.asarray(net.s[i], np.float64))[::-1]
          for i, forward in path.parts]
    s = np.concatenate([start + placed(np.maximum(v, 0.0)) for start, v in zip(path.start, at)])
    xy = np.concatenate([net.lines[i] if forward else net.lines[i][::-1] for i, forward in path.parts])
    keep = np.r_[True, np.diff(np.maximum.accumulate(s)) > 0.0]
    return placed(xy[keep]), s[keep]


def _loops(network):
    """The paths whose two ends are one place of the map, joined to each other there."""
    out = set()
    for a, sa, b, sb in network.joins:
        (p, s), (q, t) = network.path_s(a, sa), network.path_s(b, sb)
        if p == q and min(s, t) <= EVENT_MERGE_M and max(s, t) >= float(network.paths[p].length) - EVENT_MERGE_M:
            xy, _arc = line(network.net, network.paths[p])
            if len(xy) > 3 and np.hypot(*(xy[0] - xy[-1])) <= _gsh.NODE_EPS_M:
                out.add(p)
    return out


def _fold(network, path, loop):
    """(folds.read's of the path, its folds.headings) off its own line; loop: the line goes on over its first point."""
    xy, arc = line(network.net, path)
    k = [np.clip(np.searchsorted(path.start, arc, side) - 1, 0, len(path.parts) - 1) for side in ("left", "right")]
    ms = [network.members[i] for i, _forward in path.parts]     # (a vertex between two parts has one either side)
    ground = np.array([m.kind == "ground" for m in ms])
    if len(xy) < 3 or not ground.any():
        return [], None
    half, ground = np.array([float(m.lane) for m in ms])[k[1]], ground[k[0]] & ground[k[1]]
    if loop:                            # (once round before it and once after: each vertex has its own two pieces)
        ground[0] &= ground[-1]
        L, once = float(arc[-1]), slice(0, -1)
        xy, arc = np.r_[xy[once], xy[once], xy], np.r_[arc[once] - L, arc[once], arc + L]
        half, ground = np.r_[half[once], half[once], half], np.r_[ground[once], ground[once], ground[once], ground[0]]
        got = [(a, b - L if b > L else b, d) for a, b, d in _folds.read(xy, arc, half, ground) if 0.0 <= a < L]
    else:
        got = _folds.read(xy, arc, half, ground)
    return got, _folds.headings(xy, arc) if got else None


def locate(network, path_s, i, s):
    """(path, sample index) nearest member i's arc length s (path_s: each path's samples' arc lengths)."""
    p, sp = network.path_s(i, s)
    sv = path_s[p]
    k = int(np.clip(np.searchsorted(sv, sp), 1, max(1, len(sv) - 1))) if len(sv) > 1 else 0
    if len(sv) > 1 and abs(sv[k - 1] - sp) <= abs(sv[k] - sp):
        k -= 1
    return p, k


def grid(length, events, step=STEP_M, starts=()):
    """The arc lengths of a path's samples: an even step (intervals) along each of its parts (starts: where each but the first
    begins), so a part's samples are its own whatever the path goes on into, with a sample exactly at each event (a join's or
    a crossing's place on it): the nearest even sample moved there where that keeps it more than MIN_GAP of the step
    from its neighbours, else one put in (events within EVENT_MERGE_M of each other are one). All of them placed, each part's
    measured from its own start."""
    if length <= 0:
        return np.zeros(1)
    length = float(placed(length))
    ends = np.unique(np.clip(np.r_[0.0, placed(starts), length], 0.0, length))
    ends = ends[np.r_[True, np.diff(ends) > EVENT_MERGE_M]]
    ends[-1] = length
    s = np.unique(np.concatenate([a + placed(np.linspace(0.0, b - a, intervals(b - a, step)[0] + 1)) for a, b in zip(ends, ends[1:])]))
    n, h = len(s) - 1, step
    if not len(events):
        return s
    ev = np.unique(np.clip(placed(events), 0.0, length))
    ev = ev[np.r_[True, np.diff(ev) > EVENT_MERGE_M]]
    moved = np.isin(s, ends)
    extra = []
    for e in ev.tolist():
        k = int(np.clip(np.searchsorted(s, e), 1, n))
        k -= e - s[k - 1] <= s[k] - e
        if abs(s[k] - e) <= EVENT_MERGE_M:
            moved[k] = True
            continue
        lo = s[k - 1] if k > 0 else -np.inf
        hi = s[k + 1] if k < n else np.inf
        if 0 < k < n and not moved[k] and e - lo > MIN_GAP * h and hi - e > MIN_GAP * h:
            s[k] = e
            moved[k] = True
        else:
            extra.append(e)
    if extra:
        s = np.unique(np.r_[s, extra])
    return s


def sample(network, layers=()):
    """The Samples of the network's paths (step 1) and its crossings' Layers (step 2; their order is the network's
    crossings'), a sample exactly at each join and crossing, at both ends of each fold, and at each part start (a portal, a bridge end, a level
    change: the first sample of the part that starts there; a breakpoint and a tunnel entrance's row are read there, #755)."""
    net = network.net
    events = [[float(x) for x in path.start[1:]] for path in network.paths]
    for a, sa, b, sb in network.joins:
        for i, si in ((a, sa), (b, sb)):
            p, sp = network.path_s(i, si)
            events[p].append(sp)
    for x in layers:
        for i, si in ((x.a, x.sa), (x.b, x.sb)):
            p, sp = network.path_s(i, si)
            events[p].append(sp)
    xys, ss, mems, hs, off, folds, ways, even = [], [], [], [], [0], [], [], []
    loops = _loops(network)
    for p, (path, ev) in enumerate(zip(network.paths, events)):
        h = min(float(path.length), STEP_M)
        got, way = _fold(network, path, p in loops)
        folds.append(got)
        ev += [v for a, b, _d in got for v in (a, b)]
        s = grid(path.length, ev, starts=path.start[1:])
        even.append(grid(path.length, (), starts=path.start[1:]))
        xy, mem = _along(net, path, s)
        xys.append(placed(xy))
        ss.append(s)
        ways.append(np.zeros(len(s)) if way is None else np.interp(s, *way))
        mems.append(mem)
        hs.append(h)
        off.append(off[-1] + len(s))
    h = np.asarray(hs, np.float64)
    joins = []
    for a, sa, b, sb in network.joins:
        joins.append(locate(network, ss, a, sa) + locate(network, ss, b, sb))
    crossings = []
    for x in layers:
        crossings.append(locate(network, ss, x.a, x.sa) + locate(network, ss, x.b, x.sb) + (x,))
    cat = (lambda v, w: np.concatenate(v) if v else np.zeros(w))
    sm = Samples(cat(xys, (0, 2)).reshape(-1, 2), np.asarray(off, np.int64), cat(ss, 0), h,
                 cat(mems, 0).astype(np.int64), joins, crossings, folds=folds, loops=loops, even=even, heading=cat(ways, 0))
    from dataclasses import replace
    from . import layers as _layers
    sm.shared = shared_ground(network, sm, _layers.Reach(network))
    # (a clearance between two places the map's joins and the one-pavement ties cannot part by its need is none: "joined",
    # the ties read as layers.Reach's; #714)
    # (nor the ties of a stretch on which the map has the two roads cross at two levels: a ramp from under a bridge onto it)
    under = _cleared(sm, sm.crossings)
    reach = _layers.Reach(network, ties(network, replace(sm, shared=[x for x in sm.shared if x[6] not in under])))
    for k, (pa, ia, pb, ib, x) in enumerate(sm.crossings):
        if x.upper is not None:
            y = _layers.layer(network, x.a, x.sa, x.b, x.sb, x.q, reach)
            if y.upper is None:
                sm.crossings[k] = (pa, ia, pb, ib, replace(x, upper=None, need=0.0, why=y.why))
    sm.volumes = volumes(network, sm, reach)
    # (a crossing at a pair of samples of which the one road merges into the other is one too: the M1's track 789, its bridge's
    # end on the line it joins)
    merge = {pair for pa, ia, pb, ib, x in sm.volumes if x.why == "merge" for pair in ((pa, ia, pb, ib), (pb, ib, pa, ia))}
    sm.crossings = [c[:4] + (replace(c[4], upper=None, need=0.0, why="merge"),) if c[:4] in merge and c[4].upper is not None else c
                    for c in sm.crossings]
    sm.shared, sm.reach = unstacked(sm, reach), reach
    return sm


def ties(network, sm):
    """[(path a, s a, path b, s b, climb)]: the one-pavement pairs (shared_ground) of two members at one level, each sample
    with its foot on the other's line, climb the most the two may stand apart there before their terrain (problem.lean):
    the places layers.Reach holds together besides the map's joins. Two on the ground the map orders at two levels (a
    ground part past its own structure's end keeps the structure's level, layers._ordered_as) are no tie: their own
    clearance holds them apart."""
    from . import layers as _layers
    from . import problem as _problem
    out = []
    ms = network.members
    for pa, ia, pb, jb, t, d, _c in sm.shared:
        a = int(sm.off[pa]) + ia
        j = int(sm.off[pb]) + jb
        j1 = min(j + 1, int(sm.off[pb + 1]) - 1)
        ma, mb = ms[int(sm.member[a])], ms[int(sm.member[j1 if t > 0.5 else j])]
        if _layers._key(ma) != _layers._key(mb):
            continue
        out.append((pa, float(sm.s[a]), pb, float(sm.s[j] + t * (sm.s[j1] - sm.s[j])),
                    _problem.lean(d, float(ma.lane), float(mb.lane))))
    return out


def _foot(sm, pid, a, b):
    """(j, t, d) of each sample a on the line of sample b's path by b: the foot of a on it lies between that path's
    samples j and j + 1 (flat indices) at t of the way (0..1), d m from a."""
    q = sm.xy[a]
    j = b.astype(np.int64).copy()
    t = np.zeros(len(a))
    d = np.hypot(*(q - sm.xy[b]).T)
    for j0, j1 in ((b - 1, b), (b, b + 1)):
        ok = (j0 >= sm.off[pid[b]]) & (j1 < sm.off[pid[b] + 1])
        u = sm.xy[np.where(ok, j0, b)]
        ab = sm.xy[np.where(ok, j1, b)] - u
        tt = np.clip(np.einsum("ij,ij->i", q - u, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
        dd = np.hypot(*(u + tt[:, None] * ab - q).T)
        better = ok & (dd < d - 1e-9)
        j, t, d = np.where(better, j0, j), np.where(better, tt, t), np.where(better, dd, d)
    return j, t, d


def shared_ground(network, sm, reach):
    """[(path a, sample a, path b, sample j, t, d, stretch)]: where two roads (or two tracks) at one level are one pavement
    (#230, #321, #410, #791): each sample of one there (a), with the other's line where it is nearest: between that path's
    samples j and j + 1 at t of the way, d m from a.

    Two whose carriageways overlap (their lines nearer than their travel lanes' half widths together,
    Member.lane) stand on one ground, joined or not (Perth's Morley Drive roundabout and the slip lane passing it 7 m
    off, #321). Two the map joins leave their node side by side one pavement for as long as no wall fits between them
    (their lines nearer than their lanes' half widths and a wall's band, shoulders.wall_band: the stretch of their overlap
    that runs into a join of the two, _stretches and _merging: Kawazu's forks, #410). By their lanes, not by the width
    they are built to. At one level: both on the ground, or on decks of one level and the ground leading onto them
    (_levels). A tunnel shares its road's pavement only where it runs into a join of the two, for as long as their lanes
    overlap, whatever the levels: a road splitting into a tunnel and a ramp is one surface until the two are side by side
    (Vienna's S1 at Rautenweg: 4 m past the split the ramp stood 0.6 m over the tunnel's road, their lanes over each other,
    #791); as far from their join along the one as along the other: a service road at Porte Maillot leaves a trunk road and
    comes back under both in a tunnel. Where the one goes on over the other their clearance holds them instead (unstacked)."""
    from scipy.spatial import cKDTree
    if len(sm.s) < 2:
        return []
    pid = np.repeat(np.arange(len(sm.h)), np.diff(sm.off))
    from . import shoulders
    band = shoulders.wall_band()
    lane = np.array([float(m.lane) for m in network.members])[sm.member]
    open_ = np.array([m.kind != "tunnel" for m in network.members])[sm.member]
    rail = np.array([m.kind in _gsh.RAILS for m in network.members])[sm.member]
    pr = cKDTree(sm.xy).query_pairs(2.0 * float(lane.max()) + band + float(sm.h.max()), output_type="ndarray")
    a, b = pr[:, 0], pr[:, 1]
    ok = (pid[a] != pid[b]) & (rail[a] == rail[b])      # (two roads, or two tracks)
    a, b = a[ok], b[ok]
    a, b = _near(sm, pid, np.r_[a, b], np.r_[b, a], lane + band, lane)
    if not len(a):
        return []
    apart = _to_line(sm, pid, a, b)
    ok = apart < lane[a] + lane[b] + band
    a, b, apart = a[ok], b[ok], apart[ok]
    if not len(a):
        return []
    stretch = _stretches(sm, pid, a, b)
    into = _merging(sm, a, b, stretch)
    level = _levels(network, sm, reach)
    key, at = np.unique(a.astype(np.int64) * len(sm.h) + pid[b], return_index=True)
    sm.runs = key, stretch[at], set(into), level
    ok = np.where(open_[a] & open_[b], np.isin(stretch, np.fromiter(into, np.int64, len(into))), False) | (apart < lane[a] + lane[b])
    a, b, stretch = a[ok], b[ok], stretch[ok]
    if not len(a):
        return []
    j, t, d = _foot(sm, pid, a, b)
    # (a foot this near one of its two samples is at it, as an event is (EVENT_MERGE_M): a sample at a node the two roads
    # share falls a micrometre off the other's, and its row would read the next sample's by that sliver, #755)
    seg = sm.s[np.minimum(j + 1, sm.off[pid[b] + 1] - 1)] - sm.s[j]
    t = np.where(t * seg <= EVENT_MERGE_M, 0.0, np.where((1.0 - t) * seg <= EVENT_MERGE_M, 1.0, t))
    # (past the other path's end a sample is not beside it: two streets going on into each other at a node are each other's
    # way on, and what they climb along it is no lean)
    lo, hi = sm.off[pid[b]], sm.off[pid[b] + 1] - 1
    first, last = (j == lo) & (t == 0.0), np.minimum(j + 1, hi) == hi
    last &= (t == 1.0) | (j == hi)
    n0, n1 = np.where(first, lo, hi - 1), np.where(first, lo + 1, hi)
    u = (sm.xy[np.minimum(n1, hi)] - sm.xy[np.maximum(n0, lo)]) * np.where(first, -1.0, 1.0)[:, None]
    past = np.einsum("ij,ij->i", sm.xy[a] - sm.xy[np.where(first, lo, hi)], u) / np.maximum(np.hypot(*u.T), 1e-9)
    ok = ~((first | last) & (past > EVENT_MERGE_M))
    a, b, j, t, d, stretch = a[ok], b[ok], j[ok], t[ok], d[ok], stretch[ok]
    # (one row per sample and other path: its nearest place on that path's line)
    o = np.lexsort((np.hypot(*(sm.xy[a] - sm.xy[b]).T), d, pid[b], a))
    a, b, j, t, d, stretch = a[o], b[o], j[o], t[o], d[o], stretch[o]
    first = np.r_[True, (a[1:] != a[:-1]) | (pid[b][1:] != pid[b][:-1])]
    a, b, j, t, d, stretch = a[first], b[first], j[first], t[first], d[first], stretch[first]
    # (the foot's own sample, the nearer of the two it lies between; a pair whose foot is in a tunnel is none, and
    # one whose two sides are not at one level (_levels): but on the ground, up to the join the two run into, they are one
    # surface whichever of them leads onto a deck (Prague's trunk a9b6b6ce off its bridge into 1450a42c). A ramp climbing out from under the street beside it cannot also be held to the street's
    # height: #691's rows held Vienna's ramp to within 0.1 m of a street it passes 3.95 m under, no answer, #708)
    foot = np.where(t > 0.5, np.minimum(j + 1, sm.off[pid[b] + 1] - 1), j)
    road = np.array([m.kind in ("ground", "rail") for m in network.members])[sm.member]
    joining = np.isin(stretch, np.fromiter(into, np.int64, len(into)))
    merging = joining & road[a] & road[foot] & (level[a] >= 0) & (level[foot] >= 0)
    tube = ~(open_[a] & open_[foot])
    split = joining & tube & (d < lane[a] + lane[foot])
    for k in np.flatnonzero(split).tolist():    # (as far along the one road as along the other from a join of theirs)
        at = {int(pid[a[k]]): float(sm.s[a[k]]), int(pid[foot[k]]): float(sm.s[foot[k]])}
        split[k] = any(abs(abs(at[int(pid[x])] - float(sm.s[x])) - abs(at[int(pid[y])] - float(sm.s[y]))) <= lane[a[k]] + lane[foot[k]]
                       for x, y in into[int(stretch[k])])
    ok = np.where(tube, split, (level[a] == level[foot]) | merging)
    return [(int(pid[x]), int(x - sm.off[pid[x]]), int(pid[y]), int(jj - sm.off[pid[y]]), float(tt), float(dd), int(c))
            for x, y, jj, tt, dd, c in zip(a[ok].tolist(), b[ok].tolist(), j[ok].tolist(), t[ok].tolist(),
                                           d[ok].tolist(), stretch[ok].tolist())]


def _cleared(sm, pairs):
    """{stretch: [(path a, s a, path b, s b, need)]}: the clearances among pairs (crossings', volumes') on each stretch of two
    paths' overlap (shared_ground's)."""
    out = {}
    if sm.runs is None:
        return out
    key, stretch = sm.runs[:2]
    for pa, ia, pb, ib, lay in pairs:
        if lay.upper is None or pa == pb:
            continue
        a, b = int(sm.off[pa]) + int(ia), int(sm.off[pb]) + int(ib)
        for k in (a * len(sm.h) + pb, b * len(sm.h) + pa):
            at = int(np.searchsorted(key, k))
            if at < len(key) and int(key[at]) == k:
                out.setdefault(int(stretch[at]), []).append((pa, float(sm.s[a]), pb, float(sm.s[b]), float(lay.need)))
                break
    return out


def unstacked(sm, reach):
    """sm.shared less the pairs on a structure or its approach (_levels) on a stretch where one of the two roads clears the
    other (sm.crossings, sm.volumes). Where the stretch runs into a join of the two, a ramp from under a bridge onto it, they
    are one pavement from where either road can have climbed the clearance, level at both ends (reach.eased): Nanpu's ramp
    c58a60cb passes under trunk 0b9cdf88 and joins it 245 m on; held to its surface from where they cross, the junction stood
    300 m up."""
    if sm.runs is None:
        return sm.shared
    into, level = sm.runs[2:]
    over = _cleared(sm, sm.crossings + sm.volumes)

    def climb(p, s0, s1):
        return 2.0 * reach.eased(p, s0, 0.5 * (s0 + s1))

    def one(x):
        pa, ia, pb, jb, t, _d, c = x
        a, b = int(sm.off[pa]) + ia, int(sm.off[pb]) + jb
        if level[a] == level[b] == 0:
            return True
        at = {pa: float(sm.s[a]), pb: float(sm.s[b])}
        if c in over and not (c in into and all(climb(p, sp, at[p]) >= need or climb(q, sq, at[q]) >= need
                                                for p, sp, q, sq, need in over[c])):
            return False
        return True
    return [x for x in sm.shared if one(x)]


def grounded(network, sm, z):
    """Reads off sm (its crossings, volumes and shared, in place) what the laws cannot reach with every road on the ground at
    its ground (AGENTS.md 3), z (N,) the ground's height at each sample:
    - a clearance over or under a road at its ground, of a road that joins it on the ground too near there to have climbed
      the clearance (away): the two run into each other side by side, none is over the other. Nanpu's
      ramp e48b11a7, its bridge's end drawn over the lane of the street it joins 50 m on. Where their lines cross, and as
      far round it as the two overlap, the one is over the other whatever the join: that clearance stays (Prague's
      0dcf4de6, back over the road it left 73 m before);
    - a one-surface pair, one of its two clearing a road at its ground and the other at its own ground too near there. The
      same ramp comes down beside trunk 0b9cdf88, which clears that street until 16 m before the join: one surface as far as
      that, the junction stood 45 m up."""
    from .curves import MIN_KNOT_M
    from .laws import law_of
    level, reach = _levels(network, sm, sm.reach), sm.reach

    ends = {}                               # ({(path, path): [(the first's sample, the second's)]}: their joins on the ground)
    for pa, ia, pb, ib in sm.joins:
        a, b = (int(sm.off[p]) + i % int(sm.off[p + 1] - sm.off[p]) for p, i in ((pa, ia), (pb, ib)))
        if level[a] == 0 or level[b] == 0:
            ends.setdefault((pa, pb), []).append((a, b))
            ends.setdefault((pb, pa), []).append((b, a))

    met = {}                                # ({(path, path): the first's samples a clearance holds}, their lines' crossings among them)
    for pa, ia, pb, ib, lay in sm.crossings + sm.volumes:
        if lay.upper is not None:
            met.setdefault((pa, pb), set()).add(int(ia))
            met.setdefault((pb, pa), set()).add(int(ib))
    cross = {}
    for pa, ia, pb, ib, lay in sm.crossings:
        if lay.upper is not None:
            for p, q, i in ((pa, pb, int(ia)), (pb, pa, int(ib))):
                run, held = cross.setdefault((p, q), set()), met[p, q]
                for d in (1, -1):
                    k = i
                    while k in held or k + d in held:       # (a sample the other's step skips is no gap)
                        run.add(k)
                        k += d

    def away(p, q, s0, s1):
        """The most p climbs or falls from its join with q at s0 to s1: out of it level where the join carries q's grade on, its
        curve's bend gone over its shortest piece, not at once (curves: |z''| from 1 / R to 0 over w costs w^2 / 24 R)."""
        nodes = {n for _s, n in reach.at.get(q, ())}
        tied = any(kind == "join" and m in nodes and ratio is not None for s, n in reach.at.get(p, ()) if abs(s - s0) < 1e-3
                   for m, kind, ratio in reach.adj.get(n, ()))
        if not tied:
            return reach.ramp(p, s0, s1, None)[0]
        _g, radius, _kmh, drive = law_of(network.members[int(sm.member[int(sm.off[p]) + int(np.searchsorted(sm.s[sm.of(p)], min(s0, s1)))])], False)
        return reach.ramp(p, s0, s1, 0.0)[0] - MIN_KNOT_M ** 2 / (24.0 * max(radius, drive))

    def stands(x):
        """Whether the clearance x is round a crossing of the two lines, or has its height over the road at its ground from
        each join of the two."""
        pa, ia, pb, ib, lay = x
        if lay.upper is None or (pa, pb) not in ends or int(ia) in cross.get((pa, pb), ()) or int(ib) in cross.get((pb, pa), ()):
            return True
        a, b = int(sm.off[pa]) + int(ia), int(sm.off[pb]) + int(ib)
        for p, k, q, r, up in ((pa, a, pb, b, lay.upper == "a"), (pb, b, pa, a, lay.upper == "b")):
            if level[r] == 0 and level[k] != 0:
                for e, o in ends[p, q]:
                    rise = float(z[r]) - float(z[o if level[o] == 0 else e])
                    if (rise if up else -rise) + lay.need > away(p, q, float(sm.s[e]), float(sm.s[k])):
                        return False
        return True
    from dataclasses import replace
    for v in (sm.crossings, sm.volumes):
        v[:] = [x if stands(x) else x[:4] + (replace(x[4], upper=None, need=0.0, why="joined"),) for x in v]
    asked = {}                              # ({path: [(s, the height it is over (1) or under (-1) there, that sign)]}, by s)
    for pa, ia, pb, ib, lay in sm.crossings + sm.volumes:
        if lay.upper is None or pa == pb:
            continue
        a, b = int(sm.off[pa]) + int(ia), int(sm.off[pb]) + int(ib)
        for p, k, r, up in ((pa, a, b, lay.upper == "a"), (pb, b, a, lay.upper == "b")):
            if level[r] == 0:
                e = 1.0 if up else -1.0
                asked.setdefault((p, e), {}).setdefault(float(sm.s[k]), []).append(e * float(z[r]) + float(lay.need))
    asked = {k: sorted((s, max(v)) for s, v in by.items()) for k, by in asked.items()}
    down = [np.flatnonzero(level[int(a):int(b)] == 0) for a, b in zip(sm.off, sm.off[1:])]       # (each path's samples at its ground)
    forks = {}                              # ({(path, path): the second's samples where the map joins the two})
    for pa, ia, pb, ib in sm.joins:
        for p, q, i in ((pa, pb, ib), (pb, pa, ia)):
            forks.setdefault((p, q), []).append(int(i) % int(sm.off[q + 1] - sm.off[q]))

    def beside(v, x):
        k = bisect.bisect_left(v, x)
        return v[max(k - 1, 0):k + 1]

    def meets(p, a, q, b):
        """Whether p, as high at its sample a as q at its sample b, can keep its clearances and q its ground, each climbing
        at its grade between (Reach.climb, the most the laws allow: neither is level there, two roads that climb side by
        side go on climbing. Read as level at both ends, the Peripherique and the ramp climbing out of a tunnel beside it
        at Porte Maillot, their lanes over each other, were no one surface and stood 1 m apart, #953). Q's ground at a
        join of the two or past it is p's as well, one surface or not. Boston's 80110548 and c657c3d8 fork 80 m before
        their bridges: held apart for the ground at their fork, they stood 0.7 m apart, their lanes over each other."""
        o, sp, sq = int(sm.off[q]), float(sm.s[a]), float(sm.s[b])
        for e in (1.0, -1.0):
            for s, h in beside(asked.get((p, e), ()), (sp,)):
                h -= reach.climb(p, s, sp)
                for k in beside(down[q], b - o).tolist():
                    if any(min(k, b - o) <= j <= max(k, b - o) for j in forks.get((p, q), ())):
                        continue
                    if h - e * float(z[o + k]) > reach.climb(q, float(sm.s[o + k]), sq):
                        return False
        return True

    def one(x):
        pa, ia, pb, jb, t, _d, _c = x
        a, b = int(sm.off[pa]) + ia, min(int(sm.off[pb]) + jb + int(t > 0.5), int(sm.off[pb + 1]) - 1)
        return level[a] == level[b] == 0 or meets(pa, a, pb, b) and meets(pb, b, pa, a)
    sm.shared = [x for x in sm.shared if one(x)]


def approaches(network, sm):
    """(N,) bool: the samples on a path's approach to a structure (a deck, a tunnel): its ground run from one of its
    own structure's ends (a sample not on the ground next to one on it), or from where the map joins it to a
    structure's middle (a road leaving a bridge's span: it is at the deck's height there, not at its ground; #722,
    La Defense's car park storey roads (OSM level=1) entered from Rue Michel-Ange's bridge), back along the path to the
    nearest join of it (not that join's own sample), to the path's end, or to where it is down (_levels). The mid-span join's own sample is on it: it is
    on the span (one such, its join sample tied one pavement with the service road under the bridge, kept the block with
    no answer)."""
    from .layers import Reach
    return _levels(network, sm, Reach(network), True)


def _levels(network, sm, reach, approach=False):
    """(N,): the level each sample is at: a structure's own (Member.level), on an approach (approaches) its structure's, else
    0. approach: (N,) bool instead, the samples on an approach.

    A road on the ground is at its structure's level only as far from it as its laws need to come down: a clearance over a
    road like itself for each level, level at both ends (reach.eased). Dallas's US 75, on the ground 1.2 km from its own
    bridge with no join between, was read at that bridge's level, one surface with the ramp on columns beside it (164267dc),
    whose branch 780f2afb clears it from 4 m past their fork: that junction stood 135 m up (#791)."""
    kind = np.array([m.kind for m in network.members], dtype=object)[sm.member]
    ground = np.isin(kind, ("ground", "rail"))
    own = np.array([float(m.level) for m in network.members])[sm.member]
    out, level = np.zeros(len(sm.s), bool), np.where(ground, 0.0, own)
    joined = {}
    for pa, ia, pb, ib in sm.joins:
        for p, i in ((pa, ia), (pb, ib)):
            joined.setdefault(p, set()).add(int(i) % int(sm.off[p + 1] - sm.off[p]))

    def run(p, k, step, j, k0):             # (from the ground sample k on; member j: the structure, at sample k0)
        lo, hi = int(sm.off[p]), int(sm.off[p + 1])
        js, at, s0 = joined.get(p, ()), float(network.members[j].level), float(sm.s[lo + k0])
        high = max(1.0, abs(at)) * _gsh.clearance_need(net, j, j)
        while 0 <= k < hi - lo and ground[lo + k] and k not in js and \
                2.0 * reach.eased(p, s0, 0.5 * (s0 + float(sm.s[lo + k]))) < high:
            out[lo + k], level[lo + k] = True, at
            k += step
    net = network.net
    for p in range(len(sm.h)):
        lo, hi = int(sm.off[p]), int(sm.off[p + 1])
        g = ground[lo:hi]
        if g.all() or not g.any():
            continue
        for i in np.flatnonzero(g[:-1] != g[1:]).tolist():
            k, step, k0 = (i, -1, i + 1) if g[i] else (i + 1, 1, i)     # (the ground sample at the structure's end, going away)
            run(p, k, step, int(sm.member[lo + k0]), k0)
    for (a, sa, b, sb), (pa, ia, pb, ib) in zip(network.joins, sm.joins):
        for (i, si, p, k), (j, sj) in (((a, sa, pa, ia), (b, sb)), ((b, sb, pb, ib), (a, sa))):
            mj = network.members[j]
            if network.members[i].kind not in ("ground", "rail") or mj.kind not in _gsh.STRUCTURES:
                continue
            if min(float(sj), float(net.L[j]) - float(sj)) <= _gsh.JOIN_M:
                continue                # (at the structure's end: its own path's approach, above, or a join of ends)
            n = int(sm.off[p + 1] - sm.off[p])
            k = int(k) % n
            out[int(sm.off[p]) + k], level[int(sm.off[p]) + k] = True, float(mj.level)      # (the join's own sample too: it is at the deck's height, on its span)
            for step in (-1, 1):        # (from the join's own sample, each way along the path)
                if 0 <= k + step < n:
                    run(p, k + step, step, j, k)
    return out if approach else level



def _near(sm, pid, a, b, wa, wb):
    """(a, b): the pairs of samples (flat) that can stand within wa[a] + wb[b] (m, per sample) of each other as _to_line
    reads it: the line by b is no nearer to a than b itself less the longer of b's two segments. A pair search's one
    radius is the widest road's; this is each pair's own, before the lines are read."""
    X, Y = np.ascontiguousarray(sm.xy[:, 0]), np.ascontiguousarray(sm.xy[:, 1])
    seg = np.where(pid[1:] == pid[:-1], np.hypot(np.diff(X), np.diff(Y)), 0.0)
    far = wb + np.maximum(np.r_[seg, 0.0], np.r_[0.0, seg]) + 1e-6
    ok = np.square(X[a] - X[b]) + np.square(Y[a] - Y[b]) <= np.square(wa[a] + far[b])
    return a[ok], b[ok]


def _to_line(sm, pid, a, b):
    """The distance from each sample a to the line of sample b's path by b (its segments either side of b)."""
    X, Y = np.ascontiguousarray(sm.xy[:, 0]), np.ascontiguousarray(sm.xy[:, 1])
    qx, qy, bx, by = X[a], Y[a], X[b], Y[b]
    best = np.hypot(qx - bx, qy - by)
    # (a segment past the path's end is the point b alone: a segment of no length, whose nearest point is b's own)
    lo, hi = sm.off[pid[b]], sm.off[pid[b] + 1]
    for j0, j1 in ((np.maximum(b - 1, lo), b), (b, np.minimum(b + 1, hi - 1))):
        ux, uy = X[j0], Y[j0]
        abx, aby = X[j1] - ux, Y[j1] - uy
        t = np.clip(((qx - ux) * abx + (qy - uy) * aby) / np.maximum(abx * abx + aby * aby, 1e-12), 0.0, 1.0)
        best = np.minimum(best, np.hypot(ux + t * abx - qx, uy + t * aby - qy))
    return best


def _stretches(sm, pid, a, b):
    """(stretch of each pair (a[k], b[k]): an int), for pairs of samples a sample's line inside the other's volume: one
    stretch where such pairs of two paths touch one another along those paths (a sample and the next on its path both
    in pairs with the other path), whatever their levels."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n, npath = len(sm.s), len(sm.h)
    pid, a, b = pid.astype(np.int64), a.astype(np.int64), b.astype(np.int64)
    pk = np.minimum(pid[a], pid[b]) * npath + np.maximum(pid[a], pid[b])     # (the two paths)
    key, inv = np.unique(np.r_[pk * n + a, pk * n + b], return_inverse=True)
    m = len(a)
    ea, eb = [inv[:m]], [inv[m:]]
    nxt = np.flatnonzero((key[1:] == key[:-1] + 1) & (pid[key[1:] % n] == pid[key[:-1] % n]))
    ea.append(nxt)
    eb.append(nxt + 1)
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    _k, comp = connected_components(coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(len(key), len(key))),
                                    directed=False)
    return comp[inv[:m]]


def _merging(sm, a, b, stretch):
    """{stretch: [(sample, sample)]}: the stretches (_stretches' of the pairs a, b) that run into a join of their two
    paths, with those joins (flat samples): a join's two samples are one place, so they are a pair of the stretch they
    end."""
    n = len(sm.s)
    key = a.astype(np.int64) * n + b
    o = np.argsort(key, kind="stable")
    ks = key[o]
    out = {}
    for pa, ia, pb, ib in sm.joins:
        if pa == pb:
            continue
        ja = int(sm.off[pa]) + int(ia) % int(sm.off[pa + 1] - sm.off[pa])
        jb = int(sm.off[pb]) + int(ib) % int(sm.off[pb + 1] - sm.off[pb])
        for x, y in ((ja, jb), (jb, ja)):
            k = int(np.searchsorted(ks, x * n + y))
            if k < len(ks) and int(ks[k]) == x * n + y:
                got = out.setdefault(int(stretch[o[k]]), [])
                if (ja, jb) not in got:
                    got.append((ja, jb))
                break
    return out


def _merges(network, sm, pid, reach, lay, ka, kb, joins):
    """Whether the pair of samples ka and kb (Layer lay, a clearance), on a stretch that runs into the joins [(sample,
    sample)] of its two paths, is the one merging into the other there: from one of those joins its structures' own
    paths (a deck's, a tunnel's) climb less than the clearance to the pair, each leaving the join level with the road
    on the ground it joins, that road standing where it is: its grade grows on its vertical curve (reach.eased, #725).
    With no structure in the pair, never."""
    kind = [network.members[int(sm.member[k])].kind for k in (ka, kb)]
    sides = [k for k, kd in zip((ka, kb), kind) if kd in _gsh.STRUCTURES]
    if not sides:
        return False
    for ja, jb in joins:
        at = {int(pid[ja]): ja, int(pid[jb]): jb}
        if sum(reach.eased(int(pid[k]), float(sm.s[at[int(pid[k])]]), float(sm.s[k])) for k in sides) < lay.need:
            return True
    return False


CROSSED_TOL_M = 2.0     # m: a crossing this near a stretch's ends along both paths is in it (the samples' spacing)


def _crossed(network, sm, pid, pairs, stretch):
    """{stretch}: the stretches of the pairs (flat samples, their stretch) where their two paths cross (the network's
    crossings, step 1's): between its first and last sample along each path, give or take CROSSED_TOL_M. A stretch
    of one path with itself counts as crossed (a helix's turns)."""
    xs = {}
    for i, si, j, sj, _q in network.crossings:
        (p, sp), (r, sr) = network.path_s(i, si), network.path_s(j, sj)
        xs.setdefault((p, r), []).append((sp, sr))
        xs.setdefault((r, p), []).append((sr, sp))
    span = {}
    for (ka, kb), c in zip(pairs.tolist(), stretch.tolist()):
        pa, pb = int(pid[ka]), int(pid[kb])
        sa, sb = float(sm.s[ka]), float(sm.s[kb])
        lo_a, hi_a, lo_b, hi_b = span.get(c, (pa, pb, sa, sa, sb, sb))[2:]
        span[c] = (pa, pb, min(lo_a, sa), max(hi_a, sa), min(lo_b, sb), max(hi_b, sb))
    out = set()
    for c, (pa, pb, lo_a, hi_a, lo_b, hi_b) in span.items():
        t = CROSSED_TOL_M
        if pa == pb or any(lo_a - t <= sp <= hi_a + t and lo_b - t <= sr <= hi_b + t for sp, sr in xs.get((pa, pb), ())):
            out.add(c)
    return out


def volumes(network, sm, reach):
    """[(path a, sample a, path b, sample b, Layer)]: where two paths' volumes at two levels intersect in plan (the
    module doc), each sample with the other path's nearest, the Layer that of their members there (reach:
    layers.Reach(network)).

    A road does not pass under or over the carriageway it merges into ("merge"). To join a road its line runs into
    that road's width, at a shallow angle for tens of metres, and where the map has it a tunnel or a deck up to their
    node the pairs of that stretch asked it clear under or over the very road it meets there. On the stretch of two
    paths' overlap that runs into a join of the two (_merging), a pair holds its clearance only where the structure's
    own path climbs it from the join, eased onto its grade on its vertical curve (_merges): the road on the ground it
    joins is not bent to make the
    room. layers' "joined" counts both roads' climb, the street's own 14 % too: Issy's car park exit, a tunnel to its
    node on Rue Aristide Briand, was held 5.15 m under the street 20 m from there, 0.33 m more than the two can part
    and the block had no answer; where they could, the street rose 1.05 m and fell 1.18 m on flat ground for it (#199).
    Yokohama's link deck beside the motorway it joins 28 m on was held 6.35 m over it.

    A sample's pair is the other path's nearest sample, whatever its level; at one level they are no pair. (Perth: a
    ramp and a primary road leave one node and part, each onto a bridge of its own over the freeway. A sample of the
    primary still on its ground, 4.6 m from the ramp's line, lay by the ramp's last ground sample and its first deck
    sample alike; with the pairs at one level dropped first, it was paired with the deck sample and the ramp asked
    5.05 m over it 2 m from its own abutment, #155.) A path's nearest samples of itself are its neighbours: its own
    pairs are at two levels only (a helix's turns).

    One stretch of two paths overlapping (_stretches: at any level) holds one order. Where the map's levels ask each
    over the other on it, the two are side by side, their structures' ends a few metres apart along them, and no pair
    of it holds a clearance ("beside"; the user agreed, #155: Porte Maillot's two tubes, their portals 3.4 m apart and
    1 m apart along the road, each asked 5.15 m over the other there). A road stacked over another keeps one order.

    An order by OSM's layer alone (layers.on_layer: a way with a layer and no bridge or tunnel tag) holds only on a
    stretch where the two paths cross (_crossed): beside a road it runs along, the way is no deck over it ("layer"; the
    coordinator on #803: Porte Maillot's westbound avenue, layer 1, was held 6.35 m over its eastbound carriageway)."""
    from dataclasses import replace
    from scipy.spatial import cKDTree
    from . import layers as _layers
    if len(sm.s) < 2:
        return []
    ms = network.members
    pid = np.repeat(np.arange(len(sm.h)), np.diff(sm.off))
    lane = np.array([float(m.lane) for m in ms])[sm.member]
    pr = cKDTree(sm.xy).query_pairs(2.0 * float(lane.max()) + float(sm.h.max()), output_type="ndarray")
    if not len(pr):
        return []
    a, b = _near(sm, pid, np.r_[pr[:, 0], pr[:, 1]], np.r_[pr[:, 1], pr[:, 0]], np.zeros(len(sm.s)), lane)
    d = _to_line(sm, pid, a, b)
    ok = d <= lane[b]
    a, b, d = a[ok], b[ok], d[ok]
    stretch = _stretches(sm, pid, a, b) if len(a) else np.zeros(0, np.int64)
    # (two levels: _over's order, (the kind's band, the level), differs)
    band = np.array([float(_gsh.LEVEL_BAND[m.kind]) for m in ms])[sm.member]
    level = np.array([float(m.level) for m in ms])[sm.member]
    two = (band[a] != band[b]) | (level[a] != level[b])
    ok = two | (pid[a] != pid[b])
    a, b, d, stretch, two = a[ok], b[ok], d[ok], stretch[ok], two[ok]
    merging = _merging(sm, a, b, stretch) if len(a) else {}
    # (one pair per sample and other path: its nearest sample, by its line, then by the samples' own distance)
    o = np.lexsort((np.hypot(*(sm.xy[a] - sm.xy[b]).T), d, pid[b], a))
    a, b, stretch, two = a[o], b[o], stretch[o], two[o]
    first = np.r_[True, (a[1:] != a[:-1]) | (pid[b][1:] != pid[b][:-1])] if len(a) else np.zeros(0, bool)
    first &= two
    pairs, at = np.unique(np.sort(np.c_[a[first], b[first]], axis=1), axis=0, return_index=True)
    stretch = stretch[first][at]
    # (each sample's arc length on its own member, as layers.layer reads a place)
    start = np.zeros(len(ms))
    fwd = np.ones(len(ms), bool)
    for path in network.paths:
        for (i, f), s0 in zip(path.parts, path.start):
            start[i], fwd[i] = s0, f
    mem = sm.member
    ms_s = np.where(fwd[mem], sm.s - start[mem], np.asarray(network.net.L, np.float64)[mem] - (sm.s - start[mem]))
    crossed = _crossed(network, sm, pid, pairs, stretch)
    out, orders = [], {}
    for (ka, kb), c in zip(pairs.tolist(), stretch.tolist()):
        pa, pb, ma, mb = int(pid[ka]), int(pid[kb]), int(mem[ka]), int(mem[kb])
        lay = _layers.layer(network, ma, float(ms_s[ka]), mb, float(ms_s[kb]), (sm.xy[ka] + sm.xy[kb]) / 2.0, reach)
        if lay.upper is not None and c in merging and _merges(network, sm, pid, reach, lay, ka, kb, merging[c]):
            lay = replace(lay, upper=None, need=0.0, why="merge")
        if lay.upper is not None and c not in crossed and _layers.on_layer(network, ma, float(ms_s[ka]), mb,
                                                                           float(ms_s[kb])):
            lay = replace(lay, upper=None, need=0.0, why="layer")
        out.append((pa, ka - int(sm.off[pa]), pb, kb - int(sm.off[pb]), lay))
        if lay.upper is not None:
            # (the order: which path is over; a path over itself, whether its later place is over its earlier one)
            up, lo = (ka, kb) if lay.upper == "a" else (kb, ka)
            orders.setdefault(c, set()).add(int(pid[up]) if pa != pb else -1 - int(sm.s[up] > sm.s[lo]))
    return [(pa, ia, pb, ib, replace(lay, upper=None, need=0.0, why="beside")
             if lay.upper is not None and len(orders[c]) > 1 else lay)
            for (pa, ia, pb, ib, lay), c in zip(out, stretch.tolist())]
