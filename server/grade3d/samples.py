"""Step 3 of the 3D solve: every path sampled at an even step, and its joins and crossings located on the samples.

    sample(network, layers) -> Samples

A path of length L has n = max(1, round(L / STEP_M)) intervals of h = L / n, its samples at s = 0, h, ..., L, each on
the member the path is on there (its kind: a deck's samples are the deck's), with a sample exactly at each join and
crossing (grid: the nearest moved there, or one put in; the spacing then uneven, the kernel's ds). A join or a crossing
is that sample of each path; a crossing's samples carry its Layer. The samples of every path are also one flat array (off[p]: path p's first), as the ground is read for
them in one call.

A road is a strip of its member's half width (the carriageway and its shoulder), not its centre line (#155, the user):
wherever two paths' strips overlap in plan, each sample there is paired with the other path's sample nearest it, and the
pair carries its two members' Layer at that place (layers.layer, as a crossing's): the one over the other by its
clearance across the whole overlap, or one level ("grade": one surface there), or why neither (two tunnels "apart",
"merge", "open", "joined"). A path's own samples pair only at two levels (a helix's turns): along it a stretch overlaps
its own neighbours."""
from dataclasses import dataclass, field

import numpy as np

import gradeshapes as _gsh

STEP_M = _gsh.STEP_M        # m: the target step along a path (a deck's and a dip's, as the interchange solve)
EVENT_MERGE_M = 0.05        # m: a join or crossing this near a sample (or another) is at it
MIN_GAP = 0.25              # of the step: a sample moved to an event keeps this far from its neighbours


@dataclass
class Samples:
    """xy (N, 2) of every path's samples, path after path; off (P + 1,): path p's are off[p]:off[p + 1]; s (N,) each one's
    arc length on its path; h (P,) each path's step; member (N,) the member each is on; joins [(path a, sample a, path b,
    sample b)] (the sample indices within their paths); crossings [(path a, sample a, path b, sample b, Layer)]; strips
    [(path a, sample a, path b, sample b, Layer)]: the pairs where two paths' strips overlap (strips)."""
    xy: np.ndarray
    off: np.ndarray
    s: np.ndarray
    h: np.ndarray
    member: np.ndarray
    joins: list
    crossings: list
    strips: list = field(default_factory=list)

    def of(self, p):
        """slice of path p's samples in the flat arrays."""
        return slice(int(self.off[p]), int(self.off[p + 1]))

    def __len__(self):
        return len(self.s)


def intervals(length, step=STEP_M):
    """(n intervals, h) of a path of length m at the target step."""
    n = max(1, int(round(float(length) / step)))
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
        else:
            xy[sel, 0] = np.interp(local, cum, line[:, 0])
            xy[sel, 1] = np.interp(local, cum, line[:, 1])
        mem[sel] = i
    return xy, mem


def locate(network, path_s, i, s):
    """(path, sample index) nearest member i's arc length s (path_s: each path's samples' arc lengths)."""
    p, sp = network.path_s(i, s)
    sv = path_s[p]
    k = int(np.clip(np.searchsorted(sv, sp), 1, max(1, len(sv) - 1))) if len(sv) > 1 else 0
    if len(sv) > 1 and abs(sv[k - 1] - sp) <= abs(sv[k] - sp):
        k -= 1
    return p, k


def grid(length, events, step=STEP_M):
    """The arc lengths of a path's samples: an even step (intervals), with a sample exactly at each event (a join's or
    a crossing's place on it): the nearest even sample moved there where that keeps it more than MIN_GAP of the step
    from its neighbours, else one put in (events within EVENT_MERGE_M of each other are one)."""
    n, h = intervals(length, step)
    s = np.linspace(0.0, length, n + 1) if length > 0 else np.zeros(1)
    if length <= 0 or not len(events):
        return s
    ev = np.unique(np.clip(np.asarray(events, np.float64), 0.0, length))
    ev = ev[np.r_[True, np.diff(ev) > EVENT_MERGE_M]]
    moved = np.zeros(len(s), bool)
    extra = []
    for e in ev.tolist():
        k = int(round(e / h))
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
    crossings'), a sample exactly at each join and crossing."""
    net = network.net
    events = [[] for _ in network.paths]
    for a, sa, b, sb in network.joins:
        for i, si in ((a, sa), (b, sb)):
            p, sp = network.path_s(i, si)
            events[p].append(sp)
    for x in layers:
        for i, si in ((x.a, x.sa), (x.b, x.sb)):
            p, sp = network.path_s(i, si)
            events[p].append(sp)
    xys, ss, mems, hs, off = [], [], [], [], [0]
    for path, ev in zip(network.paths, events):
        n, h = intervals(path.length)
        s = grid(path.length, ev)
        xy, mem = _along(net, path, s)
        xys.append(xy)
        ss.append(s)
        mems.append(mem)
        hs.append(h if path.length > 0 else 0.0)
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
                 cat(mems, 0).astype(np.int64), joins, crossings)
    from . import layers as _layers
    sm.strips = strips(network, sm, _layers.Reach(network))
    return sm


def _to_line(sm, pid, a, b):
    """The distance from each sample a to the line of sample b's path by b (its segments either side of b)."""
    q = sm.xy[a]
    best = np.hypot(*(q - sm.xy[b]).T)
    for j0, j1 in ((b - 1, b), (b, b + 1)):
        ok = (j0 >= sm.off[pid[b]]) & (j1 < sm.off[pid[b] + 1])
        u = sm.xy[np.where(ok, j0, b)]
        ab = sm.xy[np.where(ok, j1, b)] - u
        t = np.clip(np.einsum("ij,ij->i", q - u, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
        best = np.where(ok, np.minimum(best, np.hypot(*(u + t[:, None] * ab - q).T)), best)
    return best


def strips(network, sm, reach):
    """[(path a, sample a, path b, sample b, Layer)]: where two paths' strips overlap in plan (the module doc), each
    sample with the other path's nearest, the Layer that of their members there (reach: layers.Reach(network))."""
    from scipy.spatial import cKDTree
    from . import layers as _layers
    if len(sm.s) < 2:
        return []
    ms = network.members
    pid = np.repeat(np.arange(len(sm.h)), np.diff(sm.off))
    half = np.array([float(ms[int(i)].half) for i in sm.member])
    pr = cKDTree(sm.xy).query_pairs(2.0 * float(half.max()) + float(sm.h.max()), output_type="ndarray")
    if not len(pr):
        return []
    pr = np.r_[pr, pr[:, ::-1]]
    a, b = pr[:, 0], pr[:, 1]
    d = _to_line(sm, pid, a, b)
    ok = d <= half[a] + half[b]
    a, b, d = a[ok], b[ok], d[ok]
    o = np.lexsort((d, pid[b], a))          # (one pair per sample and other path: its nearest sample)
    a, b = a[o], b[o]
    first = np.r_[True, (a[1:] != a[:-1]) | (pid[b][1:] != pid[b][:-1])] if len(a) else np.zeros(0, bool)
    pairs = np.unique(np.sort(np.c_[a[first], b[first]], axis=1), axis=0)
    # (each sample's arc length on its own member, as layers.layer reads a place)
    start = np.zeros(len(ms))
    fwd = np.ones(len(ms), bool)
    for path in network.paths:
        for (i, f), s0 in zip(path.parts, path.start):
            start[i], fwd[i] = s0, f
    mem = sm.member
    ms_s = np.where(fwd[mem], sm.s - start[mem], np.asarray(network.net.L, np.float64)[mem] - (sm.s - start[mem]))
    out = []
    for ka, kb in pairs.tolist():
        pa, pb, ma, mb = int(pid[ka]), int(pid[kb]), int(mem[ka]), int(mem[kb])
        if pa == pb and _gsh._over(ms[ma], ms[mb]) is None:
            continue
        lay = _layers.layer(network, ma, float(ms_s[ka]), mb, float(ms_s[kb]), (sm.xy[ka] + sm.xy[kb]) / 2.0, reach)
        out.append((pa, ka - int(sm.off[pa]), pb, kb - int(sm.off[pb]), lay))
    return out
