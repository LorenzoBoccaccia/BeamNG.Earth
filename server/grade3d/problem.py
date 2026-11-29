"""Step 6 of the 3D solve: the problem, its chains (one per path: its law and its earthwork) and its couplings (the joins
and the clearances), every coupling a constraint.

    pose(network, samples, laws) -> Problem

- A join holds the two paths at one height: a road meeting another in the map is continuous.
- A clearance (step 2) holds the upper path over the lower by its need, wherever the lower runs under the upper's
  carriageway (the lower's samples within the upper's half width and CLEAR_PAD_M of the crossing, across the angle they
  cross at) and the upper over the lower's.
- A path shorter than MIN_STEP_M a step (a stub of a few cm between two members) has no vertical curve: its samples
  are too close for one."""
from dataclasses import dataclass, field

import numpy as np

CLEAR_PAD_M = 1.5           # m past the upper's half width the lower is held under it (a shoulder, a parapet)
MIN_STEP_M = 0.5            # m: a path whose step is shorter has no vertical curve
MIN_SIN = 0.25              # the sine of the angle two paths cross at, at least (a crossing at 15 deg reaches 4x as far)


@dataclass
class Problem:
    """chains: [dict] one per path (laws.chain); couplings: [(chain a, sample i, chain b, sample j, kind, value)], kind
    "eq" (z_a = z_b) or "ge" (z_a - z_b >= value); why: [(what, index)] one per coupling: ("join", k) of samples.joins,
    ("clear", k) of samples.crossings; names: one per path, what it is made of (a contradiction is named by them)."""
    chains: list
    couplings: list = field(default_factory=list)
    why: list = field(default_factory=list)
    names: list = field(default_factory=list)

    def summary(self):
        kinds = {}
        for w, _k in self.why:
            kinds[w] = kinds.get(w, 0) + 1
        return dict(chains=len(self.chains), samples=sum(len(c["t"]) for c in self.chains), **kinds)


def tangent(samples, p, i):
    """The unit direction of path p at its sample i ((0, 0) for a path of one point)."""
    xy = samples.xy[samples.of(p)]
    if len(xy) < 2:
        return np.zeros(2)
    a, b = xy[max(0, i - 1)], xy[min(len(xy) - 1, i + 1)]
    d = b - a
    n = float(np.hypot(*d))
    return d / n if n > 0 else np.zeros(2)


def _reach(samples, p, i, other, k_other, half):
    """The samples of path p within half (m, across the angle) of the other path's line at its sample k_other."""
    t1, t2 = tangent(samples, p, i), tangent(samples, other, k_other)
    sin = max(MIN_SIN, abs(float(t1[0] * t2[1] - t1[1] * t2[0])))
    h = float(samples.h[p])
    n = samples.of(p).stop - samples.of(p).start
    if h <= 0:
        return [i]
    k = int(np.ceil(half / sin / h))
    return list(range(max(0, i - k), min(n - 1, i + k) + 1))


def name(network, path):
    """What a path is made of: its members' keys, kinds, classes and levels."""
    out = []
    for i in path.members():
        m = network.members[i]
        k = m.key if not isinstance(m.key, tuple) else m.key[2] if m.key[0] == "rail" else m.key[0]
        s = "%s %s %s level %g" % (k, m.kind, m.cls, m.level)
        if s not in out:
            out.append(s)
    return "; ".join(out)


def pose(network, samples, laws):
    """The Problem of the network (step 1) on its samples (step 3) at its laws (step 5)."""
    chains = []
    for p in range(len(network.paths)):
        ch = laws.chain(samples, p)
        if samples.h[p] < MIN_STEP_M:
            ch["R"] = np.zeros(len(ch["t"]))
        chains.append(ch)
    pr = Problem(chains, names=[name(network, path) for path in network.paths])

    def add(c, why):
        pr.couplings.append(c)
        pr.why.append(why)
    for k, (pa, ia, pb, ib) in enumerate(samples.joins):
        add((pa, ia, pb, ib, "eq", 0.0), ("join", k))
    for k, (pa, ia, pb, ib, lay) in enumerate(samples.crossings):
        if lay.upper is None:
            continue
        (pu, iu, mu), (pl, il, ml) = ((pa, ia, lay.a), (pb, ib, lay.b)) if lay.upper == "a" else \
            ((pb, ib, lay.b), (pa, ia, lay.a))
        half_u = float(network.members[mu].half) + CLEAR_PAD_M
        half_l = float(network.members[ml].half) + CLEAR_PAD_M
        pairs = {(iu, j) for j in _reach(samples, pl, il, pu, iu, half_u)}
        pairs |= {(j, il) for j in _reach(samples, pu, iu, pl, il, half_l)}
        for ju, jl in sorted(pairs):
            add((pu, ju, pl, jl, "ge", float(lay.need)), ("clear", k))
    for k, (pa, ia, pb, ib, held) in enumerate(beside(network, samples, chains)):
        add((pa, ia, pb, ib, "ge", -held), ("side", k))
        add((pb, ib, pa, ia, "ge", -held), ("side", k))
    return pr


SIDE_FALL = 0.08            # the steepest drivable cross-fall (grading.BANK_E_MAX): one carriageway's lanes to the other's
SIDE_COS = float(np.cos(np.radians(45.0)))     # two paths this near one direction run beside each other
#                                               (grading.CORRIDOR_ANG_DEG); more: they cross


def beside(network, samples, chains):
    """[(path a, sample i, path b, sample j, held m)]: where two paths at one level (gradeshapes._over: neither over the
    other) run beside each other with their carriageways overlapping in plan (the samples' distance across less than
    their two half widths), each sample of the one with the nearest of the other: their heights there differ by held at
    most, a drivable cross-fall (SIDE_FALL) over the distance across and the grade law over the distance along to the
    other's sample. Two carriageways that overlap are one surface: no wall can part them (the user, #142: roads whose
    lanes overlap side by side stay within a drivable side slope of each other, or get a wall, at any height difference;
    a wall stands only where ground lies between them, grading.side_held_m). Perth's trunk 9 m beside its slip road,
    their carriageways overlapping, was held 1.46 m under it: the slip road's surface lay over half its lanes."""
    from scipy.spatial import cKDTree
    import gradeshapes as _gsh
    xy, mem = samples.xy, samples.member
    if len(xy) < 2:
        return []
    ms = network.members
    half = np.array([float(m.half) for m in ms], np.float64)[mem]
    band = np.array([_gsh.LEVEL_BAND[m.kind] for m in ms], np.float64)[mem]
    level = np.array([float(m.level) for m in ms], np.float64)[mem]
    path_of = np.repeat(np.arange(len(samples.h)), np.diff(samples.off))
    tan = np.zeros_like(xy)
    for p in range(len(samples.h)):
        sl = samples.of(p)
        q = xy[sl]
        if len(q) < 2:
            continue
        d = np.empty_like(q)
        d[1:-1] = q[2:] - q[:-2]
        d[0], d[-1] = q[1] - q[0], q[-1] - q[-2]
        tan[sl] = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    pairs = cKDTree(xy).query_pairs(r=2.0 * float(half.max()), output_type="ndarray")
    if not len(pairs):
        return []
    a, b = pairs[:, 0], pairs[:, 1]
    d = xy[b] - xy[a]
    across = np.abs(tan[a, 0] * d[:, 1] - tan[a, 1] * d[:, 0])
    along = np.abs(tan[a, 0] * d[:, 0] + tan[a, 1] * d[:, 1])
    keep = ((path_of[a] != path_of[b]) & (band[a] == band[b]) & (level[a] == level[b])
            & (across < half[a] + half[b]) & (np.abs((tan[a] * tan[b]).sum(1)) >= SIDE_COS))
    a, b, across, along = a[keep], b[keep], across[keep], along[keep]
    # (each sample with the nearest sample of each other path beside it, both ways)
    best = {}
    for x, y, o, e in zip(np.r_[a, b].tolist(), np.r_[b, a].tolist(), np.r_[across, across].tolist(),
                          np.r_[along, along].tolist()):
        key = (x, int(path_of[y]))
        if key not in best or o * o + e * e < best[key][1] * best[key][1] + best[key][2] * best[key][2]:
            best[key] = (y, o, e)
    glim = np.concatenate([np.r_[c["glim"], c["glim"][-1:]] if len(c["glim"]) else np.full(len(c["t"]), 0.0)
                           for c in chains])
    out, seen = [], set()
    for (x, _q), (y, o, e) in sorted(best.items()):
        if (min(x, y), max(x, y)) in seen:
            continue
        seen.add((min(x, y), max(x, y)))
        pa, pb = int(path_of[x]), int(path_of[y])
        held = SIDE_FALL * o + max(float(glim[x]), float(glim[y])) * e
        out.append((pa, int(x - samples.off[pa]), pb, int(y - samples.off[pb]), held))
    return out
