"""Step 9 of the 3D solve: the solve in the build, what _Planner._shape_region gives a map cell.

    cell_profiles(planner, home) -> {fid: [(xy, z, mode, narrow[, deck, on])]}  a cell's heights (outputs' form), from the
                                                                    blocks, and what its sides are narrowed by (shoulders)
    block(planner, bx, by) -> Block                             one block of the planning frame's grid, solved once

The line network is cut into problems (grade3d.cuts, #791): each intersection with its links' halves, held at its cuts
to its roads' terrain (height and grade), each solved alone, once (steps 1 to 7 on its own members). The planning frame
is cut into square cores of BLOCK_M on a grid fixed in the frame (block (bx, by): bx * BLOCK_M ..): a block is the
problems whose centre is in its core (cuts.Problem.xy0), the same whichever cell asks for it. It reads the members
round its core until each of its problems is whole (_split_over), solves each and keeps its heights as outputs' pieces.

A cell's heights: its members (over the cell and CELL_PAD_M round it) as pieces (outputs.pieces of its own sampling),
each point's height read off the one problem that solved it (the blocks holding the problems over the cell,
blocks_for): its piece of the same feature and mode running the same way (DIR_COS) within NEAR_M, the nearest. Two
cells, and two problems across a cut, give a point one height. Each piece then has what each side's band is narrowed by
(narrow (k, 2): left, right of its own direction), the band less what fits there at those heights (shoulders.narrowing,
#161)."""
from dataclasses import dataclass, field
import itertools
import logging
import threading
import time

import numpy as np

import gradeshapes as _gsh
import linenet as _linenet
from . import cuts, decks, ground, laws, layers, network, outputs, plan, problem, samples, shoulders, solve
from . import curves as _curves

log = logging.getLogger("earthd.grading")

BLOCK_M = 1500.0            # m: a block's core
READ_PAD_M = 400.0          # m of members read round a box at first, doubled until the problems over it are whole
READ_PAD_MAX_M = 25600.0    # m: ... at most
WHOLE_M = 50.0              # m: a problem is whole where its parts and its cut links lie this far inside what was read
CELL_PAD_M = 150.0          # m round a cell whose members are its pieces (a plan reaches past its cell's edge)
NEAR_M = 3.0                # m: a block's piece this near a point gives its height there (grading.SHAPES_NEAR_M)
DIR_COS = 0.5               # ... running within 60 deg of the point's line (a road over itself is not its own height)
KEPT = 128                  # blocks a planner keeps
BLOCK_SLOW_S = 60.0         # s: a block solve this long is logged as a warning, its stacks dumped while it still runs
BUILD_SLOW_S = 20.0         # s: a block's network build this long is logged as a warning


@dataclass
class Block:
    """A solved block: core (lo, hi); prof {(fid, mode): (a (m, 2), b (m, 2), za (m,), zb (m,))} the segments of its
    pieces where it solved them (its problems'); seconds; diagnostics (the solve's); decks [(fid, xy_a, xy_b)] the roads
    on the ground its problems make decks over the tubes under them (decks.find); moves {(fid, mode): (a, b,
    va (m, 2), vb (m, 2))} the segments of the pieces it pushes aside in plan, each end's move (plan.moves, #319; the
    build reads them, grading.planned_roads)."""
    core: tuple
    prof: dict
    seconds: float
    diagnostics: dict
    decks: list = ()
    moves: dict = field(default_factory=dict)
    index: dict = field(default_factory=dict, repr=False, compare=False)     # (fid, mode): _Segments, made once (z_at)


def touches(line, lo, hi):
    """Whether a segment of line (k, 2) has its box over the box lo..hi."""
    line = np.asarray(line, np.float64)[:, :2]
    if len(line) == 1:
        return bool(((line[0] >= lo) & (line[0] <= hi)).all())
    a, b = line[:-1], line[1:]
    return bool(((np.minimum(a, b) <= hi) & (np.maximum(a, b) >= lo)).all(1).any())


def members_in(planner, lo, hi):
    """The members over the box lo..hi (frame m): the map cells' there, each key's longest line (ix.s1_paths.load), those
    with a segment over the box, a road's lane sections in place of its unsplit copy (gradeshapes.one_road)."""
    from ix import s1_paths
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    byk, loaded = {}, set()
    s1_paths.load(planner, lo, hi, byk, loaded)
    return _gsh.one_road([byk[q] for q in sorted(byk, key=str) if touches(byk[q].line, lo, hi)])


def _segments(pcs_prof):
    """{(fid, mode): (a, b, za, zb)} of {fid: [(xy, z, mode)]}, the segments of the finite points only (z (k,), or
    (k, n): a value of n per point, a move's)."""
    acc = {}
    for fid, lst in pcs_prof.items():
        for xy, z, mode in lst:
            ok = np.isfinite(z) if z.ndim == 1 else np.isfinite(z).all(1)
            seg = ok[:-1] & ok[1:]
            if not seg.any():
                continue
            k = np.flatnonzero(seg)
            acc.setdefault((fid, mode), []).append((xy[k], xy[k + 1], z[k], z[k + 1]))
    return {key: tuple(np.concatenate(c) for c in zip(*v)) for key, v in acc.items()}


def _moves(net, sm, pr, z, where_):
    """Block.moves of a solved block: plan.moves of its pieces at their heights (the room's program, posed before the
    heights too: plan.laws), the pieces with a move kept whole."""
    pcs = outputs.pieces_on_paths(net, sm, z)
    mv = plan.moves(net, sm, pr, pcs, z, where_)
    got = {}
    for (i, xy, _z, _p, _s), v in zip(pcs, mv):
        if np.abs(v).max(initial=0.0) > 0.0:
            m = net.members[i]
            got.setdefault(outputs.fid_of(m), []).append((xy, v, outputs.MODE[m.kind]))
    return _segments(got)


def solve_block(planner, bx, by):
    """Block (bx, by) of the planner's frame, solved (not kept: block() keeps it). The solve reads the map's own
    ranges (roads.map_only): the decks it finds are the build's, never its own input."""
    import roads as _roads
    with _roads.map_only():
        return _solve_block(planner, bx, by)


def _whole(lines, spl, pb, box):
    """Whether problem pb was read whole: its parts and the links its cuts lie on (whose other ends place its cuts)
    WHOLE_M inside the box read."""
    lo, hi = np.asarray(box[0]) + WHOLE_M, np.asarray(box[1]) - WHOLE_M
    runs = list(pb.parts)
    for p, s, _e in pb.cuts:
        runs += [(ln.p, ln.s0, ln.s1) for ln in spl.links if ln.p == p and ln.s0 - 1e-6 <= s <= ln.s1 + 1e-6]
    for p, s0, s1 in runs:
        xy, ss = lines[p]
        on = xy[(ss >= s0 - 1e-6) & (ss <= s1 + 1e-6)]
        if len(on) and not ((on >= lo).all() and (on <= hi).all()):
            return False
    return True


def _over(lines, pb, lo, hi):
    """Whether problem pb has a part over the box lo..hi."""
    for p, s0, s1 in pb.parts:
        xy, ss = lines[p]
        on = (ss >= s0 - 1e-6) & (ss <= s1 + 1e-6)
        if on.sum() and touches(xy[on], lo, hi):
            return True
    return False


def _split_over(planner, lo, hi):
    """(network, its paths' lines, its cuts.Split, [the problems over lo..hi]) of the members round the box lo..hi, read
    out until each of those problems, and each across their cuts (_ring, _settle), is whole (_whole); (None, None,
    None, []) where there are none."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    with planner.lock:
        reads = planner.__dict__.setdefault("_grade3d_reads", [])
        rlock = planner.__dict__.setdefault("_grade3d_read_lock", threading.Lock())
    with rlock:     # (one read at a time a planner: the blocks after the first find theirs in it)
        for box, net, lines, spl in reversed(reads):
            if (lo >= box[0]).all() and (hi <= box[1]).all():
                over = [pb for pb in spl.problems if _over(lines, pb, lo, hi)]
                if _all_whole(lines, spl, over, box):
                    return net, lines, spl, over
        got = _read(planner, lo, hi)
        if got[0] is not None:
            reads.append(got[4])
            del reads[:-READS]
        return got[:4]


READS = 2                   # networks a planner keeps read (_split_over)


def _all_whole(lines, spl, over, box):
    """Whether the problems over a box, those across their cuts (_ring) and those across the decks' cuts of those (their
    own sides give those cuts' targets, _free_target) were all read whole within box (_whole)."""
    ring = _ring(spl.problems, over)
    need = over + ring + _ring(spl.problems, over + ring, spl.free)
    return all(_whole(lines, spl, pb, box) for pb in need)


def _read(planner, lo, hi):
    """_split_over's read: (network, lines, split, over, (box, network, lines, split)), read round lo..hi past its
    neighbours' cores (BLOCK_M: one read serves the blocks round it) and out until whole (_all_whole)."""
    pad = READ_PAD_M + BLOCK_M
    while True:
        box = (lo - pad, hi + pad)
        ms = members_in(planner, *box)
        if not ms:
            return None, None, None, [], None
        t1 = time.perf_counter()
        net = network.build(ms, _linenet.Network(), box)
        if time.perf_counter() - t1 > BUILD_SLOW_S:
            log.warning("grading: 3D network of %d members round %s took %.1f s to build", len(ms), lo,
                        time.perf_counter() - t1)
        lines = cuts.path_lines(net)
        spl = cuts.split(net, lines=lines)
        over = [pb for pb in spl.problems if _over(lines, pb, lo, hi)]
        if pad >= READ_PAD_MAX_M or _all_whole(lines, spl, over, box):
            return net, lines, spl, over, (box, net, lines, spl)
        pad *= 2.0


def _owner(pb):
    """The block (bx, by) whose core holds problem pb's centre."""
    return tuple(int(v) for v in np.floor(np.asarray(pb.xy0, np.float64) / BLOCK_M))


def _station(plines, q, tan):
    """(path, station, sign) of the point q (2,) on the paths' lines plines (cuts.path_lines): the nearest path, q's
    station along it, sign +1 where it runs along tan (2,), -1 against; None where none is within the network's join
    distance."""
    best = None
    for c, (pxy, pss) in enumerate(plines):
        if len(pxy) < 2:
            continue
        a, b = pxy[:-1], pxy[1:]
        ab = b - a
        L2 = np.maximum((ab * ab).sum(1), 1e-12)
        u = np.clip(((q - a) * ab).sum(1) / L2, 0.0, 1.0)
        d = np.hypot(*(a + u[:, None] * ab - q).T)
        k = int(np.argmin(d))
        if best is None or d[k] < best[0]:
            st = float(pss[k] + u[k] * (pss[k + 1] - pss[k]))
            best = (float(d[k]), c, st, float(np.sign(np.dot(ab[k], tan)) or 1.0))
    if best is None or best[0] > _gsh.JOIN_M:
        return None
    return best[1:]


def _point(lines, p, s):
    """(q (2,), tan (2,)) of path p's line at its arc length s: the point and its direction."""
    xy, ss = lines[p]
    q = np.array([np.interp(s, ss, xy[:, 0]), np.interp(s, ss, xy[:, 1])])
    d = min(2.0, float(ss[-1] - ss[0]) / 2.0)
    a = np.array([np.interp(s - d, ss, xy[:, 0]), np.interp(s - d, ss, xy[:, 1])])
    b = np.array([np.interp(s + d, ss, xy[:, 0]), np.interp(s + d, ss, xy[:, 1])])
    return q, (b - a) / max(float(np.hypot(*(b - a))), 1e-9)


_TARGETS = 4096             # link targets a planner keeps (_target)


def _target(planner, net, lines, spl, p, s, elev):
    """(z, grade along path p) of the road at the cut (p, s): the link it lies on (cuts.Link) solved alone, its ground
    under its laws (posed and solved as any problem, with no end held), read at the cut. The link alone: the same
    numbers whichever problem asks, so the two problems across the cut hold one height and one grade, and a height and
    grade the road can have there (its drive law, its terrain's own curve)."""
    ln = next(ln for ln in spl.links if ln.p == p and ln.s0 - 1e-6 <= s <= ln.s1 + 1e-6)
    lp = cuts.Problem([(p, ln.s0, ln.s1)])
    k = _cut_key(net, (p, s))
    with planner.lock:
        memo = planner.__dict__.setdefault("_grade3d_targets", {})
        got = memo.get(k)
    if got is not None:
        return got
    _ms, pnet, _sm, pr = _posed(planner, net, lines, spl, lp, elev)
    q, tan = _point(lines, p, s)
    sol = solve.solve(pr, "%s, the link alone of a cut at %.0f, %.0f" % (
        where(planner, *(int(v) for v in np.floor(q / BLOCK_M))), q[0], q[1]))
    c, st, sign = _station(cuts.path_lines(pnet), q, tan)
    coff = np.r_[0, np.cumsum([ch["curve"].n_control for ch in pr.chains])].astype(np.int64)
    x = np.asarray(sol.c, np.float64)[coff[c]:coff[c + 1]]
    curve = pr.chains[c]["curve"]
    got = (float(np.asarray(_curves.basis(curve, [st], 0) @ x).ravel()[0]),
           sign * float(np.asarray(_curves.basis(curve, [st], 1) @ x).ravel()[0]))
    with planner.lock:
        if len(memo) >= _TARGETS:
            memo.clear()
        memo[k] = got
    return got


def _ends(lines, pb, pnet, pchains):
    """[((path, s) the cut, chain, station, sign)] of problem pb (cuts.Problem) posed on pnet: each cut's end of pnet's
    paths (the one whose end lies there), its station there, sign +1 where pnet's path runs along the cut's path."""
    plines = cuts.path_lines(pnet)
    ends = [(pxy[[0, -1]] if len(pxy) >= 2 else pxy, pss[[0, -1]] if len(pss) >= 2 else pss) for pxy, pss in plines]
    out = []
    for p, s, _e in pb.cuts:
        q, tan = _point(lines, p, s)
        at = _station(ends, q, tan)
        if at is None:
            continue
        c = at[0]
        st = np.asarray(pchains[c]["s"], np.float64)
        pxy = plines[c][0]
        end = 0 if np.hypot(*(pxy[0] - q)) <= np.hypot(*(pxy[-1] - q)) else 1
        u = pxy[1] - pxy[0] if end == 0 else pxy[-1] - pxy[-2]
        out.append(((p, s), c, float(st[0] if end == 0 else st[-1]), float(np.sign(np.dot(u, tan)) or 1.0)))
    return out


def _cut_key(net, cut):
    """A cut's key: its member's key and its station on that member, the same whichever block's network holds it."""
    p, s = cut
    return cuts.key(net, cuts.Problem([(p, s, s)]))


def _free_target(planner, net, lines, spl, cut, elev):
    """(z, grade along the cut's path) of a cut on a deck (cuts.Split.free: no ground to hold it to): the two problems
    either side of it (of spl, as cut first), each solved with its free cuts left free (_posed free=False), their
    heights and grades there, the mean. The same whichever block asks; the merge rule (_settle) takes a side that
    cannot meet it."""
    k = ("free", _cut_key(net, cut))
    with planner.lock:
        memo = planner.__dict__.setdefault("_grade3d_targets", {})
        got = memo.get(k)
    if got is not None:
        return got
    zs, gs = [], []
    for pb in spl.problems:
        if not any((p, s) == cut for p, s, _e in pb.cuts):
            continue
        _ms, pnet, _sm, pr = _posed(planner, net, lines, spl, pb, elev, free=False)
        q = _point(lines, *cut)[0]
        sol = solve.solve(pr, "%s, a deck's cut at %.0f, %.0f, one side alone" % (
            where(planner, *(int(v) for v in np.floor(q / BLOCK_M))), q[0], q[1]))
        coff = np.r_[0, np.cumsum([ch["curve"].n_control for ch in pr.chains])].astype(np.int64)
        x = np.asarray(sol.c, np.float64)
        for cut2, c, st, sign in _ends(lines, pb, pnet, pr.chains):
            if cut2 == cut:
                curve = pr.chains[c]["curve"]
                zs.append(float(np.asarray(_curves.basis(curve, [st], 0) @ x[coff[c]:coff[c + 1]]).ravel()[0]))
                gs.append(sign * float(np.asarray(_curves.basis(curve, [st], 1) @ x[coff[c]:coff[c + 1]]).ravel()[0]))
    got = (float(np.mean(zs)), float(np.mean(gs))) if zs else None
    with planner.lock:
        if len(memo) >= _TARGETS:
            memo.clear()
        memo[k] = got
    return got


def _held(planner, net, lines, spl, pb, pnet, pchains, elev, free=True):
    """[((path, s) the cut, its problem.Problem.held entry (chain, station, z, grade along the chain))] of problem pb
    posed on pnet: each cut's height and grade, the link's alone (_target), a deck's from the problems either side
    (_free_target); free=False: a deck's cut is left free (not held)."""
    out = []
    for cut, c, st, sign in _ends(lines, pb, pnet, pchains):
        if cut in spl.free:
            if not free:
                continue
            got = _free_target(planner, net, lines, spl, cut, elev)
            if got is None:
                continue
            z, g = got
        else:
            z, g = _target(planner, net, lines, spl, cut[0], cut[1], elev)
        out.append((cut, (c, st, z, sign * g)))
    return out


def _posed(planner, net, lines, spl, pb, elev, free=True):
    """(members, network, samples, problem) of problem pb (cuts.Problem of net): its members cut at its cuts
    (cuts.pieces), posed alone (steps 1 to 6), its cut ends held (_held)."""
    ms = cuts.pieces(net, pb)
    held = []
    for p, s, _e in pb.cuts:
        xy, ss = lines[p]
        held.append((np.interp(s, ss, xy[:, 0]), np.interp(s, ss, xy[:, 1])))
    pnet = network.build(ms, _linenet.Network(), None, np.asarray(held, np.float64).reshape(-1, 2))
    sm = samples.sample(pnet, layers.order(pnet))
    g = ground.smooth(sm, ground.under_decks(pnet, sm, ground.read(elev, sm)))
    pr = problem.pose(pnet, sm, laws.lay(pnet, sm, g, shore(planner, pnet, sm, g)))
    plan.laws(pnet, sm, pr)                 # (the room's one program: moves in plan, one level where none gives room, #764)
    h = _held(planner, net, lines, spl, pb, pnet, pr.chains, elev, free)
    pr.hold([e for _c, e in h])
    pr.cut_of = [c for c, _e in h]
    return ms, pnet, sm, pr


HELD_TOL_M = 0.02           # m: a cut end further than this from its target missed it (the two problems are one)
HELD_TOL_G = 0.002          # ... a grade further than this


def _solved(planner, net, lines, spl, pb, elev, memo, what, full=True):
    """(members, network, samples, problem, Solution, {the cuts it missed}) of problem pb, solved once a block (memo,
    by its key): a cut end HELD_TOL_M or HELD_TOL_G off its target missed it (it could not meet it under its laws).
    full=False: only its missed cuts are asked for (another block's problem): read from the planner's when it solved
    it, and kept for its own block when solved here."""
    k = cuts.key(net, pb)
    got = memo.get(k)
    if got is None:
        with planner.lock:
            done = planner.__dict__.setdefault("_grade3d_done", {})
            misses = planner.__dict__.setdefault("_grade3d_miss", {})
            got = done.pop(k, None) if full else None
            if got is None and not full and k in misses:
                got = (None, None, None, None, None, misses[k])
        if got is not None:
            if full:
                memo[k] = got
            return got
        ms, pnet, sm, pr = _posed(planner, net, lines, spl, pb, elev)
        sol = solve.solve(pr, what)
        x = np.asarray(sol.c, np.float64)
        coff = np.r_[0, np.cumsum([ch["curve"].n_control for ch in pr.chains])].astype(np.int64)
        miss = set()
        for cut, (c, s, zh, gh) in zip(pr.cut_of, pr.held):
            xc, curve = x[coff[c]:coff[c + 1]], pr.chains[c]["curve"]
            z = float(np.asarray(_curves.basis(curve, [s], 0) @ xc).ravel()[0])
            g = float(np.asarray(_curves.basis(curve, [s], 1) @ xc).ravel()[0])
            if abs(z - zh) > HELD_TOL_M or abs(g - gh) > HELD_TOL_G:
                miss.add(cut)
        got = memo[k] = (ms, pnet, sm, pr, sol, miss)
        with planner.lock:
            if len(misses) >= SHARED:
                misses.clear()
            misses[k] = miss
            if not full:            # (another block's own problem: kept for it, taken once, _solve_block)
                if len(done) >= SHARED_DONE:
                    done.clear()
                done[k] = got
    return got


SHARED = 65536              # problems' missed cuts a planner keeps (_solved)
SHARED_DONE = 256           # problems solved for another block a planner keeps for it


def _canon(net, spl, probs):
    """Give each problem of probs made of several of spl's (cuts.regroup) the centre of the one of them of the least
    key: its owner is that one's (_owner), whichever block merged them."""
    by_path = {}
    for o in spl.problems:
        for p, s0, s1 in o.parts:
            by_path.setdefault(p, []).append((s0, s1, o))
    for pb in probs:
        got = {}
        for p, a, b in pb.parts:
            for s0, s1, o in by_path.get(p, ()):
                if s0 >= a - 1e-6 and s1 <= b + 1e-6:
                    got[id(o)] = o
        if len(got) > 1:
            first = min(got.values(), key=lambda o: cuts.key(net, o))
            pb.xy0 = first.xy0


def _ring(probs, near, only=None):
    """The problems of probs sharing a cut (of only, where given) with one of near (not of near)."""
    ids = {id(pb) for pb in near}
    cs = {(p, s) for pb in near for p, s, _e in pb.cuts if only is None or (p, s) in only}
    return [pb for pb in probs if id(pb) not in ids and any((p, s) in cs for p, s, _e in pb.cuts)]


def _settle(planner, net, lines, spl, elev, bx, by, memo):
    """(the problems block (bx, by) owns, the cuts dropped): each problem solved; a cut either problem across it missed
    (_solved) is dropped, the two one problem (cuts.regroup), until every cut of the block's problems and of those
    across them is met. A road that can meet its cut only by leaving its ground (a railway held to its law over a
    crossing, a hump its drive law cannot take) is solved as one with the problem across (the coordinator, #791)."""
    dropped = set()
    probs = spl.problems
    what = where(planner, bx, by)
    while True:
        own = [pb for pb in probs if pb.xy0 is not None and _owner(pb) == (bx, by)]
        new = set()
        for pb in own:
            new |= _solved(planner, net, lines, spl, pb, elev, memo, what)[5]
        for pb in _ring(probs, own):
            new |= _solved(planner, net, lines, spl, pb, elev, memo, what, full=False)[5]
        new -= dropped
        if not new:
            return own, len(dropped)
        dropped |= new
        probs = cuts.regroup(net, lines, spl, dropped)
        _canon(net, spl, probs)


def _own(planner, bx, by):
    """(network, lines, its cuts.Split, the problems of block (bx, by) settled (_settle), their memo (_solved), the cuts
    dropped)."""
    c0 = np.array([bx, by], np.float64) * BLOCK_M
    c1 = c0 + BLOCK_M
    net, lines, spl, _over = _split_over(planner, c0, c1)
    if net is None:
        return None, None, None, [], {}, 0
    memo = {}
    own, dropped = _settle(planner, net, lines, spl, ground.planner_elev(planner), bx, by, memo)
    return net, lines, spl, own, memo, dropped


def shore(planner, net, sm, g):
    """(N,) bool: the samples of lines on the ground that lie by the sea (seatiles.near_sea, the sea read as the sea
    tiles read it: the planner's water, seacarve.SeaCarver.water), of those whose ground is under the sea's surface
    plus seatiles.LOW_ROAD_RAW_M (the points seatiles looks at); None where the planner reads no water."""
    water = getattr(planner, "water", None)
    if water is None or not len(sm):
        return None
    import seacarve
    import seatiles
    kind = np.array([m.kind for m in net.members], dtype=object)[sm.member]
    look = np.flatnonzero(np.isin(kind, laws.EARTH_KINDS)
                          & (np.asarray(g, np.float64) < seatiles.SEA_E + seatiles.LOW_ROAD_RAW_M))
    out = np.zeros(len(sm), bool)
    if len(look):
        out[look] = seatiles.near_sea(planner.frame, sm.xy[look], lambda la, lo: seacarve.sea_of(*water(la, lo)))
    return out


def where(planner, bx, by):
    """Block (bx, by) as a NotSolved names it: the block, its region and the place of its core's centre (lat, lon), the
    general area a player is in for the test and eval side to search (conflict, server/evals/block_conflict.py)."""
    c = (np.array([bx, by], np.float64) + 0.5) * BLOCK_M
    la, lo, _ = planner.frame.enu_to_geodetic(np.array([c[0]]), np.array([c[1]]), 0.0)
    return "block (%d, %d) of region (%d, %d) at %.5f, %.5f" % (bx, by, int(planner.region[0]), int(planner.region[1]),
                                                                float(np.ravel(la)[0]), float(np.ravel(lo)[0]))


_WHERE_RE = None


def where_of(text):
    """[(region (rx, ry), block (bx, by), (lat, lon))] of every block a text (a NotSolved, a log) names as where() does,
    each once, in order."""
    global _WHERE_RE
    import re
    if _WHERE_RE is None:
        _WHERE_RE = re.compile(r"block \((-?\d+), (-?\d+)\) of region \((-?\d+), (-?\d+)\) at (-?[\d.]+), (-?[\d.]+)")
    out = []
    for m in _WHERE_RE.finditer(text):
        got = ((int(m[3]), int(m[4])), (int(m[1]), int(m[2])), (float(m[5]), float(m[6])))
        if got not in out:
            out.append(got)
    return out


def conflict(planner, bx, by):
    """What contradicts in block (bx, by) when it has no answer (solve.conflict: each law and clearance by its place and
    its paths; [] when it has one). The test and eval side's search: it solves the block many times, minutes on a city's
    block, so no player waits for it (#210)."""
    import roads as _roads
    out = []
    with _roads.map_only():
        c0 = np.array([bx, by], np.float64) * BLOCK_M
        net, lines, spl, over = _split_over(planner, c0, c0 + BLOCK_M)
        elev = ground.planner_elev(planner)
        for pb in over:
            if pb.xy0 is not None and _owner(pb) == (bx, by):
                out += solve.conflict(_posed(planner, net, lines, spl, pb, elev)[3])
    return out


def _solve_block(planner, bx, by):
    t0 = time.perf_counter()
    c0 = np.array([bx, by], np.float64) * BLOCK_M
    c1 = c0 + BLOCK_M
    net, lines, spl, own, memo, dropped = _own(planner, bx, by)
    if not own:
        return Block((c0, c1), {}, time.perf_counter() - t0, {"members": 0})
    elev = ground.planner_elev(planner)
    every = (np.full(2, -np.inf), np.full(2, np.inf))
    prof, mv, dk = {}, {}, []
    diag = {"status": "Solved", "rows": 0, "unknowns": 0, "controls": 0, "members": 0, "samples": 0, "lp": None,
            "problems": len(own), "solved": len(memo), "dropped": dropped, "largest_s": 0.0, "held_dz": 0.0,
            "held_dg": 0.0}
    for k, pb in enumerate(own):
        t1 = time.perf_counter()
        what = "%s, problem %d of %d" % (where(planner, bx, by), k + 1, len(own))
        ms, pnet, sm, pr, sol, _miss = _solved(planner, net, lines, spl, pb, elev, memo, what)
        d = sol.diagnostics
        z = sol.z
        for fid, lst in outputs.profiles(pnet, sm, z).items():
            prof.setdefault(fid, []).extend(lst)
        for fid, lst in outputs.ceilings(pnet, sm, pr, z).items():
            prof.setdefault(fid, []).extend(lst)
        dk += decks.find(pnet, sm, pr, z, *every)
        for key, v in _moves(pnet, sm, pr, z, what).items():
            mv.setdefault(key, []).append(v)
        if d.get("status") != "Solved":
            diag["status"] = d.get("status")
        for f in ("rows", "unknowns", "controls"):
            diag[f] += int(d.get(f) or 0)
        diag["members"] += len(ms)
        diag["samples"] += len(sm)
        diag["largest_s"] = max(diag["largest_s"], round(time.perf_counter() - t1, 1))
        for f in ("held_dz", "held_dg"):
            diag[f] = max(diag[f], float(d.get(f) or 0.0))
    mv = {key: tuple(np.concatenate(c) for c in zip(*v)) for key, v in mv.items()}
    return Block((c0, c1), _segments(prof), time.perf_counter() - t0, diag, dk, mv)


def block(planner, bx, by):
    """Block (bx, by), solved once a run: the first asking thread of the first asking process solves it, the others
    wait for it and read it (the shared plan cache's blocks, plancache.block_*; a process without one: once per
    planner). A block with no answer is solved once too: its NotSolved is kept (plancache.block_none) and raised to
    every later asker."""
    from .solve import NotSolved
    with planner.lock:
        memo = planner.__dict__.setdefault("_grade3d_blocks", {})
        locks = planner.__dict__.setdefault("_grade3d_block_locks", {})
        got = memo.get((bx, by))
        if got is not None:
            return _kept(got)
        lk = locks.setdefault((bx, by), threading.RLock())
    with lk:
        with planner.lock:
            got = memo.get((bx, by))
        if got is not None:
            return _kept(got)
        import xproc
        xproc.check_cancel()    # (a block of a place a teleport left is not solved for it: given up before it is claimed)
        shared = planner.shared
        tag = None if shared is None else "%d_%d" % tuple(planner.region)
        got, mine = shared.block_claim(tag, bx, by) if shared is not None else (None, False)
        try:
            if got is None:
                import stackdump    # (a block still solving after BLOCK_SLOW_S: which one, and where it is, while it is)
                what = "3D block (%d, %d) of region %s still solving after %.0f s" % (bx, by, planner.region,
                                                                                    BLOCK_SLOW_S)
                watch = stackdump.watch(BLOCK_SLOW_S, what)
                try:
                    got = solve_block(planner, bx, by)
                except NotSolved as e:
                    log.error("grading: 3D block (%d, %d) of region %s: %s: %s", bx, by, planner.region,
                              type(e).__name__, e)
                    if mine:
                        shared.block_none(tag, bx, by, e)
                    with planner.lock:
                        if len(memo) >= KEPT:
                            memo.clear()
                        memo[(bx, by)] = e
                    raise
                except Exception as e:
                    log.error("grading: 3D block (%d, %d) of region %s: %s: %s", bx, by, planner.region,
                              type(e).__name__, e)
                    raise
                finally:
                    watch.cancel()
                dg = got.diagnostics
                log.log(logging.WARNING if got.seconds > BLOCK_SLOW_S else logging.INFO,
                        "grading: 3D solve block (%d, %d) of region %s: %.1f s, %s (%s problems of %s solved, %s cuts dropped; "
                        "the longest %s s; cut ends missed by %s m, grade %s at most; %s members, %s samples, %s rows, %d decks; %s controls, %s "
                        "unknowns)", bx, by, planner.region, got.seconds, dg.get("status"), dg.get("problems"),
                        dg.get("solved"), dg.get("dropped"), dg.get("largest_s"), dg.get("held_dz"), dg.get("held_dg"), dg.get("members"),
                        dg.get("samples"), dg.get("rows"), len(got.decks), dg.get("controls"), dg.get("unknowns"))
                if dg.get("members") and dg.get("status") != "Solved":
                    log.warning("grading: 3D block (%d, %d) of region %s: its core has no solved heights (%s)",
                                bx, by, planner.region, dg)
                if mine and not shared.block_store(tag, bx, by, got):
                    log.warning("grading: 3D block (%d, %d) of region %s not written to the shared cache: the run's "
                                "other processes solve it again", bx, by, planner.region)
        finally:
            if mine:
                shared.block_release(tag, bx, by)
        with planner.lock:
            if len(memo) >= KEPT:
                memo.clear()
            memo[(bx, by)] = got
        return _kept(got)


def _kept(got):
    """A kept block, or its kept NotSolved raised again (a new one of its message: one exception object raised from
    several threads would chain their tracebacks)."""
    from .solve import NotSolved
    if isinstance(got, NotSolved):
        raise NotSolved(str(got))
    return got


class _Segments:
    """A block's piece of one feature and mode, indexed once (z_at): its segments a (m, 2), ab, za, zb (m,), each one's
    direction, and a tree of their midpoints. A cell's every point was measured against every segment of its road's
    piece in every block it reaches: 12.8 million distances for one cell at Compiègne, 0.9 s each time a process asked,
    the far tiles' largest cost (#206). Searched within NEAR_M plus the longest half segment of their midpoints, a point
    meets only the segments that can lie within NEAR_M of it."""

    def __init__(self, a, b, za, zb):
        from scipy.spatial import cKDTree
        self.a, self.za, self.zb = a, za, zb
        self.ab = b - a
        self.L2 = np.maximum((self.ab * self.ab).sum(1), 1e-12)
        self.u = self.ab / np.sqrt(self.L2)[:, None]
        self.tree = cKDTree(0.5 * (a + b))
        self.r = NEAR_M + 0.5 * float(np.sqrt(self.L2).max())


def _segments_of(blk, key, store="prof"):
    got = blk.index.get((store,) + key)
    if got is None:
        got = blk.index.setdefault((store,) + key, _Segments(*getattr(blk, store)[key]))
    return got


def z_at(blk, fid, mode, pts, tan):
    """The height of block blk's piece of road fid's (mode) at the points pts (n, 2) whose line runs along tan (n, 2):
    its segment nearest each within NEAR_M running the same way (of those as near, the first; fid's own id first);
    NaN where none is. The road's family, as the build reads it (grading._shape_pick): a block keeps whichever copy
    one_road kept of the cells it reads, the road's lane section "<road>~lanes<a>-<b>" or the road itself, and a cell's
    region another where it reads other cells. Read by its own id alone, the A25's ground west of its viaduct at Popoli,
    solved by its block under the road's own id and asked for as its lane section, had no height in the cell, and the
    cell's plans could not be made (SolveMissing)."""
    return _value_at(blk, "prof", fid, mode, pts, tan, np.full(len(pts), np.nan))


def move_at(blk, fid, mode, pts, tan):
    """(n, 2): block blk's move in plan (Block.moves) of road fid's piece (mode) at the points pts (n, 2) whose line
    runs along tan (n, 2), read as z_at reads a height (the road's family); 0 where it moves none."""
    return _value_at(blk, "moves", fid, mode, pts, tan, np.zeros((len(pts), 2)))


def _value_at(blk, store, fid, mode, pts, tan, out):
    """z_at's reading of block blk's store ("prof": heights, "moves": moves in plan) into out, where it gives one."""
    have = getattr(blk, store)
    road = str(fid).partition("~lanes")[0]
    keys = sorted((k for k in have if k[1] == mode and str(k[0]).partition("~lanes")[0] == road),
                  key=lambda k: (k[0] != fid, str(k[0])))
    if not keys or not len(pts):
        return out
    best = np.full(len(pts), np.inf)
    for key in keys:
        v, d = _z_near(_segments_of(blk, key, store), pts, tan)
        take = d < best
        out[take], best[take] = v[take], d[take]
    return out


def _z_near(sg, pts, tan):
    """(value, d) of z_at on one piece's segments sg: per point the value (a height, or a move (2,)) on its nearest
    segment within NEAR_M running its way and that distance; NaN and inf where none is."""
    z_out, d_out = np.full((len(pts),) + sg.za.shape[1:], np.nan), np.full(len(pts), np.inf)
    near = sg.tree.query_ball_point(pts, sg.r)
    cnt = np.fromiter(map(len, near), np.int64, len(near))
    if not cnt.any():
        return z_out, d_out
    qi = np.repeat(np.arange(len(pts)), cnt)
    j = np.fromiter(itertools.chain.from_iterable(near), np.int64, int(cnt.sum()))
    q, a, ab = pts[qi], sg.a[j], sg.ab[j]
    t = np.clip(((q - a) * ab).sum(1) / sg.L2[j], 0.0, 1.0)
    d = np.hypot(*(a + t[:, None] * ab - q).T)
    ok = (np.abs((tan[qi] * sg.u[j]).sum(1)) >= DIR_COS) & (d <= NEAR_M)
    qi, j, t, d = qi[ok], j[ok], t[ok], d[ok]
    if not len(qi):
        return z_out, d_out
    order = np.lexsort((j, d, qi))
    first = order[np.r_[True, qi[order][1:] != qi[order][:-1]]]
    jj = j[first]
    tt = t[first] if sg.za.ndim == 1 else t[first][:, None]
    z_out[qi[first]] = sg.za[jj] + (sg.zb[jj] - sg.za[jj]) * tt
    d_out[qi[first]] = d[first]
    return z_out, d_out


def _tangents(xy):
    if len(xy) < 2:
        return np.zeros_like(xy)
    d = np.gradient(xy, axis=0)
    n = np.hypot(*d.T)
    return d / np.where(n > 0, n, 1.0)[:, None]


def decks_at(planner, fid, pts):
    """[(xy_a, xy_b)] of road fid's decks (decks.find) the blocks hold around the points pts (n, 2: where it crosses a
    tube), each block solved if it is not yet; each crossing's from the block whose core holds it."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if not len(pts):
        return []
    out = []
    for bx, by in blocks_for(planner, pts.min(0), pts.max(0)):
        for f, a, b in block(planner, bx, by).decks:
            if f == fid and not any(np.allclose(a, a2) and np.allclose(b, b2) for a2, b2 in out):
                out.append((a, b))
    return out


def blended(blks, fid, mode, xy):
    """(z (k,), move (k, 2)) of a road's points xy (k, 2) of feature fid and mode: each point's from the one problem
    that solved it, of the blocks blks: its piece of the same feature and mode running the same way within NEAR_M, the
    nearest (z_at's reading, _value_at); z NaN where none gives one, its move 0 where it moves none. The heights and the
    moves read alike: cell_profiles' pieces and the build's roads layer (grading's plan hook) put a road's every point in
    one place."""
    xy = np.asarray(xy, np.float64)
    tan = _tangents(xy)
    z, v = np.full(len(xy), np.nan), np.zeros((len(xy), 2))
    if not len(xy):
        return z, v
    best = np.full(len(xy), np.inf)
    road = str(fid).partition("~lanes")[0]
    for blk in blks:
        keys = sorted((k for k in blk.prof if k[1] == mode and str(k[0]).partition("~lanes")[0] == road),
                      key=lambda k: (k[0] != fid, str(k[0])))
        for key in keys:
            zb, d = _z_near(_segments_of(blk, key), xy, tan)
            take = d < best
            if not take.any():
                continue
            z[take], best[take] = zb[take], d[take]
            v[take] = move_at(blk, fid, mode, xy[take], tan[take]) if blk.moves else 0.0
    return z, v


_FOR = 256                  # boxes whose blocks a planner keeps (blocks_for)


def blocks_for(planner, lo, hi):
    """[(bx, by)] of the blocks holding the problems over the box lo..hi (their owners: _owner), each box's once a
    planner."""
    k = tuple(np.round(np.r_[np.asarray(lo, np.float64), np.asarray(hi, np.float64)], 1).tolist())
    with planner.lock:
        memo = planner.__dict__.setdefault("_grade3d_for", {})
        got = memo.get(k)
    if got is None:
        import roads as _roads
        with _roads.map_only():
            _net, _lines, spl, over = _split_over(planner, lo, hi)
        # (and the owners of those across their cuts: a problem merged with one over the box may be theirs, _canon)
        got = sorted({_owner(pb) for pb in over + ([] if spl is None else _ring(spl.problems, over))
                      if pb.xy0 is not None})
        with planner.lock:
            if len(memo) >= _FOR:
                memo.clear()
            memo[k] = got
    return got


def cell_box(planner, home):
    """(lo, hi) of map cell home in the planner's frame."""
    import mapcells
    w, s, e, n = (home if isinstance(home, mapcells.CellKey) else mapcells.parse(str(home))).bounds()
    x, y, _ = planner.frame.geodetic_to_enu(np.array([s, s, n, n], np.float64), np.array([w, e, w, e], np.float64), 0.0)
    xy = np.stack([np.asarray(x, np.float64), np.asarray(y, np.float64)], axis=1)
    return xy.min(0), xy.max(0)


DECK_ON_LINE_M = 3.0        # m: a deck's end lies on its road's line (decks.find puts it there); farther, the line's end


def _span_arcs(xy, spans):
    """(s (k,), [(lo, hi)]): the arc length of a road's line xy (k, 2) at each point, and of each deck of spans [(xy_a,
    xy_b)] (decks.find's ends) the arcs along the line between its two ends' places on it. An end off the line (the
    line cut short of it) is the line's end that way; both off it, the deck is not on this line."""
    xy = np.asarray(xy, np.float64)
    if len(xy) < 2:
        return np.zeros(len(xy)), []
    d = np.diff(xy, axis=0)
    L = np.hypot(d[:, 0], d[:, 1])
    s = np.r_[0.0, np.cumsum(L)]
    out = []
    for a, b in spans or ():
        at = []
        for q in (a, b):
            w = np.asarray(q, np.float64) - xy[:-1]
            t = np.clip((w * d).sum(1) / np.maximum(L * L, 1e-12), 0.0, 1.0)
            gap = np.hypot(*(w - t[:, None] * d).T)
            j = int(np.argmin(gap))
            at.append((float(s[j] + t[j] * L[j]), float(gap[j])))
        if min(at[0][1], at[1][1]) > DECK_ON_LINE_M:
            continue
        lo, hi = sorted((at[0][0], at[1][0]))
        if hi - lo > 0.0:
            out.append((lo, hi))
    return s, out


def _on_decks(xy, spans):
    """(k,) bool: the points of a road's line xy (k, 2) on one of its decks spans [(xy_a, xy_b)] (decks.find's ends):
    between the two ends' places along the line (_span_arcs)."""
    s, arcs = _span_arcs(xy, spans)
    on = np.zeros(len(s), bool)
    for lo, hi in arcs:
        on |= (s >= lo) & (s <= hi)
    return on


def deck_lines(xy, z, spans):
    """[(xy (k, 2), z (k,))] of the decks spans [(xy_a, xy_b)] (decks.find's ends) along a road's line xy (k, 2) with
    its heights z (k,): each from its one end to its other (_span_arcs: their places on the line, interpolated with
    their heights), the line's own points between. The deck as the build draws it (grading's _solved_decks: the same
    ends), not the line's points on it alone: those start up to a step inside its ends, and the ground there was held
    to nothing (Porte Maillot's lid deck 3f87a954 began 3.8 m after the road it comes off ended, that road's ground
    over the deck there, #439)."""
    xy = np.asarray(xy, np.float64)
    z = np.asarray(z, np.float64)
    s, arcs = _span_arcs(xy, spans)
    out = []
    for lo, hi in arcs:
        ss = np.r_[lo, s[(s > lo) & (s < hi)], hi]
        out.append((np.c_[np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])], np.interp(ss, s, z)))
    return out
    d = np.diff(xy, axis=0)
    L = np.hypot(d[:, 0], d[:, 1])
    s = np.r_[0.0, np.cumsum(L)]
    for a, b in spans:
        at = []
        for q in (a, b):
            w = np.asarray(q, np.float64) - xy[:-1]
            t = np.clip((w * d).sum(1) / np.maximum(L * L, 1e-12), 0.0, 1.0)
            gap = np.hypot(*(w - t[:, None] * d).T)
            j = int(np.argmin(gap))
            at.append((float(s[j] + t[j] * L[j]), float(gap[j])))
        if min(at[0][1], at[1][1]) > DECK_ON_LINE_M:
            continue
        lo, hi = sorted((at[0][0], at[1][0]))
        if hi - lo > 0.0:
            on |= (s >= lo) & (s <= hi)
    return on


def cell_profiles(planner, home):
    """{fid: [(xy, z, mode, narrow[, deck, on])]} of map cell home: its members' pieces, their heights the blocks'
    blended, and what the band on its left and right is narrowed by there (shoulders.narrowing); a road on the ground the
    blocks make a deck of also what that deck's is (deck (k, 2): its deck's points', each other point its nearest's along
    the piece), its narrow then the road's on the ground all along, and which of its points are on the deck (on (k,)
    bool, _on_decks of the blocks' decks: the one answer to where the solve made a deck of it). The members as the solve has them, the
    map's own ranges (a deck the solve made is still its road's "set" piece: grading's deck heights read it there)."""
    import roads as _roads
    lo, hi = cell_box(planner, home)
    with _roads.map_only():
        ms = members_in(planner, lo - CELL_PAD_M, hi + CELL_PAD_M)
    if not ms:
        return {}
    net = network.build(ms, _linenet.Network())
    sm = samples.sample(net)
    pcs = outputs.pieces_on_paths(net, sm, np.zeros(len(sm)))
    if not pcs:
        return {}
    allxy = np.concatenate([xy for _i, xy, _z, _p, _s in pcs])
    need = blocks_for(planner, allxy.min(0), allxy.max(0))
    # (one after another: a block is many small problems, Python's work, and its neighbours share its read and its
    # problems, _split_over, _solved)
    got = {k: block(planner, *k) for k in need}
    solved, moved = [], []
    for i, xy, _z, p, ss in pcs:
        m = net.members[i]
        z, v = blended(got.values(), outputs.fid_of(m), outputs.MODE[m.kind], xy)
        ok = np.isfinite(z)
        if ok.any() and not ok.all():   # (a point no block gave a height: its piece's neighbours', along it)
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
            z = np.interp(s, s[ok], z[ok])
        solved.append((i, xy, z, p, ss))
        moved.append((i, xy + v, z, p, ss))
    # (step 10: what each side's band is narrowed by, at the heights: the shoulders that fit, #161; a road's points
    # the blocks make a deck of over a tube, step 8, are that deck there. Each road where the blocks put it in plan,
    # step 11: the band and the wall between two roads pushed apart fit outside both, #319)
    spans = [(f, a, b) for blk in got.values() for f, a, b in blk.decks]
    lids = [_on_decks(xy, [(a, b) for f, a, b in spans if f == outputs.fid_of(net.members[i])])
            if net.members[i].kind == "ground" else np.zeros(len(xy), bool) for i, xy, _z, _p, _s in solved]
    solved = moved
    fitted = shoulders.narrowing(net, solved, lids)
    # (such a road is built twice at its deck's ends: the deck, and the road on the ground that leads onto it, its
    # abutment's. Each reads its own there, never the two blended along the line: the deck its deck's all along it,
    # the road on the ground what it is fitted as on the ground at the deck's points too. Blended, the deck's ends
    # tapered to the road's wall, and the road's asphalt at the abutment went 0.5 m out onto the trench's wall: Paris,
    # Rue du General Anselin over Voie AX, a 7.3 m step under its left wheels)
    grounded = shoulders.narrowing(net, solved) if any(v.any() for v in lids) else fitted
    prof = {}
    for n, ((i, xy, z, _p, s), (left, right)) in enumerate(zip(solved, fitted)):
        if not np.isfinite(z).any():
            continue
        m = net.members[i]
        narrow = np.stack([left, right], axis=1)
        item = (xy, z, outputs.MODE[m.kind], narrow)
        if lids[n].any():
            on = np.flatnonzero(lids[n])
            s = np.asarray(s, np.float64)
            near = on[np.abs(s[:, None] - s[on][None]).argmin(1)]
            item = (xy, z, outputs.MODE[m.kind], np.where(lids[n][:, None], np.stack(grounded[n], axis=1), narrow),
                    narrow[near], lids[n].copy())
        prof.setdefault(outputs.fid_of(m), []).append(item)
    for fid in sorted({outputs.fid_of(net.members[i]) for i, *_r in solved if net.members[i].kind == "tunnel"}):
        if fid in prof:         # (its ceiling and the tracks it carries, outputs.ceilings: none where no block has one)
            for mode in ("ceil", "carry"):
                prof[fid].extend(_ceilings_held(got, fid, mode))
    return prof


def _ceilings_held(got, fid, mode="ceil"):
    """[(xy (2, 2), z (2,), mode, narrow)] of tunnel fid's ceiling (outputs.ceilings' mode "ceil", or "carry"): each
    block's segments as it has them (a tunnel is one problem's: one block has them). Never resampled at other points: a run of the ceiling read at
    the cell's points and again at the tube's lost its ends at each, and the footprint of a track at a run's end with
    them (#269)."""
    out = []
    for blk in got.values():
        seg = blk.prof.get((fid, mode))
        if seg is None:
            continue
        a, b, za, zb = seg
        for k in range(len(a)):
            out.append((np.stack([a[k], b[k]]), np.array([za[k], zb[k]]), mode, np.zeros((2, 2))))
    return out
