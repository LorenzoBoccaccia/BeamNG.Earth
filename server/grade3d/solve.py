"""Step 7 of the 3D solve: the heights of every sample, the least earthwork that holds every join, clearance and law.

    solve(problem) -> Solution        the whole problem, one linear program
    blocks(problem, samples) -> [Block]     the area cut into square cores, each with what lies within RAMP_M and
                                      MARGIN_M round it (its paths' runs there, the couplings of two samples there)
    solve_blocks(problem, samples) -> Solution   each block solved, the answers blended across RAMP_M either side of each
                                      core's edge (weights summing to 1: a join's or a clearance's two samples, at one
                                      place, take one blend of two answers that each hold it)
    measure(problem, z) -> dict       what the answer did: the earthwork, moves off the terrain, grades and curves past
                                      the laws, the clearances short, the joins' gaps

The earthwork is linear in depth: a sample's |z - t| times its w (laws: length x width x speed^2), so a conflict goes
whole to where it costs least, not shared out as a squared pull shares it. Known and never bent: the joins (one
height), the clearances (the upper over the lower by its need at least), each path's grade (per segment, laws.glim),
vertical curve (its change of grade between two segments at most their mean length over R), a major road's drive
law as the drivability measure reads it (chords: every chord of the line straight between its samples) and the
junctions' ground (two roads' overlapping carriageways one pavement, leaning JUNCTION_GRADE at most between their
lines: problem.shared, "lean"). Among answers
of one earthwork, the one whose grades change least (TIE of the median sample's cost per m of path and unit of grade change).
Among those, a free piece (_free: paths the map's joins hold together, all decks and tunnels, which cost no
earthwork) sits with its mean height nearest its ground's (TIE_FREE per m): nothing else puts it at a height, and
HiGHS gave such a tunnel whatever vertex it reached (a street mapped as a tunnel under a deck, joined to nothing:
5.2 m, an open trench under the 8 m marsh, then 0.0 m, 8 m down in a tube, with four more rows elsewhere; the user
agreed, #155). A thousandth of TIE: it moves the piece whole rather than bend it.

One answer per problem, by rule, not by HiGHS's path (#373). The least cost is reached by many answers (a deck's
curvature anywhere along it, a junction's lean either way): the same Maillot block with its rows in another order
moved primary_link bridge ea7bf85b 0.10-0.17 m and other samples up to 0.95 m at one cost, and an unrelated join 70 m
off moved it as far; the set of least-cost answers was 4.4 m wide at Maillot, 135 m at Nanpu. So a second program
takes, among every least-cost answer (_least), the one of least drive-law load: per curve sample its metres of path
times u^2, u its grade change's share of its curve law (a major road's law is laws.drive_radius: u is drivability's
lift_g over laws.DRIVE_LIFT_G), u^2 as its chord over LOAD_BANDS equal bands (a linear program: the curvature spread
along the road, not piled at its law as a vertex piles it). Among those, the one nearest its ground (GROUND_TIE per m
of path and m off its terrain, every sample, a deck's and a tunnel's too). What that leaves free was 0 at Maillot,
at most 1.8 cm at Nanpu; an unrelated join's change moved no sample over 50 m from it more than 4 mm (plain: 0.8 m).
A tunnel's terrain is the hill over it, not its ground: its samples are nearest instead to its own profile, the curve
between its ends that meets their grades there (_tube_line; the user, #412: "a curve between the two ends having the
same grade as the end at the junction point and then curved between the ends to meet these grades at the calculated
junction points"). Nearest the hill, a 600 m tube under a 12 m hill went 11.3 -> 16.5 -> 11.3 m, up to the clearance
of the road over it, every road over a tube on its lid (#451). Past its last junction, where the map stops in the
rock, it runs level from that junction (c84f6867 on #451). Its clearance under the roads over it stays a law.

With no answer the problem contradicts itself and nothing is made of it (NotSolved, naming where it is: the block, its
region and its place, #210). What contradicts is searched on the test and eval side, never where a player waits for
the ground (conflict: an irreducible set of its laws and clearances that cannot hold together with the joins, each by
its place and its paths, for the map's data there to be read; server/evals/block_conflict.py, the eval's and
drivability's failures). The search solves the problem again and again: a Boston block's ground waited 4 min for it,
its neighbour's whole solve took 30 s (#206).

    conflict(problem[, block]) -> [str]   the contradiction of a problem (or of one of its blocks) with no answer"""
from concurrent.futures import Future
from dataclasses import dataclass, field
import os
import queue
import threading
import time

from types import SimpleNamespace

import highspy
import numpy as np
import scipy.sparse as sp

TIE = 1.0e-3                # of the median sample's cost: per m of path and unit of grade change
TIE_FREE = 1.0e-6           # of the median sample's cost: per m a free piece's mean height lies off its ground's (_free)
LOAD_BANDS = 4              # equal bands of the share of its curve law a sample's grade change uses (_rule's load)
GROUND_TIE = 1.0e-3         # per m of path and m off its terrain, of the load's unit (_rule)
RULE_GAP = 1.0e-7           # of the least cost: an answer costing at most this share more is of least cost (_least). HiGHS
                            # reaches the least cost to its tolerances, 1e-7 its default: nearer, the least-cost answer it
                            # gave would not hold itself
HIGHS_THREADS = max(2, min(8, (os.cpu_count() or 2) // 2))     # threads the process's HiGHS solves run on

# HiGHS keeps a task executor per thread that calls it, with worker threads of its own, torn down when that thread
# ends. On Windows the thread then never ends: its join waits for ever (scipy 1.17.1, 2026-11-27: a thread that ran one
# linprog and returned hung its join in PyThread_join_thread; Popoli's plans waited on a pool's shutdown for 30 min, no
# road in the game). So every solve of the process runs on HIGHS_THREADS threads of its own that live as long as it does
# (daemon threads, never joined), whatever thread asks.
_HIGHS_Q = queue.Queue()
_HIGHS_LOCK = threading.Lock()
_HIGHS_RUNNING = []

# (HiGHS's model status as the solve reads it: 0 an answer, 1 a limit reached, 2 no answer, 3 unbounded, 4 the solver
# failed; scipy's linprog's numbers, which the solve read before #562)
_STATUS = {highspy.HighsModelStatus.kOptimal: 0, highspy.HighsModelStatus.kTimeLimit: 1,
           highspy.HighsModelStatus.kIterationLimit: 1, highspy.HighsModelStatus.kInfeasible: 2,
           highspy.HighsModelStatus.kModelError: 2, highspy.HighsModelStatus.kUnbounded: 3}


def _highs_worker():
    while True:
        fut, job, queued = _HIGHS_Q.get()
        if not fut.set_running_or_notify_cancel():
            continue
        try:
            fut.set_result(job(time.perf_counter() - queued))
        except BaseException as e:      # (the caller's to raise)
            fut.set_exception(e)


def _model(c, A_ub, b_ub, A_eq, b_eq, bounds):
    """A highspy.Highs of the program min c x, A_ub x <= b_ub, A_eq x = b_eq, bounds one (lo, hi) per column (None:
    unbounded; no bounds: (0, None) each), its rows A_ub's then A_eq's. HiGHS's options are its defaults (presolve, the
    dual simplex, its tolerances), its log off."""
    c = np.asarray(c, np.float64)
    m = len(c)
    ub = sp.csr_matrix((0, m)) if A_ub is None else sp.csr_matrix(A_ub)
    eq = sp.csr_matrix((0, m)) if A_eq is None else sp.csr_matrix(A_eq)
    bu = np.zeros(0) if A_ub is None else np.asarray(b_ub, np.float64)
    be = np.zeros(0) if A_eq is None else np.asarray(b_eq, np.float64)
    pairs = [(0.0, None)] * m if bounds is None else list(bounds)
    if len(pairs) != m or ub.shape[1] != m or eq.shape[1] != m or len(bu) != ub.shape[0] or len(be) != eq.shape[0]:
        raise ValueError("grade3d.solve: a program's sizes disagree: %d costs, rows %s and %s, %d bounds" % (
            m, ub.shape, eq.shape, len(pairs)))
    A = sp.vstack([ub, eq], format="csc")
    A.sort_indices()
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = m, A.shape[0]
    lp.col_cost_ = c
    lp.col_lower_ = np.array([-np.inf if lo is None else float(lo) for lo, _hi in pairs], np.float64)
    lp.col_upper_ = np.array([np.inf if hi is None else float(hi) for _lo, hi in pairs], np.float64)
    lp.row_lower_ = np.r_[np.full(len(bu), -np.inf), be]
    lp.row_upper_ = np.r_[bu, be]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = m, A.shape[0]
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.passModel(lp)
    return h


def _run(h, n_ub, queued_s):
    """h run (from its basis, when it has one): {x, fun, status (_STATUS), message, nit, ineqlin.marginals,
    eqlin.marginals (each row's price, A_ub's rows then A_eq's), queued_s, wall_s, cpu_s (this thread's)}."""
    t0, c0 = time.perf_counter(), time.thread_time()
    h.run()
    wall, cpu = time.perf_counter() - t0, time.thread_time() - c0
    st, info = h.getModelStatus(), h.getInfo()
    out = SimpleNamespace(x=None, fun=None, status=_STATUS.get(st, 4), message=h.modelStatusToString(st),
                          nit=int(info.simplex_iteration_count or info.ipm_iteration_count),
                          ineqlin=SimpleNamespace(marginals=None), eqlin=SimpleNamespace(marginals=None),
                          queued_s=queued_s, wall_s=wall, cpu_s=cpu)
    if out.status == 0:
        sol = h.getSolution()
        dual = np.asarray(sol.row_dual, np.float64)
        out.x, out.fun = np.asarray(sol.col_value, np.float64), float(info.objective_function_value)
        out.ineqlin.marginals, out.eqlin.marginals = dual[:n_ub], dual[n_ub:]
    return out


def highs(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, then=None):
    """The program (_model) solved by HiGHS (highspy) on one of the process's HiGHS threads, waited for (_run's result).
    then: None, or a function of the answer giving (cost, rows, lo, hi): the same model with those costs (every
    column's) and those rows' bounds (indices among A_ub's rows then A_eq's), re-solved from the answer's basis (a warm
    start: the same answer as solved afresh, in a few iterations; the first solve then without presolve, its basis the
    model's own). The result is then the second solve's, the first's as
    its .first; with no first answer, the first's alone. Every program of grade3d is solved here, the one door to HiGHS
    (evals/solve_check.py keeps its answers)."""
    n_ub = 0 if A_ub is None else A_ub.shape[0]

    def job(queued_s):
        h = _model(c, A_ub, b_ub, A_eq, b_eq, bounds)
        if then is not None:
            # (a model to be re-solved is solved first without presolve, so the basis it starts from is the model's own
            # simplex basis. A presolved answer's basis is rebuilt by postsolve: re-solved from it, Boston's Bowker's
            # block (0, -1) of region (309, 378) failed its factorization ("Not Set") and Maillot's (0, -1) of region
            # (518, 352) ended "Unknown", a primal-dual error of 1e-5; first solved without presolve, both solve in 2 to
            # 3 s, against 53 and 35 s for the rule's program solved afresh, #562)
            h.setOptionValue("presolve", "off")
        first = _run(h, n_ub, queued_s)
        if then is None or first.status != 0:
            return first
        cost, rows, lo, hi = then(first)
        cost = np.asarray(cost, np.float64)
        basis = h.getBasis()
        h.changeColsCost(len(cost), np.arange(len(cost), dtype=np.int32), cost)
        for r, a, z in zip(np.asarray(rows, np.int64).tolist(), np.asarray(lo, np.float64).tolist(),
                           np.asarray(hi, np.float64).tolist()):
            h.changeRowBounds(r, a, z)      # (highspy 1.12 changes a set of rows' bounds one row at a time)
        h.clearSolver()
        h.setBasis(basis)
        out = _run(h, n_ub, 0.0)
        out.first = first
        return out
    with _HIGHS_LOCK:
        while len(_HIGHS_RUNNING) < HIGHS_THREADS:
            t = threading.Thread(target=_highs_worker, daemon=True, name="highs_%d" % len(_HIGHS_RUNNING))
            t.start()
            _HIGHS_RUNNING.append(t)
    fut = Future()
    _HIGHS_Q.put((fut, job, time.perf_counter()))
    return fut.result()


@dataclass
class Solution:
    """z (N,): every sample's height, path after path (samples.off); seconds; diagnostics."""
    z: np.ndarray
    seconds: float
    diagnostics: dict = field(default_factory=dict)


class NotSolved(RuntimeError):
    """The problem has no answer (its laws and clearances contradict each other with its joins) or the solver ended
    without one: no heights are made of it (there is no fallback)."""


def _flat(chains, couplings):
    """(off (P + 1,), flat index of each coupling's two samples (C, 2))."""
    off = np.r_[0, np.cumsum([len(c["t"]) for c in chains])].astype(np.int64)
    ab = np.array([(off[c[0]] + c[1] % (off[c[0] + 1] - off[c[0]]), off[c[2]] + c[3] % (off[c[2] + 1] - off[c[2]]))
                   for c in couplings], np.int64).reshape(-1, 2)
    return off, ab


class _Rows:
    """The rows of A x <= b, by group (a law of one path, one crossing's clearances, the earthwork's)."""

    def __init__(self):
        self.r, self.c, self.v, self.b, self.g = [], [], [], [], []
        self.n = 0

    def add(self, cols, vals, b, group):
        """Rows k of len(b): sum over j of vals[j][k] x[cols[j][k]] <= b[k]."""
        b = np.asarray(b, np.float64)
        k = self.n + np.arange(len(b))
        for cj, vj in zip(cols, vals):
            self.r.append(k)
            self.c.append(np.asarray(cj, np.int64))
            self.v.append(np.broadcast_to(np.asarray(vj, np.float64), k.shape))
        self.b.append(b)
        self.g += group if isinstance(group, list) else [group] * len(b)
        self.n += len(b)

    def matrix(self, ncol):
        if not self.n:
            return sp.csr_matrix((0, ncol)), np.zeros(0)
        return (sp.csr_matrix((np.concatenate(self.v), (np.concatenate(self.r), np.concatenate(self.c))),
                              shape=(self.n, ncol)), np.concatenate(self.b))


def chords(c):
    """The drive law's rows of chain c (laws.Laws.drive): (cols (k, 6) its own sample indices, coef (k, 6), bound (k,)):
    |sum of coef x z at cols| <= bound, z(s - C) - 2 z(s) + z(s + C) read on the line straight between its samples, at
    most C^2 / the drive radius where s lies (C: laws.DRIVE_CHORD_M), at every point s the measure can take: the line's
    second difference over the chord is straight in s between the samples and the samples' places C either side of
    them, so those points (all three chords inside the chain) hold every other. The radius where s lies: its segment's
    two samples', the stricter (a segment across a joint of two members, either's, as laws.glim's grade). No row where
    neither has one (0). Read at the samples alone, as a change of grade at most the step over the radius, a city's
    50 km/h primary (its own curve gentler than its drive radius) was held to the drive radius at each 4 m sample and
    measured up to 7 x 4 / 25 = 1.12 times the limit on the line between them: Vienna's Suedtiroler Platz, 0.216 g
    (#321)."""
    from . import laws as _laws
    drive = np.asarray(c.get("drive", ()), np.float64)
    n = len(c["t"])
    none = np.zeros((0, 6), np.int64), np.zeros((0, 6)), np.zeros(0)
    if n < 2 or not (drive > 0).any():
        return none
    C = _laws.DRIVE_CHORD_M
    s = np.r_[0.0, np.cumsum(np.asarray(c["ds"], np.float64))]
    t = np.unique((s[:, None] + np.array([-C, 0.0, C])[None, :]).ravel())
    t = t[(t - C >= -1e-9) & (t + C <= s[-1] + 1e-9)]
    if not len(t):
        return none
    u = np.stack([t - C, t, t + C], axis=1)                         # (k, 3) the chord's three points
    j = np.clip(np.searchsorted(s, u, side="right") - 1, 0, n - 2)
    f = np.clip((u - s[j]) / np.maximum(s[j + 1] - s[j], 1e-9), 0.0, 1.0)
    rad = np.maximum(drive[j[:, 1]], drive[j[:, 1] + 1])
    on = rad > 0
    if not on.any():
        return none
    j, f, rad = j[on], f[on], rad[on]
    w = np.array([1.0, -2.0, 1.0])[None, :]
    cols = np.stack([j[:, 0], j[:, 0] + 1, j[:, 1], j[:, 1] + 1, j[:, 2], j[:, 2] + 1], axis=1)
    coef = np.stack([(1 - f[:, 0]) * w[:, 0], f[:, 0] * w[:, 0], (1 - f[:, 1]) * w[:, 1], f[:, 1] * w[:, 1],
                     (1 - f[:, 2]) * w[:, 2], f[:, 2] * w[:, 2]], axis=1)
    return cols, coef, C * C / rad


GOES_ON_DEG = 35.0      # a path's end joined end to end to another's this near straight on: the road goes on (grading's
                        # CONT_TURN_DEG, one road planned in pieces)


def through(chains, couplings, off):
    """The drive law's rows across a join: [(path, flat cols (k, 6), coef (k, 6), bound (k,))], chords() of the paths'
    lines run on through their joint where a path's end is joined to another's end ("eq") and the road goes on: one
    OSM way (chains' "way"), which the measure reads whole whatever its turns, or another going on straight (a turn of
    GOES_ON_DEG at most). Each chord has a point on either side of the joint, read on through as many such joints as
    it reaches (a short piece between two). Suedtiroler Platz's primary deck turns 67 degrees inside its way at that
    node: two paths, a 0.2 m step at their joint. The measure reads a deck or a tunnel on into the one it
    joins, as a car drives it (drivability._lead): held along each path alone, Vienna's Suedtiroler Platz bent its
    four decks' 0.84 g at the node where they meet, a 9 m piece between two of their joints."""
    from . import laws as _laws
    C = _laws.DRIVE_CHORD_M

    def ends(p):
        n = len(chains[p]["t"])
        return n, np.r_[0.0, np.cumsum(np.asarray(chains[p]["ds"], np.float64))]

    def heading(p, e):
        # (unit direction into path p from its end e (0: start, 1: end), over up to 2 C)
        n, s = ends(p)
        xy = np.asarray(chains[p]["xy"], np.float64)
        k = np.flatnonzero(np.abs(s - (s[0] if e == 0 else s[-1])) <= 2.0 * C)
        j = k[-1] if e == 0 else k[0]
        v = xy[j] - xy[0 if e == 0 else n - 1]
        return v / max(float(np.hypot(*v)), 1e-9)

    cos = float(np.cos(np.radians(GOES_ON_DEG)))
    link, joints = {}, []
    for c in couplings:
        if c[4] != "eq":
            continue
        pa, ia, pb, ib = c[:4]
        na, nb = len(chains[pa]["t"]), len(chains[pb]["t"])
        if pa == pb or na < 2 or nb < 2:
            continue
        ia, ib = ia % na, ib % nb
        if ia not in (0, na - 1) or ib not in (0, nb - 1):
            continue
        ea, eb = int(ia == na - 1), int(ib == nb - 1)
        same = "way" in chains[pa] and "way" in chains[pb] and chains[pa]["way"][ia] == chains[pb]["way"][ib]
        if not same and float(np.dot(heading(pa, ea), heading(pb, eb))) > -cos:
            continue                                                    # (a turn into another road: not going on)
        if (pa, ea) in link or (pb, eb) in link:
            continue
        link[(pa, ea)], link[(pb, eb)] = (pb, eb), (pa, ea)
        joints.append(((pa, ea), (pb, eb)))

    def run(p, e, reach):
        # (flat indices and arc lengths walking away from path p's end e, on through further joints, reach m)
        idx, ss, at, seen = [], [], 0.0, set()
        while (p, e) not in seen:
            seen.add((p, e))
            n, s = ends(p)
            k = np.arange(n) if e == 0 else np.arange(n)[::-1]
            d = np.abs(s[k] - s[k[0]])
            take = k[1:] if idx else k                                  # (a joint's sample once)
            dd = d[1:] if idx else d
            idx.append(off[p] + take)
            ss.append(at + dd)
            at += float(d[-1])
            if at >= reach or (p, 1 - e) not in link:
                break
            p, e = link[(p, 1 - e)]
        return np.concatenate(idx), np.concatenate(ss)

    flat_drive = np.concatenate([np.asarray(c.get("drive", np.zeros(len(c["t"]))), np.float64) for c in chains])
    out = []
    for (pa, ea), (pb, eb) in joints:
        reach = 2.0 * C + max(float(np.max(chains[pa]["ds"])), float(np.max(chains[pb]["ds"])))
        fa, sa = run(pa, ea, reach)
        fb, sb = run(pb, eb, reach)
        keep_a, keep_b = sa <= reach + 1e-9, sb <= reach + 1e-9
        fa, sa, fb, sb = fa[keep_a][::-1], -sa[keep_a][::-1], fb[keep_b][1:], sb[keep_b][1:]
        flat, s = np.r_[fa, fb], np.r_[sa, sb]
        if len(s) < 3:
            continue
        cols, coef, bound = chords({"t": s, "ds": np.maximum(np.diff(s), 1e-3), "drive": flat_drive[flat]})
        if not len(bound):
            continue
        across = (s[cols[:, 0]] < -1e-9) & (s[cols[:, 5]] > 1e-9)      # (a chord with a point on either side)
        if across.any():
            out.append((pa, flat[cols[across]], coef[across], bound[across]))
    return out


def program(chains, couplings, why):
    """The linear program of the chains and couplings: (c, A_ub, b_ub, A_eq, b_eq, bounds, groups, n, lay), x = [z (n),
    p, q (m each: z - t = p - q at the samples that cost, the earthwork's p + q), vp, vq (k each: the grade change at
    each curve's sample vp - vq, its |change| vp + vq), f (a free piece's |mean height - its ground's|)]; groups one
    per A_ub row; lay {t, sl
    (each sample's terrain and metres of path), vp, vq (the first column of each), ell, R (each curve sample's mean
    segment length and radius)}: what the rule's second program reads (_rule). Each |.| of a sample is two parts of
    one equality row, not a column over two rows: the dual simplex's basis is a row each, and Yokohama's block of 4,142
    members took 25.4 s on 330,912 rows with them as two rows each, 3.3 s on 126,816 and 85,281 equalities as parts
    (#216). The same cost: the least sum of two parts is the |.|."""
    off, ab = _flat(chains, couplings)
    n = int(off[-1])
    t = np.concatenate([np.asarray(c["t"], np.float64) for c in chains]) if chains else np.zeros(0)
    w = np.concatenate([np.asarray(c["w"], np.float64) for c in chains]) if chains else np.zeros(0)
    cost = np.flatnonzero(w > 0)
    m = len(cost)
    # (the curves' samples: every inner sample of a path whose member has a vertical curve, at its member's radius)
    mid, a_ds, b_ds, rad, p_of = [], [], [], [], []
    for p, c in enumerate(chains):
        k = len(c["t"])
        if k < 3:
            continue
        r = np.asarray(c["R"], np.float64)[1:-1]
        on = np.flatnonzero(r > 0)
        if not len(on):
            continue
        ds = np.asarray(c["ds"], np.float64)
        mid.append(off[p] + 1 + on)
        a_ds.append(ds[:-1][on])
        b_ds.append(ds[1:][on])
        rad.append(r[on])
        p_of.append(np.full(len(on), p))
    mid = np.concatenate(mid) if mid else np.zeros(0, np.int64)
    a_ds = np.concatenate(a_ds) if a_ds else np.zeros(0)
    b_ds = np.concatenate(b_ds) if b_ds else np.zeros(0)
    rad = np.concatenate(rad) if rad else np.zeros(0)
    p_of = np.concatenate(p_of) if p_of else np.zeros(0, np.int64)
    kv = len(mid)
    free = _free(couplings, off, ab, n, w)
    P0, Q0 = n, n + m
    VP0, VQ0 = n + 2 * m, n + 2 * m + kv
    F0 = n + 2 * m + 2 * kv
    eq = [k for k, c in enumerate(couplings) if c[4] == "eq"]
    ge = [k for k, c in enumerate(couplings) if c[4] == "ge"]
    lean = [k for k, c in enumerate(couplings) if c[4] == "lean"]
    within = [k for k, c in enumerate(couplings) if c[4] == "within"]
    ncol = F0 + len(free)
    rows, eqs = _Rows(), _Rows()
    if eq:
        e = np.asarray(eq)
        eqs.add([ab[e, 0], ab[e, 1]], [1.0, -1.0], [float(couplings[k][5]) for k in eq], ("join",))
    for j, idx in enumerate(free):
        # (|its mean height - its ground's mean| <= its column: the free piece sits where its ground is)
        k = len(idx)
        cols = [np.array([i]) for i in idx] + [np.array([F0 + j])]
        mean_t = float(t[idx].mean())
        rows.add(cols, [np.array([1.0 / k])] * k + [np.array([-1.0])], [mean_t], ("earth",))
        rows.add(cols, [np.array([-1.0 / k])] * k + [np.array([-1.0])], [-mean_t], ("earth",))
    eqs.add([cost, P0 + np.arange(m), Q0 + np.arange(m)], [1.0, -1.0, 1.0], t[cost], ("earth",))   # z - p + q = t
    for p, c in enumerate(chains):
        k = len(c["t"])
        if k < 2:
            continue
        i = off[p] + np.arange(k - 1)
        lim = np.asarray(c["glim"], np.float64) * np.asarray(c["ds"], np.float64)
        rows.add([i + 1, i], [1.0, -1.0], lim, ("grade", p))
        rows.add([i + 1, i], [-1.0, 1.0], lim, ("grade", p))
    if kv:
        # (grade after - grade before: (z+ - z) / b - (z - z-) / a = vp - vq; |it| = vp + vq at most (a + b) / 2 / R)
        ca, cb = 1.0 / a_ds, 1.0 / b_ds
        VP, VQ = VP0 + np.arange(kv), VQ0 + np.arange(kv)
        eqs.add([mid - 1, mid, mid + 1, VP, VQ], [ca, -(ca + cb), cb, -1.0, 1.0], np.zeros(kv), ("earth",))
        rows.add([VP, VQ], [1.0, 1.0], (a_ds + b_ds) / 2.0 / rad, [("curve", int(p)) for p in p_of])
    for p, c in enumerate(chains):
        # (the drive law as the measure reads it: chords; |.| <= bound as two rows)
        cols, coef, bound = chords(c)
        if len(bound):
            cj = [off[p] + cols[:, k] for k in range(6)]
            rows.add(cj, [coef[:, k] for k in range(6)], bound, ("drive", p))
            rows.add(cj, [-coef[:, k] for k in range(6)], bound, ("drive", p))
    for p, cols, coef, bound in through(chains, couplings, off):
        rows.add([cols[:, k] for k in range(6)], [coef[:, k] for k in range(6)], bound, ("drive", p))
        rows.add([cols[:, k] for k in range(6)], [-coef[:, k] for k in range(6)], bound, ("drive", p))
    if ge:
        g = np.asarray(ge)
        rows.add([ab[g, 1], ab[g, 0]], [1.0, -1.0], [-float(couplings[k][5]) for k in ge], [why[k] for k in ge])
    if within:
        # (|z_a - z_b| <= its value: two roads beside each other no move in plan gives a wall's room, plan.laws)
        g = np.asarray(within)
        lim = [float(couplings[k][5]) for k in within]
        rows.add([ab[g, 0], ab[g, 1]], [1.0, -1.0], lim, [why[k] for k in within])
        rows.add([ab[g, 0], ab[g, 1]], [-1.0, 1.0], lim, [why[k] for k in within])
    if lean:
        # (|z_a - ((1 - t) z_j + t z_j+1)| <= its value: the junctions' ground, problem.shared)
        g = np.asarray(lean)
        tt = np.array([float(couplings[k][6]) for k in lean])
        j0 = ab[g, 1]
        j1 = j0 + (tt > 0)
        allow = np.array([float(couplings[k][5]) for k in lean])
        grp = [why[k] for k in lean]
        rows.add([ab[g, 0], j0, j1], [1.0, -(1.0 - tt), -tt], allow, grp)
        rows.add([ab[g, 0], j0, j1], [-1.0, 1.0 - tt, tt], allow, grp)
    A, b = rows.matrix(ncol)
    A_eq, b_eq = eqs.matrix(ncol) if eqs.n else (None, None)
    unit = float(np.median(w[cost])) if m else 1.0
    tie = TIE * unit * (a_ds + b_ds) / 2.0
    c = np.r_[np.zeros(n), w[cost], w[cost], tie, tie, np.full(len(free), TIE_FREE * unit)]
    # (a sample's floor, laws.lay's lo: the sea's, by its terrain; -inf none)
    lo = np.concatenate([np.asarray(c["lo"], np.float64) for c in chains]) if chains else np.zeros(0)
    bounds = [(None if not np.isfinite(v) else float(v), None) for v in lo] + [(0.0, None)] * (ncol - n)
    # (each sample's metres of path: half of each segment it ends)
    sl = np.zeros(n)
    for p, ch in enumerate(chains):
        ds = np.asarray(ch["ds"], np.float64)
        sl[off[p]:off[p + 1] - 1] += ds / 2.0
        sl[off[p] + 1:off[p + 1]] += ds / 2.0
    lay = dict(t=t, sl=sl, vp=VP0, vq=VQ0, ell=(a_ds + b_ds) / 2.0, R=rad)
    return c, A, b, A_eq, b_eq, bounds, rows.g, n, lay


def _free(couplings, off, ab, n, w):
    """[flat sample indices of each free piece]: the samples the paths and the map's joins (couplings "eq") hold
    together, none of them costing earthwork (laws: a deck's, a tunnel's): nothing else puts the piece at a height."""
    from scipy.sparse.csgraph import connected_components
    if not n:
        return []
    along = np.setdiff1d(np.arange(n - 1), off[1:-1] - 1)          # (each sample and the next on its path)
    eq = np.array([k for k, c in enumerate(couplings) if c[4] == "eq"], np.int64)
    ea = np.r_[along, ab[eq, 0]] if len(eq) else along
    eb = np.r_[along + 1, ab[eq, 1]] if len(eq) else along + 1
    ncomp, comp = connected_components(sp.coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(n, n)), directed=False)
    held = np.zeros(ncomp, bool)
    held[comp[w > 0]] = True
    return [np.flatnonzero(comp == g) for g in np.flatnonzero(~held)]


def _where(A, b, A_eq, b_eq, bounds, gid, todo):
    """The groups of todo the problem's conflict rests on: each group's rows given one slack of its own, their sum the
    least it can be (the elastic program, always with an answer while the joins have one); the groups with a row whose
    price (its dual) is not 0. Those prices are a certificate that the problem has no answer (Farkas'), read on those
    rows alone: those groups, with the joins and the earthwork's rows, have none. [] when it has no answer."""
    G = len(todo)
    rows = np.concatenate([np.asarray(gid[g], np.int64) for g in todo])
    cols = np.repeat(np.arange(G), [len(gid[g]) for g in todo])
    S = sp.csr_matrix((np.full(len(rows), -1.0), (rows, cols)), shape=(A.shape[0], G))
    Ae = sp.hstack([A, S], format="csr")
    Aeq = None if A_eq is None else sp.hstack([A_eq, sp.csr_matrix((A_eq.shape[0], G))], format="csr")
    res = highs(np.r_[np.zeros(A.shape[1]), np.ones(G)], A_ub=Ae, b_ub=b, A_eq=Aeq, b_eq=b_eq,
                bounds=list(bounds) + [(0.0, None)] * G)
    if res.status != 0:
        return []
    price = np.abs(np.asarray(res.ineqlin.marginals, np.float64))
    return [g for g in todo if (price[gid[g]] > 1e-9).any()]


def _irreducible(A, b, A_eq, b_eq, bounds, groups):
    """An irreducible set of the groups (a path's grade, a path's curve, one crossing's clearances) that has no answer
    with the joins and the rest of the earthwork's rows: each taken out in turn, a half of those left first, and left out
    for good while what remains still has none. Read among the groups the conflict rests on (_where: the elastic
    program's prices, one program), a few of the block's thousands: read round the conflict, the reach doubled until
    the groups within it had no answer, Nanpu's block (-11, 5), its 2,910 rows of junction ground, was not named in an
    hour, and drivability timed out instead of naming it (#380)."""
    gid = {}
    for r, g in enumerate(groups):
        gid.setdefault(g, []).append(r)
    zero = np.zeros(A.shape[1])

    def feasible(mask):
        return highs(zero, A_ub=A[mask], b_ub=b[mask], A_eq=A_eq, b_eq=b_eq, bounds=bounds).status == 0
    mask = np.zeros(len(b), bool)
    for g in gid:
        if g[0] == "earth":
            mask[gid[g]] = True
    todo = _where(A, b, A_eq, b_eq, bounds, gid, [g for g in gid if g[0] != "earth"])
    for g in todo:
        mask[gid[g]] = True
    alive = mask
    core = []
    chunk = len(todo)
    while todo:
        chunk = max(1, min(chunk, len(todo)) // 2) if len(todo) > 1 else 1
        part, rest = todo[:chunk], todo[chunk:]
        trial = alive.copy()
        for g in part:
            trial[gid[g]] = False
        if not feasible(trial):
            alive, todo, chunk = trial, rest, len(rest)
        elif chunk == 1:
            core.append(part[0])
            todo, chunk = rest, len(rest)
    return core


def _named(chains, couplings, why, names, core):
    """The contradiction's groups as text: each clearance by its need, its place and its two paths; each law by its
    value and its path."""
    out = []
    for g in core:
        if g[0] == "clear":
            k = next(j for j, w in enumerate(why) if w == g)
            pa, ia, pb, ib, _kind, need = couplings[k][:6]
            q = np.asarray(chains[pa]["xy"])[ia % len(chains[pa]["t"])]
            out.append("clearance %.2f m at (%.1f, %.1f): [%s] over [%s]" % (need, q[0], q[1], names[pa], names[pb]))
        elif g[0] == "ground":
            ks = [j for j, w in enumerate(why) if w == g]
            pa, ia, pb = couplings[ks[0]][:3]
            q = np.asarray(chains[pa]["xy"])[[couplings[k][1] % len(chains[pa]["t"]) for k in ks]]
            from . import problem as _problem
            out.append("junction ground (one pavement, lean %.2f at most) (%.1f, %.1f) to (%.1f, %.1f): [%s] with [%s]"
                       % (_problem.JUNCTION_GRADE, q[0, 0], q[0, 1], q[-1, 0], q[-1, 1], names[pa], names[pb]))
        elif g[0] == "room":
            k = next(j for j, w in enumerate(why) if w == g)
            pa, ia, pb, ib, _kind, cut = couplings[k][:6]
            q = np.asarray(chains[pa]["xy"])[ia % len(chains[pa]["t"])]
            out.append("one level (within %.1f m) at (%.1f, %.1f): [%s] beside [%s], no move in plan gives the wall "
                       "between them its room (#319)" % (cut, q[0], q[1], names[pa], names[pb]))
        else:
            c = chains[g[1]]
            xy = np.asarray(c["xy"])
            from . import laws as _laws
            law = ("grade %.3f" % float(np.min(c["glim"]))) if g[0] == "grade" else \
                ("vertical curve %.0f m" % float(np.max(c["R"]))) if g[0] == "curve" else \
                ("drive %.2f g over a %.0f m chord (%.0f m)" % (_laws.DRIVE_LIFT_G, 2 * _laws.DRIVE_CHORD_M,
                                                               float(np.max(c["drive"]))))
            out.append("%s of [%s], (%.1f, %.1f) to (%.1f, %.1f)" % (law, names[g[1]], xy[0, 0], xy[0, 1], xy[-1, 0],
                                                                       xy[-1, 1]))
    return out


def _solve(chains, couplings, why, names, what):
    """(z, diagnostics) of the chains and couplings; NotSolved naming what (where it is) when there is no answer."""
    c, A, b, A_eq, b_eq, bounds, _groups, n, lay = program(chains, couplings, why)
    if n == 0:
        return np.zeros(0), dict(status="Solved", rows=0)
    res, one = _rule(c, A, b, A_eq, b_eq, bounds, n, lay, lambda x: _tube_line(chains, couplings, x, lay["t"]))
    if res.status == 2:
        raise NotSolved("grade3d: %s has no answer: its laws and clearances cannot hold together with the map's joins "
                        "(%d paths, %d rows, LP %s; what contradicts: server/evals/block_conflict.py)" % (
                            what, len(chains), int(A.shape[0]) + (0 if A_eq is None else int(A_eq.shape[0])),
                            _lp_time(res)))
    if res.status != 0:
        raise NotSolved("grade3d: %s not solved: %s" % (what, res.message))
    if one.status != 0:
        raise NotSolved("grade3d: %s: no one answer among its least-cost answers (_rule): %s" % (what, one.message))
    return one.x[:n], dict(status="Solved", rows=int(A.shape[0]) + (0 if A_eq is None else int(A_eq.shape[0])),
                           objective=float(res.fun), lp=_lp_time(res), rule=_lp_time(one))


def _cap(fun, c):
    """The right side of _least's last row: the least cost fun and RULE_GAP of it, over c's largest coefficient."""
    cv = np.asarray(c, np.float64)
    top = float(np.max(np.abs(cv))) if len(cv) else 0.0
    return (float(fun) + RULE_GAP * abs(float(fun))) / (top if top > 0.0 else 1.0)


def _least(res, c, A, b, A_eq, b_eq, bounds):
    """Every least-cost answer of a solved program (res), as a program of its own: (A_ub, b_ub, A_eq, b_eq, bounds),
    the program's own rows and bounds and one row more, its cost at most the least (res.fun) and RULE_GAP of it: the
    rule's answer costs at most that much more earthwork than the least, spread where the rule puts it. Read off no
    price, so which least-cost answer the rule takes is the rule's alone, whatever rows the program gives and in
    whichever order, whichever of its duals HiGHS reaches (#562). Read off one dual (complementary slackness: each row
    whose price was not 0 held at its limit), it was read through tolerances: a price split between two rows the same
    moved Maillot's rule 3e-3 (#558), and a rounding's price on a slack row left the rule's program with no answer at
    Compiegne's block (-9, -7) of region (520, 349) (#423).
    The row is the cost over its largest coefficient, its right side alike: the same row, at the scale of a law's.
    Written in the cost's own numbers, HiGHS's presolve took the rule's program to "Not Set" at its first iteration
    (test_grade3d_outputs' scene: coefficients to 92, a right side of 0.06), at any slack up to a tenth of the cost;
    over its largest coefficient it solves, with presolve or without, to one answer (#562). res None: the row is there,
    its right side infinite (the program's own answers, every one; _rule's first solve)."""
    cv = np.asarray(c, np.float64)
    top = float(np.max(np.abs(cv))) if len(cv) else 0.0
    top = top if top > 0.0 else 1.0
    A_ub = sp.vstack([A, sp.csr_matrix(cv[None, :] / top)], format="csr")
    b_ub = np.r_[b, np.inf if res is None else _cap(res.fun, cv)]
    if A_eq is None:
        A_eq, b_eq = sp.csr_matrix((0, len(c))), np.zeros(0)
    return A_ub, b_ub, A_eq, b_eq, list(bounds)


def _tube_line(chains, couplings, z, t):
    """t (n,) with each tunnel's run of samples (a chain's tube) on its own profile instead, from its ends as the
    first answer z lays them. An end with a road outside it in its chain is a junction: its height and that road's
    grade there, met (the user, #412). A chain's end the map joins to another road (a coupling "eq") is a junction too,
    its height met, its grade the curve's own (free: no straight-on road to meet). An end with neither, where the map
    stops in the rock, is the profile's free end: from a junction at its other end it runs level at that junction's
    height (c84f6867 on #451, comment 7414814521: the Galleria Adige-Garda at Torbole, its first 167 m mapped from the
    lake, went down at -17 %, the first answer's grade carried on; the real tunnel climbs about 1 % inland). A tube
    with no junction at either end keeps the first answer: nothing to measure it from."""
    out = np.array(t, np.float64, copy=True)
    off, ab = _flat(chains, couplings)
    joined = set(ab[[k for k, c in enumerate(couplings) if c[4] == "eq"]].ravel().tolist())
    for p, ch in enumerate(chains):
        k0 = int(off[p])
        k = len(ch["t"])
        tube = np.asarray(ch.get("tube", np.zeros(k, bool)), bool)
        ds = np.asarray(ch["ds"], np.float64)
        s = np.r_[0.0, np.cumsum(ds)]
        zz = z[k0:k0 + k]
        edges = np.flatnonzero(np.diff(np.r_[0, tube.astype(np.int8), 0]))
        for i0, i1 in zip(edges[::2], edges[1::2] - 1):
            if i1 - i0 < 2:
                continue
            z0, z1 = float(zz[i0]), float(zz[i1])
            g0 = (zz[i0] - zz[i0 - 1]) / ds[i0 - 1] if i0 > 0 else None
            g1 = (zz[i1 + 1] - zz[i1]) / ds[i1] if i1 < k - 1 else None
            at0 = g0 is not None or k0 + i0 in joined
            at1 = g1 is not None or k0 + i1 in joined
            L = s[i1] - s[i0]
            u = (s[i0:i1 + 1] - s[i0]) / L
            if at0 and at1:
                # (the cubic a + b u + c u^2 + d u^3 through both ends' heights, meeting each grade given; where an
                # end has none its curvature is 0: the curve straightens into it)
                dz = z1 - z0
                if g0 is not None and g1 is not None:
                    b, c, d = L * g0, 3 * dz - 2 * L * g0 - L * g1, L * g0 + L * g1 - 2 * dz
                elif g0 is not None:
                    d = -(dz - L * g0) / 2
                    b, c = L * g0, -3 * d
                elif g1 is not None:
                    d = (L * g1 - dz) / 2
                    b, c = dz - d, 0.0
                else:
                    b, c, d = dz, 0.0, 0.0
                out[k0 + i0:k0 + i1 + 1] = z0 + b * u + c * u ** 2 + d * u ** 3
            elif at0 or at1:
                out[k0 + i0:k0 + i1 + 1] = z0 if at0 else z1
            else:
                out[k0 + i0:k0 + i1 + 1] = zz[i0:i1 + 1]
    return out


def _rule(c, A, b, A_eq, b_eq, bounds, n, lay, tube=None):
    """(least, one): the program's least-cost answer, then the one answer the rule takes among its least-cost answers
    (_least): the least drive-law load, then the least change from the ground (the module's docstring), each a highs()
    result whose x starts with the program's own columns. tube: None, or a function of the least-cost answer's heights
    giving the ground the rule measures from instead of lay["t"] (_tube_line).
    One model: the rule's program with _least's row off and the rule's columns free and costing nothing, solved for the
    least cost (the program's own answers, the same least cost); then the rule's cost, _least's row at that least and the
    ground rows' tube, re-solved from that answer's basis. The same answer as the rule's program solved afresh, in a
    few iterations: afresh, the dual simplex took 28 to 115 s over Maillot's and Popoli's blocks, 3x the least-cost
    program's columns from a cold start; warm, about 2 s (#562)."""
    Au, bu, Ae, be, bn = _least(None, c, A, b, A_eq, b_eq, bounds)
    N = len(c)
    kv = len(lay["R"])
    B = LOAD_BANDS
    nl, ng = 2 * B * kv, 2 * n
    # (new columns: each curve sample's grade change rising, then falling, in B bands of 1 / B of its law each [vp_k,
    # vq_k], and each sample's height over, then under, its terrain [gp, gq])
    cap = lay["ell"] / lay["R"] / B
    Ik, In = sp.identity(kv, format="csr"), sp.identity(n, format="csr")

    def at(col, M, width):
        return [sp.csr_matrix((M.shape[0], col)), M, sp.csr_matrix((M.shape[0], N + nl + ng - col - width))]
    rise = sp.hstack(at(lay["vp"], Ik, kv), format="csr") - sp.hstack(at(N, sp.hstack([Ik] * B), B * kv), format="csr")
    fall = sp.hstack(at(lay["vq"], Ik, kv), format="csr") - sp.hstack(at(N + B * kv, sp.hstack([Ik] * B), B * kv),
                                                                     format="csr")
    ground = sp.hstack(at(0, In, n), format="csr") - sp.hstack(at(N + nl, sp.hstack([In, -In]), ng), format="csr")

    def wide(M):
        return sp.hstack([M, sp.csr_matrix((M.shape[0], nl + ng))], format="csr")
    A2 = wide(Au)
    Ae2 = sp.vstack([wide(Ae), rise, fall, ground], format="csr")
    be2 = np.r_[be, np.zeros(2 * kv), lay["t"]]
    # (the load ell u^2, u = |grade change| R / ell the share of its law: band k of u costs (2k + 1) / B per unit of u,
    # the chord of u^2 through k / B and (k + 1) / B; per unit of grade change R (2k + 1) / B)
    slope = np.concatenate([lay["R"] * (2 * k + 1) / B for k in range(B)])
    c2 = np.r_[np.zeros(N), slope, slope, GROUND_TIE * lay["sl"], GROUND_TIE * lay["sl"]]
    band = [(0.0, float(v)) for k in range(B - 1) for v in cap] + [(0.0, None)] * kv   # (the last: the curve row's)
    bn2 = list(bn) + band + band + [(0.0, None)] * ng
    ground_rows = Au.shape[0] + Ae.shape[0] + 2 * kv + np.arange(n)
    cap_row = Au.shape[0] - 1

    def rule(least):
        t = lay["t"] if tube is None else tube(least.x[:n])
        return (c2, np.r_[cap_row, ground_rows], np.r_[-np.inf, t], np.r_[_cap(least.fun, c), t])
    one = highs(np.r_[np.asarray(c, np.float64), np.zeros(nl + ng)], A_ub=A2, b_ub=bu, A_eq=Ae2, b_eq=be2,
                bounds=bn2, then=rule)
    return getattr(one, "first", one), one


def _lp_time(res):
    """{queued_s, wall_s, cpu_s, nit} of a highs() result (its log's)."""
    return dict(queued_s=round(res.queued_s, 2), wall_s=round(res.wall_s, 2), cpu_s=round(res.cpu_s, 2),
                nit=int(getattr(res, "nit", 0) or 0))


def solve(problem):
    """The heights of the problem's samples: one linear program of the whole (NotSolved when it has no answer)."""
    t0 = time.perf_counter()
    z, d = _solve(problem.chains, problem.couplings, problem.why, problem.names, "the area")
    return Solution(z, time.perf_counter() - t0, d)


def conflict(problem, block=None):
    """The contradiction of the problem (or of its block b, block_of) when it has no answer: an irreducible set of its
    laws and clearances that cannot hold together with its joins, each named by its place and its paths; [] when it has
    an answer. The test and eval side's search (NotSolved names only where): it solves the problem many times."""
    if block is None:
        chains, couplings, why, names = problem.chains, problem.couplings, problem.why, problem.names
    else:
        chains, couplings, why = _chains_of(problem, block), block.couplings, block.why
        names = [problem.names[p] for p, _a, _e in block.runs]
    c, A, b, A_eq, b_eq, bounds, groups, n, _lay = program(chains, couplings, why)
    if n == 0 or highs(c, A_ub=A, b_ub=b, A_eq=A_eq, b_eq=b_eq, bounds=bounds).status != 2:
        return []
    return _named(chains, couplings, why, names, _irreducible(A, b, A_eq, b_eq, bounds, groups))


def _value(z, off, c):
    """The coupled quantity z_a - z_b (a "lean": z_b between its samples j and j + 1 at t of the way)."""
    def at(p, i):
        return z[off[p] + (i % (off[p + 1] - off[p]))]
    if c[4] == "lean" and c[6] > 0:
        return at(c[0], c[1]) - ((1.0 - c[6]) * at(c[2], c[3]) + c[6] * at(c[2], c[3] + 1))
    return at(c[0], c[1]) - at(c[2], c[3])


def measure(problem, z):
    """{earthwork (the cost), moved_mean, moved_p99, moved_max (m off the terrain where that costs), grade_excess_max,
    curve_excess_max, drive_excess_max (past the laws; the drive law's in m of the chord's second difference),
    lean_excess_max (m past the junctions' ground's lean), join_gap_max (m), clear_short_max (m), clear_short_count
    (more than 0.05 m), floor_short_max (m under a sample's floor, laws.lay's lo)}."""
    off = np.r_[0, np.cumsum([len(c["t"]) for c in problem.chains])].astype(np.int64)
    moved, gx, cx, dx, work, sunk = [], [0.0], [0.0], [0.0], 0.0, 0.0
    for p, c in enumerate(problem.chains):
        zp = z[off[p]:off[p + 1]]
        w, t = np.asarray(c["w"]), np.asarray(c["t"])
        if (w > 0).any():
            moved.append(np.abs(zp - t)[w > 0])
            work += float((w * np.abs(zp - t)).sum())
        sunk = max(sunk, float(np.max(np.asarray(c["lo"]) - zp, initial=0.0)))
        if len(zp) >= 2:
            ds = np.asarray(c["ds"])
            g = np.diff(zp) / ds
            gx.append(float(max(0.0, (np.abs(g) - np.asarray(c["glim"])).max())))
            r = np.asarray(c["R"], np.float64)[1:-1]
            if len(zp) >= 3 and (r > 0).any():
                on = r > 0
                cx.append(float(max(0.0, (np.abs(np.diff(g)) - (ds[:-1] + ds[1:]) / 2.0 / np.where(on, r, 1.0))[on].max())))
            cols, coef, bound = chords(c)
            if len(bound):
                dx.append(float(max(0.0, (np.abs((coef * zp[cols]).sum(1)) - bound).max())))
    for _p, cols, coef, bound in through(problem.chains, problem.couplings, off):
        dx.append(float(max(0.0, (np.abs((coef * z[cols]).sum(1)) - bound).max())))
    moved = np.concatenate(moved) if moved else np.zeros(1)
    gap, short, n_short, lean = 0.0, 0.0, 0, 0.0
    for c, (what, _k) in zip(problem.couplings, problem.why):
        v = float(_value(z, off, c))
        if c[4] == "eq":
            gap = max(gap, abs(v - c[5]))
        elif c[4] == "lean":
            lean = max(lean, abs(v) - c[5])
        elif what == "clear":
            s = max(0.0, c[5] - v)
            short = max(short, s)
            n_short += s > 0.05
    return dict(earthwork=work, moved_mean=float(moved.mean()), moved_p99=float(np.percentile(moved, 99)),
                moved_max=float(moved.max()), grade_excess_max=max(gx), curve_excess_max=max(cx),
                drive_excess_max=max(dx), lean_excess_max=lean, join_gap_max=gap,
                clear_short_max=short, clear_short_count=n_short, floor_short_max=sunk)


def worst(problem, z, n=10, what="clear"):
    """The n couplings of kind what ("clear", "join") most short of what they ask: [(short m, coupling index)]."""
    off = np.r_[0, np.cumsum([len(c["t"]) for c in problem.chains])].astype(np.int64)
    out = []
    for k, (c, (w, _i)) in enumerate(zip(problem.couplings, problem.why)):
        if w != what:
            continue
        v = float(_value(z, off, c))
        out.append((abs(v - c[5]) if c[4] == "eq" else max(0.0, c[5] - v), k))
    return sorted(out, reverse=True)[:n]


BLOCK_M = 1500.0        # m: a block's core
RAMP_M = 100.0          # m either side of a core's edge over which two blocks' answers are blended
MARGIN_M = 300.0        # m past the blend each block reaches (its free cut ends that far from where it is used)
WORKERS = 6             # blocks solved at once at most


@dataclass
class Block:
    """core (lo (2,), hi (2,)); runs [(path, first sample, last sample)]: its chains; couplings and why, remapped to the
    runs; idx (n,): the flat sample index of each of its samples, in the runs' order."""
    core: tuple
    runs: list
    couplings: list
    why: list
    idx: np.ndarray


def block_of(problem, samples, c0, c1, reach, path_of=None):
    """The Block of core c0..c1 ((2,) each; an infinite side has no seam): a path's samples within reach of the core are
    its runs (a path leaving and coming back two), a coupling is the block's where both its samples are. None when no
    sample is in reach."""
    xy = samples.xy
    if path_of is None:
        path_of = np.repeat(np.arange(len(samples.h)), np.diff(samples.off))
    k = np.flatnonzero(((xy >= np.asarray(c0) - reach) & (xy <= np.asarray(c1) + reach)).all(1))
    if not len(k):
        return None
    runs, idx = [], []
    run_of = np.full(len(xy), -1, np.int64)
    pos_in = np.zeros(len(xy), np.int64)
    brk = np.flatnonzero((np.diff(k) != 1) | (np.diff(path_of[k]) != 0)) + 1
    for seg in np.split(k, brk):
        p = int(path_of[seg[0]])
        run_of[seg] = len(runs)
        pos_in[seg] = np.arange(len(seg))
        runs.append((p, int(seg[0] - samples.off[p]), int(seg[-1] - samples.off[p])))
        idx.append(seg)
    cps, why = [], []
    for c, w in zip(problem.couplings, problem.why):
        n_a = samples.off[c[0] + 1] - samples.off[c[0]]
        n_b = samples.off[c[2] + 1] - samples.off[c[2]]
        fa, fb = samples.off[c[0]] + c[1] % n_a, samples.off[c[2]] + c[3] % n_b
        if run_of[fa] < 0 or run_of[fb] < 0:
            continue
        if c[4] == "lean" and c[6] > 0 and (fb + 1 >= len(run_of) or run_of[fb + 1] != run_of[fb]):
            continue                    # (its other side's two samples are one run's)
        cps.append((int(run_of[fa]), int(pos_in[fa]), int(run_of[fb]), int(pos_in[fb])) + tuple(c[4:]))
        why.append(w)
    return Block((np.asarray(c0, np.float64), np.asarray(c1, np.float64)), runs, cps, why, np.concatenate(idx))


def blocks(problem, samples, block_m=BLOCK_M, ramp_m=RAMP_M, margin_m=MARGIN_M):
    """[Block] of the problem over its samples' extent, cores of block_m from the samples' least corner (block_of)."""
    xy = samples.xy
    if not len(xy):
        return []
    lo, hi = xy.min(0), xy.max(0)
    nx, ny = (max(1, int(np.ceil((hi[k] - lo[k]) / block_m))) for k in (0, 1))
    path_of = np.repeat(np.arange(len(samples.h)), np.diff(samples.off))
    out = []
    for bx in range(nx):
        for by in range(ny):
            c0 = lo + np.array([bx, by]) * block_m
            c1 = c0 + block_m
            # (the area's own edges are no seam: an outer core reaches past them, its weight 1 to the last sample)
            c0 = np.where([bx == 0, by == 0], -np.inf, c0)
            c1 = np.where([bx == nx - 1, by == ny - 1], np.inf, c1)
            b_ = block_of(problem, samples, c0, c1, ramp_m + margin_m, path_of)
            if b_ is not None:
                out.append(b_)
    return out


def _chains_of(problem, b):
    """The problem's chains cut to block b's runs."""
    chains = []
    for p, a, e in b.runs:
        ch = dict(problem.chains[p])
        for key in ("t", "w", "xy", "R", "drive", "lo", "way", "tube"):
            if key in ch:
                ch[key] = np.asarray(ch[key])[a:e + 1]
        for key in ("ds", "glim"):
            ch[key] = np.asarray(ch[key])[a:e]
        chains.append(ch)
    return chains


def solve_block(problem, b, what=None):
    """(z (len(b.idx),), diagnostics, seconds) of block b of the problem. what: the block as a NotSolved names it (its
    core by default)."""
    chains = _chains_of(problem, b)
    s0 = time.perf_counter()
    z, d = _solve(chains, b.couplings, b.why, [problem.names[p] for p, _a, _e in b.runs],
                  what or "block %s" % (np.round(np.asarray(b.core, np.float64).ravel(), 0).tolist(),))
    return z, d, time.perf_counter() - s0


def blend_weight(xy, core, ramp_m=RAMP_M):
    """A block's weight at the points xy: 1 inside its core past ramp_m from the edge, falling linearly to 0 ramp_m
    outside it (two neighbours' weights sum to 1 across their shared edge; four at a corner)."""
    c0, c1 = core
    w = np.ones(len(xy))
    r = 2.0 * ramp_m
    for k in (0, 1):
        w *= np.clip((xy[:, k] - (c0[k] - ramp_m)) / r, 0.0, 1.0) * np.clip(((c1[k] + ramp_m) - xy[:, k]) / r, 0.0, 1.0)
    return w


def solve_blocks(problem, samples, block_m=BLOCK_M, ramp_m=RAMP_M, margin_m=MARGIN_M, workers=None):
    """The heights of the problem's samples, block by block (blocks), blended (blend_weight). diagnostics: the blocks,
    the slowest block's seconds and all of theirs."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.perf_counter()
    bl = blocks(problem, samples, block_m, ramp_m, margin_m)
    n = int(workers or max(1, min(WORKERS, (os.cpu_count() or 2) // 2)))
    with ThreadPoolExecutor(n) as ex:
        got = list(ex.map(lambda b_: solve_block(problem, b_), bl))
    num, den = np.zeros(len(samples)), np.zeros(len(samples))
    worst_s, total = 0.0, 0.0
    per_block = []
    for b, (zb, d, secs) in zip(bl, got):
        per_block.append(dict(core=[float(v) for v in np.r_[b.core[0], b.core[1]]], chains=len(b.runs), samples=len(b.idx),
                              couplings=len(b.couplings), seconds=round(secs, 2), rows=d.get("rows")))
        w = blend_weight(samples.xy[b.idx], b.core, ramp_m)
        np.add.at(num, b.idx, w * zb)
        np.add.at(den, b.idx, w)
        worst_s, total = max(worst_s, secs), total + secs
    z = num / np.where(den > 0, den, 1.0)
    sol = Solution(z, time.perf_counter() - t0, dict(blocks=len(bl), status="Solved", worst_block_s=round(worst_s, 2),
                                                     solve_s=round(total, 2), workers=n))
    sol.per_block = per_block
    return sol
