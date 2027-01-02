"""Step 7 of the 3D solve: each path's height as a curve (curves.py), the least earthwork that holds every join, clearance
and law, one convex quadratic program on the curves' control heights.

    solve(problem) -> Solution        the area's problem, one program
    conflict(problem) -> [str]        the contradiction of a problem with no answer
    measure(problem, sol) -> dict     what the answer did, read off the curves every metre

The unknowns are the control heights c of every path's cubic B-spline (invariant 12: a few per path, the samples read
them as z = B c). Rows are written only where something happens:
- a join: the two paths' heights equal there; and where one road goes on into another (problem "grade") their grades
  related by the cosine of their angle;
- a clearance: the upper over the lower by its need, at the stations of its pairs CLEAR_STEP_M apart at most (the curves
  are cubic between: the measure reads them every metre);
- one pavement (problem "lean", samples.shared_ground): two roads on the ground that overlap or run side by side into a join
  stand at one height: |z_a - z_b at the foot of a on b's line| at most its lean. We infer it, the map does not make it: it gives way
  as little as the map's clearances and joins need (_tie_rows, #555), and what gave way is named (parted);
- the laws a road is driven by, which give way where nothing else can (the user, 2026-12-23, #555): |row| at most its limit
  plus an excess, in g, that costs LAW_W times the earthwork's weight a metre, LAW_RISE times that past LAW_KNEE_G, so an
  excess spreads along the road. Up to the limit nothing is charged, and past it so much that a block whose laws can
  all hold keeps them. A fast road's change of grade is more g, so it gives way last. What gave way is named (past).
  A clearance, a join of the map and what is below are never eased. The laws: a grade law: every control coefficient of the grade (curves.grade_rows: the grade lies between them) at most the
  loosest segment limit of its span, and each segment stricter than that held once more at its midpoint at its own limit
  (a span of one law is that law; #867); a vertical curve law and a major road's drive law: |z''| at every breakpoint
  (z'' is linear between them) at most 1 / R, 1 / the drive radius;
- a sea floor: a sample by the sea never under it;
- a road on the ground under another's clearance (problem's "road"): never under its ground's curve tau by more than
  FIT_TOL_M there; the upper makes the room (AGENTS.md 3 and 5, #716).
The earthwork is linear in depth, per control height: w_k |c_k - tau_k|, tau the control heights of the curve that fits
the terrain, w_k the metres of path, times the carriageway's width, times (speed / REF)^2 that its basis function
carries (laws' weight per sample, spread by the basis: a deck and a tunnel cost nothing). A tunnel's entrance (invariant
1) holds unless a law cannot reach it, or the tunnel has no room there under the ground over it or under a line on the
ground (_lifts: that line stays near its ground), and then yields as little as they need: an order of solves, not a weight. A
block with entrances is solved first for the least sum of |z - the approach road's line| at them under every row, with
DIG_FIRST a metre each metre of road on the ground is off its ground, so an entrance yields before a road is dug for it (#1064); then
for the least cost with that sum held (to PORTAL_HOLD_M; LP.first; the coordinator's ruling on
#728: invariant 1 is lexicographic). As a weight (1000 times the approach's earthwork per m) it stood 10x over the
earthwork's largest: lower, Popoli's portals moved 4.7 m; at it, HiGHS took 629 s to find no answer at Vienna's A23,
proved in 2.6 s at a tenth (#709). A tunnel's
controls are held to its profile between its ends (_profile, TUBE_W).

A linear cost alone has many answers of one cost, and which one came out hung on the order of the rows: 14 of 124 programs
moved over 1 cm when they were shuffled, one 0.67 m (#1099). So three quadratic costs are beside it (_energy), and the
program has one answer:
- the bending of each path's curve, BEND times the integral of (z'')^2, exact (z'' is linear between breakpoints);
- the twist of its lean where that is solved, BEND times the integral of the slope of its edge's height over its line,
  squared; both BEND_GROUND times it where the path costs earthwork (_stiff);
- a tie, TIE times (z - its reference)^2 a metre (problem.reference: a structure's the line between its landings, a ground
  road's its terrain). It holds what nothing else does: a viaduct stood 109 m over the ground at the Nanpu Bridge (#941).
The first solve of the order is linear and asks for its least costs alone: HiGHS's, exact. The program is Clarabel's
(answer).

With no answer the problem contradicts itself and nothing is made of it (NotSolved, naming where it is: the block, its
region and its place, #210). What contradicts is searched on the test and eval side, never where a player waits for
the ground (conflict: an irreducible set of its joins, clearances and laws that cannot hold together, each by its place
and its paths; server/evals/block_conflict.py). The search solves the problem again and again."""
from concurrent.futures import Future
from dataclasses import dataclass, field
import os
import queue
import threading
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve

from . import curves as _curves, surfaces as _surfaces

BEND = 500.0                # m2, of the median earthwork weight per m: the integral of a path's (z'')^2, and of the slope of its edge
                            # over its line, squared (_energy), where it costs no earthwork: a deck, a tunnel
BEND_GROUND = 50.0          # ... and where it does, and has its ground to follow: at 500 the loose end of a service road at Compiegne was
                            # dug 0.86 m to run straighter, one at Popoli 2.1 m (#1099)
TIE = 2.0e-4                # 1/m, of the same: a metre of road a metre off its reference, squared. At 1e-3 it bent a deck 400 m long
                            # 1.6 times as sharply; at 1e-5 Bowker's answers moved up to 0.5 m when shuffled (#1099)
PORTAL_HOLD_M = 0.01        # m: the entrances' least total offset (the first solve's) is held to within this after it
PROFILE_EVERY = 3           # samples: the tunnel's profile is held at every this many of them
TUBE_W = 3.0e-2             # of the median earthwork weight per m: a tube's control height off its profile. More than the tie of the
                            # deck over it, or the tube dips to let the deck down (1.3 m under one 600 m long at 1e-3, #1099)
LAW_W = 1000.0              # of the median earthwork weight per m: a metre of road past a law by 1 g (_law_rows), and ...
LAW_RISE = 10.0             # ... this many times it past LAW_KNEE_G, so an excess spreads along the road
LAW_KNEE_G = 0.05           # g
CURVE_SHARE = 0.1           # of LAW_W: a vertical curve's first LAW_KNEE_G past its limit, weighed against the earth it saves (past
                            # that, a law's price). At 0.1 Prague moves 11 % less earth, 7 roads past their curve; at
                            # 0.03 and 0.01 5 and 4 % less again, 26 and 47 roads past it (#791)
LAW_FIRST_M = 100.0         # m of a tunnel entrance's offset a g m of excess costs in the entrances' solve (LP.first)
LIFT_FIRST = 30.0           # ... and a m a line on the ground stands over its ground above a tunnel, or a tunnel over its most
                            # under the ground (_lifts): dearer than the tunnel's two entrances going down for it with their
                            # approaches (DIG_FIRST), cheaper than those past a law. At 10 a motorway's tunnel in a hill
                            # lifted the street over it 3.9 m
DIG_FIRST = 0.05            # ... and a m a metre of road on the ground stands off its ground, whatever its class (AGENTS.md 3): an
                            # entrance gives way a metre rather than have 20 m of road dug or lifted a metre more, what a metre
                            # of depth adds to an approach at 5 %
JOINT_M = 1.0e-3            # m between two samples at one joint, along the roads (_bridged)
LIFT_HOLD_M = 0.01          # m: their least total lift (the first solve's) is held to within this after it
DRIVE_FIRST = 10.0          # ... and a g m of a major road's drive law's, this many times that (LAW_RISE times more past LAW_KNEE_G):
                            # there a road gives up to 10 g m of grade or curve to save 1 g m of drive, no more. At 100
                            # Yan'an's (-2, 1) and (-3, 1) halved an excess they cannot remove for 28 and 42 % more
                            # earthwork, a primary 5.5 m further up and a grade 0.139 past; the other blocks measured
                            # answer alike at 10 and 100 (the coordinator on #555)
DRIVE_HOLD_GM = 1.0e-3      # g m: the drive law's least excess (the first solve's) is held to within this after it
TIE_FIRST = 1.0             # m of a tunnel entrance's offset a m2 of an inferred tie's excess costs in the first solve (a m past
                            # its limit over a m of road, _tie_rows): 100 m2 of it weigh as much as 1 g m of grade or curve
TIE_HOLD_M2 = 1.0e-5        # m2: the ties' least excess (the first solve's) is held to within this after it
MEET_FIRST = 0.3            # m of a tunnel entrance's offset a m one of a road's last three control heights is off where it goes on into the next
                            # program (a chain's "meet") costs in the first solve: an entrance stays (AGENTS.md 1), and the two
                            # programs are one instead (junctions)
MEET_HOLD_M = 1.0e-3        # m: their least total (the first solve's) is held to within this after it
HELD_ZERO = 1.0e-9           # of what the first solve holds: this much of it is none (its simplex ends at its corners, 0 among them)
CLEAR_STEP_M = 1.0          # m: the stations of a clearance's pairs are this far apart at most (the measure's own reading step: at 4 m a cubic
                            # dipped 11 cm short between two stations at Popoli's A25)
COST_MAX = 1.0e4            # the largest cost HiGHS is given, the objective in units that make it so: at 6e6 (m2 of earth times a
                            # law's price) its simplex stopped on Prague's trunk fork, its dual values too large, "Not Set";
                            # at 1e5 on three streets at Bologna's 929, a reduced cost 2.5e-7 off by rounding alone where HiGHS
                            # allows 1e-7 whatever the costs are (#791)
QP_COST = 1.0e2             # the largest cost Clarabel is given, as COST_MAX
QUAD_LEAST = 1.0e-9         # m of road the tie counts at the least: a height that stands for none has one answer too
QP_ZERO = 1.0e-12           # a row's coefficient under this is rounding, not a coefficient: on it Clarabel's steps broke down (#1099)
HIGHS_THREADS = max(2, min(8, (os.cpu_count() or 2) // 2))     # threads the process's HiGHS solves run on

# HiGHS keeps a task executor per thread that calls it, with worker threads of its own, torn
# down when that thread ends. On Windows the thread then never ends: its join waits for ever (scipy 1.17.1, 2026-11-27: a
# thread that ran one linprog and returned hung its join in PyThread_join_thread; Popoli's plans waited on a pool's
# shutdown for 30 min, no road in the game). So every solve of the process runs on HIGHS_THREADS threads of its own that
# live as long as it does (daemon threads, never joined), whatever thread asks.
_HIGHS_Q = queue.Queue()
_HIGHS_LOCK = threading.Lock()
_HIGHS_RUNNING = []


@dataclass
class Result:
    """What a solver made of an LP: status ("Optimal", "Infeasible", or the model status it ended on), x, fun, row_dual (one
    per row), nit (its iterations), ray (an "Infeasible" end's certificate, one multiplier per row: the rows
    whose combination no x holds, Farkas'), queued_s, wall_s (s), cpu_s (its thread's); first_s: the first solve's wall
    time of an LP solved as an order of solves (LP.first; None for one solve)."""
    status: str
    x: np.ndarray
    fun: float
    row_dual: np.ndarray
    nit: int
    ray: np.ndarray = None
    queued_s: float = 0.0
    wall_s: float = 0.0
    cpu_s: float = 0.0
    first_s: float = None


def _scaled(cost, most=COST_MAX):
    """(cost over k, k): its largest most at most."""
    cost = np.asarray(cost, np.float64)
    k = max(1.0, float(np.abs(cost).max(initial=0.0)) / most)
    return cost / k, k


def _run(lp, options):
    import highspy
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    for k, v in options.items():
        h.setOptionValue(k, v)
    inf = highspy.kHighsInf
    m = highspy.HighsLp()
    A = sp.csc_matrix(lp.A)
    m.num_col_, m.num_row_ = int(A.shape[1]), int(A.shape[0])
    m.col_cost_ = _scaled(lp.cost)[0]
    m.col_lower_, m.col_upper_, m.row_lower_, m.row_upper_ = (np.clip(np.asarray(v, np.float64), -inf, inf)
                                                              for v in (lp.col_lo, lp.col_hi, lp.lo, lp.hi))
    m.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    m.a_matrix_.start_ = A.indptr.astype(np.int32)
    m.a_matrix_.index_ = A.indices.astype(np.int32)
    m.a_matrix_.value_ = A.data.astype(np.float64)
    m.a_matrix_.num_col_, m.a_matrix_.num_row_ = m.num_col_, m.num_row_
    h.passModel(m)
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    sol, info, k = h.getSolution(), h.getInfo(), _scaled(lp.cost)[1]
    nit = int(info.simplex_iteration_count) + max(0, int(info.ipm_iteration_count))
    ray = None
    if status == "Infeasible":
        _st, has, vals = h.getDualRay()
        ray = np.asarray(vals, np.float64)[:A.shape[0]] if has else None
    return Result(status, np.asarray(sol.col_value, np.float64), k * float(info.objective_function_value),
                  k * np.asarray(sol.row_dual, np.float64)[:A.shape[0]], nit, ray=ray)


def _highs_worker():
    while True:
        fut, lp, options, queued = _HIGHS_Q.get()
        if not fut.set_running_or_notify_cancel():
            continue
        try:
            t0, c0 = time.perf_counter(), time.thread_time()
            res = _run(lp, options)
            # (what the solve took: queued, its wall time, its own thread's CPU time; the log line says them)
            res.queued_s, res.wall_s, res.cpu_s = t0 - queued, time.perf_counter() - t0, time.thread_time() - c0
            fut.set_result(res)
        except BaseException as e:      # (the caller's to raise)
            fut.set_exception(e)


def highs(lp, options=None):
    """The Result of HiGHS on the LP's cost alone (neither its quad nor its first), run on one of the process's HiGHS threads and waited for. Without HiGHS's presolve,
    for every program: its presolve failed on programs that solve as they are (Popoli's block (-3, -2), its least-cost
    program optimal in 2 s with presolve off and "Solve error", Status 4, with it on; Storrow's and Bowker's "Not Set"
    alike: found by agent de0f6896). One setting for every solve, no retry; options adds HiGHS options (the elastic
    program's IPM)."""
    options = dict(options or {}, presolve="off")
    with _HIGHS_LOCK:
        while len(_HIGHS_RUNNING) < HIGHS_THREADS:
            t = threading.Thread(target=_highs_worker, daemon=True, name="highs_%d" % len(_HIGHS_RUNNING))
            t.start()
            _HIGHS_RUNNING.append(t)
    fut = Future()
    _HIGHS_Q.put((fut, lp, options, time.perf_counter()))
    return fut.result()


def answer(lp):
    """The Result of the program: the first of its order of solves, where it has one, by HiGHS, whose simplex reaches its least
    exactly (an interior point stopped up to 9 % over it, #1099); then the least of its costs with what that reached held, by
    Clarabel. What it reached 0 of is out of the program, its columns with it: held to within a hair of 0 by a row over all of
    them, Clarabel ended "AlmostSolved" on a trunk's ramp at Castlegar (#1101). A first with no answer is the program's."""
    A, lo, hi, first = sp.csr_matrix(lp.A), lp.lo, lp.hi, None
    there = np.ones(A.shape[1], bool)
    if lp.first is not None:
        first = highs(LP(lp.first, A, lo, hi, lp.col_lo, lp.col_hi, lp.groups))
        if first.status != "Optimal":
            return first
        held = [(h, float(h @ first.x), slack) for h, slack in lp.held]
        for h, least, _slack in held:
            if least <= HELD_ZERO:
                there &= h <= 0
        held = [v for v in held if v[1] > HELD_ZERO]
        A = sp.vstack([A, sp.csr_matrix(np.array([h for h, _least, _slack in held]).reshape(-1, A.shape[1]))], format="csr")[:, there]
        lo = np.r_[lo, np.full(len(held), -np.inf)]
        hi = np.r_[hi, [least + slack for _h, least, slack in held]]
    res = _clarabel(LP(lp.cost[there], A, lo, hi, lp.col_lo[there], lp.col_hi[there], lp.groups, quad=lp.quad), A, lo, hi)
    if len(res.x):
        x = np.zeros(len(there))
        x[there] = res.x
        res.x = x
    res.row_dual = res.row_dual[:lp.A.shape[0]]
    res.ray = None if res.ray is None else res.ray[:lp.A.shape[0]]
    if first is not None:
        res.nit, res.first_s = res.nit + first.nit, first.wall_s
        res.queued_s, res.wall_s, res.cpu_s = first.queued_s, res.wall_s + first.wall_s, res.cpu_s + first.cpu_s
    return res


GIVES = ("on",), ("clear", "under", "over")     # the rows that give way where the laws a road is driven by have no answer with
                            # them, in this order: one pavement, which we infer; then the map's clearances (relaxed)
GIVE_M = 1.0e-4             # m: a row that gives way gives this much more than the least, so there is room to solve in


def relaxed(lp, laws, most):
    """(the program lp, which has no answer, with one; [(group, m)] what gave way and how far): the laws a road is driven by, the
    excess columns laws ((n,) bool) held at 0 in it, stay, and the rows of GIVES give way by the least that leaves an answer: the
    first kind alone where that is enough, then the next with it, a metre of it at a hundred metres of the one before. Where
    none of them leaves one, the laws give way too, their columns as far as most, as little as they can (program's first
    solve). None where the laws are not why it has none: what the map asks contradicts itself, and that is its builder's to
    hear (NotSolved). One rule with one order (the user's, #1101; the coordinator, 2026-12-30)."""
    kind = np.array([next((t for t, names in enumerate(GIVES) if g is not None and g[0] in names), -1) for g in lp.groups], np.int64)
    n, hi = lp.A.shape[1], np.where(laws, most, lp.col_hi)
    if highs(LP(np.zeros(n), lp.A, lp.lo, lp.hi, lp.col_lo, hi, [])).status != "Optimal":
        return None
    for last in range(len(GIVES) + 1):
        at = np.flatnonzero((kind >= 0) & (kind <= last))
        k, free = len(at), last == len(GIVES)
        if not k and not free:
            continue
        S = sp.csr_matrix((np.ones(k), (at, np.arange(k))), shape=(lp.A.shape[0], k))
        price = 100.0 ** kind[at]
        cost = np.r_[np.where(laws, 100.0 ** len(GIVES), 0.0) if free else np.zeros(n), price, price]
        got = highs(LP(cost, sp.hstack([lp.A, -S, S], format="csr"), lp.lo, lp.hi, np.r_[lp.col_lo, np.zeros(2 * k)],
                       np.r_[hi if free else lp.col_hi, np.full(2 * k, np.inf)], []))
        if got.status != "Optimal":
            continue
        over, under = got.x[n:n + k], got.x[n + k:]
        by, lo, up = {}, np.array(lp.lo, np.float64), np.array(lp.hi, np.float64)
        up[at] += over + GIVE_M
        lo[at] -= under + GIVE_M
        for r, v in zip(at.tolist(), (over + under).tolist()):
            if v > VIOLATION_M:
                by[lp.groups[r]] = max(by.get(lp.groups[r], 0.0), v)
        return LP(lp.cost, lp.A, lo, up, lp.col_lo, hi if free else lp.col_hi, lp.groups, quad=lp.quad, first=lp.first,
                  held=lp.held), sorted(by.items(), key=lambda kv: -kv[1])
    return None


def _clarabel(lp, A, lo, hi):
    """The Result of the LP's cost and quad under lo <= A x <= hi and its columns' bounds, by Clarabel (native quadprog)."""
    import fast
    t0, c0 = time.perf_counter(), time.thread_time()
    n = A.shape[1]
    eq = lo == hi
    up, down = np.isfinite(hi) & ~eq, np.isfinite(lo) & ~eq
    cu, cl = np.isfinite(lp.col_hi), np.isfinite(lp.col_lo)
    # (the rows in the cones' order: the equalities, the upper sides, the lower ones, the columns' bounds. Laid out in one go:
    # stacked by scipy, block on block, it took as long as Clarabel does)
    ends = np.cumsum([eq.sum(), up.sum(), down.sum(), cu.sum(), cl.sum()])
    row, on = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr)), np.abs(A.data) >= QP_ZERO
    r, c, v = [], [], []
    for mask, first, sign in ((eq, 0, 1.0), (up, ends[0], 1.0), (down, ends[1], -1.0)):
        at = on & mask[row]
        r.append((np.cumsum(mask) - 1 + first)[row[at]])
        c.append(A.indices[at])
        v.append(sign * A.data[at])
    for mask, first, sign in ((cu, ends[2], 1.0), (cl, ends[3], -1.0)):
        c.append(np.flatnonzero(mask))
        r.append(first + np.arange(len(c[-1])))
        v.append(np.full(len(c[-1]), sign))
    M = sp.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(int(ends[-1]), n))
    M.sort_indices()
    cost, k = _scaled(lp.cost, QP_COST)
    H = sp.csr_matrix((n, n)) if lp.quad is None else sp.csr_matrix(
        (lp.quad.data, lp.quad.indices, np.r_[lp.quad.indptr, np.full(n - lp.quad.shape[0], lp.quad.nnz)]), shape=(n, n))
    row = np.repeat(np.arange(n), np.diff(H.indptr))
    up_ = H.indices >= row
    P = sp.csc_matrix((H.data[up_] * (1.0 / k), (row[up_], H.indices[up_])), shape=(n, n))
    P.sort_indices()
    status, x, z, nit = fast.native(712, "grade3d's solve").quadratic_program(
        P.indptr.astype(np.int64), P.indices.astype(np.int64), P.data, cost, M.indptr.astype(np.int64),
        M.indices.astype(np.int64), M.data, np.r_[hi[eq], hi[up], -lo[down], lp.col_hi[cu], -lp.col_lo[cl]], int(eq.sum()))
    a, b = int(eq.sum()), int(eq.sum() + up.sum())
    y = np.zeros(A.shape[0])            # (each row's multiplier, its upper side's less its lower's)
    y[eq], y[up] = z[:a], z[a:b]
    y[down] -= z[b:b + int(down.sum())]
    # (an "Almost" infeasible one is by a hair: whether it has an answer, and what gives for it, a simplex says, relaxed)
    status = {"Solved": "Optimal", "PrimalInfeasible": "Infeasible", "AlmostPrimalInfeasible": "Infeasible"}.get(status, status)
    ray = y if status == "Infeasible" else None
    return Result(status, x, float(lp.cost @ x + 0.5 * x @ (H @ x)), -k * y, nit, ray=ray, wall_s=time.perf_counter() - t0,
                  cpu_s=time.thread_time() - c0)


@dataclass
class Solution:
    """z (N,): every sample's height, path after path (samples.off); c (M,): every path's control heights, path after
    path; seconds; diagnostics."""
    z: np.ndarray
    seconds: float
    diagnostics: dict = field(default_factory=dict)
    c: np.ndarray = None


class NotSolved(RuntimeError):
    """The problem has no answer (its laws and clearances contradict each other with its joins) or the solver ended
    without one: no heights are made of it (there is no fallback)."""


def _flat(chains, couplings):
    """(off (P + 1,), flat index of each coupling's two samples (C, 2))."""
    off = np.r_[0, np.cumsum([len(c["t"]) for c in chains])].astype(np.int64)
    ab = np.array([(off[c[0]] + c[1] % (off[c[0] + 1] - off[c[0]]), off[c[2]] + c[3] % (off[c[2] + 1] - off[c[2]]))
                   for c in couplings], np.int64).reshape(-1, 2)
    return off, ab


def _forest(ab, ks):
    """The joins of ks (coupling indices; ab their flat samples) that tie two samples the ones before them have not tied:
    a spanning forest of the map's joins, one height per joined set of samples. A node where k members meet is k - 1 rows,
    not a row per pair: the rest are the forest's rows summed, and an equality system with them is singular (Nanpu's block
    (-1, 1): 1033 of its 2634 joins, its simplex's bases singular, its first solve not done after 88 min, #803)."""
    parent = {}

    def root(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    out = []
    for k in ks:
        a, b = root(int(ab[k, 0])), root(int(ab[k, 1]))
        if a != b:
            parent[a] = b
            out.append(k)
    return out


def _joined(couplings, ab):
    """The joins (coupling indices) whose two samples the program holds at one height: _forest's, of the joins but those of two
    places apart that lie on one surface (the one on the other's, or both on a third road's). A road's place on another's surface has its
    height from it (_surface_rows: that road's, and what it leans over the way between their lines); a row for the join too, of
    a mouth 5.7 m to the side, held the road level across there (#1049). Two ends at one place keep their row: the members' own
    ends, not the samples, one of which stands for both ends of the members its path goes on over (Compiegne's ring, whose sample
    at a node was 2.1 m off it, at the exit its path goes on into: the ring stood 0.18 m apart there)."""
    on = {int(ab[k, 0]): c[2] for k, c in enumerate(couplings) if c[4] == "on"}
    ks = []
    for k, c in enumerate(couplings):
        if c[4] != "eq":
            continue
        a, b = (on.get(int(v)) for v in ab[k])
        if a == c[2] or b == c[0] or (a is not None and a == b):
            if c[6] >= _surfaces.ONE_PLACE_M:
                continue
        ks.append(k)
    return _forest(ab, ks)


def _shift(M, col0, ncol):
    """csr M (k, m) as the columns col0 .. col0 + m of a matrix of ncol columns."""
    M = sp.csr_matrix(M)
    return sp.csr_matrix((M.data, M.indices + col0, M.indptr), shape=(M.shape[0], ncol))


@dataclass
class LP:
    """min cost x + 0.5 y' quad y, y the first columns of x (quad csr, symmetric; None: linear), over lo <= A x <= hi, col_lo <= x <= col_hi: one row per law (a |.| <= lim is one ranged row, a join
    one equality, #709); groups one per row (a join, one crossing's clearances, a path's law; None for the rows that
    define the costs' parts, never relaxed); lay the layout (Z, off, coff, N, ...).

    first (costs, or None): an order of solves. The least of first x under the rows comes first; then the least of cost x
    with each of held [(costs, slack)] kept at what it was there plus its slack (a row more each: answer)."""
    cost: np.ndarray
    A: sp.csr_matrix
    lo: np.ndarray
    hi: np.ndarray
    col_lo: np.ndarray
    col_hi: np.ndarray
    groups: list
    lay: dict = field(default_factory=dict)
    first: np.ndarray = None
    held: list = ()
    quad: sp.csr_matrix = None


def lp_of(cost, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None):
    """The LP of a program written as A_ub x <= b_ub, A_eq x = b_eq, bounds [(lo or None, hi or None)] per column (the
    plan's)."""
    n = len(cost)
    blocks, lo, hi = [], [], []
    if A_ub is not None and A_ub.shape[0]:
        blocks.append(sp.csr_matrix(A_ub))
        lo.append(np.full(A_ub.shape[0], -np.inf))
        hi.append(np.asarray(b_ub, np.float64))
    if A_eq is not None and A_eq.shape[0]:
        blocks.append(sp.csr_matrix(A_eq))
        lo.append(np.asarray(b_eq, np.float64))
        hi.append(np.asarray(b_eq, np.float64))
    A = sp.vstack(blocks, format="csr") if blocks else sp.csr_matrix((0, n))
    bounds = bounds if bounds is not None else [(0.0, None)] * n
    col_lo = np.array([-np.inf if a is None else float(a) for a, _b in bounds])
    col_hi = np.array([np.inf if b is None else float(b) for _a, b in bounds])
    return LP(np.asarray(cost, np.float64), A, np.concatenate(lo) if lo else np.zeros(0),
              np.concatenate(hi) if hi else np.zeros(0), col_lo, col_hi, [])


class _Rows:
    """The rows lo <= A x <= hi over ncol columns, by group."""

    def __init__(self, ncol):
        self.ncol, self.m, self.lo, self.hi, self.g = ncol, [], [], [], []

    def _put(self, M, lo, hi, group):
        k = M.shape[0]
        if not k:
            return
        self.m.append(sp.csr_matrix(M))
        self.lo.append(np.broadcast_to(np.asarray(lo, np.float64), (k,)))
        self.hi.append(np.broadcast_to(np.asarray(hi, np.float64), (k,)))
        self.g += group if isinstance(group, list) else [group] * k

    def add(self, M, b, group):
        """M x <= b (M csr (k, ncol); b scalar or (k,))."""
        self._put(M, -np.inf, b, group)

    def two(self, M, lim, group):
        """|M x| <= lim: one ranged row each."""
        lim = np.asarray(lim, np.float64)
        self._put(M, -lim, lim, group)

    def between(self, M, lo, hi, group):
        """lo <= M x <= hi."""
        self._put(M, lo, hi, group)

    def eq(self, M, v, group):
        """M x = v."""
        self._put(M, v, v, group)

    def lp(self, cost, col_lo, col_hi, lay):
        if not self.m:
            A, lo, hi = sp.csr_matrix((0, self.ncol)), np.zeros(0), np.zeros(0)
        else:
            A, lo, hi = sp.vstack(self.m, format="csr"), np.concatenate(self.lo), np.concatenate(self.hi)
        g = list(self.g)
        keep = ~_implied(A, lo, hi)
        if not keep.all():
            A, lo, hi, g = A[keep], lo[keep], hi[keep], [x for x, k in zip(g, keep) if k]
        return LP(np.asarray(cost, np.float64), A, lo, hi, np.asarray(col_lo, np.float64), np.asarray(col_hi, np.float64),
                  g, lay)


FORM_REL = 1.0e-9           # two rows whose entries, each divided by its row's largest, agree within this are one form


def _implied(A, lo, hi):
    """bool (rows,): the rows another row implies: the same linear form (equal up to a scale, FORM_REL), its range within
    theirs; of rows with one range the first is kept. Each form is posed once: a law posed twice on the same heights (a
    breakpoint's z'' under its vertical curve and its drive law, a join the map makes at both ends of a node, a pavement or
    a wall's room on a joined pair) is a pair of parallel rows, and the simplex's bases on them are singular or nearly so
    (Nanpu's block (-1, 1): 7.2k of its 88k rows, its first solve still not done after 88 min, #803)."""
    A = sp.csr_matrix(A)
    A.sort_indices()
    n = A.shape[0]
    cnt = np.diff(A.indptr)
    out = np.zeros(n, bool)
    if not n or not A.nnz:
        return out
    row = np.repeat(np.arange(n), cnt)
    pos = np.arange(A.nnz) - A.indptr[row]
    o = np.lexsort((-np.abs(A.data), row))
    full = cnt > 0
    sc = np.ones(n)
    sc[full] = A.data[o[A.indptr[:-1][full]]]          # (each row's largest entry, signed)
    k = int(cnt.max())
    key = np.zeros((n, 2 * k), np.int64)
    key[:, :k] = -1
    key[row, pos] = A.indices
    key[row, k + pos] = np.rint(A.data / sc[row] / FORM_REL).astype(np.int64)
    _u, cls, size = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    cls = cls.ravel()
    L, H = lo / sc, hi / sc
    neg = sc < 0
    L[neg], H[neg] = hi[neg] / sc[neg], lo[neg] / sc[neg]
    many = np.flatnonzero(full & (size[cls] > 1))
    for idx in np.split(many[np.argsort(cls[many], kind="stable")],
                        np.flatnonzero(np.diff(np.sort(cls[many], kind="stable"))) + 1):
        for i in idx:
            for j in idx:
                if i != j and not out[j] and L[j] >= L[i] and H[j] <= H[i] and (L[j] > L[i] or H[j] < H[i] or j < i):
                    out[i] = True
                    break
    return out


def _limit(c, u, key, most=False):
    """(k,) the least positive c[key] (per sample) within a sample step of each station u of the path: inf where none.
    most: the greatest."""
    s, v = np.asarray(c["s"], np.float64), np.asarray(c[key], np.float64)
    h = float(c["step"]) + 1e-9
    lo = np.searchsorted(s, u - h, "left")
    hi = np.searchsorted(s, u + h, "right")
    out = np.full(len(u), np.inf)
    for j, (a, b) in enumerate(zip(lo.tolist(), hi.tolist())):
        seg = v[a:b]
        seg = seg[seg > 0]
        if len(seg):
            out[j] = seg.max() if most else seg.min()
    return out


def _bounds(c, u):
    """{"curve": (k,), "drive": (k,)}: the largest |z''| at each station u of path c, 1 / its law's radius (inf: none).
    The drive law's is held to what the built line reads: the profile is the curve's heights at the samples (every
    samples.STEP_M), straight between them, so its second difference over the measure's chord C can exceed the curve's by
    up to 4 (h^2 / 8) z'' (a chord's three points, each off the curve by at most h^2 / 8 z'' on a line chorded between
    samples): the bound is that much under the law, C^2 / (C^2 + h^2 / 2) of it. (To go when the build reads the curve.)"""
    from . import laws as _laws
    from . import samples as _samples
    C = _laws.DRIVE_CHORD_M
    read = C * C / (C * C + _samples.STEP_M ** 2 / 2.0)
    curve = 1.0 / _limit(c, u, "R")
    u = np.asarray(u, np.float64)
    land = _land(c, u)
    if land.any() and c["curve"].length > 0:
        # (a road on its land: no stricter than its terrain's own, tau's z'' there, where its class has a curve law)
        own = np.abs(_curves.basis(c["curve"], u, 2) @ np.asarray(c["tau"], np.float64))
        curve = np.where(land & (curve > 0), np.maximum(curve, own), curve)
    return {"curve": curve, "drive": read / _limit(c, u, "drive")}


def _land(c, u):
    """(k,) bool: whether every sample within a sample step of each station u of path c is on land (laws: on the ground,
    not stacked), where the road follows its terrain's own curve."""
    land = np.asarray(c.get("land", np.zeros(len(c["s"]), bool)), bool)
    s = np.asarray(c["s"], np.float64)
    h = float(c["step"]) + 1e-9
    a = np.searchsorted(s, u - h, "left")
    b = np.searchsorted(s, u + h, "right")
    run = np.r_[0, np.cumsum(~land)]
    return run[b] - run[a] == 0


def _grade_span(c):
    """(lim, mid, glm): the grade law as the program and the measure apply it.
    lim (n_control - 1,): the bound of each control coefficient of the grade (curves.grade_rows: d_k is the grade's
    coefficient on [u_{k+1}, u_{k+4}] of the full knot vector u): the loosest of the segment limits its span covers (a
    span of one law is that law). Where every sample of its span is on land (laws), no stricter than the coefficient of
    tau, the road's own terrain curve: tau always holds its limit, so a road on its ground never has to leave it.
    mid, glm (k,): one exact row per segment stricter than the loosest limit of a coefficient whose span mixes laws: its
    midpoint and its own limit there (on land, no stricter than tau's own grade there). A span's single minimum spread
    a short stricter stretch over the whole span: a car park ramp's 5 m landing at 5 % held the ramp's first 16 m to
    5 % (#867)."""
    curve = c["curve"]
    g = np.asarray(c["glim"], np.float64)
    nc = curve.n_control
    if nc < 2 or not len(g):
        return np.full(max(nc - 1, 0), np.inf), np.zeros(0), np.zeros(0)
    u = curve.full
    s = np.asarray(c["s"], np.float64)
    i0 = np.clip(np.searchsorted(s, u[1:nc], "right") - 1, 0, len(g) - 1)
    i1 = np.clip(np.searchsorted(s, u[4:nc + 3], "left") - 1, 0, len(g) - 1)
    gg = np.where(g > 0, g, np.inf)
    lo_sp = np.array([gg[a:max(a, b) + 1].min() for a, b in zip(i0.tolist(), i1.tolist())])
    hi_sp = np.array([gg[a:max(a, b) + 1].max() for a, b in zip(i0.tolist(), i1.tolist())])
    mixed = hi_sp > lo_sp
    out = np.where(mixed, hi_sp, lo_sp)
    segs = sorted({j for k in np.flatnonzero(mixed).tolist() for j in range(i0[k], max(i0[k], i1[k]) + 1)
                   if gg[j] < hi_sp[k]})
    mid = ((s[segs] + s[np.minimum(np.asarray(segs, np.int64) + 1, len(s) - 1)]) / 2.0) if segs else np.zeros(0)
    glm = gg[segs] if segs else np.zeros(0)
    land = np.asarray(c.get("land", np.zeros(len(s), bool)), bool)
    if land.any():
        D, _den = _curves.grade_rows(curve)
        own = np.abs(np.asarray(D @ np.asarray(c["tau"], np.float64)).ravel())
        run = np.r_[0, np.cumsum(~land)]
        whole = run[i1 + 2] - run[i0] == 0          # (segments i0 .. i1: samples i0 .. i1 + 1)
        out = np.where(whole & np.isfinite(out), np.maximum(out, own), out)
        if segs:
            ownm = np.abs(np.asarray(_curves.basis(curve, mid, 1) @ np.asarray(c["tau"], np.float64)).ravel())
            glm = np.where(_land(c, mid), np.maximum(glm, ownm), glm)
    return out, mid, glm


def _grade_limit(c):
    """(n_control - 1,) the bound of each control coefficient of the grade (_grade_span): the loosest segment limit of
    its span, no stricter than tau's own grade on land."""
    return _grade_span(c)[0]


def _clears(couplings, why, ab, s, pid):
    """The "ge" couplings that are rows: of each clearance's pairs (sorted along the two paths) the first and last, and
    each whose two stations are CLEAR_STEP_M past the last kept's in all, or whose need differs from it."""
    by = {}
    for k, c in enumerate(couplings):
        if c[4] == "ge":
            by.setdefault(why[k], []).append(k)
    keep = []
    for ks in by.values():
        ks.sort(key=lambda k: (pid[ab[k, 0]], pid[ab[k, 1]], s[ab[k, 0]], s[ab[k, 1]]))
        last = None
        for j, k in enumerate(ks):
            su, sl = s[ab[k, 0]], s[ab[k, 1]]
            if (last is None or j == len(ks) - 1 or couplings[k][5] != couplings[last][5]
                    or pid[ab[k, 0]] != pid[ab[last, 0]] or pid[ab[k, 1]] != pid[ab[last, 1]]
                    or abs(su - s[ab[last, 0]]) + abs(sl - s[ab[last, 1]]) >= CLEAR_STEP_M):
                keep.append(k)
                last = k
    return sorted(keep)


def _under(chains, couplings):
    """{chain: (k,) its samples}: the lower samples of every clearance's pairs ("ge") that are a road on the ground (the
    chain's "road", problem.pose): each held at its ground's curve (tau) less FIT_TOL_M at least, the clearance made by
    the upper (AGENTS.md 3 and 5, #716); and those of a crossing's window beside its structure (the chain's "beside",
    problem.over), which keep their ground as those under it do (AGENTS.md 3: not dug under it for another structure)."""
    out = {}
    for p, c in enumerate(chains):
        road, by = c.get("road"), c.get("beside")
        if road is not None and by is not None and (np.asarray(road, bool) & np.asarray(by, bool)).any():
            out.setdefault(p, set()).update(np.flatnonzero(np.asarray(road, bool) & np.asarray(by, bool)).tolist())
    for c in couplings:
        if c[4] != "ge":
            continue
        road = chains[c[2]].get("road")
        i = c[3] % len(chains[c[2]]["t"])
        if road is not None and bool(road[i]):
            out.setdefault(c[2], set()).add(i)
    return {p: np.array(sorted(v), np.int64) for p, v in out.items()}


def _tubes(c):
    """[(first, end, height)] of a chain's tunnels, samples first .. end - 1; height: the higher of its entrances' ground."""
    t, tube = np.asarray(c["t"], np.float64), np.asarray(c["tube"], bool)
    edge = np.flatnonzero(np.diff(np.r_[False, tube, False].astype(np.int8)))
    return [(a, b, max(t[max(a - 1, 0)], t[min(b, len(t) - 1)])) for a, b in zip(edge[::2].tolist(), edge[1::2].tolist())]


def _bridged(chains, couplings, ab, off, tau, at):
    """(N,) the ground of every line on the ground, tau, but where a tunnel is under it (flat samples at): there, and along
    the roads joined to it as far past them as the ground over a tunnel is read (ground.BESIDE_M), the straight line
    between the ground at either side. The roads and tracks are followed through their joints: a roundabout or a slip road
    over a cutting is several short pieces, of which one may end in it. Pieces that nowhere come out of it keep tau."""
    from . import ground as _ground
    N = len(tau)
    on = np.concatenate([np.asarray(c["ground"], bool) for c in chains])
    i = np.concatenate([np.arange(a, b - 1) for a, b in zip(off[:-1], off[1:])]).astype(np.int64)
    ds = np.concatenate([np.diff(np.asarray(c["s"], np.float64)) for c in chains])
    joint = np.array([ab[k] for k, c in enumerate(couplings) if c[4] == "eq"], np.int64).reshape(-1, 2)
    a, b = np.r_[i, joint[:, 0]], np.r_[i + 1, joint[:, 1]]
    d = np.maximum(np.r_[ds, np.zeros(len(joint))], JOINT_M)
    keep = on[a] & on[b] & (a != b)
    a, b, d = a[keep], b[keep], d[keep]
    ends, first = np.unique(np.sort(np.c_[a, b], axis=1), axis=0, return_index=True)
    (a, b), d = ends.T, d[first]
    graph = sp.csr_matrix((d, (a, b)), (N, N))
    near = csgraph.dijkstra(graph, directed=False, indices=np.unique(at), min_only=True, limit=_ground.BESIDE_M[-1])
    hole = np.isfinite(near)
    flow = sp.csr_matrix((1.0 / d, (a, b)), (N, N))
    flow = flow + flow.T
    _n, comp = csgraph.connected_components(flow[hole][:, hole], directed=False)
    rim = np.asarray(flow[hole][:, ~hole].sum(axis=1)).ravel() > 0
    tau, inside = np.asarray(tau, np.float64), np.flatnonzero(hole)
    out = tau.copy()
    # (each net of roads by itself: solved with others beside it, its last bits were those of the company it had, and which
    # junctions are posed together is where the player came from, #916)
    for n in np.unique(comp[rim]):
        k = inside[comp == n]
        rest = np.setdiff1d(np.arange(N), k)
        rows = sp.diags(np.asarray(flow[k].sum(axis=1)).ravel()) - flow[k][:, k]
        out[k] = spsolve(rows.tocsc(), flow[k][:, rest] @ tau[rest])
    return out


def _lifts(chains, couplings, ab, at_tau, off):
    """[(flat samples (k,), the most height of each (k,))] of the tunnels, one group a price in the first solve,
    where a tunnel has no room at its entrances' height:
    - under a line on the ground: the tunnel's samples under it (the clearance's), at most that clearance under the line's own
      ground (at_tau (N,); across a cutting the heightmap reads under the line too, _bridged, no higher than the tunnel at its own
      most needs). A crossing at the tunnel's mouth asks for the clearance over the open approach too: that is the tunnel's
      way under the line as well, or the line went up for nothing over it (Vienna's Breitenleer, 2.5 m);
    - under the ground over it (the chain's "most", laws.under_ground): the tunnel's own stretch, at most that.
    So the tunnel goes down for both, as far as its approaches' laws let it, and the line above takes what is left. A line that
    stands over its ground for another reason, the tunnel far under it, pays nothing here (Vienna's Kennedybruecke, whose streets
    also cross the railway's cutting beside the tunnel)."""
    tubes = [_tubes(c) for c in chains]
    asks, under = {}, {}
    for k, c in enumerate(couplings):
        if c[4] == "ge" and chains[c[0]]["ground"][c[1] % len(chains[c[0]]["t"])]:
            asks.setdefault((c[0], c[2]), []).append(k)
    asks = {(p, q): ks for (p, q), ks in asks.items()
            if any(chains[q]["tube"][couplings[k][3] % len(chains[q]["t"])] for k in ks)}
    own = _bridged(chains, couplings, ab, off, at_tau, ab[[k for ks in asks.values() for k in ks], 0]) if asks else at_tau
    for ks in asks.values():
        for k in ks:
            c = couplings[k]
            j, need = c[3] % len(chains[c[2]]["t"]), float(c[5])
            top = next((h for a, b, h in tubes[c[2]] if a <= j < b), float(chains[c[2]]["t"][j]))   # (the approach's, its own ground)
            most, u = float(chains[c[2]]["most"][j]), int(ab[k, 0])
            room = max(at_tau[u], min(own[u], most + need)) - need
            if room < top:
                rows, low = under.setdefault((c[0], c[2]), {}), int(ab[k, 1])
                rows[low] = min(room, rows.get(low, np.inf))
    out = [(np.array(sorted(v), np.int64), np.array([v[u] for u in sorted(v)])) for _k, v in sorted(under.items())]
    for p, c in enumerate(chains):
        most = np.asarray(c["most"], np.float64)
        for a, b, top in tubes[p]:
            low = np.flatnonzero(most[a:b] < top) + a
            for run in np.split(low, np.flatnonzero(np.diff(low) > 1) + 1) if len(low) else ():
                out.append((int(off[p]) + run, most[run]))
    return out


def _portals(chains):
    """[(chain p, station, the approach road's line there)]: each end of a tunnel (chain "tube") whose other side is a road
    on the ground, whether its earthwork costs anything or not (within a crossing's reach it costs nothing, laws.yields: left
    out, Vienna's Rautenweg's entrances stood 3 m under their approaches' line, #1064): the station of the member boundary between the two samples, the
    approach's terrain at its sample; and each end of a tunnel joined to nothing (chain "mouths"), at the ground there."""
    out = []
    for p, c in enumerate(chains):
        out += [(p, float(e), float(np.interp(e, c["s"], c["t"]))) for e in c["mouths"]]
        tube, on, s = np.asarray(c["tube"], bool), np.asarray(c["ground"], bool), np.asarray(c["s"], np.float64)
        for i in np.flatnonzero(tube[:-1] != tube[1:]).tolist():
            a, b = (i, i + 1) if not tube[i] else (i + 1, i)           # (the approach's sample, the tube's)
            if not on[a]:
                continue
            st = np.asarray(c["starts"], np.float64)
            at = st[(st > min(s[a], s[b]) - 1e-9) & (st <= max(s[a], s[b]) + 1e-9)]
            # (the entrance's own sample: samples.grid puts one at each part start, or within EVENT_MERGE_M of it, and
            # a breakpoint on it; read off its row, not a hair beside it, #755)
            e = float(at[0]) if len(at) else float(s[b])
            out.append((p, float(s[a] if abs(s[a] - e) < abs(s[b] - e) else s[b]), float(c["t"][a])))
    return out


def _profile(chains, joined, off, coff, N, Z):
    """[(chain p, rows csr (m, N), cover (m,))]: each tunnel's profile the user's rule gives (#412: "a curve between the two
    ends having the same grade as the end at the junction point and then curved between the ends to meet these grades at
    the calculated junction points"; #451: past its last junction, where the map stops in the rock, it runs level from that
    junction). Rows z(s) - the cubic's height at s = 0, for stations s of the tube, the
    cubic written on its own two ends' heights and grades, as the build reads them: the first and last tube sample's
    height, the grade of the segment out of the tube there (linear in the controls); the curve's height off it at every
    PROFILE_EVERY-th sample of the tube, each costing the metres it stands for:
    - an end with a road outside it in its chain is a junction: its height and the grade there;
    - an end the map joins to another road (joined: flat sample indices of the couplings "eq"), and the mouths of a
      tunnel joined to nothing (chain "mouths"), its height, the grade free:
      the cubic straightens into it (zero curvature);
    - an end with neither is free: with a junction at the other end the tube runs level from it; with none the profile
      is its reference's (problem.reference)."""
    out = []
    for p, c in enumerate(chains):
        tube = np.asarray(c["tube"], bool)
        if not tube.any() or c["curve"].length <= 0:
            continue
        curve, s = c["curve"], np.asarray(c["s"], np.float64)
        u, nc = curve.full, curve.n_control
        n = len(s)
        edges = np.flatnonzero(np.diff(np.r_[0, tube.astype(np.int8), 0]))
        for i0, i1 in zip(edges[::2].tolist(), (edges[1::2] - 1).tolist()):
            s0, s1 = float(s[i0]), float(s[i1])
            mouth = len(c["mouths"]) > 0
            k0 = "A" if i0 > 0 else "B" if mouth or off[p] + i0 in joined else None
            k1 = "A" if i1 < n - 1 else "B" if mouth or off[p] + i1 in joined else None
            L = s1 - s0
            if L <= 0 or (k0 is None and k1 is None):
                continue
            row = lambda i: sp.csr_matrix(Z[int(off[p]) + i])
            z0, z1 = row(i0), row(i1)
            g0 = (row(i0) - row(i0 - 1)) * (L / (s[i0] - s[i0 - 1])) if i0 > 0 else None
            g1 = (row(i1 + 1) - row(i1)) * (L / (s[i1 + 1] - s[i1])) if i1 < n - 1 else None
            one = lambda u_: np.ones_like(u_)
            if (k0, k1) == ("A", "A"):
                terms = [(z0, lambda u_: 2 * u_ ** 3 - 3 * u_ ** 2 + 1), (g0, lambda u_: u_ ** 3 - 2 * u_ ** 2 + u_),
                         (z1, lambda u_: -2 * u_ ** 3 + 3 * u_ ** 2), (g1, lambda u_: u_ ** 3 - u_ ** 2)]
            elif (k0, k1) == ("A", "B"):
                terms = [(z0, lambda u_: 1 - 1.5 * u_ ** 2 + 0.5 * u_ ** 3), (z1, lambda u_: 1.5 * u_ ** 2 - 0.5 * u_ ** 3),
                         (g0, lambda u_: u_ - 1.5 * u_ ** 2 + 0.5 * u_ ** 3)]
            elif (k0, k1) == ("B", "A"):
                terms = [(z0, lambda u_: 1 - u_ + (u_ ** 3 - u_) / 2), (z1, lambda u_: u_ - (u_ ** 3 - u_) / 2),
                         (g1, lambda u_: (u_ ** 3 - u_) / 2)]
            elif (k0, k1) == ("B", "B"):
                terms = [(z0, lambda u_: 1 - u_), (z1, lambda u_: u_)]
            elif k0 is not None:
                terms = [(z0, one)]             # (level from the junction at its start)
            else:
                terms = [(z1, one)]             # (level into the junction at its end)
            idx = np.unique(np.r_[np.arange(i0, i1 + 1, PROFILE_EVERY), i1])
            q = (s[idx] - s0) / L
            R = Z[int(off[p]) + idx]
            for row_, poly in terms:
                R = R - sp.csr_matrix(poly(q)[:, None]) @ row_
            cover = np.gradient(s[idx]) if len(idx) > 1 else np.ones(1)
            out.append((p, sp.csr_matrix(R), cover))
    return out


def _law_rows(chains, coff, N, bp_at, Dd, span):
    """The rows of the laws that may give way (the user, 2026-12-23, #555), lo - excess <= row x controls <= hi + excess, the
    excess in g: {M csr (k, N), lim (k,) the larger of |lo| and hi, lo (k,), hi (k,): the class's own limit either way, and its
    terrain's the way its terrain goes alone (AGENTS.md 3), a grade no steeper than its ground is there: tau rings where its
    pieces are short, and read off tau alone a busway at Vienna's Kennedybruecke climbed at 19 % over flat ground,
    g (k,): the g a unit of the row is, m (k,): the metres of road it stands for, times how its speed weighs a grade,
    group [("grade" | "curve" | "drive", path)], at (k,): its station on the path}.
    - z'' at each breakpoint, by its vertical curve law and by its drive law, a row each: v^2 |z''| / g, v the speed the
      law is read at. The curve law's is the road's own there (the chain's "v", laws.driven), so a fast road resists by
      itself; the drive law's is the speed it is written at, its class's (laws.drive_radius);
    - the grade's coefficients and the segments of _grade_span: the grade is the g along the road, times (v / REF)^2."""
    from . import laws as _laws
    M, lim, lows, highs, g, m, group, where = [], [], [], [], [], [], [], []

    def sided(most, own, down, up):         # (most: with the terrain's, own: the class's; down, up: the terrain's least and most)
        lim.append(most)
        lows.append(-np.clip(-down, np.minimum(own, most), most))
        highs.append(np.clip(up, np.minimum(own, most), most))
    for p, c in enumerate(chains):
        curve, off_land = c["curve"], {**c, "land": np.zeros(len(c["s"]), bool)}
        D, den = _curves.grade_rows(curve)
        if not D.shape[0]:
            continue
        glim, mid, glm = _grade_span(c)
        on = np.flatnonzero(np.isfinite(glim))
        u = curve.full
        at = np.r_[(u[1:curve.n_control] + u[4:curve.n_control + 3])[on] / 2.0, mid]
        R = sp.vstack([D[on], _curves.basis(curve, mid, 1)], format="csr") if len(mid) else D[on]
        M.append(_shift(R, int(coff[p]), N))
        own = _grade_span(off_land)
        s = np.asarray(c["s"], np.float64)
        rise = np.diff(np.asarray(c["t"], np.float64)) / np.maximum(np.diff(s), 1e-9)      # (its ground's grade, one a segment)
        first = np.clip(np.searchsorted(s, np.r_[u[1:curve.n_control][on], mid] + 1e-9, "right") - 1, 0, len(rise) - 1)
        last = np.clip(np.searchsorted(s, np.r_[u[4:curve.n_control + 3][on], mid] - 1e-9, "left") - 1, first, len(rise) - 1)
        sided(np.r_[glim[on], glm], np.r_[own[0][on], own[2]], np.array([rise[a:b + 1].min() for a, b in zip(first, last)]),
              np.array([rise[a:b + 1].max() for a, b in zip(first, last)]))
        g.append(np.ones(len(at)))
        ds = np.r_[np.diff(s), 0.0]
        seg = ds[np.clip(np.searchsorted(s, mid, "right") - 1, 0, len(s) - 1)]
        m.append(np.r_[den[on] / 3.0, seg] * (_speed(c, at) * 3.6 / _laws.REF_KMH) ** 2)
        group += [("grade", p)] * len(at)
        where.append(at)
    k0 = 0
    for p, u in bp_at:
        c = chains[p]
        rows = np.arange(k0, k0 + len(u))
        k0 += len(u)
        b, own = _bounds(c, u), _bounds({**c, "land": np.zeros(len(c["s"]), bool)}, u)["curve"]
        bend = np.asarray(_curves.basis(c["curve"], u, 2) @ np.asarray(c["tau"], np.float64)).ravel()
        cv, dr = np.where(b["curve"] > 0, b["curve"], np.inf), np.where(b["drive"] > 0, b["drive"], np.inf)
        # (the drive law's radius is V^2 / (DRIVE_LIFT_G g), V its class's speed: V^2 / g is DRIVE_LIFT_G times it)
        for law, least, per in (("curve", cv, _speed(c, u) ** 2 / _laws.DRIVE_G),
                                ("drive", dr, _laws.DRIVE_LIFT_G * _limit(c, u, "drive"))):
            on = np.flatnonzero(np.isfinite(least))
            if len(on):
                M.append(Dd[rows[on]])
                sided(least[on], own[on] if law == "curve" else least[on], bend[on], bend[on])
                g.append(per[on])
                m.append(span[rows[on]])
                where.append(np.asarray(u, np.float64)[on])
                group += [(law, p)] * len(on)
    if not M:
        return dict(M=sp.csr_matrix((0, N)), lim=np.zeros(0), lo=np.zeros(0), hi=np.zeros(0), g=np.zeros(0),
                    m=np.zeros(0), group=[], at=np.zeros(0))
    return dict(M=sp.vstack(M, format="csr"), lim=np.concatenate(lim), lo=np.concatenate(lows), hi=np.concatenate(highs),
                g=np.concatenate(g), m=np.concatenate(m), group=group, at=np.concatenate(where))


def _tie_rows(couplings, off, ab, Z, chains, sl):
    """The rows of the ties we infer (a pavement's "lean": two roads side by side at one level), each
    |row x controls| <= lim + excess, the excess in m: {M csr (k, N), lim (k,), m (k,): the metres of road it stands for
    (its sample's, shared by the sample's rows with the same road), k: its coupling}. The map does not make them, so they
    give way to what it does make (the coordinator on #555): on Yan'an Road a ramp's ground part leaves the primary at
    their join and is 6.35 m over it 160 m on, where its deck starts; held beside it all along, all of Yan'an had no
    answer."""
    ks = [k for k, c in enumerate(couplings) if c[4] == "lean"]
    if not ks:
        return dict(M=sp.csr_matrix((0, Z.shape[1])), lim=np.zeros(0), m=np.zeros(0), k=[])
    a, j, t = ab[ks, 0], ab[ks, 1].copy(), np.zeros(len(ks))
    j1 = j.copy()
    for i, k in enumerate(ks):
        # (the foot is between b's samples j and j + 1 at t of the way, on the line between them: its height is theirs
        # interpolated, read off their rows, #755)
        pb = couplings[k][2]
        j1[i], t[i] = min(j[i] + 1, off[pb + 1] - 1), float(couplings[k][6])
    M = _curves.exact(sp.csr_matrix(Z[a] - (sp.diags(1.0 - t) @ Z[j] + sp.diags(t) @ Z[j1])))
    key = np.array([(x, couplings[k][2]) for x, k in zip(a.tolist(), ks)], np.int64)
    _u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return dict(M=M, lim=np.array([float(couplings[k][5]) for k in ks]), m=sl[a] / cnt[np.ravel(inv)], k=ks)


PAST_G = 1.0e-3             # g: an excess under it is round-off, not a law given way
PAST_M = 0.01               # m: a tie's


def past(problem, lp, x):
    """[{law, road, g, total, at [x, y]}] of the laws the answer x gave way at, one per road and law, the most g first: the
    most it is past its limit, the g the road is left with there (total: its grade, or v^2 |z''| / g at the law's speed)
    and the place. Of a chain with "kept" (first station, last), whose heights are no answer past them (junctions), between
    them alone."""
    laws, base = lp.lay["laws"], lp.lay["base"]
    k = len(laws["lim"])
    e = np.asarray(x[base:base + 4 * k], np.float64).reshape(4, k).sum(axis=0)
    total = np.abs(laws["M"] @ np.asarray(x[:lp.lay["N"]], np.float64)) * laws["g"]
    most = {}
    for i in np.flatnonzero(e > PAST_G).tolist():
        g = laws["group"][i]
        lo, hi = problem.chains[g[1]].get("kept", (-np.inf, np.inf))
        if not lo - 1e-6 <= laws["at"][i] <= hi + 1e-6:
            continue
        if g not in most or e[i] > e[most[g]]:
            most[g] = i
    out = []
    for (law, p), i in sorted(most.items(), key=lambda kv: -e[kv[1]]):
        c = problem.chains[p]
        s, xy = np.asarray(c["s"], np.float64), np.asarray(c["xy"], np.float64)
        out.append({"law": law, "road": problem.names[p], "g": round(float(e[i]), 4), "total": round(float(total[i]), 4),
                    "at": [round(float(np.interp(laws["at"][i], s, xy[:, q])), 1) for q in (0, 1)]})
    return out


def parted(problem, lp, x):
    """[{tie, roads [a, b], m, total, at [x, y]}] of the inferred ties the answer x gave way at (_tie_rows), one per pair
    of roads, the most m first: the most it is past its limit, how far apart the two stand there and the place."""
    ties = lp.lay["ties"]
    k = len(ties["lim"])
    at = lp.lay["base"] + 4 * len(lp.lay["laws"]["lim"])
    e = np.asarray(x[at:at + 2 * k], np.float64).reshape(2, k).sum(axis=0) if k else np.zeros(0)
    most = {}
    for i in np.flatnonzero((e > PAST_M) & (np.asarray(ties["k"], np.int64) >= 0)).tolist():
        c = problem.couplings[ties["k"][i]]
        g = tuple(sorted((c[0], c[2])))
        if g not in most or e[i] > e[most[g]]:
            most[g] = i
    out = []
    for i in sorted(most.values(), key=lambda i: -e[i]):
        c = problem.couplings[ties["k"][i]]
        xy = np.asarray(problem.chains[c[0]]["xy"], np.float64)
        out.append({"tie": "pavement", "roads": [problem.names[c[0]], problem.names[c[2]]],
                    "m": round(float(e[i]), 3), "total": round(float(e[i] + ties["lim"][i]), 3),
                    "at": [round(float(v), 1) for v in xy[c[1] % len(xy)][:2]]})
    return out


def _speed(c, u):
    """(k,) m/s: the fastest a road is driven (the chain's "v") within a sample step of each station u of its path."""
    v = _limit(c, u, "v", most=True)
    return np.where(np.isfinite(v), v, float(np.max(c["v"])))


def width(c):
    """The columns chain c has among the first N of the program: its control heights, then its cross slopes (surfaces)."""
    return c["curve"].n_control + int(np.count_nonzero(c.get("tilt", ())))


def _slope_map(chains, off, coff, N):
    """(E csr (n, N), bank0 (n,)): each sample's cross slope is bank0 + E x."""
    rows, cols = [], []
    for p, c in enumerate(chains):
        k = np.flatnonzero(c.get("tilt", ()))
        rows.append(off[p] + k)
        cols.append(coff[p] + c["curve"].n_control + np.arange(len(k)))
    rows, cols = np.concatenate(rows).astype(np.int64), np.concatenate(cols).astype(np.int64)
    return (sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(int(off[-1]), N)),
            np.concatenate([np.asarray(c.get("bank0", np.zeros(len(c["s"]))), np.float64) for c in chains]))


def _surface_rows(problem, off, coff, N, Z, E, bank0):
    """(csr (k, N), rhs (k,), [coupling]) of the "on" couplings (surfaces): the heights, the tangents, the cross slopes."""
    chains = problem.chains
    who = [k for k, c in enumerate(problem.couplings) if c[4] == "on"]
    if not who:
        return None
    cs = [problem.couplings[k] for k in who]
    pa, ia, pb, jb = np.array([c[:4] for c in cs], np.int64).T
    d, t, cos, sin = np.array([(c[5], c[6], *c[7]) for c in cs], np.float64).T
    height, tangent = np.array([(bool(c[8]), bool(c[9])) for c in cs]).T
    s, off = np.concatenate([np.asarray(c["s"], np.float64) for c in chains]), np.asarray(off, np.int64)
    a, j = off[pa] + ia, off[pb] + jb
    j1 = np.minimum(j + 1, off[pb + 1] - 1)
    ds = s[j1] - s[j]
    by = lambda v, M: sp.diags(v) @ M
    e, b = by(1.0 - t, E[j]) + by(t, E[j1]), (1.0 - t) * bank0[j] + t * bank0[j1]
    grade = _grades(chains, coff, N, pb, s[j] + t * ds)
    per = np.where(ds > 0, 1.0 / np.where(ds > 0, ds, 1.0), 0.0)
    de, db = by(per, E[j1] - E[j]), np.where(ds > 0, (bank0[j1] - bank0[j]) / np.where(ds > 0, ds, 1.0), 0.0)
    leans = np.diff(E.indptr)[a] > 0
    rows = (Z[a] - by(1.0 - t, Z[j]) - by(t, Z[j1]) - by(d, e),
            _grades(chains, coff, N, pa, s[a]) - by(cos, grade) + by(sin, e) - by(d * cos, de),
            E[a] - by(sin, grade) - by(cos, e))
    rhs = np.stack([d * b, d * cos * db - sin * b, cos * b - bank0[a]], axis=1)
    use = np.stack([height, tangent, leans], axis=1)
    k, what = np.nonzero(use)           # (a coupling's rows after each other: its height, its tangent, its cross slope)
    if not len(k):
        return None
    return _curves.exact(sp.vstack(rows, format="csr")[what * len(who) + k]), rhs[k, what], [who[i] for i in k.tolist()]


def _grades(chains, coff, N, p, s):
    """csr (k, N): the grade of chain p[i]'s curve at its station s[i]."""
    order = np.argsort(p, kind="stable")
    M = sp.vstack([_shift(_curves.basis(chains[q]["curve"], s[at], 1), int(coff[q]), N)
                   for at in np.split(order, np.flatnonzero(np.diff(p[order])) + 1) for q in (int(p[at[0]]),)], format="csr")
    back = np.empty(len(order), np.int64)
    back[order] = np.arange(len(order))
    return M[back]


def _ease_rows(chains, off, E):
    """{as _tie_rows'}, its "k" the chain p as -1 - p: the height of a carriageway's
    edge over its line changes by what it may ease to the next sample (surfaces), to a road level across where the unknowns
    stop. It gives way where two surfaces the road joins are nearer each other than that takes."""
    at, edge, ease, m, k = [], [], [], [], []
    for p, c in enumerate(chains):
        on = np.asarray(c.get("tilt", ()), bool)
        if not on.any():
            continue
        s, given = np.asarray(c["s"], np.float64), on & ~np.isfinite(np.asarray(c["leans"], np.float64))
        i = np.flatnonzero((on[:-1] | on[1:]) & ~(given[:-1] & given[1:]))      # (both on a surface: it decides)
        at.append(int(off[p]) + i)
        edge.append(np.asarray(c["lane"], np.float64)[i])
        ease.append(np.asarray(c["ease"], np.float64)[i])
        m.append(s[i + 1] - s[i])
        k += [-1 - p] * len(i)
    if not k:
        return dict(M=[], lim=[], m=[], k=[])
    at, edge, ease, m = (np.concatenate(v) for v in (at, edge, ease, m))
    return dict(M=[sp.csr_matrix(sp.diags(edge) @ (E[at + 1] - E[at]))], lim=edge * ease * m, m=m, k=k)


def _near_rows(chains, off, Z, E, bank0, sl, under):
    """{as _ease_rows', "lo" and "hi" the least and the most}: a chain's height where its pavement goes on into a road that has its
    heights already (its "near", junctions): at t of the way from its sample j to the next, d m to its left, the height v there
    within most. And a connector's ground under a structure (under, _under's): its ends are its junctions', and held to it to the
    last mm as a junction's roads are it had no answer (the M1's), so there it gives way as little as it must."""
    near = [[(j, t, d, v - most, v + most) for j, t, d, v, most in c.get("near", ())] for c in chains]
    for p, idx in under.items():
        if chains[p].get("held"):
            floor = np.asarray(Z[off[p] + idx] @ _taus(chains)).ravel() - _curves.FIT_TOL_M
            near[p] += [(int(i), 0.0, 0.0, float(v), np.inf) for i, v in zip(idx, floor)]
    p = np.repeat(np.arange(len(chains)), [len(v) for v in near])
    if not len(p):
        return dict(M=[], lo=[], hi=[], m=[], k=[])
    j, t, d, lo, hi = np.array([v for rows in near for v in rows], np.float64).T
    a = np.asarray(off, np.int64)[p] + j.astype(np.int64)
    b = np.minimum(a + 1, np.asarray(off, np.int64)[p + 1] - 1)
    by = lambda v, M: sp.diags(v) @ M
    M = by(1.0 - t, Z[a] + by(d, E[a])) + by(t, Z[b] + by(d, E[b]))
    bank = d * ((1.0 - t) * bank0[a] + t * bank0[b])
    return dict(M=[sp.csr_matrix(M)], lo=(lo - bank).tolist(), hi=(hi - bank).tolist(), m=sl[a].tolist(), k=(-1 - p).tolist())


def _corner_rows(chains, off, coff, N, E, bank0, unit):
    """{as _near_rows', "cost" what a m of its excess costs}: the two legs of a corner tighter than its lanes at one height at their inside edge
    (surfaces.corners). A step there is a metre of road bent by so much, and is weighed against the earth as a vertical
    curve is (CURVE_SHARE of LAW_W up to LAW_KNEE_G, all of it past that), not before it (m 0: _tie_rows' order): before it, 3 cm
    at a kink of Compiegne's ring lifted a primary 0.9 m."""
    M, lo, hi, cost, k = [], [], [], [], []
    for p, c in enumerate(chains):
        s = np.asarray(c["s"], np.float64)
        for a, b, d in c.get("corners", ()):
            row, bank = sp.csr_matrix((1, N)), 0.0
            for at, sign in ((a, 1.0), (b, -1.0)):
                j = int(np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(s) - 2))
                t, i = (at - s[j]) / (s[j + 1] - s[j]), int(off[p]) + j
                row = row + sign * (_shift(_curves.basis(c["curve"], [at]), int(coff[p]), N) + d * ((1.0 - t) * E[i] + t * E[i + 1]))
                bank += sign * d * ((1.0 - t) * bank0[i] + t * bank0[i + 1])
            for free, share in ((0.0, CURVE_SHARE), (LAW_KNEE_G, 1.0 - CURVE_SHARE)):
                M.append(row)
                lo.append(-bank - free)
                hi.append(-bank + free)
                cost.append(share * LAW_W * unit[p])
                k.append(-1 - p)
    return dict(M=M, lo=lo, hi=hi, m=[0.0] * len(M), k=k, cost=cost)


def _taus(chains):
    """(N,) the chains' tau, 0 at their cross slopes' columns."""
    return np.concatenate([np.r_[np.asarray(c["tau"], np.float64), np.zeros(width(c) - c["curve"].n_control)] for c in chains])


def _stiff(c, at):
    """The price of bending and twist at stations at of the chain: BEND_GROUND where it costs earthwork, BEND where not."""
    return BEND + (BEND_GROUND - BEND) * np.interp(at, np.asarray(c["s"], np.float64), np.asarray(c["w"], np.float64) > 0)


def _energy(chains, off, N, Z, E, bp_at, Dd, unit, w, sl, lane, ref):
    """(csr (N, N), (N,)): the quadratic costs 0.5 y'H y + q'y of the first N unknowns y, positive definite: each path's
    bending and its lean's twist, exact integrals, and the tie to the reference (the module's docstring). Dd: z'' at the
    breakpoints bp_at. One product for all the paths: a product a path, each as wide as the program, costs paths x controls."""
    H = sp.csr_matrix((N, N))
    if bp_at:
        # (z'' runs straight from a to b over h m: its square's integral is h (a^2 + a b + b^2) / 3; a span's price is its mean.
        # h: the span after each breakpoint, none after a path's last)
        h = np.concatenate([np.r_[2.0 * unit[p] * np.diff(u) * _stiff(chains[p], u[:-1, None] + np.diff(u)[:, None] * np.linspace(0.1, 0.9, 5)).mean(axis=1), 0.0]
                            for p, u in bp_at])
        H = Dd.T @ sp.diags([(h + np.r_[0.0, h[:-1]]) / 3.0, h[:-1] / 6.0, h[:-1] / 6.0], [0, 1, -1]) @ Dd
    if E.nnz:
        pid = np.repeat(np.arange(len(chains)), np.diff(off))
        s, stiff = np.concatenate([np.asarray(c["s"], np.float64) for c in chains]), np.where(w > 0, BEND_GROUND, BEND)
        half = np.maximum.reduceat(lane, off[:-1])[pid[1:]]
        G = E[1:] - E[:-1]
        price = np.where(pid[1:] == pid[:-1], (stiff[1:] + stiff[:-1]) * unit[pid[1:]] * half ** 2 / np.maximum(np.diff(s), JOINT_M), 0.0)
        H = H + G.T @ sp.diags(price) @ G
    per = np.repeat(unit, np.diff(off)) * sl
    mass = 2.0 * TIE * np.maximum(np.asarray(Z.T @ per).ravel() + np.asarray(E.T @ (per * lane ** 2)).ravel(), QUAD_LEAST)
    return sp.csr_matrix(H + sp.diags(mass)), -mass * ref


def program(problem):
    """The LP of the problem, x = [c (N control heights), P, Q (z's controls that cost: c - ref = P - Q, the earthwork's
    P + Q), PP, PQ (a tunnel entrance's height off its
    approach's), TP, TQ (a tube's control height off its profile, _profile)]."""
    chains, couplings, why = problem.chains, problem.couplings, problem.why
    off, ab = _flat(chains, couplings)
    n = int(off[-1])
    coff = np.r_[0, np.cumsum([width(c) for c in chains])].astype(np.int64)
    N = int(coff[-1])
    Z = sp.block_diag([sp.hstack([b, sp.csr_matrix((b.shape[0], width(c) - b.shape[1]))], format="csr")
                       for c in chains for b in [_curves.basis(c["curve"], c["s"])]], format="csr")
    E, bank0 = _slope_map(chains, off, coff, N)
    s_flat = np.concatenate([np.asarray(c["s"], np.float64) for c in chains])
    pid = np.repeat(np.arange(len(chains)), np.diff(off))
    t = np.concatenate([np.asarray(c["t"], np.float64) for c in chains])
    w = np.concatenate([np.asarray(c["w"], np.float64) for c in chains])
    sl = np.zeros(n)                    # (each sample's metres of path: half of each segment it ends)
    for p, c in enumerate(chains):
        ds = np.asarray(c["ds"], np.float64)
        sl[off[p]:off[p + 1] - 1] += ds / 2.0
        sl[off[p] + 1:off[p + 1]] += ds / 2.0
    cost = w > 0
    per_m = np.where(sl > 0, w / np.maximum(sl, 1e-9), 0.0)
    # (the median earthwork weight per m, of each piece solved on its own: chain "piece", intersections)
    piece = np.array([c.get("piece", 0) for c in chains], np.int64)
    of = piece[pid]
    unit = np.array([float(np.median(per_m[(per_m > 0) & (of == g)])) if ((per_m > 0) & (of == g)).any() else 1.0
                     for g in range(int(piece.max(initial=0)) + 1)])[piece]              # (per chain)
    wc = np.asarray(Z.T @ w).ravel()
    # (leaning costs the earth it moves: half its half width, m of height a unit of cross slope)
    lane = np.concatenate([np.asarray(c.get("lane", np.zeros(len(c["s"]))), np.float64) for c in chains])
    wc += np.asarray(E.T @ (w * lane / 2.0)).ravel()
    tau, ref = (np.concatenate([np.r_[np.asarray(c[k], np.float64), np.zeros(width(c) - c["curve"].n_control)] for c in chains])
                for k in ("tau", "ref"))
    mw = np.flatnonzero(wc > 0)
    m = len(mw)
    # (the breakpoints: z'' at each, the curve and drive laws there)
    bp_at = [(p, c["curve"].knots) for p, c in enumerate(chains) if c["curve"].length > 0]
    Dd = sp.vstack([_shift(_curves.basis(chains[p]["curve"], u, 2), int(coff[p]), N) for p, u in bp_at], format="csr") \
        if bp_at else sp.csr_matrix((0, N))
    span = np.concatenate([(np.r_[u[1:], u[-1]] - np.r_[u[0], u[:-1]]) / 2.0 for _p, u in bp_at]) if bp_at else np.zeros(0)
    portals = _portals(chains)
    kp = len(portals)
    Zp = sp.vstack([_shift(_curves.basis(chains[p]["curve"], [s], 0), int(coff[p]), N) for p, s, _h in portals],
                   format="csr") if kp else sp.csr_matrix((0, N))
    joined = set(ab[[k for k, c in enumerate(couplings) if c[4] == "eq"]].ravel().tolist())
    tubes = _profile(chains, joined, off, coff, N, Z)
    Rt = _curves.exact(sp.vstack([r for _p, r, _w in tubes], format="csr")) if tubes else sp.csr_matrix((0, N))
    kt = Rt.shape[0]
    laws = _law_rows(chains, coff, N, bp_at, Dd, span)
    kl = len(laws["lim"])
    lifts = _lifts(chains, couplings, ab, np.asarray(Z @ tau).ravel(), off)
    ku = len(lifts)
    base = N + 2 * m + 2 * kp + 2 * kt + ku
    ties = _tie_rows(couplings, off, ab, Z, chains, sl)
    under = _under(chains, couplings)
    ease, near = _ease_rows(chains, off, E), _near_rows(chains, off, Z, E, bank0, sl, under)
    corner = _corner_rows(chains, off, coff, N, E, bank0, unit)
    price = corner.pop("cost")
    for name, more in corner.items():
        near[name] = near[name] + more
    if ease["M"] or near["M"]:
        ties = dict(M=sp.vstack([ties["M"]] + ease["M"] + near["M"], format="csr"), lim=np.r_[ties["lim"], ease["lim"], np.zeros(len(near["m"]))],
                    m=np.r_[ties["m"], ease["m"], near["m"]], k=ties["k"] + ease["k"] + near["k"])
    kq = len(ties["lim"])
    wq = np.r_[np.zeros(kq - len(price)), price]
    own = ties["lim"][:kq - len(near["m"])]
    ties["lo"], ties["hi"] = np.r_[-own, near["lo"]], np.r_[own, near["hi"]]
    meets = [(p, end, *_curves.held_end(c["curve"], end, at)) for p, c in enumerate(chains) for end, at in c.get("meet", ())]
    km = 3 * len(meets)
    past_ = 4 * kl + 2 * kq + 2 * km    # (the excesses' columns: the laws', the ties', then what a road is off where it goes on)
    ncol = base + past_
    rows = _Rows(ncol)
    Zc = _shift(Z, 0, ncol)

    def sample_rows(ia, ib):
        return Zc[ia] - Zc[ib]
    eq = _joined(couplings, ab)
    if eq:
        e = np.asarray(eq)
        rows.eq(sample_rows(ab[e, 0], ab[e, 1]), 0.0, [why[k] for k in eq])
    # (grade of a at its station = factor x b's: the grades read off the curves' derivative rows)
    for k, c in enumerate(couplings):
        if c[4] == "grade":
            pa, ia, pb, ib = c[:4]
            sa = float(chains[pa]["s"][ia % len(chains[pa]["s"])])
            sb = float(chains[pb]["s"][ib % len(chains[pb]["s"])])
            Ga = _shift(_curves.basis(chains[pa]["curve"], [sa], 1), int(coff[pa]), ncol)
            Gb = _shift(_curves.basis(chains[pb]["curve"], [sb], 1), int(coff[pb]), ncol)
            rows.eq(Ga - float(c[5]) * Gb, 0.0, why[k])
    got = _surface_rows(problem, off, coff, N, Z, E, bank0)
    if got:
        rows.eq(_shift(got[0], 0, ncol), got[1], [("on", k) for k in got[2]])
    ge = _clears(couplings, why, ab, s_flat, pid)
    if ge:
        g = np.asarray(ge)
        rows.add(-sample_rows(ab[g, 0], ab[g, 1]), [-float(couplings[k][5]) for k in ge], [why[k] for k in ge])
    for p, idx in under.items():
        if chains[p].get("held"):
            continue                        # (_near_rows)
        rows.add(-Zc[off[p] + idx], -(Z[off[p] + idx] @ tau - _curves.FIT_TOL_M), ("under", p))
    for p, c in enumerate(chains):      # (a road held where it goes on past the program: its height, its grade and its cross slope there)
        for s, end, at in c.get("held", ()):
            for d, what in enumerate(("height", "tangent")):
                rows.eq(_shift(_curves.basis(c["curve"], [s], d), int(coff[p]), ncol), at[d], [("end", p, what, end)])
            i = int(off[p + 1]) - 1 if end else int(off[p])
            if E[i].nnz:
                rows.eq(_shift(E[i], 0, ncol), at[2] - bank0[i], None)
    if ku:      # (each group at most its lift over its most)
        at_, of_ = np.concatenate([v for v, _z in lifts]), np.repeat(np.arange(ku), [len(v) for v, _z in lifts])
        rows.add(Zc[at_] - sp.csr_matrix((np.ones(len(at_)), (np.arange(len(at_)), base - ku + of_)), shape=(len(at_), ncol)),
                 np.concatenate([z for _v, z in lifts]), None)
    for p, c in enumerate(chains):
        lo = np.asarray(c["lo"], np.float64)
        fin = np.flatnonzero(np.isfinite(lo))
        if len(fin):
            rows.add(-Zc[off[p] + fin], -lo[fin], ("floor", p))
    if kl:      # (lo <= row <= hi, but for its excess: E1 + E2 above, F1 + F2 below, each in g)
        inv = sp.diags(1.0 / laws["g"])
        rows.between(sp.hstack([laws["M"], sp.csr_matrix((kl, base - N)), -inv, -inv, inv, inv, sp.csr_matrix((kl, 2 * kq + 2 * km))],
                           format="csr"), laws["lo"], laws["hi"], laws["group"])
    if kq:      # (|z_a - z_b| <= the tie's limit + its excess: one above, one below, in m)
        rows.between(sp.hstack([ties["M"], sp.csr_matrix((kq, base - N + 4 * kl)), -sp.identity(kq), sp.identity(kq), sp.csr_matrix((kq, 2 * km))],
                           format="csr"), ties["lo"], ties["hi"], [why[k] if k >= 0 else ("ease", -1 - k) for k in ties["k"]])
    # (the costs' parts, never relaxed)
    if m:   # (c - P + Q = ref: tau where it costs earthwork)
        rows.eq(sp.hstack([sp.csr_matrix((np.ones(m), (np.arange(m), mw)), shape=(m, N)), -sp.identity(m), sp.identity(m),
                           sp.csr_matrix((m, 2 * kp + 2 * kt + ku + past_))], format="csr"), ref[mw], None)
    if kp:  # (z at the entrance - PP + PQ = the approach's line)
        rows.eq(sp.hstack([Zp, sp.csr_matrix((kp, 2 * m)), -sp.identity(kp), sp.identity(kp),
                           sp.csr_matrix((kp, 2 * kt + ku + past_))], format="csr"), np.array([h for _p, _s, h in portals]), None)
    if kt:  # (z at the tube's stations - its profile = TP - TQ)
        rows.eq(sp.hstack([Rt, sp.csr_matrix((kt, 2 * m + 2 * kp)), -sp.identity(kt), sp.identity(kt),
                           sp.csr_matrix((kt, ku + past_))],
                          format="csr"), 0.0, None)
    if km:  # (its height, its grade and its bend where it goes on into the next program, as its last three control heights)
        at_ = np.concatenate([int(coff[p]) + on for p, _end, on, _v in meets])
        rows.eq(sp.hstack([sp.csr_matrix((np.ones(km), (np.arange(km), at_)), shape=(km, ncol - 2 * km)), -sp.identity(km), sp.identity(km)], format="csr"),
                np.concatenate([v for _p, _end, _on, v in meets]), [("meet", p, end) for p, end, _on, _v in meets for _ in range(3)])
    wt = TUBE_W * (np.concatenate([unit[p] * w_ for p, _r, w_ in tubes]) if tubes else np.zeros(0))
    wl = LAW_W * laws["m"] * (unit[[g[1] for g in laws["group"]]] if kl else 1.0)
    first = np.where([g[0] == "curve" for g in laws["group"]], CURVE_SHARE, 1.0) if kl else 1.0
    H, q = _energy(chains, off, N, Z, E, bp_at, Dd, unit, w, sl, lane, ref)
    cvec = np.r_[q, wc[mw], wc[mw], np.zeros(2 * kp), wt, wt, np.zeros(ku), np.tile(np.r_[first * wl, LAW_RISE * wl], 2), wq, wq, np.zeros(2 * km)]
    lay = dict(lifts=lifts, E=E, bank0=bank0, piece=piece, Z=Z, off=off, coff=coff, N=N, m=m, kp=kp, portals=portals, ncol=ncol, laws=laws, ties=ties, base=base, meets=[(p, end) for p, end, _on, _v in meets])
    hi = np.full(ncol, np.inf)
    hi[base:base + kl] = hi[base + 2 * kl:base + 3 * kl] = LAW_KNEE_G
    lo = np.r_[np.full(N, -np.inf), np.zeros(ncol - N)]
    at = E.tocoo()
    if at.nnz:
        most = np.concatenate([np.asarray(c.get("leans", np.zeros(len(c["s"]))), np.float64) for c in chains])[at.row]
        lo[at.col], hi[at.col] = np.minimum(-most - bank0[at.row], 0.0), np.maximum(most - bank0[at.row], 0.0)
    lp = rows.lp(cvec, lo, hi, lay)
    lp.quad = H
    drive = np.array([g[0] == "drive" for g in laws["group"]], bool)
    if kp or ku or drive.any() or kq or km:
        # (an order of solves: invariant 3's 0.20 g for a major road, the only roads with a drive law, gives way only
        # where no answer holds it, the coordinator on #555: at a price beside the earthwork Paris' trunk gave it up for
        # 1500 m2; then a line on the ground over a tunnel, its least lift; then invariant 1's entrances' least offset. Then the costs, with both held. What the grade and curve
        # laws gave way there is priced beside the earthwork again: held too, it was bought at any earthwork, Barcelona's
        # street 20 m up to bring a car park's lane in 0.17 steep)
        dw = np.where(drive, laws["m"], 0.0)
        excess = np.tile(np.r_[dw, LAW_RISE * dw], 2)
        zero = np.zeros(N + 2 * m)
        dig = np.zeros(m)
        if kp:
            # (of the pieces with an entrance alone: the others' first solve is what it is without one beside them)
            on = np.concatenate([np.asarray(c["ground"], bool) for c in chains]) & np.isin(of, piece[[p for p, _s, _h in portals]])
            dig = DIG_FIRST * np.asarray(Z.T @ (sl * on)).ravel()[mw]
        lp.first = np.r_[np.zeros(N), dig, dig, np.ones(2 * kp), np.zeros(2 * kt), np.full(ku, LIFT_FIRST),
                         np.tile(np.where(drive, 0.0, LAW_FIRST_M * laws["m"]), 4) + DRIVE_FIRST * LAW_FIRST_M * excess,
                         TIE_FIRST * np.tile(ties["m"], 2), np.full(2 * km, MEET_FIRST)]
        lp.held = [(np.r_[zero, np.zeros(2 * kp + 2 * kt + ku), excess, np.zeros(2 * kq + 2 * km)], DRIVE_HOLD_GM)] if drive.any() else []
        if kq:
            lp.held.append((np.r_[zero, np.zeros(2 * kp + 2 * kt + ku + 4 * kl), np.tile(ties["m"], 2), np.zeros(2 * km)], TIE_HOLD_M2))
        if km:
            lp.held.append((np.r_[np.zeros(ncol - 2 * km), np.ones(2 * km)], MEET_HOLD_M))
        if ku:
            lp.held.append((np.r_[zero, np.zeros(2 * kp + 2 * kt), np.ones(ku), np.zeros(past_)], LIFT_HOLD_M))
        if kp:
            lp.held.append((np.r_[zero, np.ones(2 * kp), np.zeros(2 * kt + ku + past_)], PORTAL_HOLD_M))
    return lp


def _named(chains, couplings, why, names, core):
    """The contradiction's groups as text: each join and clearance by its place and its two paths; each law by its value
    and its path."""
    out = []
    for g in core:
        if g[0] in ("clear", "join", "ground"):
            k = next(j for j, w in enumerate(why) if w == g)
            pa, ia, pb, ib = couplings[k][:4]
            q = np.asarray(chains[pa]["xy"])[ia % len(chains[pa]["t"])]
            r = np.asarray(chains[pb]["xy"])[ib % len(chains[pb]["t"])]
            if g[0] == "ground":
                out.append("one pavement at (%.1f, %.1f): [%s] with [%s]" % (q[0], q[1], names[pa], names[pb]))
            elif g[0] == "clear":
                # (the upper's place and the lower's, and whether a crossing of the map's lines or two volumes overlapping
                # in plan asks it)
                out.append("clearance %.2f m (%s) at (%.1f, %.1f) over (%.1f, %.1f): [%s] over [%s]" % (
                    couplings[k][5], "volume" if isinstance(g[1], tuple) else "crossing", q[0], q[1], r[0], r[1],
                    names[pa], names[pb]))
            else:
                out.append("join at (%.1f, %.1f): [%s] with [%s]" % (q[0], q[1], names[pa], names[pb]))
        else:
            if g[0] == "on":
                k = couplings[g[1]]
                xy = np.asarray(chains[k[0]]["xy"], np.float64)[k[1]]
                out.append("[%s] on the surface of [%s] at (%.1f, %.1f)" % (names[k[0]], names[k[2]], xy[0], xy[1]))
                continue
            c = chains[g[1]]
            xy = np.asarray(c["xy"])
            from . import laws as _laws
            law = ("grade %.3f" % float(np.min(c["glim"]))) if g[0] == "grade" else \
                ("vertical curve %.0f m" % float(np.max(c["R"]))) if g[0] == "curve" else \
                ("sea floor") if g[0] == "floor" else \
                ("its lean's easing") if g[0] == "ease" else \
                ("its ground under another's clearance") if g[0] == "under" else \
                ("its clearance over a road at its ground") if g[0] == "over" else \
                ("its meeting point at its %s" % ("end" if g[2] else "start")) if g[0] == "meet" else \
                ("the %s of its middle at its %s" % (g[2], "end" if g[3] else "start")) if g[0] == "middle" else \
                ("drive %.2f g over a %.0f m chord (%.0f m)" % (_laws.DRIVE_LIFT_G, 2 * _laws.DRIVE_CHORD_M,
                                                               float(np.max(c["drive"]))))
            out.append("%s of [%s], (%.1f, %.1f) to (%.1f, %.1f)" % (law, names[g[1]], xy[0, 0], xy[0, 1], xy[-1, 0],
                                                                       xy[-1, 1]))
    return out


VIOLATION_M = 1.0e-6        # m (or its law's units): an elastic slack over this is a row the program cannot hold


def _gid(lp):
    """{group: [rows]} of the LP's relaxable groups (not None)."""
    gid = {}
    for r, g in enumerate(lp.groups):
        if g is not None:
            gid.setdefault(g, []).append(r)
    return gid


def _elastic(lp, gid, todo):
    """The elastic program of the LP on the groups of todo: each group's rows given two slacks of their own (one under,
    one over its range), their sum the least it can be; it has an answer whenever the rows that define the costs' parts
    have one. (Result, {group: its slacks' sum})."""
    G = len(todo)
    rows = np.concatenate([np.asarray(gid[g], np.int64) for g in todo]) if G else np.zeros(0, np.int64)
    cols = np.repeat(np.arange(G), [len(gid[g]) for g in todo])
    S = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(lp.A.shape[0], G))
    n = lp.A.shape[1]
    e = LP(np.r_[np.zeros(n), np.ones(2 * G)], sp.hstack([lp.A, -S, S], format="csr"), lp.lo, lp.hi,
           np.r_[lp.col_lo, np.zeros(2 * G)], np.r_[lp.col_hi, np.full(2 * G, np.inf)], [])
    res = highs(e)
    s = res.x[n:n + G] + res.x[n + G:] if len(res.x) == n + 2 * G else np.zeros(G)
    return res, {g: float(v) for g, v in zip(todo, s)}


NAMED_MOST = 12             # groups a NotSolved names at the most (the largest first)


def _certificate(lp, ray):
    """[group]: the groups of the rows an infeasibility certificate combines (|multiplier| over 1e-9 of its largest),
    the largest first; the rows that define the costs' parts are none."""
    y = np.abs(np.asarray(ray, np.float64))
    if not len(y) or y.max() <= 0:
        return []
    out = {}
    for r in np.flatnonzero(y > 1e-9 * y.max()):
        g = lp.groups[r]
        if g is not None:
            out[g] = max(out.get(g, 0.0), float(y[r]))
    return [g for g, _v in sorted(out.items(), key=lambda kv: -kv[1])]


def _where(lp, gid, todo):
    """The groups of todo the problem's conflict rests on: those with a row whose price in the elastic program (its dual)
    is not 0. Those prices are a certificate that the problem has no answer (Farkas'), read on those rows alone. [] when
    the elastic program ends without an answer."""
    res, _s = _elastic(lp, gid, todo)
    if res.status != "Optimal":
        return []
    price = np.abs(res.row_dual)
    return [g for g in todo if (price[gid[g]] > 1e-9).any()]


def _irreducible(lp):
    """An irreducible set of the groups (a join, a path's grade, a path's curve, one clearance) that has no answer with the
    rows that define the costs' parts: each taken out in turn, a half of those left first, and left out for good while
    what remains still has none. Read among the groups the conflict rests on (_where: the elastic program's prices, one
    program)."""
    gid = _gid(lp)
    zero = np.zeros(lp.A.shape[1])

    def feasible(mask):
        return highs(LP(zero, lp.A[mask], lp.lo[mask], lp.hi[mask], lp.col_lo, lp.col_hi, [])).status == "Optimal"
    base = np.array([g is None for g in lp.groups], bool)
    todo = _where(lp, gid, list(gid))
    alive = base.copy()
    for g in todo:
        alive[gid[g]] = True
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


def _lp_time(res):
    """{queued_s, wall_s, cpu_s, nit (, first_s)} of an answer() (its log's; first_s: the first solve of the
    order, program)."""
    out = dict(queued_s=round(res.queued_s, 2), wall_s=round(res.wall_s, 2), cpu_s=round(res.cpu_s, 2), nit=int(res.nit))
    if res.first_s is not None:
        out["first_s"] = round(res.first_s, 2)
    return out


def solve(problem, what="the area"):
    """The Solution of the problem: one program. Where it ends without an answer, its elastic program says why
    (NotSolved): the groups it cannot hold, each by its place and its paths, or that the program has an answer the solver
    did not reach. A diagnosis: no heights are made of it (#709)."""
    t0 = time.perf_counter()
    if not problem.chains or not sum(len(c["t"]) for c in problem.chains):
        return Solution(np.zeros(0), 0.0, dict(status="Solved", rows=0), np.zeros(0))
    lp = program(problem)
    lay = lp.lay
    rows = int(lp.A.shape[0])
    res = answer(lp)
    if res.status != "Optimal":
        head = "grade3d: %s has no answer: its clearances cannot hold together with the map's joins (%d paths, " \
               "%d rows, %s, LP %s" % (what, len(problem.chains), rows, res.status, _lp_time(res))
        gid = _gid(lp)
        if res.ray is not None:
            held = _certificate(lp, res.ray)
            if held:
                raise NotSolved("%s; its certificate's %d groups): %s" % (head, len(held), "; ".join(
                    _named(problem.chains, problem.couplings, problem.why, problem.names, held[:NAMED_MOST]))))
        el, slack = _elastic(lp, gid, list(gid))
        held = [g for g, v in sorted(slack.items(), key=lambda kv: -kv[1]) if v > VIOLATION_M]
        if el.status == "Optimal" and held:
            raise NotSolved("%s; elastic %.3f over %d groups in %.1f s): %s" % (
                head, sum(slack.values()), len(held), el.wall_s, "; ".join(
                    _named(problem.chains, problem.couplings, problem.why, problem.names, held[:NAMED_MOST]))))
        raise NotSolved("grade3d: %s not solved: %s (LP %s); its elastic program %s, %.3g over its rows" % (
            what, res.status, _lp_time(res), el.status, sum(slack.values())))
    x = np.asarray(res.x[:lay["N"]], np.float64)
    z = np.asarray(lay["Z"] @ x).ravel()
    diag = dict(status="Solved", rows=rows, unknowns=int(lay["ncol"]), controls=int(lay["N"]),
                samples=int(lay["off"][-1]), objective=float(res.fun), lp=_lp_time(res), past=past(problem, lp, res.x),
                parted=parted(problem, lp, res.x))
    return Solution(z, time.perf_counter() - t0, diag, x)


def conflict(problem):
    """The contradiction of the problem when it has no answer: an irreducible set of its joins, clearances and laws that
    cannot hold together, each named by its place and its paths; [] when it has an answer. The test and eval side's
    search: it solves the problem many times."""
    if not problem.chains:
        return []
    lp = program(problem)
    if answer(lp).status == "Optimal":
        return []
    return _named(problem.chains, problem.couplings, problem.why, problem.names, _irreducible(lp))


def measure(problem, sol):
    """{earthwork (the cost), moved_mean, moved_p99, moved_max (m off the terrain where that costs), grade_excess_max (the
    curves read every metre), curve_excess_max, drive_excess_max (1 / m of z'' at the breakpoints past the laws),
    join_gap_max (m), grade_gap_max (a road going on into another), clear_short_max (m; every pair of every clearance, not
    the stations the rows hold), clear_short_count (more than 0.05 m), floor_short_max (m under a sample's floor),
    under_short_max (m a road on the ground under another's clearance is under its ground, past FIT_TOL_M: _under)}."""
    chains = problem.chains
    off = np.r_[0, np.cumsum([len(c["t"]) for c in chains])].astype(np.int64)
    coff = np.r_[0, np.cumsum([width(c) for c in chains])].astype(np.int64)
    z = sol.z
    moved, gx, cx, dx, work, sunk = [], [0.0], [0.0], [0.0], 0.0, 0.0
    for p, c in enumerate(chains):
        zp = z[off[p]:off[p + 1]]
        w, t = np.asarray(c["w"]), np.asarray(c["t"])
        if (w > 0).any():
            moved.append(np.abs(zp - t)[w > 0])
            work += float((w * np.abs(zp - t)).sum())
        sunk = max(sunk, float(np.max(np.asarray(c["lo"]) - zp, initial=0.0)))
        curve = c["curve"]
        if curve.length <= 0:
            continue
        cp = sol.c[coff[p]:coff[p] + chains[p]["curve"].n_control]
        s = np.unique(np.r_[np.arange(0.0, curve.length, 1.0), curve.knots])
        g = _curves.basis(curve, s, 1) @ cp
        lim_k, mid, glm = _grade_span(c)
        if len(lim_k):
            # (the grade at a station is between those of the 3 coefficients of its span: its limit the greatest of them)
            j = np.clip(np.searchsorted(curve.knots, s, "right") - 1, 0, curve.n - 1)
            pad = np.r_[lim_k, np.inf, np.inf]
            lim = np.maximum.reduce([pad[np.minimum(j + q, len(pad) - 1)] for q in range(3)])
            lim = np.where(np.isfinite(lim), lim, 0.0)
            gx.append(float(max(0.0, np.max(np.abs(g) - lim, where=lim > 0, initial=0.0))))
        if len(mid):
            gm = _curves.basis(curve, mid, 1) @ cp
            gx.append(float(max(0.0, np.max(np.abs(gm) - glm, initial=0.0))))
        zz = np.abs(_curves.basis(curve, curve.knots, 2) @ cp)
        for key, out in (("curve", cx), ("drive", dx)):
            lim = _bounds(c, curve.knots)[key]
            on = lim > 0
            out.append(float(max(0.0, np.max(zz[on] - lim[on], initial=0.0))))
    moved = np.concatenate(moved) if moved else np.zeros(1)
    gap, ggap, short, n_short, lean_x = 0.0, 0.0, 0.0, 0, 0.0
    one = set(_joined(problem.couplings, _flat(chains, problem.couplings)[1]))
    for k, (c, (what, _k)) in enumerate(zip(problem.couplings, problem.why)):
        pa, ia, pb, ib = c[:4]
        if c[4] == "lean":
            nb = off[pb + 1] - off[pb]
            j = ib % nb
            zb = (1.0 - float(c[6])) * float(z[off[pb] + j]) + float(c[6]) * float(z[off[pb] + min(j + 1, nb - 1)])
            lean_x = max(lean_x, abs(float(z[off[pa] + ia % (off[pa + 1] - off[pa])]) - zb) - float(c[5]))
            continue
        if c[4] == "grade":
            sa, sb = (float(chains[q]["s"][i % len(chains[q]["s"])]) for q, i in ((pa, ia), (pb, ib)))
            ga = float((_curves.basis(chains[pa]["curve"], [sa], 1) @ sol.c[coff[pa]:coff[pa] + chains[pa]["curve"].n_control])[0])
            gb = float((_curves.basis(chains[pb]["curve"], [sb], 1) @ sol.c[coff[pb]:coff[pb] + chains[pb]["curve"].n_control])[0])
            ggap = max(ggap, abs(ga - c[5] * gb))
            continue
        v = float(z[off[pa] + ia % (off[pa + 1] - off[pa])] - z[off[pb] + ib % (off[pb + 1] - off[pb])])
        if c[4] == "eq":
            gap = max(gap, abs(v - c[5]) if k in one else 0.0)
        elif what == "clear":
            sh = max(0.0, c[5] - v)
            short = max(short, sh)
            n_short += sh > 0.05
    under = 0.0
    for p, idx in _under(chains, problem.couplings).items():
        c = chains[p]
        ground_at = _curves.basis(c["curve"], np.asarray(c["s"], np.float64)[idx]) @ np.asarray(c["tau"], np.float64)
        under = max(under, float(np.max(ground_at - _curves.FIT_TOL_M - z[off[p] + idx], initial=0.0)))
    return dict(earthwork=work, moved_mean=float(moved.mean()), moved_p99=float(np.percentile(moved, 99)),
                moved_max=float(moved.max()), grade_excess_max=max(gx), curve_excess_max=max(cx),
                drive_excess_max=max(dx), join_gap_max=gap, grade_gap_max=ggap, clear_short_max=short,
                clear_short_count=n_short, floor_short_max=sunk, lean_excess_max=max(0.0, lean_x),
                under_short_max=under)
