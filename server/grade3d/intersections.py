"""Step 7 of the 3D solve: each intersection solved together, moved and tilted as one, its roads led to the middles of the
links to the next ones (#791).

    Heights(network, samples, problem)      the area's roads as intersections and links (no solve yet)
    Heights.solve(want (N,) bool) -> z      the heights of every intersection with a sample wanted, NaN at the others'

The user, 2026-12-23: "we solve the intersection together then tilt or move up or down to minimize earthwork between the
intersection and the midpoint of a road that connect an intersection to the next and then we adjust that leading road to
meet the midpoint tangentially and the intersection tangentially".

- An intersection is every road tied by a coupling of the problem: a join, a clearance (a crossing at two levels, two volumes
  over each other), one pavement, the room of a wall. On each road it is the stretch between its tied samples there (a
  core).
- A link is a road between two cores, on the ground, on a deck or in a tunnel. It is cut at its middle sample. The height and
  the grade there are the link's own (middles): the link alone under its laws, on its terrain, its entrances and its
  landing line; so both sides read the same two numbers. A link of under two samples a side is none: its ends are one core.
- An intersection with its half links is solved with their ends free (one linear program, solve.program): every law in it.
  Then its cores are one rigid piece, moved up or down and tilted (three unknowns), and its half links' curves are led from
  it to the middles, in one linear program for the least earthwork of it all (_settle): the curve is one through the core's
  end and ends at the middle, so it meets both tangentially. Every law holds there too, and no entrance goes further off
  its height than the intersection's own solve left it (invariant 1).
- A half link that can't do that makes its link's two intersections one, solved again. No other way out."""
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr

from . import curves as _curves, problem as _problem, solve as _solve

MEET_M = 0.001              # m: a half link that meets its middle (its grade there over the half's length too) within this does


class _Sets:
    """Disjoint sets of 0 .. n - 1."""

    def __init__(self, n):
        self.p = list(range(n))

    def root(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)
        return a != b


class Link:
    """A road between two cores: path, its samples i and j (the cores' ends), k its middle, a and b the cores; cut; why it is
    not (a text); at (height, grade) at k, along the path (Heights.middles)."""

    def __init__(self, path, i, j, k, a, b):
        self.path, self.i, self.j, self.k, self.a, self.b = path, i, j, k, a, b
        self.cut, self.why, self.at = True, "", None


class _Program:
    """One piece's part of a batch's linear program: its columns and rows, its control heights the first n of the columns."""

    def __init__(self, lp, chains, n, cost, A, col_lo, col_hi, lo, hi, first, groups, portals):
        self.__dict__.update(lp=lp, chains=chains, n=n, cost=cost, A=A, col_lo=col_lo, col_hi=col_hi, lo=lo, hi=hi, first=first,
                             groups=groups, portals=portals)


class Heights:
    def __init__(self, network, samples, problem):
        self.net, self.sm, self.pr = network, samples, problem
        self.off = np.asarray(samples.off, np.int64)
        self.z = np.full(len(samples), np.nan)
        self.lock = threading.RLock()
        self.log = []                       # (the merges and what the moves gained: dicts, for the diagnostics)
        self.failed = {}                    # {core: NotSolved}
        self._cores()

    # ---- the intersections and the links ----

    def _flat(self, p, i):
        return int(self.off[p]) + int(i) % int(self.off[p + 1] - self.off[p])

    def _cores(self):
        """self.cores [(path, first, last)], self.sets their intersections, self.links [Link], self.of_path {path: ([core],
        [Link])} in order along it."""
        n, off = len(self.sm), self.off
        pid = np.repeat(np.arange(len(off) - 1), np.diff(off))
        ties, touch = [], {}
        for c in self.pr.couplings:
            a, b = self._flat(c[0], c[1]), self._flat(c[2], c[3])
            ties.append((a, b))
            if len(c) > 6 and c[6] > 0:             # (a foot between two samples is on both)
                b2 = min(b + 1, int(off[c[2] + 1]) - 1)
                ties.append((a, b2))
        tied, step = np.zeros(n, bool), np.zeros(n, bool)       # step[v]: v and v + 1 of its path are in one core
        for a, b in ties:
            tied[a] = tied[b] = True
            touch.setdefault(a, set()).add(int(pid[b]))
            touch.setdefault(b, set()).add(int(pid[a]))
        for v, others in touch.items():             # (tied to one road at two samples running: along it between them too)
            if v + 1 < n and pid[v + 1] == pid[v] and others & touch.get(v + 1, set()):
                step[v] = True
        self.cores, self.links, self.of_path, core_of = [], [], {}, {}
        for p in range(len(off) - 1):
            o = int(off[p])
            an = np.flatnonzero(tied[o:off[p + 1]])
            mine = []
            for i in an.tolist():
                if mine and (step[o + mine[-1][1]:o + i].all() or i - mine[-1][1] < 4):
                    mine[-1][1] = i
                else:
                    mine.append([i, i])
            ids = list(range(len(self.cores), len(self.cores) + len(mine)))
            self.cores += [(p, a, b) for a, b in mine]
            for q, (a, b) in zip(ids, mine):
                for i in range(a, b + 1):
                    core_of[o + i] = q
            s = self.sm.s[self.sm.of(p)]
            links = []
            for (q, (_a, i)), (r, (j, _b)) in zip(zip(ids, mine), zip(ids[1:], mine[1:])):
                k = int(np.clip(np.abs(s[i:j + 1] - 0.5 * (s[i] + s[j])).argmin() + i, i + 2, j - 2))
                links.append(Link(p, i, j, k, q, r))
            self.links += links
            self.of_path[p] = (ids, links)
        self.sets = _Sets(len(self.cores))
        for a, b in ties:
            self.sets.join(core_of[a], core_of[b])
        self._inner()

    def _inner(self):
        """The links whose two ends are one intersection are inside it."""
        for ln in self.links:
            if ln.cut and self.sets.root(ln.a) == self.sets.root(ln.b):
                ln.cut, ln.why = False, ln.why or "its two ends are one intersection"

    def stretches(self, p):
        """[(first sample, last sample, [core], cut at its start, cut at its end)] of path p: what each intersection holds of
        it, from link's middle to link's middle; [] for a path no road meets."""
        ids, links = self.of_path[p]
        out, i0, held, start = [], 0, [], None
        for q, ln in zip(ids, links + [None]):
            held.append(q)
            if ln is None or ln.cut:
                last = ln.k if ln is not None else int(self.off[p + 1] - self.off[p]) - 1
                out.append((i0, last, held, start, ln))
                i0, held, start = last, [], ln
        return out

    # ---- the middles ----

    def middles(self, links):
        """Each link's height and grade at its middle: the link alone, a road from core to core under its laws, its ends free
        (solve.program on its terrain, its entrances, its landing line). One that has no answer alone is not cut."""
        links = [ln for ln in links if ln.at is None and ln.cut]
        if not links:
            return
        chains = []
        for n, ln in enumerate(links):
            ch = _problem.part(self.pr.chains[ln.path], ln.i, ln.j)
            ch["piece"] = n
            chains.append(ch)
        _problem.shape(chains)
        for ln, ch, prog in zip(links, chains, self._split(chains, [], [], len(links))):
            prog.link = ln
            prog.chain = ch

        def one(prog):
            return self._run(prog.cost, prog.A, prog.lo, prog.hi, prog.col_lo, prog.col_hi, prog.first)
        progs = self._last
        for prog, r in zip(progs, _map(one, progs)):
            ln, ch = prog.link, prog.chain
            if r.status != "Optimal":
                ln.why = "the link alone has no answer (%s)" % r.status
                ln.cut = False
                self.sets.join(ln.a, ln.b)
                continue
            c, at = r.x[:prog.n], float(ch["s"][ln.k - ln.i])
            ln.at = tuple(float((_curves.basis(ch["curve"], [at], d) @ c)[0]) for d in (0, 1))
        self._inner()

    # ---- the programs ----

    def _split(self, chains, couplings, why, count):
        """[_Program] of the pieces 0 .. count - 1 of a batch (each chain's "piece"), from one solve.program of them all."""
        lp = _solve.program(_problem.Problem(chains, couplings, why, [""] * len(chains)))
        A, N, coff = sp.csr_matrix(lp.A), lp.lay["N"], lp.lay["coff"]
        A.sort_indices()
        piece = np.array([ch["piece"] for ch in chains], np.int64)
        ncol = A.shape[1]
        col = np.full(ncol, -1, np.int64)
        col[:N] = np.repeat(piece, np.diff(coff))
        first = A.indices[A.indptr[:-1]]                        # (every row holds a control height, its first column)
        row = col[first]
        r_of = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
        aux = A.indices >= N
        col[A.indices[aux]] = row[r_of[aux]]
        used = col >= 0
        co, ro = np.argsort(np.where(used, col, count), kind="stable"), np.argsort(row, kind="stable")
        B = A[ro][:, co].tocsr()
        cb, rb = np.searchsorted(col[co][:int(used.sum())], np.arange(count + 1)), np.searchsorted(row[ro], np.arange(count + 1))
        base, kp = N + 2 * lp.lay["m"] + 2 * lp.lay["K"], lp.lay["kp"]
        by = [[] for _ in range(count)]
        for q, ch in enumerate(chains):
            by[ch["piece"]].append(q)
        out = []
        for g in range(count):
            cs, rs = co[cb[g]:cb[g + 1]], ro[rb[g]:rb[g + 1]]
            S = B[rb[g]:rb[g + 1]]
            S = sp.csr_matrix((S.data, S.indices - cb[g], S.indptr), shape=(len(rs), len(cs)))
            f = None if lp.first is None else lp.first[cs]
            out.append(_Program(lp, by[g], int((cs < N).sum()), lp.cost[cs], S, lp.col_lo[cs], lp.col_hi[cs], lp.lo[rs], lp.hi[rs],
                                f if f is not None and f.any() else None, [lp.groups[r] for r in rs],
                                np.flatnonzero((cs >= base) & (cs < base + 2 * kp))))
        self._last = out
        return out

    @staticmethod
    def _run(cost, A, lo, hi, col_lo, col_hi, first=None):
        lp = _solve.LP(cost, A, lo, hi, col_lo, col_hi, [None] * A.shape[0])
        if first is not None:
            lp.first, lp.hold = first, _solve.PORTAL_HOLD_M
        return _solve.highs(lp)

    def _pieces(self, roots):
        """(chains, couplings, why) of the intersections roots, each chain with its piece, its path and first sample, its
        cores (their first and last samples in it) and its cut ends' links."""
        number = {r: n for n, r in enumerate(roots)}
        chains, where = [], {}
        for p in self.of_path:
            for i0, i1, held, start, end in self.stretches(p):
                n = number.get(self.sets.root(held[0]))
                if n is None:
                    continue
                ch = _problem.part(self.pr.chains[p], i0, i1)
                ch.update(piece=n, path=p, first=i0, held=[(self.cores[q][1] - i0, self.cores[q][2] - i0) for q in held],
                          cut=(start, end), name=self.pr.names[p])
                where.setdefault(p, []).append((i0, i1, len(chains)))
                chains.append(ch)

        def at(p, i):
            i = int(i) % int(self.off[p + 1] - self.off[p])
            for i0, i1, c in where.get(p, ()):
                if i0 <= i <= i1:
                    return c, i - i0
            return None
        cps, why = [], []
        for c, w in zip(self.pr.couplings, self.pr.why):
            a, b = at(c[0], c[1]), at(c[2], c[3])
            if a is not None and b is not None:
                cps.append(a + b + tuple(c[4:]))
                why.append(w)
        return chains, cps, why

    def _whole(self, prog, chains, coff):
        """The rows of a piece's cut ends: (M csr over its control heights, values, [Link]): two a cut end, its height and its
        grade over the half's length."""
        rows, vals, links = [], [], []
        for c in prog.chains:
            ch = chains[c]
            for e, ln in enumerate(ch["cut"]):
                if ln is None:
                    continue
                at = float(ch["s"][-1]) if e else 0.0
                half = float(abs(self.sm.s[self._flat(ln.path, ln.k)] - self.sm.s[self._flat(ln.path, ln.i if e else ln.j)]))
                for d, unit in ((0, 1.0), (1, half)):
                    b = sp.csr_matrix(_curves.basis(ch["curve"], [at], d))
                    rows.append((b.indices + coff[c], b.data * unit))
                    vals.append(ln.at[d] * unit)
                links.append(ln)
        M = sp.csr_matrix((np.concatenate([r[1] for r in rows]), np.concatenate([r[0] for r in rows]),
                           np.cumsum([0] + [len(r[0]) for r in rows])), shape=(len(rows), prog.n)) if rows else sp.csr_matrix((0, prog.n))
        return M, np.asarray(vals), links

    def _settle(self, prog, chains, coff, joins, c0, off0, move=True):
        """(Result, control heights, {Link}: those whose middle it can't meet): the piece's cores as they are in c0 moved up or
        down and tilted together, its half links led to their middles, the least earthwork of it all (the module's doc). off0:
        each entrance's distance off its height in the piece's own solve."""
        n, ncol = prog.n, prog.A.shape[1]
        M, v, links = self._whole(prog, chains, coff)
        core, X = np.zeros(n, bool), np.zeros((n, 2))
        for c in prog.chains:
            ch, o = chains[c], int(coff[c])
            Z = sp.csr_matrix(_curves.basis(ch["curve"], ch["s"]))
            X[o:o + Z.shape[1]] = ch["plan"]
            for a, b in ch["held"]:
                s = np.asarray(ch["s"][a:b + 1])
                s = np.unique(np.r_[s, 0.5 * (s[1:] + s[:-1])])
                core[o + np.unique(sp.csr_matrix(_curves.basis(ch["curve"], s)).indices)] = True
        only = np.asarray(abs(prog.A[:, :n]) @ (~core).astype(np.float64)).ravel() == 0
        law = np.array([g is not None for g in prog.groups], bool)
        same = law & (prog.lo == prog.hi)
        X -= X[core].mean(0) if core.any() else 0.0
        # (the joins inside it: the two roads are at one place in plan there, so they move as one)
        J = sp.csr_matrix(joins)[:, :n]
        J = J[np.asarray(abs(J) @ (~core).astype(np.float64)).ravel() == 0]
        if J.shape[0]:
            for d in (0, 1):
                X[:, d] -= lsmr(J, J @ X[:, d], atol=1e-14, btol=1e-14, maxiter=2000)[0]
        X[~core] = 0.0
        scale = max(1.0, float(np.abs(X).max(initial=0.0)))
        T = np.c_[core.astype(np.float64), X / scale] if move else np.zeros((n, 0))
        k = T.shape[1]
        rest = np.r_[np.flatnonzero(~core), np.arange(n, ncol)]
        base = np.zeros(ncol)
        base[:n][core] = c0[core]
        at = prog.A @ base
        E = sp.csr_matrix(sp.hstack([M, sp.csr_matrix((M.shape[0], ncol - n))]))
        keep = ~(only & same)
        lo, hi = prog.lo - at, prog.hi - at
        inside = only & law                         # (what the piece's own solve holds to its tolerance, it holds)
        lo[inside], hi[inside] = np.minimum(lo[inside], 0.0), np.maximum(hi[inside], 0.0)

        def over(S):
            S = sp.csr_matrix(S)
            return sp.hstack([_curves.exact(S[:, :n] @ T) if k else sp.csr_matrix((S.shape[0], 0)), S[:, rest]], format="csr")
        A = over(prog.A[keep])
        ends = over(E)
        ev = v - np.asarray(E @ base).ravel()
        cost = np.r_[prog.cost[:n] @ T, prog.cost[rest]]
        col_lo, col_hi = np.r_[np.full(k, -np.inf), prog.col_lo[rest]], np.r_[np.full(k, np.inf), prog.col_hi[rest]]
        if len(prog.portals):
            col_hi = col_hi.copy()
            pos = np.empty(ncol, np.int64)
            pos[rest] = np.arange(len(rest)) + k
            col_hi[pos[prog.portals]] = off0 + _solve.PORTAL_HOLD_M
        r = self._run(cost, sp.vstack([A, ends], format="csr"), np.r_[lo[keep], ev], np.r_[hi[keep], ev], col_lo, col_hi)
        if r.status != "Optimal":
            m = len(ev)
            slack = sp.hstack([sp.identity(m), -sp.identity(m)], format="csr")
            r2 = self._run(np.r_[np.zeros(A.shape[1]), np.ones(2 * m)],
                           sp.bmat([[A, None], [ends, slack]], format="csr"), np.r_[lo[keep], ev], np.r_[hi[keep], ev],
                           np.r_[col_lo, np.zeros(2 * m)], np.r_[col_hi, np.full(2 * m, np.inf)])
            if r2.status != "Optimal":
                return r2, None, set(links)
            x = r2.x[A.shape[1]:]
            miss = (x[:m] + x[m:]).reshape(-1, 2).max(axis=1)
            return r, None, {ln for ln, e in zip(links, miss) if e > MEET_M} or set(links)
        c = np.zeros(ncol)
        c[rest] = r.x[k:]
        c[:n] += base[:n] + (T @ r.x[:k] if k else 0.0)
        return r, c[:n], set()

    def _solve_piece(self, prog, chains, coff, joins):
        """(control heights or None, {Link} to join, {diagnostics})."""
        t0 = time.perf_counter()
        r = self._run(prog.cost, prog.A, prog.lo, prog.hi, prog.col_lo, prog.col_hi, prog.first)
        d = dict(samples=int(sum(len(chains[c]["s"]) for c in prog.chains)), roads=len(prog.chains), controls=prog.n,
                 rows=int(prog.A.shape[0]), status=r.status, solve_s=round(time.perf_counter() - t0, 3))
        if r.status != "Optimal":
            d["ray"] = [prog.groups[i] for i in np.flatnonzero(np.abs(r.ray) > 1e-9 * np.abs(r.ray).max())
                        if prog.groups[i] is not None] if r.ray is not None and np.abs(r.ray).max() > 0 else []
            return None, set(), d
        if not any(ln is not None for c in prog.chains for ln in chains[c]["cut"]):
            d["cost"] = float(r.fun)
            return r.x[:prog.n], set(), d
        t0 = time.perf_counter()
        r2, c, bad = self._settle(prog, chains, coff, joins, r.x[:prog.n], r.x[prog.portals])
        d.update(alone=float(r.fun), settle_s=round(time.perf_counter() - t0, 3), settle=r2.status)
        if c is not None:
            d["cost"] = float(r2.fun)
        return c, bad, d

    # ---- the solve ----

    def _roots(self, want):
        """The intersections with a sample wanted."""
        out = set()
        for p in np.unique(np.searchsorted(self.off, np.flatnonzero(want), side="right") - 1).tolist():
            w = want[self.off[p]:self.off[p + 1]]
            out |= {self.sets.root(held[0]) for i0, i1, held, _s, _e in self.stretches(p) if held and w[i0:i1 + 1].any()}
        return out

    def _next(self, roots):
        """Those and the ones a link leads to from them."""
        out = set(roots)
        for ln in self.links:
            if ln.cut:
                a, b = self.sets.root(ln.a), self.sets.root(ln.b)
                if a in roots or b in roots:
                    out |= {a, b}
        return out

    def solve(self, want):
        """The module's docstring. A link is cut only where both its intersections meet its middle, so the ones next to those
        wanted are solved too. An intersection with no answer is in self.failed (its NotSolved), its heights NaN."""
        with self.lock:
            self._lone(want)
            done = self.__dict__.setdefault("_done", {})        # {intersection: its cores when it was solved}
            for turn in range(len(self.links) + 1):
                mine = self._next(self._roots(want))
                self.middles([ln for ln in self.links if ln.cut and (self.sets.root(ln.a) in mine or self.sets.root(ln.b) in mine)])
                mine = self._next(self._roots(want))
                size = {}
                for q in range(len(self.cores)):
                    size[self.sets.root(q)] = size.get(self.sets.root(q), 0) + 1
                todo = sorted(r for r in mine if done.get(r) != (size[r], self._ends(r)))
                if not todo:
                    break
                bad = self._batch(todo, turn)
                for r in todo:
                    done[r] = (size[r], self._ends(r))
                for ln in sorted(bad, key=lambda ln: (ln.path, ln.i)):
                    self.sets.join(ln.a, ln.b)
                    ln.cut, ln.why = False, "a half link can't meet its middle within the laws, its entrances kept"
                self._inner()
            return self.z

    def _ends(self, r):
        """(the number of cut links of intersection r)"""
        return sum(ln.cut and (self.sets.root(ln.a) == r) + (self.sets.root(ln.b) == r) for ln in self.links)

    def _batch(self, roots, turn):
        chains, cps, why = self._pieces(roots)
        _problem.shape(chains)
        for d in (0, 1):
            for ch, x in zip(chains, _curves.fit_all([ch["curve"] for ch in chains], [ch["s"] for ch in chains],
                                                     [ch["xy"][:, d] for ch in chains], smooth=1e-9)):
                ch.setdefault("plan", np.zeros((len(x), 2)))[:, d] = x
        progs = self._split(chains, cps, why, len(roots))
        coffs = []
        for prog in progs:
            o = np.zeros(len(chains), np.int64)
            at = 0
            for c in prog.chains:
                o[c] = at
                at += chains[c]["curve"].n_control
            coffs.append(o)
        joins = self._joins(chains, cps, progs, coffs)
        bad = set()
        for root, prog, coff, (c, miss, d) in zip(roots, progs, coffs, _map(
                lambda a: self._solve_piece(a[0], chains, *a[1:]), list(zip(progs, coffs, joins)))):
            d.update(turn=turn, at=tuple(np.round(np.mean([chains[c_]["xy"].mean(0) for c_ in prog.chains], axis=0), 1)),
                     merged=len(miss))
            self.log.append(d)
            bad |= miss
            self.failed.pop(root, None)
            if c is None and not miss:
                held = list(dict.fromkeys(d.pop("ray", [])))[:_solve.NAMED_MOST]
                self.failed[root] = "an intersection of %d roads round (%.1f, %.1f) has no answer (HiGHS %s): %s" % (
                    len(prog.chains), d["at"][0], d["at"][1], d["status"], "; ".join(_solve._named(
                        chains, cps, why, [ch["name"] for ch in chains], held)))
            for q in prog.chains:
                ch = chains[q]
                o = int(self.off[ch["path"]]) + ch["first"]
                self.z[o:o + len(ch["s"])] = np.nan if c is None else np.asarray(
                    _curves.basis(ch["curve"], ch["s"]) @ c[coff[q]:coff[q] + ch["curve"].n_control]).ravel()
        return bad

    @staticmethod
    def _joins(chains, cps, progs, coffs):
        """Per piece the csr rows (over its control heights) of the height of one road less the other's at each of its joins."""
        Z = [None] * len(chains)
        rows = [[] for _ in progs]
        for pa, ia, pb, ib, kind, *_v in cps:
            if kind != "eq":
                continue
            g = chains[pa]["piece"]
            r = []
            for c, i, sign in ((pa, ia, 1.0), (pb, ib, -1.0)):
                if Z[c] is None:
                    Z[c] = sp.csr_matrix(_curves.basis(chains[c]["curve"], chains[c]["s"]))
                b = Z[c][i]
                r.append((b.indices + coffs[g][c], sign * b.data))
            rows[g].append((np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r])))
        return [sp.csr_matrix((np.concatenate([d for _i, d in rs]), np.concatenate([i for i, _d in rs]),
                               np.cumsum([0] + [len(i) for i, _d in rs])), shape=(len(rs), prog.n)) if rs
                else sp.csr_matrix((0, prog.n)) for rs, prog in zip(rows, progs)]

    def _lone(self, want):
        """The paths no road meets: each alone."""
        lone = [p for p, (ids, _l) in self.of_path.items() if not ids and want[self.sm.of(p)].any()
                and np.isnan(self.z[self.sm.of(p)]).all()]
        if not lone:
            return
        chains = []
        for n, p in enumerate(lone):
            ch = _problem.part(self.pr.chains[p], 0, int(self.off[p + 1] - self.off[p]) - 1)
            ch["piece"] = n
            chains.append(ch)
        _problem.shape(chains)
        progs = self._split(chains, [], [], len(lone))
        for p, ch, prog, r in zip(lone, chains, progs, _map(lambda g: self._run(
                g.cost, g.A, g.lo, g.hi, g.col_lo, g.col_hi, g.first), progs)):
            if r.status == "Optimal":
                self.z[self.sm.of(p)] = np.asarray(_curves.basis(ch["curve"], ch["s"]) @ r.x[:prog.n]).ravel()
            else:
                self.failed[("path", p)] = "the road %s alone has no answer (HiGHS %s)" % (self.pr.names[p], r.status)


def _map(f, items):
    """[f(x)] on the threads HiGHS runs on."""
    if len(items) < 2:
        return [f(x) for x in items]
    with ThreadPoolExecutor(_solve.HIGHS_THREADS) as ex:
        return list(ex.map(f, items))
