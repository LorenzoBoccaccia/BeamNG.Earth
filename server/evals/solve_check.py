#!/usr/bin/env python3
"""The merge check (#544, #545): every map cell the eval's build plans round its junctions has a 3D solve. Solve only, no meshes.

    python server/evals/solve_check.py --out check.json                       (the junctions of server/evals/junctions.json)
    python server/evals/solve_check.py --out check.json --against main.json   (exit 1 on a cell with no answer main had)
    python server/evals/solve_check.py --only a5_underpass,compiegne_roundabout --out check.json

Per junction, in its own process (Earth's state is per process; a time limit per junction, --timeout): the map cells of the
square AREA_M each side of its point, one after the other (a region solves one asking at a time), each asked as its plans
ask (grading._plan_cell): the decks round it, then the roads of the cell (grade3d.region.solved). A cell whose solve raises
is a failure, named by the cell and the message (grade3d.solve.NotSolved: the place). The map data comes from Earth's
cache, what it lacks fetched, as the eval does.

Each HiGHS program's answer is kept (--answers, keep_answers, #548): a program an earlier run solved, unchanged and by
the same solver code, gets its answer back without solving, so a change that leaves a cell's programs as they were
checks it in the time its programs take to build. A program changed in any entry is solved.

The cells are asked nearest the point first. In iteration mode (`--stop-first`, with the cells that failed last time from the
caller's history else its baseline) those come before the others, and the first cell with no answer ends the run.
A solve keeps the heights earlier ones gave, and a build plans its cells side by side:
asked in another order, a junction can be posed in another cell's solve, so the build may still fail where this is ok.
solve_check by itself asks for every cell and reports every failure. A Rust panic is a failed cell with its message.
Each cell's time is printed (`SOLVE_CELL`) and kept in the result ("solved"), and a failed cell's key in
"failed_cells". The child writes its result JSON to its own `--result` file, whole, after each cell: a run stopped at its
time limit says which cells were done. Its output (each solve as it ends, build_log) goes to the log file run's caller names.

The run takes the machine's heavy-run lock (server/tests/heavylock.py) for its whole length. --out writes
{junction: {"status": ok | failed | timeout | error, "failures": [message], "cells": n, "seconds": s,
"failed_cells": [key], "solved": [{"cell", "seconds", "status"}]}}; --against
compares with a former run's file: a failure whose key (failure_key) the former run did not have is new, and a new one
exits 1. Without --against it exits 1 on any failure."""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.dirname(HERE)
AREA_M = 640.0              # m each side of the point: as far as earth_view's terrain block and road tiles reach
TIMEOUT_S = 1800.0          # s a junction's solve may take


def specs(entries, only=None):
    """[(name, anchor (lat, lon), at (lat, lon), aid)] of junction entries (junctions.json's list), as earth_eval gives
    them to earth_view."""
    out = []
    for j in entries:
        if only and j["name"] not in only:
            continue
        if not j.get("at"):
            continue            # (a point by xy: not in the eval's set of points)
        at = (float(j["at"][0]), float(j["at"][1]))
        anchor = tuple(j["anchor"]) if "anchor" in j else (round(at[0], 2), round(at[1], 2))
        out.append((j["name"], anchor, at, int(j.get("aid", 9))))
    return out


def junctions(path, only=None):
    """[(name, anchor (lat, lon), at (lat, lon), aid)] of the eval's junction set, as earth_eval gives them to earth_view."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return specs(data if isinstance(data, list) else data["junctions"], only)


_CELL_RE = re.compile(r"\bcell (\d+/\d+/\d+)|\bround (-?\d+\.\d+), (-?\d+\.\d+) of region")


def cell_keys(text):
    """The map cells ('cell z/x/y') a text names, by their key or by the place a NotSolved gives, each once, in order."""
    out = []
    for m in _CELL_RE.finditer(text or ""):
        key = m[1]
        if key is None:
            if SERVER not in sys.path:
                sys.path.insert(0, SERVER)
            import mapcells
            key = str(mapcells.cell_of(float(m[2]), float(m[3])))
        if "cell %s" % key not in out:
            out.append("cell %s" % key)
    return out


def failed_cells(entry):
    """The cells a junction's history entry or solve_check result says failed: its failed_cells field, else the cells its
    failures (or label/error) name, each once in order."""
    if not isinstance(entry, dict):
        return []
    if entry.get("failed_cells"):
        return list(dict.fromkeys(entry["failed_cells"]))
    texts = [t for f in ("failures", "label", "error", "cut") for t in (entry.get(f) if isinstance(entry.get(f), list) else [entry.get(f)])]
    return list(dict.fromkeys(k for t in texts if t for k in cell_keys(str(t))))


def failure_key(message):
    """A failure's place, the same across runs: its map cell, else the message without its numbers' noise."""
    return (cell_keys(message) or [re.sub(r"\(.*", "", message).strip()])[0]


def new_failures(now, before):
    """{junction: [key]} of the failures in now (a run's dict) that before did not have; a junction before did not run is
    compared with nothing (all its failures new), a timeout or an error is a failure of its own."""
    out = {}
    for name, r in now.items():
        keys = _keys(r)
        old = _keys(before.get(name, {}))
        fresh = sorted(k for k in keys if k not in old)
        if fresh:
            out[name] = fresh
    return out


def _keys(r):
    if r.get("status") in ("timeout", "error"):
        return {r["status"]}
    return {failure_key(m) for m in r.get("failures", [])}


def _arrays_digest(h, v):
    """Feed v (a program's part: a sparse or dense matrix, a vector, the bounds, None) into hash h, exactly."""
    import numpy as np
    import scipy.sparse as sp
    if v is None:
        h.update(b"N")
    elif sp.issparse(v):
        m = sp.csr_matrix(v)
        m.sort_indices()
        h.update(b"S%r" % (m.shape,))
        for part in (m.data, m.indices, m.indptr):
            h.update(np.ascontiguousarray(part).tobytes())
    elif isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple)):
        h.update(b"B")          # (bounds: (lo, hi) pairs, None unbounded)
        h.update(np.array([[np.nan if x is None else float(x) for x in p] for p in v], np.float64).tobytes())
    else:
        a = np.ascontiguousarray(np.asarray(v, np.float64))
        h.update(b"A%r" % (a.shape,))
        h.update(a.tobytes())


def program_key(args, kw, version):
    """The hash of one program (its costs, rows, bounds and order of solves) and of version (the solvers' code): two calls
    with one key get one answer."""
    import hashlib
    h = hashlib.sha256(version.encode())
    lp = args[0] if args else kw.get("lp")
    for k in ("cost", "quad", "A", "lo", "hi", "col_lo", "col_hi", "first"):
        h.update(k.encode())
        _arrays_digest(h, getattr(lp, k))
    for held, slack in lp.held:
        _arrays_digest(h, held)
        h.update(repr(float(slack)).encode())
    return h.hexdigest()


def keep_answers(solve, folder, stats):
    """Wrap solve.answer (grade3d.solve's one door to its solvers) so each program's answer is kept in folder under
    program_key: a program solved by an earlier run, unchanged and by the same solver code (its functions' own source, the
    versions of highspy and earthfast), gets that run's answer without solving. stats counts the calls, the answers kept and the
    seconds the solvers took."""
    import inspect
    import pickle
    import earthfast
    import highspy
    os.makedirs(folder, exist_ok=True)
    version = "\0".join([getattr(highspy, "__version__", ""), str(earthfast.VERSION)]
                        + [inspect.getsource(f) for f in (solve.answer, solve._clarabel, solve._scaled, solve.highs, solve._run)])
    inner = solve.answer

    def answer(*args, **kw):
        key = program_key(args, kw, version)
        p = os.path.join(folder, key[:2], key + ".pkl")
        stats["programs"] += 1
        try:
            with open(p, "rb") as f:
                res = pickle.load(f)
            stats["kept"] += 1
            return res
        except (OSError, EOFError, pickle.UnpicklingError):
            pass
        t0 = time.perf_counter()
        res = inner(*args, **kw)
        stats["solver_s"] += time.perf_counter() - t0
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = "%s.%d.tmp" % (p, os.getpid())
        with open(tmp, "wb") as f:
            pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, p)
        return res
    solve.answer = answer


def error_line(ex):
    """A cell failure's one line: its type and first message line (a Rust panic included: it derives from
    BaseException, not Exception)."""
    text = str(ex).strip()
    return "%s: %s" % (type(ex).__name__, text.splitlines()[0] if text else repr(ex))


def one(name, anchor, at, aid, cache, answers=None, first="", stop=False, result_path=None):
    """The child: ask for every cell round the point (the module's docstring). first: the cells asked before the others, those
    not round the point left out; stop: the first cell with no answer is the last asked."""
    os.environ.update(BNE_SHAPES="1", BNGE_PLANCACHE="off", BNGE_BLOCKCACHE="off")
    sys.path.insert(0, SERVER)
    stats = dict(programs=0, kept=0, solver_s=0.0)
    if answers:
        from grade3d import solve
        keep_answers(solve, answers, stats)
    import logging
    import blockworker
    import build_log
    import geodesy
    import mapcells
    from grade3d import region
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout)       # (run's log file; stderr is what a crash says)
    log = build_log.start()
    t0 = time.perf_counter()
    state = blockworker._State(cache, False, True, True, True, True, airports=False, sea=False)
    blockworker._s = state
    state.anchor(aid, *anchor)
    ev = geodesy.EnuFrame(*anchor)
    e, n, _ = (float(v) for v in ev.geodetic_to_enu(at[0], at[1], 0.0))

    def off(cell):              # (m from the point to the cell's box, then to its middle)
        planner = state.plan_store.planner_of_cell(cell)
        lo, hi = region.cell_box(planner, cell)
        p = [float(v) for v in planner.frame.geodetic_to_enu(at[0], at[1], 0.0)[:2]]
        return (sum(max(a - v, 0.0, v - b) ** 2 for a, v, b in zip(lo, p, hi)),
                sum((0.5 * (a + b) - v) ** 2 for a, v, b in zip(lo, p, hi)), str(cell))
    cells = {"cell " + str(c): c for c in sorted(mapcells.cells_for_frame_box(ev, (e - AREA_M, n - AREA_M, e + AREA_M, n + AREA_M)), key=off)}
    remembered = [k for k in cell_keys(first) if k in cells]
    failures, failed, solved = [], [], []

    def result(status):
        text = json.dumps(dict(status=status, failures=failures, cells=len(cells), seconds=round(time.perf_counter() - t0, 1),
                               programs=stats["programs"], kept=stats["kept"], solver_s=round(stats["solver_s"], 1),
                               solved=solved, failed_cells=failed))
        if result_path:
            with open(result_path + ".part", "w", encoding="utf-8") as f:
                f.write(text + "\n")
            os.replace(result_path + ".part", result_path)
        elif status != "running":
            print("SOLVE_CHECK " + text, flush=True)
    for key in remembered + [k for k in cells if k not in remembered]:
        result("running")
        t, status = time.perf_counter(), "ok"
        try:
            planner = state.plan_store.planner_of_cell(cells[key])
            planner._cell_deck_patches(cells[key])
            region.solved(planner, [cells[key]])
        except BaseException as ex:     # noqa: BLE001 (a cell with no answer or a Rust panic: named)
            if isinstance(ex, (KeyboardInterrupt, SystemExit)):
                raise
            status = "failed"
            failed.append(key)
            failures.append("%s: %s" % (key, error_line(ex)))
        solved.append({"cell": key, "seconds": round(time.perf_counter() - t, 2), "status": status})
        log("SOLVE_CELL %s %s %.2f s" % (key, status, solved[-1]["seconds"]))
        if stop and failed:
            break
    result("failed" if failures else "ok")


def run(js, cache, timeout, answers=None, log=print):
    if os.path.join(SERVER, "tests") not in sys.path:
        sys.path.insert(0, os.path.join(SERVER, "tests"))
    import tempfile
    import runguard
    out = {}
    for item in js:
        name, anchor, at, aid = item[:4]
        first = item[4] if len(item) > 4 else ()
        stop = bool(item[5]) if len(item) > 5 else False
        log_path = item[6] if len(item) > 6 else os.devnull
        t0 = time.time()
        fd, result_path = tempfile.mkstemp(prefix="solve_check-", suffix=".json")
        os.close(fd)
        cmd = [sys.executable, os.path.abspath(__file__), "--one", name, "--anchor=%r,%r" % anchor,
               "--at=%r,%r" % at, "--aid", str(aid), "--cache", cache, "--result", result_path,
               "--answers", answers or "off"]
        if first:
            cmd += ["--first", "|".join(first)]
        if stop:
            cmd += ["--stop-first"]
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                p = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True, timeout=timeout, cwd=SERVER)
            try:
                with open(result_path, encoding="utf-8") as f:
                    r = json.load(f)
                if r["status"] == "running":        # (it ended without its last word)
                    raise ValueError(result_path)
            except (OSError, ValueError):
                crash = runguard.crash_name(p.returncode)
                r = dict(status="error", failures=["crashed: %s" % crash] if crash else
                         [(p.stderr.strip().splitlines() or ["exit %d" % p.returncode])[-1]])
        except subprocess.TimeoutExpired:
            r = dict(status="timeout", failures=["no result in %.0f s" % timeout])
            try:
                with open(result_path, encoding="utf-8") as f:
                    part = json.load(f)
                r.update(cells=part["cells"], solved=part["solved"], failed_cells=part["failed_cells"])
                r["failures"] = ["no result in %.0f s, %d of %d cells asked" % (timeout, len(part["solved"]), part["cells"])] + part["failures"]
            except (OSError, ValueError):
                pass
        finally:
            try:
                os.remove(result_path)
            except OSError:
                pass
        r.setdefault("seconds", round(time.time() - t0, 1))
        out[name] = r
        log("%-28s %-8s %5.0f s  %s/%s programs kept, HiGHS %s s  %s" % (
            name, r["status"], r["seconds"], r.get("kept", "-"), r.get("programs", "-"), r.get("solver_s", "-"),
            "; ".join(r.get("failures", []))[:200]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--junctions", default=os.path.join(HERE, "junctions.json"))
    ap.add_argument("--only", help="comma list of junction names")
    ap.add_argument("--out", help="write the results here (json)")
    ap.add_argument("--against", help="a former run's --out: only a failure it did not have fails the check")
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S, help="s per junction")
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "beamng-earth"))
    ap.add_argument("--answers", default=os.path.join(os.path.expanduser("~"), ".cache", "beamng-earth-solve-check"),
                    help="the folder each program's answer is kept in (keep_answers); 'off': every program solved")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--anchor", help=argparse.SUPPRESS)
    ap.add_argument("--at", help=argparse.SUPPRESS)
    ap.add_argument("--aid", type=int, default=9, help=argparse.SUPPRESS)
    ap.add_argument("--first", default="", help=argparse.SUPPRESS)
    ap.add_argument("--stop-first", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--result", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.one:
        pair = lambda s: tuple(float(v) for v in s.split(","))
        one(a.one, pair(a.anchor), pair(a.at), a.aid, a.cache,
            None if a.answers == "off" else a.answers, a.first, a.stop_first, a.result or None)
        return 0
    js = junctions(a.junctions, set(a.only.split(",")) if a.only else None)
    sys.path.insert(0, os.path.join(SERVER, "tests"))
    import heavylock
    import runguard
    runguard.guard()            # (a junction's process crashes silently, named below, and ends with this one, #568)
    with heavylock.held("solve_check: %d eval areas" % len(js)):
        got = run(js, a.cache, a.timeout, a.answers)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(got, f, indent=1, sort_keys=True)
    bad = sum(r["status"] != "ok" for r in got.values())
    if a.against:
        with open(a.against, encoding="utf-8") as f:
            fresh = new_failures(got, json.load(f))
        for name, keys in sorted(fresh.items()):
            print("NEW %s: %s" % (name, "; ".join(keys)))
        print("solve_check: %d areas, %d with a failure, %d with a new one" % (len(got), bad, len(fresh)))
        return 1 if fresh else 0
    print("solve_check: %d areas, %d with a failure" % (len(got), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
