"""server/evals/solve_check.py: the merge check's own logic (the junction set as earth_eval reads it, a failure's place,
what is new against a former run); no Earth build.

    python -m pytest tests
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import solve_check as sc  # noqa: E402

PANIC = "PanicException: index out of bounds (the len is 4 but the index is 9)"
CELL = "cell 14/8936/5681: NotSolved: the roads round 48.20171, 16.35570 of region (558, 355): the road ends at a junction with no answer"


def test_the_junctions_are_the_eval_s_points_with_its_anchors(tmp_path):
    p = tmp_path / "j.json"
    p.write_text(json.dumps({"junctions": [
        {"name": "a", "at": [49.371, 8.6861]},
        {"name": "b", "at": [35.4, 139.6], "anchor": [35.41, 139.62], "aid": 7},
        {"name": "c", "anchor": [1.0, 2.0], "xy": [10, 20]}]}), encoding="utf-8")
    got = sc.junctions(str(p))
    assert got == [("a", (49.37, 8.69), (49.371, 8.6861), 9), ("b", (35.41, 139.62), (35.4, 139.6), 7)]
    assert [g[0] for g in sc.junctions(str(p), {"b"})] == ["b"]


def test_the_repository_s_set_reads():
    js = sc.junctions(os.path.join(os.path.dirname(__file__), "..", "junctions.json"))
    assert len(js) >= 20 and len({j[0] for j in js}) == len(js)


def test_a_failure_s_place_is_its_cell_or_its_kind():
    assert sc.failure_key(CELL) == "cell 14/8936/5681"
    assert sc.failure_key(PANIC) == sc.failure_key(PANIC.replace("4", "7")) != sc.failure_key(CELL)


def test_failed_cells_are_read_from_the_field_or_the_failure_text():
    assert sc.failed_cells({"failed_cells": ["cell 14/1/2"], "failures": [CELL]}) == ["cell 14/1/2"]
    assert sc.failed_cells({"failures": [CELL]}) == ["cell 14/8936/5681"]
    # (a build's own message names the place alone: the cell it is in)
    assert sc.failed_cells({"label": "failed: " + CELL.partition(": ")[2]}) == ["cell 14/8936/5681"]
    assert sc.failed_cells({"label": "failed early: none named"}) == sc.failed_cells(None) == []


def _stub_tree(tmp_path, cells):
    """A temp Earth tree holding a copy of solve_check.py and of build_log.py and stubs of what they read of Earth (cells {key:
    what asking for it does}, nearest first; the asked in calls.txt), to run the real child process with no Earth build."""
    import shutil
    server = tmp_path / "tree" / "server"
    for d in ("evals", "grade3d", "tests"):
        (server / d).mkdir(parents=True)
    here = os.path.join(os.path.dirname(__file__), "..")
    for f in ("solve_check.py", "build_log.py"):
        shutil.copy(os.path.join(here, f), server / "evals" / f)
    (server / "grade3d" / "__init__.py").write_text("", encoding="utf-8")
    (server / "netfetch.py").write_text("class Fetcher:\n    def _get(self):\n        pass\n", encoding="utf-8")
    (server / "blockworker.py").write_text('''
import geodesy
class _Planner:
    frame = geodesy.EnuFrame()
    def _cell_deck_patches(self, cell):
        self.decks = cell
class _Store:
    def planner_of_cell(self, cell, one=_Planner()):
        return one
class _State:
    def __init__(self, *a, **k):
        self.plan_store = _Store()
    def anchor(self, *a):
        pass
''', encoding="utf-8")
    (server / "geodesy.py").write_text('''
class EnuFrame:
    def __init__(self, *a):
        pass
    def geodetic_to_enu(self, la, lo, h):
        return 0.0, 0.0, 0.0
''', encoding="utf-8")
    (server / "mapcells.py").write_text('''
class CellKey(tuple):
    def __str__(self):
        return "/".join(self)
def cells_for_frame_box(ev, box):
    return [CellKey(c.split("/")) for c in %r]
''' % sorted(cells), encoding="utf-8")
    (server / "tests" / "runguard.py").write_text("def crash_name(rc):\n    return None\n", encoding="utf-8")
    (server / "grade3d" / "region.py").write_text('''
import logging, os, time
CELLS = %r
class _Panic(BaseException):
    pass
def cell_box(pl, cell):
    x = 100.0 * list(CELLS).index(str(cell))
    return (x, 0.0), (x + 100.0, 100.0)
def solved(pl, cells):
    cell, = map(str, cells)
    assert str(pl.decks) == cell           # (the decks round it are asked for first, as its plans ask)
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calls.txt"), "a") as f:
        f.write(cell + "\\n")
    print("WORKER PRINT " * 20, flush=True)
    logging.getLogger("earthd.grading").info("3D solve of %%s", cell)
    how, what = CELLS[cell]
    if how == "sleep":
        time.sleep(what)
    if how == "panic":
        raise _Panic(what)
    if how == "fail":
        raise RuntimeError(what)
''' % cells, encoding="utf-8")
    return server


OK = ("ok", None)


def _load_stub(server, tag):
    import importlib.util
    path = server / "evals" / "solve_check.py"
    spec = importlib.util.spec_from_file_location("stub_solve_check_" + tag, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _asked(server):
    return (server / "calls.txt").read_text(encoding="utf-8").split()


def test_real_child_asks_the_remembered_cells_first_then_from_the_site_out(tmp_path):
    server = _stub_tree(tmp_path, {"14/9/1": OK, "14/5/1": OK, "14/7/1": OK})
    stub, log = _load_stub(server, "order"), tmp_path / "solve.log"
    got = stub.run([("j", (0.0, 0.0), (0.0, 0.0), 9, ["cell 14/99/99", "cell 14/7/1"], True, str(log))], str(tmp_path), 30.0, None,
                   lambda m: None)["j"]
    assert got["status"] == "ok" and got["cells"] == 3, got
    assert _asked(server) == ["14/7/1", "14/9/1", "14/5/1"], "a cell not round the point is left out"
    assert [c["cell"] for c in got["solved"]] == ["cell 14/7/1", "cell 14/9/1", "cell 14/5/1"]
    text = log.read_text(encoding="utf-8")      # (what the solves print stays out of the result)
    assert "WORKER PRINT" in text and text.count("SOLVE_CELL") == 3
    assert text.count("s] INFO earthd.grading: 3D solve of 14/") == 3


def test_real_child_a_panic_is_a_failed_cell_in_both_modes(tmp_path):
    for tag, stop, asked in (("alone", False, ["14/1/1", "14/2/1", "14/3/1"]), ("stop", True, ["14/1/1", "14/2/1"])):
        server = _stub_tree(tmp_path / tag, {"14/1/1": OK, "14/2/1": ("panic", "rust panic detail"), "14/3/1": OK})
        got = _load_stub(server, tag).run([("j", (0.0, 0.0), (0.0, 0.0), 9, (), stop)], str(tmp_path), 30.0, None, lambda m: None)["j"]
        assert got["status"] == "failed" and got["failures"] == ["cell 14/2/1: _Panic: rust panic detail"], got
        assert got["failed_cells"] == ["cell 14/2/1"] and _asked(server) == asked


def test_real_child_stopped_at_its_limit_says_which_cells_were_done(tmp_path):
    server = _stub_tree(tmp_path, {"14/1/1": OK, "14/2/1": ("sleep", 60.0), "14/3/1": OK})
    got = _load_stub(server, "limit").run([("j", (0.0, 0.0), (0.0, 0.0), 9, (), True)], str(tmp_path), 8.0, None, lambda m: None)["j"]
    assert got["status"] == "timeout" and got["failures"] == ["no result in 8 s, 1 of 3 cells asked"], got
    assert [(c["cell"], c["status"]) for c in got["solved"]] == [("cell 14/1/1", "ok")] and got["failed_cells"] == []


def test_only_a_failure_the_former_run_did_not_have_is_new():
    before = {"a5": {"status": "failed", "failures": [PANIC]}, "comp": {"status": "ok", "failures": []},
              "slow": {"status": "ok", "failures": []}}
    now = {"a5": {"status": "failed", "failures": [PANIC]}, "comp": {"status": "failed", "failures": [CELL]},
           "slow": {"status": "timeout", "failures": ["no result in 1800 s"]}, "fresh": {"status": "ok", "failures": []}}
    assert sc.new_failures(now, before) == {"comp": ["cell 14/8936/5681"], "slow": ["timeout"]}
    # (a failure fixed is not new; nothing failing is nothing new)
    assert sc.new_failures(before, now) == {}


def _lp(cost, A, hi, col_hi):
    import numpy as np
    import scipy.sparse as sp
    from types import SimpleNamespace
    return SimpleNamespace(cost=np.asarray(cost, np.float64), A=sp.csr_matrix(A), lo=np.full(len(hi), -np.inf),
                           hi=np.asarray(hi, np.float64), col_lo=np.array([0.0, -np.inf]),
                           col_hi=np.asarray(col_hi, np.float64), quad=None, first=None, held=())


def test_a_program_s_key_is_its_every_entry_and_the_solver_s_code():
    import numpy as np
    import scipy.sparse as sp
    A = np.array([[1.0, 0.0], [0.5, -2.0]])
    lp = _lp([1.0, 2.0], A, [1.0, 3.0], [np.inf, 5.0])
    k = sc.program_key((lp,), {}, "v1")
    assert sc.program_key((_lp([1.0, 2.0], sp.coo_matrix(A), [1.0, 3.0], [np.inf, 5.0]),), {}, "v1") == k
    assert sc.program_key((_lp([1.0, 2.0], A, [1.0, 3.0000001], [np.inf, 5.0]),), {}, "v1") != k
    assert sc.program_key((_lp([1.0, 2.0], A, [1.0, 3.0], [np.inf, 6.0]),), {}, "v1") != k
    for part, v in (("quad", sp.identity(2, format="csr")), ("first", np.ones(2)), ("held", [(np.ones(2), 0.01)])):
        more = _lp([1.0, 2.0], A, [1.0, 3.0], [np.inf, 5.0])
        setattr(more, part, v)
        assert sc.program_key((more,), {}, "v1") != k, part
    assert sc.program_key((lp,), {}, "v2") != k


def test_an_unchanged_program_gets_its_kept_answer_without_solving(tmp_path):
    import types
    import numpy as np
    calls = []

    def answer(lp):
        calls.append(1)
        return {"x": np.asarray(lp.cost) * 2, "status": "Optimal"}

    def other():
        return None
    parts = dict(answer=answer, **{k: other for k in ("highs", "_run", "_scaled", "_clarabel")})
    solve = types.SimpleNamespace(**parts)
    stats = dict(programs=0, kept=0, solver_s=0.0)
    sc.keep_answers(solve, str(tmp_path), stats)
    A = np.eye(2)
    a = solve.answer(_lp([1.0, 2.0], A, [1.0, 1.0], [np.inf, np.inf]))
    again = types.SimpleNamespace(**parts)      # (a later run: a new process, the same folder)
    sc.keep_answers(again, str(tmp_path), stats)
    b = again.answer(_lp([1.0, 2.0], A, [1.0, 1.0], [np.inf, np.inf]))
    again.answer(_lp([1.0, 3.0], A, [1.0, 1.0], [np.inf, np.inf]))
    assert len(calls) == 2 and stats["programs"] == 3 and stats["kept"] == 1
    assert np.array_equal(a["x"], b["x"]) and b["status"] == "Optimal"
