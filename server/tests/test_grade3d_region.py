"""grade3d.region: the solve in the build. A cell's roads solved with their whole junctions, once a run; the same height at a
point whichever cell asks; every member's line reads its height through the grader's _shape_at."""
import threading
from types import SimpleNamespace

import numpy as np

import geodesy
import gradeshapes as gsh
import grading
import linenet
import mapcells
from gradeshapes import Member
from grade3d import junctions, outputs, region, ribbons


def _line(x0, y0, x1, y1, step=20.0):
    n = max(2, int(np.hypot(x1 - x0, y1 - y0) / step) + 1)
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


class _Planner:
    """What the region reads of a planner: its frame, lock, elevation and each cell's members (here every cell has them
    all: load keeps each key once)."""

    def __init__(self, members):
        self.frame = geodesy.EnuFrame(45.0, 7.0)
        self.lock = threading.RLock()
        self.members = members
        self.shared = None          # (no plan cache shared with other processes)
        self.region = (0, 0)

    def _shape_members(self, _k):
        return self.members

    def elev(self, la, lo):
        e, n, _ = self.frame.geodetic_to_enu(np.asarray(la, np.float64), np.asarray(lo, np.float64), 0.0)
        return 20.0 + 5.0 * np.sin(np.asarray(e) / 300.0) + 3.0 * np.cos(np.asarray(n) / 250.0)


class _Region:
    def __init__(self, frame, prof):
        self.frame, self.prof = frame, prof

    def _shape_region(self, _home):
        return self.prof


def _city(lo, hi):
    ms = [Member(("mw", "ground", "0"), _line(0, lo, 0, hi), "ground", "motorway", 100, 0.0, 6.0, None, None, lane=6.0)]
    for k, y in enumerate(np.arange(lo + 100, hi, 300.0)):
        ms += [Member(("s%d" % k, "ground", "0"), _line(lo, y, -60, y), "ground", "secondary", None, 0.0, 4.0, None,
                      None, lane=4.0),
               Member(("s%d" % k, "deck", 0, int(y)), _line(-60, y, 60, y, 10.0), "deck", "secondary", None, 1.0, 4.0,
                      None, None, lane=4.0),
               Member(("s%d" % k, "ground", "1"), _line(60, y, hi, y), "ground", "secondary", None, 0.0, 4.0, None,
                      None, lane=4.0)]
    return ms


def setup_function(_f):
    linenet.reset()


def test_two_cells_agree_and_every_line_reads_its_height():
    pl = _Planner([])
    home = mapcells.cell_of(45.0, 7.0)
    lo, hi = region.cell_box(pl, home)
    east = mapcells.CellKey(home.z, home.x + 1, home.y)
    pl.members = _city(float(lo[1]) - 300, float(hi[1]) + 300)
    prof = {c: region.cell_profiles(pl, c) for c in (home, east)}
    # (the roads of both are solved with the first asked for: nothing is left for the second)
    part, = region.solved(pl, [home, east])
    assert part.prof and part.asked == {str(home): None}
    # (every member over the cell reads its whole line, in its mode)
    for m in pl.members:
        if not region.touches(m.line, lo, hi):
            continue
        zz, modes = grading._Planner._shape_at(_Region(pl.frame, prof[home]), m.line, m.line, outputs.fid_of(m),
                                               (outputs.MODE[m.kind],))
        assert np.isfinite(zz).all(), m.key
    # (where both cells have a road, one height, and one narrowing each side: the shoulders that fit there, #161)
    diffs, wdiffs = [], []
    for fid, lst in prof[home].items():
        for xy, zz, mode, narrow in lst:
            if fid in prof[east]:
                zb, _ = grading._Planner._shape_at(_Region(pl.frame, prof[east]), xy, xy, fid, (mode,))
                ok = np.isfinite(zb)
                diffs.append(np.abs(zb[ok] - zz[ok]))
                left, right = grading._Planner._shape_narrow_at(_Region(pl.frame, prof[east]), xy, xy, fid, (mode,))
                ok = np.isfinite(left)
                wdiffs.append(np.abs(np.c_[left, right][ok] - narrow[ok]))
    assert diffs and np.concatenate(diffs).max() < 0.02
    assert wdiffs and np.concatenate(wdiffs).max() < 0.05
    # (each bridge clears the motorway, read where the build reads it)
    for k, y in enumerate(np.arange(float(lo[1]) - 200, float(hi[1]) + 300, 300.0)):
        if not lo[1] + 100 < y < hi[1] - 100:
            continue
        q = np.array([[0.0, y]])
        zd, _ = grading._Planner._shape_at(_Region(pl.frame, prof[home]), q, q, "s%d" % k, ("deck",))
        zm, _ = grading._Planner._shape_at(_Region(pl.frame, prof[home]), q, q, "mw", ("set",))
        assert zd[0] - zm[0] >= gsh.HEADROOM_M + gsh.deck_depth(120.0) - 0.1


def test_a_cell_s_ribbons_are_its_roads_whole_with_the_heights_the_build_reads():
    pl = _Planner(_city(-800, 800))
    cells = _cells_round(mapcells.cell_of(45.0, 7.0))
    strips = outputs.joined([st for c in cells for st in region.ribbons(pl, c)])
    parts = region.solved(pl, cells)
    side = next(st for st in strips if st.parts[0][0] == "s2")
    assert [q[:2] for q in side.parts] in ([("s2", "set"), ("s2", "deck"), ("s2", "set")],)       # (a road over its bridge is one ribbon)
    sf = ribbons.surface(strips)
    for i, st in enumerate(strips):
        for (fid, mode, a), b in zip(st.parts, [q[2] for q in st.parts[1:]] + [len(st.at) - 1]):
            np.testing.assert_array_equal(region.heights(parts, fid, mode, st.at[a:b + 1, :2]), st.at[a:b + 1, outputs.Z])
        # (the first road in the solve's order keeps its line; the others meet it at their own heights here, none at one level)
        assert np.abs(sf.at(st.at[:, :2], i).z - st.at[:, outputs.Z]).max() < 1e-6


def _cells_round(home):
    return [mapcells.CellKey(home.z, home.x + i, home.y + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]


def test_a_cell_s_pieces_of_its_roads_are_the_same_whichever_cell_was_solved_first():
    """Each step of a road in one cell alone, and all of them together the roads whole."""
    cells = _cells_round(mapcells.cell_of(45.0, 7.0))
    got = []
    for order in (cells, cells[::-1]):
        pl = _Planner(_city(-800, 800))
        for c in order:
            region.ribbons(pl, c)
        got.append({c: region.ribbons(pl, c) for c in cells})
    assert sum(bool(v) for v in got[0].values()) > 1
    for c in cells:
        a, b = got[0][c], got[1][c]
        assert [st.parts for st in a] == [st.parts for st in b]
        for p, q in zip(a, b):
            np.testing.assert_allclose(p.at, q.at, atol=1e-6)
    whole = [st for part in region.solved(pl, cells) for st in part.strips]
    assert sum(len(st.at) - 1 for v in got[1].values() for st in v) == sum(len(st.at) - 1 for st in whole)


def _road(x, parts, rank=(50.0, 4.0, 400.0), turn=0.0):
    """A Strip along x (turned by turn) on z = 0.03 x + 1e-4 x^2, leaning 0.02 to its left."""
    x = np.asarray(x, np.float64)
    xy = np.c_[x * np.cos(turn), x * np.sin(turn)]
    return outputs.Strip(np.c_[xy, x - x[0], 0.03 * x + 1e-4 * x * x, 0.03 + 2e-4 * x, np.full(len(x), 0.02), np.full(len(x), 4.0)], parts, rank)


def test_a_road_solved_in_two_askings_is_one_ribbon_whichever_was_first_and_whichever_way_each_was_read():
    x = np.arange(0.0, 401.0, 10.0)
    whole = _road(x, [("r", "set", 0), ("r", "deck", 15), ("r", "set", 25)])
    a = _road(x[:16], [("r", "set", 0), ("r~lanes0-1", "deck", 15)])        # (it ends where the bridge starts)
    b = _road(x[15:31], [("r", "set", 0), ("r", "deck", 0), ("r", "set", 10)], rank=(50.0, 4.0, 900.0))
    c = _road(x[30:], [("r", "set", 0)])
    fork = _road(x[15:31] - 150.0, [("q", "set", 0)], turn=0.2)
    fork.at[:, :2] += a.at[-1, :2]
    for order in ([a, b, c, fork], [fork, c, b, a], [b.back(), a, c.back(), fork], [a.back(), fork.back(), b, c]):
        got = outputs.joined(order)
        assert len(got) == 2
        one, = (st for st in got if len(st.at) == len(x))
        np.testing.assert_allclose(one.at, whole.at, rtol=0, atol=1e-12)
        assert one.rank == (50.0, 4.0, 900.0)
        assert [(f.partition("~")[0], m, i) for f, m, i in one.parts] == whole.parts
    back = whole.back()
    assert back.parts == [("r", "set", 0), ("r", "deck", 15), ("r", "set", 25)] and back.at[0, outputs.GRADE] == -whole.at[-1, outputs.GRADE]
    np.testing.assert_allclose(back.back().at, whole.at, rtol=0, atol=1e-12)


def test_a_cell_is_solved_once(monkeypatch):
    solves, solve_ = [], region._solve
    monkeypatch.setattr(region, "_solve", lambda planner, key, *a: solves.append(key) or solve_(planner, key, *a))
    pl = _Planner(_city(-800, 800))
    home = mapcells.cell_of(45.0, 7.0)
    a, = region.solved(pl, [home])
    b, = region.solved(pl, [home])
    assert b is a and a.prof and solves == [str(home)]
    # (a place on its roads is in it: nothing solved for it)
    assert region.solved_at(pl, [[0.0, 0.0]])[0] is a and solves == [str(home)]


def test_the_junctions_are_made_once_for_each_map_read(monkeypatch):
    # (#1032: once to see how far they reach and again to be solved, 12 of the 54 at Vienna's Suedtiroler Platz)
    made, posed, init, pose = [], [], junctions.Junctions.__init__, region._posed
    monkeypatch.setattr(junctions.Junctions, "__init__", lambda js, net, sm, *a, **kw: made.append(sm) or init(js, net, sm, *a, **kw))
    monkeypatch.setattr(region, "_posed", lambda *a: posed.append(pose(*a)) or posed[-1])
    part, = region.solved(_Planner(_city(-800, 800)), [mapcells.cell_of(45.0, 7.0)])
    assert part.diagnostics["rounds"] == [len(sm) for _read, _net, sm, _pr in posed] and part.diagnostics["posing"] > 0.0
    assert posed and [id(sm) for sm in made] == [id(sm) for _read, _net, sm, _pr in posed]


def test_a_part_gives_the_next_solve_its_heights_and_cross_slopes_to_the_last_bit(monkeypatch):
    # (the A20's roads came out 1e-13 m apart by which of its cells was solved first: a slope kept along the map's axes and
    # turned back to its road's)
    c, s = np.cos(0.3), np.sin(0.3)
    pl = _Planner([m._replace(line=m.line @ np.array([[c, s], [-s, c]])) for m in _city(-800, 800)])
    left, leans = [], region._leans
    monkeypatch.setattr(region, "_leans", lambda *a: left.append(a) or leans(*a))
    parts = region.solved(pl, [mapcells.cell_of(45.0, 7.0)])
    (net, sm, z, _flat), = left
    lean = 0.05 * np.sin(sm.xy[:, 0] / 70.0)
    part = region.Part({}, parts[0].prof, 0.0, {}, leans=leans(net, sm, z, lean))
    got_z, got_lean, _grade = region._given(net, sm, [part])
    on = np.isfinite(got_z)
    np.testing.assert_array_equal(got_z[on], z[on])
    on = np.isfinite(got_lean)
    assert on.sum() > 100
    np.testing.assert_array_equal(got_lean[on], lean[on])


def test_roads_with_no_answer_are_solved_once_too(monkeypatch, tmp_path):
    # (Pregerson's block, 6-10 min a solve, was solved again by every cell asking for it: kept, its NotSolved raised)
    import plancache
    import pytest
    from grade3d import solve
    calls = []

    def none(planner, key, pts, got):
        calls.append(pts.tolist())
        return region.Part({key: "%s: these cannot hold together" % region.where(planner, pts)}, {}, 0.0, {})

    monkeypatch.setattr(region, "_solve", none)
    pl = _Planner(_city(-800, 800))
    pl.region = (12, -3)
    la, lo, _ = pl.frame.enu_to_geodetic(np.array([0.0]), np.array([200.0]), 0.0)
    for _ in range(3):
        with pytest.raises(solve.NotSolved, match="cannot hold together") as e:
            region.solved_at(pl, [[0.0, 200.0]])
    assert calls == [[[0.0, 200.0]]]
    # (it names the place, in one line: the server's log says where, #210)
    assert "round %.5f, %.5f of region (12, -3)" % (la[0], lo[0]) in str(e.value) and "\n" not in str(e.value)
    # (and through the plan cache the run's processes share: another process reads it, solves nothing)
    pl.shared, pl.region = plancache.PlanCache(str(tmp_path), "t"), (5, 6)
    pl._grade3d_parts = region._Parts()
    with pytest.raises(solve.NotSolved):
        region.solved_at(pl, [[0.0, 500.0]])
    other = _Planner(pl.members)
    other.shared, other.region = plancache.PlanCache(str(tmp_path), "t"), (5, 6)
    with pytest.raises(solve.NotSolved, match="cannot hold together"):
        region.solved_at(other, [[0.0, 500.0]])
    assert calls == [[[0.0, 200.0]], [[0.0, 500.0]]]


class _Cell:
    """What a planner's _shape_members reads of a cell: its plan (one track, on the ground then on a deck) and its nodes."""

    def __init__(self):
        self.lock = threading.RLock()

    def _cell_enu(self, _k):
        return {"ground": [], "ground_lane": [], "ground_core": [], "bridges": [], "bridge_lane": [],
                "rail_ground": [_line(0, 0, 100, 0)], "rail_ground_ids": ["t1"],
                "rail_bridges": [_line(100, 0, 200, 0)], "rail_bridge_ids": ["t1"], "rail_bridge_levels": [1.0],
                "rail_ground_cls": ["narrow_gauge"], "rail_bridge_cls": ["standard_gauge"]}

    def _cell_nodes(self, _k):
        line = _line(0, 0, 200, 0)
        return {"t1": (frozenset({"n0", "n1", "n2"}), (("n0", 0.0, 0.0), ("n1", 100.0, 0.0), ("n2", 200.0, 0.0)),
                       (0.0, 100.0, 200.0), line, line[:, 0].copy())}

    def _shape_tunnels(self, _k):
        return []


def test_a_cells_tracks_carry_their_map_nodes():
    # (a track meets a road where the map joins them, as a road meets a road: without its nodes it was read as joined
    # wherever a point of each lay within 5 cm, Yokohama's rail deck to the street under it)
    # (each piece the nodes on its own stretch: the ground 0..100 m, the deck 100..200 m, both the one they meet at)
    ms = {m.kind: m for m in grading._Planner._cell_members(_Cell(), "k")}
    assert sorted(ms) == ["rail", "rail_deck"]
    assert (ms["rail"].cls, ms["rail_deck"].cls) == ("narrow_gauge", "rail")     # (a narrow gauge may climb on a rack, #1113)
    assert ms["rail"].nodes == frozenset({"n0", "n1"}) and len(ms["rail"].node_xy) == 2
    assert ms["rail_deck"].nodes == frozenset({"n1", "n2"}) and len(ms["rail_deck"].node_xy) == 2


class _LinkCell(_Cell):
    """A cell with a motorway and a motorway link on the ground (the link's ground part: ground_link)."""

    def _cell_enu(self, _k):
        return {"ground": [(_line(0, 0, 100, 0), 5.0, "motorway"), (_line(0, 10, 100, 10), 3.0, "motorway")],
                "ground_ids": [("m", 0, 1.0, 1.0), ("l", 0, 1.0, 1.0)], "ground_link": [False, True],
                "ground_lane": [4.0, 2.0], "ground_core": [5.0, 3.0], "bridges": [],
                "bridge_lane": []}

    def _cell_nodes(self, _k):
        return {}


def test_a_links_ground_part_is_a_link():
    # (Pregerson's HOV connector: its ground part read as a motorway, held to a motorway's 934 m curves and 6.5 %
    # where its deck had a link's; its block had no answer)
    ms = {str(m.key[0]): m for m in grading._Planner._cell_members(_LinkCell(), "k")}
    assert ms["m"].cls == "motorway" and ms["l"].cls == "motorway_link"


class _Copies:
    """A planner whose two map cells each have a copy of the road r, from the one into the other, of its own width, and the
    second one, its owner (its middle is there), a road of its own."""

    def __init__(self, homes, lonlat):
        self.lock, self.md, self.homes = threading.RLock(), self, homes
        middle = 0.5 * (lonlat[0] + lonlat[-1])

        class Roads:
            ids = np.array(["r"])
            coord_off, ring_off, part_off = np.array([0, len(lonlat)]), np.array([0, 1]), np.array([0, 1])

            def __len__(self):
                return 1
        Roads.lonlat, Roads.attrs = lonlat, dict(cx=middle[:1], cy=middle[1:])
        self.roads = Roads

    def cell(self, k, layers, kind):
        f = self.roads()
        f.own = np.array([mapcells.cell_of(f.attrs["cy"][0], f.attrs["cx"][0]) == k])
        return SimpleNamespace(layers={"roads": f})

    def _cell_members(self, k):
        i = self.homes.index(k)
        got = self.__dict__.setdefault("_made", {})
        if i not in got:
            got[i] = [Member(("r", "ground", "0"), _line(0, 0, 100, 0), "ground", "motorway", None, 0.0, (9.0, 7.0)[i], None, None)]
            got[i] += [Member(("own", "ground", "0"), _line(0, 50, 100, 50), "ground", "tertiary", None, 0.0, 3.0, None, None)] * i
        return got[i]

    _home_members = grading._Planner._home_members


def test_every_cell_has_a_road_as_the_cell_that_builds_it_has_it():
    # (the A61's motorway ceb36d5a, 14 m wide in one cell and 18 m in another: the solve took the one or the other with the
    # cells it read, #791)
    home = mapcells.cell_of(45.0, 7.0)
    east = mapcells.CellKey(home.z, home.x + 1, home.y)
    _w, s, e, n = home.bounds()
    pl = _Copies([home, east], np.array([(e - 1e-3, 0.5 * (s + n)), (e + 2e-3, 0.5 * (s + n))]))
    a, b = ({m.key[0]: m for m in grading._Planner._shape_members(pl, k)} for k in (home, east))
    assert a["r"].half == b["r"].half == 7.0 and sorted(b) == ["own", "r"] and sorted(a) == ["r"]


class _Cut(_Copies):
    """The road r longer than a cell reads: the first cell's copy ends in the second, whose own copy begins past the first
    and names a third."""

    def cell(self, k, layers, kind):
        got = _Copies.cell(self, k, layers, kind)
        if k == self.homes[1]:
            got.layers["roads"].own = np.array([False])
        return got


def test_a_road_cut_in_every_copy_is_the_cells_own():
    # (the Gotthard's second road tunnel, 17 km, not open yet: the copy of the cell where 14/8583/5784's read of it ends
    # has none of its 0.8 km in 14/8583/5784, #791)
    home = mapcells.cell_of(45.0, 7.0)
    east = mapcells.CellKey(home.z, home.x + 1, home.y)
    _w, s, e, n = home.bounds()
    pl = _Cut([home, east], np.array([(e - 1e-3, 0.5 * (s + n)), (e + 2e-3, 0.5 * (s + n))]))
    a, b = ({m.key[0]: m for m in grading._Planner._shape_members(pl, k)} for k in (home, east))
    assert a["r"].half == 9.0 and b["r"].half == 7.0


class _Sections(_Copies):
    """The road r uncut in the first cell, which has no lane tags, and in lane sections in the second, its owner."""

    def cell(self, k, layers, kind):
        got = _Copies.cell(self, k, layers, kind)
        if k == self.homes[1]:
            got.layers["roads"].ids = np.array(["r~lanes000000000-500000000"])
        return got

    def _cell_members(self, k):
        if k != self.homes[1]:
            return _Copies._cell_members(self, k)
        return self.__dict__.setdefault("_cut", [Member(("r~lanes%s" % n, "ground", "0"), _line(x, 0, x + 50, 0), "ground", "motorway", None, 0.0, 7.0, None, None)
                                                 for n, x in (("000000000-500000000", 0), ("500000000-1000000000", 50))])


def test_a_road_uncut_in_one_cell_is_there_in_its_owners_lane_sections():
    # (the A61's b62acf67, #999: three sections in its owner, whole in six cells of nine, 4 m a side in the one and 6 m in the other)
    home = mapcells.cell_of(45.0, 7.0)
    east = mapcells.CellKey(home.z, home.x + 1, home.y)
    _w, s, e, n = home.bounds()
    pl = _Sections([home, east], np.array([(e - 1e-3, 0.5 * (s + n)), (e + 2e-3, 0.5 * (s + n))]))
    a, b = (grading._Planner._shape_members(pl, k) for k in (home, east))
    assert [m.key for m in a] == [m.key for m in b] and len(a) == 2 and {m.half for m in a} == {7.0}


def test_a_road_partly_over_the_tiles_read_has_all_its_lane_sections():
    ms = [Member(("r~lanes%d" % k, "ground", "0"), _line(x, 0, x + 2000, 0), "ground", "motorway", None, 0.0, half, None, None)
          for k, x, half in ((0, 0.0, 5.0), (1, 2000.0, 9.0))]
    pl = _Planner(ms)
    near = region._tiles_round(pl, np.array([[100.0, 0.0]]), region.REACH_M)
    assert [m.key for m in region._members(pl, near)] == [m.key for m in ms]


def test_the_solves_deck_of_a_road_is_found_by_any_of_its_ids(monkeypatch):
    # (the A5 at Heidelberg, #999: the deck over its underpass was kept under the road's own id, and the cell that draws it asked by its
    # lane section's)
    a, b = np.array([0.0, 0.0]), np.array([9.0, 0.0])
    monkeypatch.setattr(region, "solved_at", lambda _pl, _pts: [SimpleNamespace(decks=[("r~lanes000000000-500000000", a, b), ("s", a, b)])])
    for fid in ("r", "r~lanes500000000-1000000000", "r~lanes000000000-500000000"):
        assert len(region.decks_at(None, fid, np.array([[4.0, 0.0]]))) == 1, fid


def test_a_lines_points_on_its_deck():
    # (a road's line every 4 m and its deck from 9 to 30 m along it, decks.find's ends: the points between them; a
    # deck of the road elsewhere, past this line's end, none of its points; one that begins on it and ends past its
    # end, to its end)
    xy = np.stack([np.arange(0.0, 41.0, 4.0), np.zeros(11)], axis=1)
    on = region._on_decks(xy, [(np.array([9.0, 0.5]), np.array([30.0, -0.5]))])
    assert on.tolist() == [False, False, False, True, True, True, True, True, False, False, False]
    assert not region._on_decks(xy, [(np.array([200.0, 0.0]), np.array([240.0, 0.0]))]).any()
    assert not region._on_decks(xy, []).any()
    on = region._on_decks(xy, [(np.array([30.0, 0.0]), np.array([60.0, 0.0]))])
    assert on.tolist() == [False] * 8 + [True] * 3


def test_a_deck_s_line_runs_from_its_own_end_to_its_own_end_not_from_the_road_s_points_on_it():
    # (#439: the deck as the build draws it; the road's points on it start up to a step inside its ends, and the
    # ground before its first one was held to nothing: Porte Maillot's lid deck 3f87a954, 3.8 m)
    xy = np.stack([np.arange(0.0, 41.0, 4.0), np.zeros(11)], axis=1)
    z = np.arange(11, dtype=np.float64)
    (dxy, dz), = region.deck_lines(xy, z, [(np.array([9.0, 0.5]), np.array([30.0, -0.5]))])
    assert np.allclose(dxy[:, 0], [9.0, 12.0, 16.0, 20.0, 24.0, 28.0, 30.0]) and np.allclose(dxy[:, 1], 0.0)
    assert np.allclose(dz, dxy[:, 0] / 4.0)
    (dxy, _dz), = region.deck_lines(xy, z, [(np.array([30.0, 0.0]), np.array([60.0, 0.0]))])
    assert np.allclose(dxy[[0, -1], 0], [30.0, 40.0])             # (an end past the line's end: the line's end)
    assert region.deck_lines(xy, z, [(np.array([200.0, 0.0]), np.array([240.0, 0.0]))]) == []


def test_a_road_the_solve_makes_a_deck_of_is_read_as_that_deck_or_as_the_road_on_the_ground():
    # (cell_profiles gives such a road's piece both: what it is narrowed by as the road on the ground, and as the deck
    # made of it; the deck's builder reads the one, the ground's the other, and a piece with no deck has the one)
    from types import SimpleNamespace
    xy = np.stack([np.arange(0.0, 41.0, 4.0), np.zeros(11)], axis=1)
    ground, deck = np.tile([4.2, 0.0], (11, 1)), np.tile([3.0, 2.5], (11, 1))
    reg = {"r": [(xy, np.zeros(11), "set", ground, deck)], "q": [(xy + [0.0, 50.0], np.zeros(11), "set", ground)]}
    pl = SimpleNamespace(_shape_region=lambda h: reg)
    pts = xy[2:6] + [1.0, 0.2]
    read = grading._Planner._shape_narrow_at
    assert np.allclose(read(pl, pts, pts, "r", ("deck", "set"), ["k"], True), [[3.0] * 4, [2.5] * 4])
    assert np.allclose(read(pl, pts, pts, "r", ("fill", "cut", "set"), ["k"]), [[4.2] * 4, [0.0] * 4])
    assert np.allclose(read(pl, pts[::-1], pts[::-1], "r", ("deck", "set"), ["k"], True), [[2.5] * 4, [3.0] * 4])
    far = pts + [0.0, 50.0]
    assert np.allclose(read(pl, far, far, "q", ("deck", "set"), ["k"], True), [[4.2] * 4, [0.0] * 4])


def _z_at_every_segment(part, fid, mode, pts, tan):
    """z_at as it was before its index: every point measured against every segment of the piece (the oracle)."""
    out = np.full(len(pts), np.nan)
    got = part.prof.get((fid, mode))
    if got is None or not len(pts):
        return out
    a, b, za, zb = got
    ab = b - a
    L2 = np.maximum((ab * ab).sum(1), 1e-12)
    u = ab / np.sqrt(L2)[:, None]
    q = pts[:, None, :]
    t = np.clip(((q - a) * ab).sum(2) / L2, 0.0, 1.0)
    d = np.hypot(*(a + t[..., None] * ab - q).transpose(2, 0, 1))
    d = np.where(np.abs(tan @ u.T) >= region.DIR_COS, d, np.inf)
    j = np.argmin(d, axis=1)
    r = np.arange(len(j))
    return np.where(d[r, j] <= region.NEAR_M, za[j] + (zb[j] - za[j]) * t[r, j], np.nan)


def test_z_at_reads_what_every_segment_would_give():
    # (#210: a cell's every point met every segment of its road in every block, 12.8 million distances a cell at
    # Compiegne; indexed, each meets the segments that can lie within NEAR_M of it, with the same answer)
    rng = np.random.default_rng(7)
    s = np.linspace(0.0, 900.0, 181)
    line = np.c_[s, 40.0 * np.sin(s / 120.0)]
    back = line[::-1] + [0.0, 2.0]          # (the road over itself the other way, 2 m off: never its height)
    a = np.r_[line[:-1], back[:-1], line[10:60:7] + [0.5, 1.0]]
    b = np.r_[line[1:], back[1:], line[11:61:7] + [0.5, 1.0]]
    za, zb = rng.uniform(0, 30, len(a)), rng.uniform(0, 30, len(a))
    part = region.Part({}, {("r", "set"): (a, b, za, zb)}, 0.0, {})
    pts = np.r_[line + rng.normal(0, 2.0, line.shape), rng.uniform(-50, 950, (400, 2)), line[:40]]
    tan = rng.normal(size=pts.shape)
    tan[:181] = region._tangents(line)
    tan /= np.hypot(*tan.T)[:, None]
    want = _z_at_every_segment(part, "r", "set", pts, tan)
    got = region.z_at(part, "r", "set", pts, tan)
    assert np.isfinite(want).sum() > 150 and np.isnan(want).sum() > 150     # (both: heights found and none found)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.allclose(got[np.isfinite(want)], want[np.isfinite(want)], rtol=0, atol=1e-9)
    assert np.isnan(region.z_at(part, "q", "set", pts, tan)).all()


def test_z_at_reads_a_road_whichever_copy_of_it_was_solved():
    # (Popoli's A25 west of its viaduct: its block solved the road under its own id, the cell asked for its lane
    # section "<road>~lanes<a>-<b>" there, and no height was found: SolveMissing, the cell's plans not made)
    x = np.linspace(0.0, 100.0, 11)
    line = np.c_[x, np.zeros_like(x)]
    seg = lambda ln, z: (ln[:-1], ln[1:], z[:-1], z[1:])
    part = region.Part({}, {("r", "set"): seg(line, np.full(11, 5.0)),
                            ("r~lanes010-020", "set"): seg(line + [0.0, 1.0], np.full(11, 7.0)),
                            ("rx", "set"): seg(line, np.full(11, 9.0))}, 0.0, {})
    tan = np.tile([1.0, 0.0], (3, 1))
    pts = np.array([[50.0, 0.0], [50.0, 0.9], [50.0, 0.5]])
    # (the nearest of the road's copies; as near, its own id's)
    assert np.allclose(region.z_at(part, "r", "set", pts, tan), [5.0, 7.0, 5.0])
    assert np.allclose(region.z_at(part, "r~lanes010-020", "set", pts, tan), [5.0, 7.0, 7.0])
    assert np.allclose(region.z_at(part, "r~lanes000-010", "set", pts, tan), [5.0, 7.0, 5.0])
    assert np.isnan(region.z_at(part, "r", "deck", pts, tan)).all()      # (another mode: another piece)
    assert np.allclose(region.z_at(part, "rx", "set", pts, tan), 9.0)      # (another road, its name begun the same)


def test_a_clearance_the_laws_cannot_make_gives_way_as_far_as_they_need_and_is_named_with_its_place():
    # (a level-2 deck, and a road under it at level 1 that turns and comes back over it at level 3 20 m on: two clearances,
    # some 13 m to climb in the 40 m between them, which no grade limit allows. The grade and drive laws stay; the clearances give, no more than that takes, and say so: #1101)
    c = 750.0
    ms = [Member(("mid", "deck", "0"), _line(c - 300, c, c + 300, c, 10.0), "deck", "secondary", None, 2.0, 4.0, None,
                 None, lane=4.0),
          Member(("lo", "deck", "0"), np.array([[c - 10, c - 300], [c - 10, c + 10], [c + 10, c + 10]]), "deck",
                 "secondary", None, 1.0, 4.0, None, None, lane=4.0),
          Member(("hi", "deck", "0"), _line(c + 10, c + 10, c + 10, c - 300, 10.0), "deck", "secondary", None, 3.0, 4.0,
                 None, None, lane=4.0)]
    part, = region.solved_at(_Planner(ms), [[c, c]])

    def z(fid, x, along):
        q = np.array([[x, c]]) + np.outer([-1.0, 0.0, 1.0], along)
        return region.heights([part], fid, "deck", q)[1]
    assert not [q for q in part.diagnostics["past"] if q["law"] in ("grade", "drive")]
    # (each by its name, its place and how far: what is left of it is what it asked less that, and no less)
    need, gave = gsh.HEADROOM_M + gsh.deck_depth(120.0) - 0.1, part.diagnostics["gave"]
    assert gave and all(g.startswith("clearance") and "mid" in g and ("lo" in g or "hi" in g) for g in gave)
    by = {at: max((float(g.rsplit(", ", 1)[1][:-2]) for g in gave if "at (%d" % at in g), default=0.0) for at in (734, 760)}
    assert max(by.values()) > 1.0
    assert z("mid", c - 10, (1.0, 0.0)) - z("lo", c - 10, (0.0, 1.0)) >= need - by[734] - 0.01
    assert z("hi", c + 10, (0.0, 1.0)) - z("mid", c + 10, (1.0, 0.0)) >= need - by[760] - 0.01
    assert region.solved_at(_Planner(_city(-800, 800)), [[0.0, 0.0]])[0].diagnostics["past"] == []
    assert region.solved_at(_Planner(_city(-800, 800)), [[0.0, 0.0]])[0].diagnostics["gave"] == []


def test_a_part_read_back_from_the_shared_cache_has_the_ends_its_junctions_left(tmp_path):
    import plancache
    rows = np.arange(14.0).reshape(2, 7)
    part = region.Part({"k": None}, {}, 1.0, {}, ends={("r", "set"): rows, ("s", "deck"): rows[:1] + 0.5},
                       strips=[outputs.Strip(rows, [("r", "set", 0), ("r", "deck", 1)], (50.0, 4.0, 300.5)), outputs.Strip(rows + 0.1, [("s", "set", 0)], (30.0, 3.0, 9.0))])
    pc = plancache.PlanCache.__new__(plancache.PlanCache)
    pc.dir = str(tmp_path)
    assert pc.part_store("1_2", 0, part)
    back = pc.part_load("1_2", 0)
    assert set(back.ends) == set(part.ends)
    for k in part.ends:
        np.testing.assert_array_equal(back.ends[k], part.ends[k])
    assert [(st.parts, st.rank) for st in back.strips] == [(st.parts, st.rank) for st in part.strips]
    for st, was in zip(back.strips, part.strips):
        np.testing.assert_array_equal(st.at, was.at)


def test_a_road_going_on_from_a_part_s_end_is_read_off_the_part_it_is_in():
    # (Popoli's primary: a junction's piece gave its end's height 3 m past it, over the connector solved after it: 0.29 m)
    x = lambda *v: np.array([(k, 0.0) for k in v])
    first = region.Part({}, {("r", "ground"): (x(10.0), x(20.0), np.array([1.0]), np.array([2.0]))}, 0.0, {})
    then = region.Part({}, {("r", "ground"): (x(0.0), x(10.0), np.array([0.0]), np.array([1.0]))}, 0.0, {})
    q = np.c_[np.arange(0.0, 21.0), np.zeros(21)]
    for parts in ([first, then], [then, first]):
        assert np.abs(region.heights(parts, "r", "ground", q) - q[:, 0] / 10.0).max() < 1e-9
