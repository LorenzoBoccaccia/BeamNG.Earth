"""The interchange replays (tests/interchanges.py) run offline, and what they measure today holds.

The solver switch (BNE_INTERCHANGE, crossings.ON) is read at import, so each mode runs in its own process.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import geodesy  # noqa: E402
import interchanges  # noqa: E402
import mapcells  # noqa: E402
import mapdata  # noqa: E402
import mapgeom  # noqa: E402
import roadsmooth  # noqa: E402


def replay(name, interchange):
    env = dict(os.environ)
    env.pop("BNE_INTERCHANGE", None)
    if interchange:
        env["BNE_INTERCHANGE"] = "1"
    out = subprocess.run([sys.executable, str(HERE / "interchanges.py"), name], env=env, capture_output=True,
                         text=True, timeout=600, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


class FixturesTest(unittest.TestCase):
    def test_every_site_loads(self):
        for name in interchanges.SITES:
            with self.subTest(name):
                site = interchanges.load(name)
                self.assertTrue(site.cells)
                z = site.sample([site.origin[0]], [site.origin[1]])
                self.assertTrue(abs(float(z[0])) < 9000)


def stored(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: interchanges._structured(k, a[k]) for k in a.files}


CAPTURES = sorted(p for prefix in ("drive", "interchange", "truth") for p in interchanges.FIXTURES.glob(f"{prefix}_*.npz"))


class RoadsAsReadTest(unittest.TestCase):
    """#1030: a replay's roads are the server's, their lane sections split and their bends rounded."""

    def server(self, data, folder):
        """The server's map data (mapdata.MapData), its cell files and level crossing nodes those of the capture's data."""
        at = {str(k): i for i, k in enumerate(data["cells"]) if f"cell{i}.ids" in data}

        def layer_arrays(key, layer, kind):
            p = f"cell{at[str(key)]}."
            return {"provenance": "{}", **{k[len(p):]: v for k, v in data.items() if k.startswith(p)}}, True

        def join(f, key):
            f.__dict__["_rail_nodes"] = interchanges._rail_nodes(data, at[str(key)])
        md = mapdata.MapData(folder, fetcher=mock.Mock(), release="2026-10-21.0")
        md.layer_arrays, md.layer_stamp = layer_arrays, lambda key, layer: None
        md._osm_join = lambda key, f, kind, ident=None: (f, True, False)        # (the capture holds its tags joined)
        md._dec_key = lambda key, layer, arrays: (None, {})
        md.osm_tags_build = lambda network=True: None
        md.rail_tags, md.lane_tags = SimpleNamespace(version=lambda: "1", known=lambda: "1", join=join), None
        md.__dict__.pop("drive_tags", None)
        return md, at

    def test_a_captures_roads_are_the_servers_to_the_bit(self):
        # (Prague's 14/8850/5552: three walking ways over level crossings, which are streets; Bologna's: a motorway's slip roads)
        for name in ("interchange_prague_924", "interchange_bologna_929"):
            data = stored(interchanges.FIXTURES / f"{name}.npz")
            got = interchanges._as_read(data, name)
            moved = split = 0
            with tempfile.TemporaryDirectory() as folder:
                md, at = self.server(data, folder)
                for key, i in at.items():
                    k = mapcells.CellKey(*(int(v) for v in key.split("/")))
                    (f, _prov, _n), _hit, _s = md._decoded_layer(k, "roads", "demand", geodesy.EnuFrame(*k.center()), remember=False)
                    f.en = None
                    want, p = f.to_arrays(f"cell{i}."), f"cell{i}."
                    self.assertEqual({k for k in got if k.startswith(p)}, set(want))
                    for k, v in want.items():
                        with self.subTest(name=name, column=k):
                            self.assertEqual(v.dtype, got[k].dtype)
                            if v.dtype == object:
                                self.assertEqual(repr(v.tolist()), repr(got[k].tolist()))
                            else:
                                self.assertEqual(v.tobytes(), got[k].tobytes())
                    moved += want[p + "lonlat"].tobytes() != data[p + "lonlat"].tobytes()
                    split += len(want[p + "ids"]) > len(data[p + "ids"])
            self.assertEqual(moved, len(at))
            self.assertTrue(split, name)

    def test_a_street_over_a_level_crossing_is_a_road(self):
        data = stored(interchanges.FIXTURES / "interchange_prague_924.npz")
        got = interchanges._as_read(data, "prague")
        cls = {i: c for n in range(len(data["cells"])) for i, c in zip(got[f"cell{n}.ids"].tolist(), got[f"cell{n}.attr.class"].tolist())}
        self.assertEqual([c for i, c in sorted(cls.items()) if i.startswith(("ec564ae3", "f6d7dd51", "f7e8a789"))],
                         ["service", "service", "residential"])

    def test_every_capture_says_how_it_has_its_roads(self):
        self.assertEqual(len(CAPTURES), 39)
        for path in CAPTURES:
            with self.subTest(path.stem), np.load(path, allow_pickle=False) as a:
                version = int(a["roadsmooth"])
                sections = any(k.endswith(".attr.lane_section_profile") for k in a.files)
                if version:     # (read already: the server's rounding must still be that one, or its lines are no longer the server's)
                    self.assertEqual(version, roadsmooth.VERSION, "the server rounds bends another way now: capture this place again "
                                     "from the current map release (tools/capture_interchange_fixture.py: as mapped), and measure its baseline again")
                else:
                    self.assertFalse(sections)
                    for i in range(len(a["cells"])):
                        self.assertEqual(f"cell{i}.ids" in a.files, f"cell{i}.rail_nodes" in a.files)
                    self.assertTrue(str(a["rail_nodes_built"]))

    def test_roads_read_already_are_left(self):
        data = {"roadsmooth": np.array(5), "cells": np.array(["14/1/1"])}
        self.assertIs(interchanges._as_read(data, "x"), data)

    def test_a_capture_that_doesnt_say_is_refused(self):
        with self.assertRaisesRegex(ValueError, "drive_x"):
            interchanges._as_read({"cells": np.array(["14/1/1"])}, "drive_x")


class CutToHeightsTest(unittest.TestCase):
    """#995: a road ends where the captured heights do. Past them each place read the height of the capture's edge, and
    Casagranda's tunnel, solved on those, moved 42 m from its place."""

    def setUp(self):
        self.frame = geodesy.EnuFrame(45.0, 10.0)

    def cell(self, lines, **more):
        """One cell's arrays of the roads lines [(k, 2) m in the frame], their ranges over all of each but for more's."""
        ll = [np.c_[tuple(np.asarray(v) for v in self.frame.enu_to_geodetic(*np.asarray(xy, float).T, 0.0)[1::-1])] for xy in lines]
        f = mapgeom.build("roads", np.array(["road%d" % i for i in range(len(lines))]), [(mapgeom.LINE, [[v]]) for v in ll])
        f.own, f.clipped = np.ones(len(lines), bool), np.zeros(len(lines), bool)
        f.attrs["name"] = np.array(["n%d" % i for i in range(len(lines))])
        for k, rows in more.items():
            if k == "osm_lane_parts":
                f.attrs[k] = np.empty(len(lines), object)
                f.attrs[k][:] = rows
            else:
                f.rules[k] = mapgeom.rule_table(rows)
        return f.to_arrays("c.")

    def cut(self, data, half=1000.0):
        f = mapgeom.Features.from_arrays("roads", interchanges._cut_to_heights(data, "c.", self.frame, half), "c.")
        return f, [np.c_[self.frame.geodetic_to_enu(ll[:, 1], ll[:, 0], 0.0)[:2]] for i in range(len(f)) for ll in [f.parts(i)[0][0]]]

    def test_a_road_inside_is_as_it_was(self):
        data = self.cell([[(-900, 0), (900, 0)]], flags=[(0, "is_bridge", (0.2, 0.3))])
        self.assertIs(interchanges._cut_to_heights(data, "c.", self.frame, 1000.0), data)

    def test_what_the_map_says_of_a_road_stays_where_it_is(self):
        # (4000 m of road, its middle half inside: a bridge at -200..0 m, a node at +400 m, one at each end, past the heights)
        data = self.cell([[(0, 0), (0, 10)], [(-2000, 0), (-300, 0), (2000, 0)]], osm_lane_parts=[None, [(0.0, 0.2, "a", {}), (0.2, 0.6, "b", {}), (0.6, 1.0, "c", {})]],
                         flags=[(1, "is_bridge", (0.45, 0.5)), (1, "is_tunnel", (0.0, 0.1))], connectors=[(0, "x", (0.0, 0.0)), (1, "s", (0.0, 0.0)), (1, "m", (0.6, 0.6)), (1, "e", (1.0, 1.0))])
        f, xy = self.cut(data)
        self.assertEqual(f.ids.tolist(), ["road0", "road1"])
        np.testing.assert_allclose(xy[1], [(-1000, 0), (-300, 0), (1000, 0)], atol=0.2)       # (straight in degrees)
        r = f.rules["flags"]
        self.assertEqual((r.feature.tolist(), r.value.tolist()), ([1], ["is_bridge"]))
        np.testing.assert_allclose(np.r_[r.start, r.end] * 2000 - 1000, [-200, 0], atol=0.2)
        r = f.rules["connectors"]
        self.assertEqual((r.feature.tolist(), r.value.tolist()), ([0, 1], ["x", "m"]))
        np.testing.assert_allclose(np.r_[r.start[1], r.end[1]] * 2000 - 1000, [400, 400], atol=0.2)
        got = f.attrs["osm_lane_parts"]
        self.assertIsNone(got[0])
        self.assertEqual([g[2] for g in got[1]], ["b", "c"])
        np.testing.assert_allclose([g[:2] for g in got[1]], [(0.0, 0.7), (0.7, 1.0)], atol=1e-5)

    def test_a_road_that_comes_back_is_two(self):
        f, xy = self.cut(self.cell([[(900, -1500), (900, 500), (1500, 500), (1500, 0), (0, 0)], [(1200, 0), (1200, 90)]]))
        self.assertEqual((f.ids.tolist(), f.attrs["name"].tolist()), (["road0", "road0~2"], ["n0", "n0"]))      # (the second is outside whole)
        np.testing.assert_allclose(xy[0], [(1000, 0), (0, 0)], atol=0.2)
        np.testing.assert_allclose(xy[1], [(900, -1000), (900, 500), (1000, 500)], atol=0.2)

    def test_a_lane_section_goes_on_from_its_road(self):
        prof = dict(offset=0.0, end_off=(1.0, 2.0), reach=[3.0, 4.0], ends=[0.5, 0.25], length=4000.0, phase=70.0, stations=[0.0, 2500.0, 4000.0],
                    line=[[0.0, 0.0], [2.5, 0.0], [4.0, 0.0]])
        got = interchanges._profile_between(prof, 0.25, 1.0, 4000.0)
        self.assertEqual(got, dict(prof, end_off=(0.0, 2.0), reach=[0.0, 4.0], ends=[1.0, 0.25], length=3000.0, phase=1070.0,
                                   stations=[0.0, 1500.0, 3000.0], line=[[1.0, 0.0], [2.5, 0.0], [4.0, 0.0]]))
        self.assertEqual(interchanges._profile_between({"phase": 70.0, "base": 2}, 0.25, 1.0, 4000.0), {"phase": 1070.0, "base": 2})

    def test_the_whole_copy_of_a_road_in_sections_is_known_whatever_is_cut_off(self):
        # (two cells of the A5 have it in lane sections and two whole: one section lies past the 600 m kept. Popoli's A25 ends past
        # the captured heights, its end sections cut off)
        for name, roads_ in (("a5_underpass", ("7df5b974", "8fe92ad1")), ("popoli_sr17_aldo_moro", ("08a77b6f", "ae40784f"))):
            site = interchanges.load(name, "drive", keep_m=600.0)
            ids = {str(q) for f in site.cells.values() for q in f.ids}
            for road in roads_:
                whole = {q for q in ids if q.startswith(road) and "~lanes" not in q}
                self.assertTrue(whole and whole <= site.replaced, (name, road, whole))
                self.assertTrue(any(q.startswith(road) and "~lanes" in q for q in ids - site.replaced), (name, road))

    def test_the_sections_of_a_road_are_kept_together(self):
        site = interchanges.load("a5_underpass", "drive", keep_m=600.0)
        spans = sorted(tuple(int(v) for v in str(q).partition("~lanes")[2].split("-"))
                       for q in site.cells["14/8584/5601"].ids if str(q).startswith("7df5b974"))
        self.assertEqual((spans[0][0], spans[-1][1]), (0, 1000000000))
        self.assertEqual([a for a, _b in spans[1:]], [b for _a, b in spans[:-1]])

    def test_no_road_of_a_replay_is_past_its_heights(self):
        site = interchanges.load("castlegar_939", keep_m=600.0)         # (its railway runs 20 km down the valley)
        for f in site.cells.values():
            e, n, _ = site.frame.geodetic_to_enu(f.lonlat[:, 1], f.lonlat[:, 0], 0.0)
            self.assertLess(max(np.abs(e).max(), np.abs(n).max()), 3200.01)


class SilistraTest(unittest.TestCase):
    """GitHub #936: the bridge at Aydemir pitched at ~43 %; under 10 % with the solver and, since PR #993, without it."""

    def test_without_the_solver_the_deck_is_passable_too(self):
        # (it pitched at ~43 % without the solver until PR #993: a road meeting the deck at grade near its abutment no
        # longer raises an approach fill there, and the deck lies at 3.5 % without the solver as well)
        r = replay("silistra_936", interchange=False)
        self.assertFalse(r["interchange"])
        self.assertEqual(r["decks"], 1)
        self.assertLess(r["max_grade"], 0.1)

    def test_the_solver_levels_it(self):
        r = replay("silistra_936", interchange=True)
        self.assertTrue(r["interchange"])
        self.assertEqual(r["decks"], 1)
        self.assertLess(r["max_grade"], 0.1)
        self.assertLess(r["max_grade_jump"], 0.05)



class OverpassHeadroomTest(unittest.TestCase):
    """GitHub #960: the M1's overpass near Dundalk ends on the carriageways' 3 m fork stubs; the motorway under it now
    dips as under a single span (grading.UNDER_STUB_M): 3.3 m of road over road before, over 6 m now."""

    def test_the_m1_clears_its_overpass(self):
        r = replay("m1_ireland_960", interchange=False)
        self.assertGreater(r["min_gap"], 6.0)
        self.assertEqual(r["low"], [])



class JunctionGapTest(unittest.TestCase):
    """GitHub #915: at Tonkin Highway x Morley Drive a trunk road ends 1.7 m short of its junction; at 0.5 m it was
    left out of the underpass's dip and stood as 40-90 % steps where it met the lowered roads (grading.UNDER_NODE_M)."""

    def test_no_steps_round_the_interchange(self):
        r = replay("perth_915", interchange=False)
        self.assertLess(r["road_max_grade"], 0.25)
        self.assertEqual(r["low"], [])


class SelfOverpassTest(unittest.TestCase):
    """#148: Kawazu's Nanadaru loop, one road's helix at OSM layers 1, 2 and 3. Its level-2 turn was dropped as its
    level-3 turn's copy: the solve never saw it, its heights a line between its ends (19.5 %), 0.0-0.2 m from the turn
    over it for 100 m and more, the trucks on one turn in the other's deck."""

    def test_the_loops_turns_clear_each_other(self):
        r = replay("kawazu_nanadaru_148", interchange=False)
        self.assertGreater(r["min_self_gap"], interchanges.LOW_GAP_M)
        self.assertEqual(r["low"], [])


if __name__ == "__main__":
    unittest.main()
