"""The OSM road tags joined at the roads layer's decode (mapdata roads 10; R7 of ~/bnge-tests/manifestaudit): a cell
file is Overture's alone, its tags come from the server run's one build of the weekly tag shards (pagesdata's session),
that build is in MapData.versions() ("osmtags") and the decoded roads' cache key, a tile that cannot be read makes a
stand-in (nothing kept is made of it), and decisions' weekly slices hold what a cell's join reads.

No network: two weekly tag shard builds of a small Layercake-like file (test_osm_tag_shards' fixture), served by a
local transport; the roads layer files are written here as Overture's would be (no tags)."""
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[2] / "tools"), str(HERE.parent)]
import mapcells  # noqa: E402
import mapdata  # noqa: E402
import mapfixtures as mf  # noqa: E402
import mapgeom as mg  # noqa: E402
import osmtagshards  # noqa: E402
import pagesdata  # noqa: E402
import revisit  # noqa: E402
import roadlayercache  # noqa: E402
import test_osm_tag_shards as ts  # noqa: E402

BASE = "https://shards.test/osmtags"
CELL_A = mapcells.cell_of(ts.LAT0, ts.LON0)
CELL_B = mapcells.CellKey(14, CELL_A.x + 1, CELL_A.y)
LONG = 950001               # a way across both cells, its lane count changed between the two weeks


def week_rows(lanes):
    lat = sum(CELL_A.bounds()[1::2]) / 2
    rows = ts.fixture_rows()
    rows.append((LONG, dict(highway="primary", name="Long Road", lanes=lanes, surface="asphalt"),
                 np.array([[ts.LON0 - 0.035, lat], [ts.LON0 + 0.035, lat + 1e-4]])))
    return rows


def roads_file(key, rows):
    """Cell key's roads layer file as Overture's tiles give it (no OSM tags): a road segment for every fixture way
    whose line reaches the cell, its source record that way."""
    lon0, lat0, lon1, lat1 = key.bounds()
    picked = []
    for wid, tags, line in rows:
        if line is None or tags.get("highway") in ("raceway", "busway", "footway", "construction"):
            continue
        if line[:, 0].max() < lon0 or line[:, 0].min() > lon1 or line[:, 1].max() < lat0 or line[:, 1].min() > lat1:
            continue
        picked.append((wid, tags, np.asarray(line, np.float64)))
    n = len(picked)
    coord_off = np.r_[0, np.cumsum([len(p[2]) for p in picked])].astype(np.int64)
    cx = np.array([(p[2][:, 0].min() + p[2][:, 0].max()) / 2 for p in picked])
    cy = np.array([(p[2][:, 1].min() + p[2][:, 1].max()) / 2 for p in picked])
    ox, oy = mapcells.owner(cx, cy, key.z)
    out = {"ids": mg.text_column([f"{wid:08d}-0000-4000-8000-000000000000" for wid, _t, _l in picked]),
           "kind": np.full(n, mg.LINE, np.uint8), "part_off": np.arange(n + 1, dtype=np.int64),
           "ring_off": np.arange(n + 1, dtype=np.int64), "coord_off": coord_off,
           "lonlat": np.concatenate([p[2] for p in picked]) if n else np.zeros((0, 2)),
           "own": (ox == key.x) & (oy == key.y), "clipped": np.zeros(n, bool),
           "attr.class": mg.text_column([{"primary": "primary", "motorway": "motorway"}.get(t["highway"], "residential")
                                         for _w, t, _l in picked]),
           "attr.subtype": mg.text_column(["road"] * n), "attr.subclass": mg.text_column([""] * n),
           "attr.name": mg.text_column([t.get("name") for _w, t, _l in picked]),
           "attr.src_dataset": mg.text_column(["OpenStreetMap"] * n),
           "attr.src_record": mg.text_column([f"w{wid}@1" for wid, _t, _l in picked]),
           "attr.cx": cx, "attr.cy": cy,
           "provenance": np.array(json.dumps({"id": "overture:test", "datasets": []}))}
    return out


class Week:
    """A weekly build of the tag shards (built, its manifest and parts under BASE/<built>/...)."""

    def __init__(self, tmp, built, rows):
        self.built = built
        d = os.path.join(tmp, built)
        os.makedirs(d)
        parquet = os.path.join(d, "highways.parquet")
        ts.write_parquet(parquet, rows)
        out = os.path.join(d, "out")
        import build_osm_tag_shards as bt
        m = bt.build(parquet, out, workers=1, tmp=os.path.join(d, "work"), log=lambda s: None, root_max=40, z=13,
                     part_bytes=0)
        self.files = {}
        m = dict(m, built=built, archive=f"{built}/osmtags.pmtiles")
        with open(os.path.join(out, "osmtags.pmtiles"), "rb") as fh:
            self.files[f"{BASE}/{built}/osmtags.pmtiles"] = fh.read()
        self.manifest = json.dumps(m).encode()


class LaneParts:
    """OSM's lane tags (railtags.LaneTags) of a build: every road's lanes change halfway along it, each a motorway
    carriageway (the roads lanesections.split cuts)."""
    built = "lt1"

    class shards:
        def __contains__(self, _shard):
            return True
    shards = shards()

    def version(self):
        return self.built

    known = version

    def join(self, feats, key):
        import railtags
        n = len(feats)
        feats.attrs["class"] = mg.text_column(["motorway"] * n)
        feats.rules["oneway"] = mg.RuleTable(np.arange(n, dtype=np.int32), np.ones(n, np.float32),
                                             np.zeros(n, np.float32), np.ones(n, np.float32))
        parts = np.empty(n, object)
        for i in range(n):
            parts[i] = [(0.0, 0.5, "1", {"lanes": "3"}), (0.5, 1.0, "2", {"lanes": "4"})]
        feats.attrs[railtags.LANE_PARTS] = parts


def lanesections_kept():
    import lanesections
    return [k for k in lanesections.KEPT if k != "_bnge_joinev"]        # (evidence: of a decode alone)


@unittest.skipIf(ts.duckdb is None, "DuckDB not installed")
class JoinAtDecodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="osmjoin-test-")
        cls.w1 = Week(cls.tmp, "W1", week_rows("3"))
        cls.w2 = Week(cls.tmp, "W2", week_rows("5"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.cache = tempfile.mkdtemp(prefix="osmjoin-cache-")
        self.addCleanup(shutil.rmtree, self.cache, True)
        self.enterContext(mock.patch.object(osmtagshards, "BASE", BASE))
        self.enterContext(mock.patch.object(osmtagshards, "ON", True))
        self.enterContext(mock.patch.object(mapdata, "MIRROR_MB", 0))
        self.files = {**self.w1.files, **self.w2.files}
        self.addCleanup(self.end_run)
        self.files_by_cell = {k: roads_file(k, week_rows("3")) for k in (CELL_A, CELL_B)}

    def end_run(self):
        os.environ.pop(pagesdata.SESSION_ENV, None)
        pagesdata.session_reset()

    def run_on(self, week, down=False):
        """A server run whose tag shards are week (pinned on disk at its start, a session of its own): its MapData,
        the layer files read as written here (Overture's alone)."""
        self.end_run()
        d = os.path.join(self.cache, "pagesdata", "osmtags")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "manifest.json"), "wb") as fh:
            fh.write(week.manifest)
        pagesdata.start_session(self.cache)
        t = mf.Transport(dict(self.files))
        if down:
            t.fail["shards.test"] = 503
        md = mapdata.MapData(self.cache, mf.fetcher(t), mf.RELEASE)
        self.addCleanup(md.close)
        md.rail_tags = md.lane_tags = md.station_tags = None
        md.layer_arrays = lambda key, layer, kind="demand": (copy.copy(self.files_by_cell[mapdata._key(key)]), True)
        md.osmtags = mock.Mock(cell=mock.Mock(side_effect=OSError("no Layercake here")),
                               highway_geometry=lambda *a, **k: {})
        return md

    def lanes_of(self, f, wid=LONG):
        i = list(f.attrs["src_record"]).index(f"w{wid}@1")
        return float(f.attrs["osm_lanes"][i])

    def test_join_reads_only_the_ways_it_can_use(self):
        """The ways osmtags._join_ways picks of a tile give the same columns as every way of the extent (#721): the
        records' own ways, a segment without one by its name, the motorways' geometry match; and a way none of them
        can reach is not made into tags."""
        import osmtags
        md = self.run_on(self.w1)
        made = []
        real = osmtags._tags_of

        def tags_of(rows):
            made.append({r[0] for r in rows})
            return real(rows)
        got = {}
        for name, pick in (("all", lambda t, f, extra: np.ones(len(t["id"]), bool)), ("join", osmtags._join_ways)):
            for key in (CELL_A, CELL_B):
                arrays = {k: v for k, v in copy.deepcopy(self.files_by_cell[key]).items() if k != "provenance"}
                recs = arrays["attr.src_record"].tolist()
                for i in range(0, len(recs), 2):        # (every other road a relation's: its tags by its name)
                    recs[i] = "r%d@1" % (i + 1)
                gone = len(recs) - 1                    # (and one road neither its record nor its name knows)
                arrays["attr.src_record"] = mg.text_column(recs)
                names = arrays["attr.name"].tolist()
                names[gone] = "no such street"
                arrays["attr.name"] = mg.text_column(names)
                f = mg.Features.from_arrays("roads", arrays, "")
                made.clear()
                with mock.patch.object(osmtags, "_join_ways", pick), mock.patch.object(osmtags, "_tags_of", tags_of):
                    f, ok, _moved = md._osm_join(key, f, "demand")
                self.assertTrue(ok)
                got[name, str(key)] = (f, set().union(*made))
        fewer = 0
        for key in (CELL_A, CELL_B):
            (a, every), (b, few) = got["all", str(key)], got["join", str(key)]
            self.assertEqual(list(a.attrs), list(b.attrs))
            for c in a.attrs:
                np.testing.assert_array_equal(np.asarray(a.attrs[c]), np.asarray(b.attrs[c]), err_msg=c)
            np.testing.assert_array_equal(a.lonlat, b.lonlat)
            self.assertLessEqual(few, every)
            fewer += len(every) - len(few)
        self.assertGreater(fewer, 0, "every way of the tiles was made into tags")

    def test_cells_of_different_weeks_join_the_runs_build(self):
        """The cell files hold no tags: whenever a cell was fetched, a run joins its own week's tags into every cell,
        so the copies of one way in two cells agree; a newer week re-keys every cell of the next run."""
        md = self.run_on(self.w1)
        self.assertEqual(md.osm_tags_build(), "W1")
        self.assertEqual(md.versions()["osmtags"], "W1")
        a1 = md.cell(CELL_A, ("roads",)).layers["roads"]
        self.assertEqual(self.lanes_of(a1), 3.0)
        self.assertEqual(a1.__dict__.get("_osm_built"), "W1")
        self.assertIsNone(a1.__dict__.get("_bnge_fallback"))
        self.assertIn('"osmtags": "W1"', a1.__dict__["_bnge_cell"][2])
        # a week later: cell A's file is the one fetched in week 1, cell B's is fetched now; both join W2
        md = self.run_on(self.w2)
        self.assertEqual(md.versions()["osmtags"], "W2")
        a2 = md.cell(CELL_A, ("roads",)).layers["roads"]
        b2 = md.cell(CELL_B, ("roads",)).layers["roads"]
        self.assertEqual(self.lanes_of(a2), 5.0)
        self.assertEqual(self.lanes_of(b2), 5.0, "one way, one week's tags in both cells")
        for col in ("osm_lanes", "osm_surface", "osm_width", "osm_maxspeed"):
            self.assertEqual(repr(a2.attrs[col][list(a2.attrs["src_record"]).index(f"w{LONG}@1")]),
                             repr(b2.attrs[col][list(b2.attrs["src_record"]).index(f"w{LONG}@1")]), col)
        self.assertEqual({a2.__dict__["_osm_built"], b2.__dict__["_osm_built"]}, {"W2"})

    def test_a_join_of_the_same_build_is_the_same(self):
        """Two runs on one build (and two processes' MapData) join byte-identical layers."""
        out = []
        for _ in range(2):
            md = self.run_on(self.w2)
            out.append(mapdata._layer_arrays(md.cell(CELL_A, ("roads",)).layers["roads"]))
        self.assertEqual(list(out[0]), list(out[1]))
        for k in out[0]:
            self.assertEqual(out[0][k].dtype, out[1][k].dtype, k)
            self.assertEqual(out[0][k].tobytes(), out[1][k].tobytes(), k)

    def test_the_decoded_roads_key_holds_the_build(self):
        """roadlayercache's key of a cell changes with the run's tag build (the same file, the same switches)."""
        with mock.patch.object(mapdata, "MIRROR_MB", 64):
            keys = []
            for week in (self.w1, self.w1, self.w2):
                md = self.run_on(week)
                os.makedirs(os.path.dirname(md.path(CELL_A, "roads")), exist_ok=True)
                p = md.path(CELL_A, "roads")
                if not os.path.exists(p):
                    md._store(p, self.files_by_cell[CELL_A])
                k, vers = md._dec_key(CELL_A, "roads", self.files_by_cell[CELL_A])
                self.assertEqual(vers["osm_tags"], week.built)
                keys.append(k)
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[1], keys[2])

    def split_run(self, week, neighbour="whole"):
        """run_on, its decodes kept on disk: every road's lanes change halfway (LaneParts), so cell A is cut in lane sections,
        its split reading cell B as one with a slip road's mouth there does. neighbour: "whole", "stand-in" (B's file is one)
        or "other tags" (B's OSM tags not of the run's build). The cells' decodes from scratch are counted (md.made)."""
        import lanesections
        md = self.run_on(week)
        md.lane_tags = LaneParts()
        for key in (CELL_A, CELL_B):
            p = md.path(key, "roads")
            if not os.path.exists(p):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                md._store(p, self.files_by_cell[key])
        arrays, join, split, md.made = md.layer_arrays, md._osm_join, lanesections.split, []

        def layer_arrays(key, layer, kind="demand"):
            got, hit = arrays(key, layer, kind)
            return (mapdata.StandIn(got), False) if neighbour == "stand-in" and mapdata._key(key) == CELL_B else (got, hit)

        def osm_join(key, f, kind, ident=mapdata._ASK):
            f, ok, moved = join(key, f, kind, ident)
            return f, ok and not (neighbour == "other tags" and mapdata._key(key) == CELL_B), moved

        def split_reading_b(f, frame, context):
            md.made.append(1)
            lon0, lat0, lon1, lat1 = CELL_B.bounds()
            context((lat0 + lat1) / 2, (lon0 + lon1) / 2)
            return split(f, frame, context)
        md.layer_arrays, md._osm_join = layer_arrays, osm_join
        self.enterContext(mock.patch.object(lanesections, "split", split_reading_b))
        self.addCleanup(roadlayercache.flush, 60)
        return md

    def roads_a(self, md):
        import lanesections
        f = md.cell(CELL_A, ("roads",)).layers["roads"]
        self.assertTrue(roadlayercache.flush(60))
        self.assertIn(lanesections.PROFILE, f.attrs, "the fixture must be split")
        return f

    def test_a_cell_cut_in_lane_sections_is_kept_and_read_back(self):
        # (#1083: the split lost the OSM build's mark and 53 of Vienna's 146 cells were decoded again by every reader)
        with mock.patch.object(mapdata, "MIRROR_MB", 64):
            made = self.roads_a(self.split_run(self.w1))
            md = self.split_run(self.w1)
            read = self.roads_a(md)
            self.assertEqual(md.made, [], "decoded again")
            a, b = mapdata._layer_arrays(made), mapdata._layer_arrays(read)
            self.assertEqual(list(a), list(b))
            for k in a:
                self.assertEqual(a[k].dtype, b[k].dtype, k)
                self.assertEqual(repr(a[k].tolist()), repr(b[k].tolist()), k)
            for k in lanesections_kept():
                self.assertEqual(made.__dict__.get(k), read.__dict__.get(k), k)

    def test_a_cell_split_with_a_neighbour_not_whole_is_not_kept_until_it_is(self):
        with mock.patch.object(mapdata, "MIRROR_MB", 64):
            for bad in ("stand-in", "other tags"):
                with self.subTest(neighbour=bad):
                    shutil.rmtree(os.path.join(self.cache, "mapdata-mirror"), True)
                    f = self.roads_a(self.split_run(self.w1, bad))
                    self.assertIsNotNone(f.__dict__.get("_bnge_fallback"))
                    for again in (True, False):         # (the neighbour whole: made again and kept, then read back)
                        md = self.split_run(self.w1)
                        self.assertIsNone(self.roads_a(md).__dict__.get("_bnge_fallback"))
                        self.assertEqual(bool(md.made), again)

    def test_a_kept_split_cell_is_made_again_when_what_it_was_made_of_changes(self):
        with mock.patch.object(mapdata, "MIRROR_MB", 64):
            def made(week=self.w1, lanes="lt1"):
                md = self.split_run(week)
                md.lane_tags.built = lanes
                self.roads_a(md)
                return bool(md.made)
            self.assertEqual([made(), made()], [True, False])
            p = self.split_run(self.w1).path(CELL_B, "roads")          # (the neighbour's file written again)
            os.utime(p, ns=(1, 1))
            self.assertEqual([made(), made()], [True, False], "the neighbour's file")
            self.assertEqual([made(self.w2), made(self.w2)], [True, False], "the OSM tags' build")
            self.assertEqual([made(self.w2, "lt2"), made(self.w2, "lt2")], [True, False], "the lane tags' build")
            with mock.patch.object(revisit, "code_key", lambda: "the next code"):
                self.assertEqual([made(self.w2, "lt2"), made(self.w2, "lt2")], [True, False], "the server's code")

    def test_a_split_cell_is_no_input_of_a_product_that_checks_only_the_cells_it_read(self):
        # (roadsurf3's lane graphs keep the stamps of the cells read, not of those these were split with)
        with mock.patch.object(mapdata, "MIRROR_MB", 64):
            md = self.split_run(self.w1)
            self.assertFalse(md.roads_complete(CELL_A, self.roads_a(md)))
            md = self.run_on(self.w1)
            self.assertTrue(md.roads_complete(CELL_A, md.cell(CELL_A, ("roads",)).layers["roads"]))

    def test_shards_unreachable_make_a_stand_in(self):
        """The run's build known but its tile not to be had (the Layercake file failing too): the layer has no tags of
        the run's build, so it is a stand-in: nothing kept is made of it (a revisit fault in the taker), and it is
        decoded again later."""
        md = self.run_on(self.w2, down=True)
        self.assertEqual(md.osm_tags_build(), "W2", "the run's build: decided from the pin, not the network")
        before = revisit.faults()
        f = md.cell(CELL_A, ("roads",)).layers["roads"]
        self.assertIsNotNone(f.__dict__.get("_bnge_fallback"))
        self.assertEqual(f.__dict__.get("_osm_built"), "none")
        self.assertGreater(revisit.faults(), before)
        self.assertFalse(md.roads_complete(CELL_A, f))

    def test_the_layercake_file_stands_in_for_a_down_tile(self):
        md = self.run_on(self.w2, down=True)
        md.osmtags = mock.Mock(cell=mock.Mock(return_value=({LONG: {"lanes": 9}}, [])),
                               highway_geometry=lambda *a, **k: {})
        f = md.cell(CELL_A, ("roads",)).layers["roads"]
        self.assertEqual(f.__dict__.get("_osm_built"), "layercake")
        self.assertIsNotNone(f.__dict__.get("_bnge_fallback"), "another source than the run's build: a stand-in")

    def test_a_run_without_a_build_reads_the_layercake_file_keyed_so(self):
        self.end_run()
        pagesdata.start_session(self.cache)
        t = mf.Transport({})                    # (no manifest published: none for the run)
        md = mapdata.MapData(self.cache, mf.fetcher(t), mf.RELEASE)
        self.addCleanup(md.close)
        md.rail_tags = md.lane_tags = md.station_tags = None
        md.layer_arrays = lambda key, layer, kind="demand": (copy.copy(self.files_by_cell[mapdata._key(key)]), True)
        md.osmtags = mock.Mock(cell=mock.Mock(return_value=({LONG: {"lanes": 9}}, [])),
                               highway_geometry=lambda *a, **k: {})
        self.assertEqual(md.osm_tags_build(), "layercake")
        f = md.cell(CELL_A, ("roads",)).layers["roads"]
        self.assertIsNone(f.__dict__.get("_bnge_fallback"))
        self.assertEqual(md.versions()["osmtags"], "layercake")

    def test_decisions_slices_hold_the_tags(self):
        """decisions' slice of a cell: its OSM road tags' digest, the same for two builds whose tags of the cell are
        the same, another when they differ; None when the tile cannot be had."""
        import decisions
        md = self.run_on(self.w1)
        src = decisions.weekly_of(md)
        self.assertIsNone(src["rails"])
        self.assertIsNone(decisions.slice_digest(src, tuple(CELL_A), [], fetch=False), "not in memory yet")
        d1 = decisions.slice_digest(src, tuple(CELL_A), [])
        self.assertIsNotNone(d1)
        self.assertEqual(decisions.slice_digest(src, tuple(CELL_A), [], fetch=False), d1, "now in memory")
        far = mapcells.CellKey(14, CELL_A.x, CELL_A.y + 3)      # (no way of the changed one there)
        f1 = decisions.slice_digest(src, tuple(far), [])
        md = self.run_on(self.w2)
        src = decisions.weekly_of(md)
        self.assertNotEqual(decisions.slice_digest(src, tuple(CELL_A), []), d1, "its lanes changed")
        self.assertEqual(decisions.slice_digest(src, tuple(far), []), f1, "nothing changed there")
        shutil.rmtree(os.path.join(self.cache, "pagesdata", "osmtags", "W2"))     # (the tiles not on disk either)
        md = self.run_on(self.w2, down=True)
        self.assertIsNone(decisions.slice_digest(decisions.weekly_of(md), tuple(CELL_A), []))

    def test_versions_vkey_and_slices(self):
        """The build is a weekly key: out of the decisions' vkey (per item instead), and the slices' set in it."""
        import decisions
        v = {"pipeline": 9, "osmtags": "W1"}
        self.assertEqual(decisions.vkey(v), decisions.vkey(dict(v, osmtags="W2")))
        self.assertIn("osmtags", decisions.vkey_doc(v)["slices"])


if __name__ == "__main__":
    unittest.main()
