"""Drivability of the roads round reported places: the heights a car's wheels meet, measured offline on the replays
(fixtures/drive_*.npz and fixtures/interchange_*.npz, tools/capture_interchange_fixture.py; interchanges.load).

    python server/tests/drivability.py [NAME ...]             # each site's score against the baseline's
    python server/tests/drivability.py --baseline [NAME ...]  # the baseline's scores, without measuring
    python server/tests/drivability.py --json [NAME ...]      # one JSON line per site
    python server/tests/drivability.py --update [NAME ...]    # write those sites' measurements to the baseline
    (--jobs N or BNE_DRIVE_JOBS: sites measured at once at the most, each in its own process; never more than
    half the CPUs, nor than the memory free when the run starts holds with a share left to other programs: site_jobs)
    (--timeout S or BNE_DRIVE_TIMEOUT: the run's limit in seconds, TIMEOUT_S by default; the sites still measuring then
    are stopped and count as failed)
The last line is always the run's summary: how many sites were measured, worse than the baseline, better, and failed
(a site that raised, crashed or ran out of time). The exit code is 1 when any site failed or got worse, else 0, so a
caller waits for the process to end and reads its last line; nothing has to watch the output for a line that a failed
run never prints. An all-site run takes minutes.

measure(name) reports, for the roads within RADIUS_M of the place:
  steps   metres of wheel track with a step over its limit
  parts   {"<surface>:<feature id>": {metric: value, metric_at: [x, y], "class"}} of every part with a metric over its
          limit (METRICS); x / y: m east / north of the place where that metric is largest
Metrics (1 m samples z):
  step_m  |z(s - 1) - 2 z(s) + z(s + 1)| on every wheel track: a ledge or a kink, not a hill (a steady 30 % grade has
          none, a 1 m ledge is a 1 m step)
  grade   |z(s + 4) - z(s)| / 4 on a major road's centre line: a ramp no car climbs
  lift_g  v^2 |z(s - 5) - 2 z(s) + z(s + 5)| / 25 / g on a major road's centre line, v its posted limit, or
          its class's speed where the map has none (driven), or what the map's corner there lets a car go at, the lower (cornerspeed, the solve's own):
          the vertical acceleration of a car at that speed, a crest that throws it or a dip that bottoms it out
Surfaces: a road on the ground on the graded physics ground (Grader.apply with ROAD_LIFT, as the terrain blocks) along
three wheel tracks; a bridge deck or a tunnel floor on its profile (centre line) with LEAD_M of what joins it before
and after: the deck or tunnel that meets it there, else the road on the ground; a deck where the ground is higher on
that ground (the car meets the higher surface); and on its two outer wheel tracks on what lies under them there, its own
surface, another deck's or tube's beside it, or the ground (_surface_under, #1100). The roads and decks the road tiles draw: a cell without the lane tags has
a road whole that its own cell has in lane sections, and the tiles leave that copy out (interchanges._replaced). Measured,
the A5 near Heidelberg's ran as a road on the ground over the underpass its sections cross on a deck: steps of 5.3 m on
a road no tile draws (#999).

score(): how far a site's roads are from drivable, one number: per bad part and metric log2(value / limit), so halving
a defect takes a point off and fixing it takes all of its points; 0 when every road is within the limits.

test_drivability.py holds every site to fixtures/drivability_baseline.json (steps and each part's metrics): no part may
get worse and no part may become bad, and an improvement must be written back (--update) so that it cannot get worse
again. The fixtures never change, so a part's id names the same road in every run.
"""
import argparse
import contextlib
import hashlib
import json
import math
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heavylock  # noqa: E402
import interchanges  # noqa: E402
from grade3d import network  # noqa: E402
import cornerspeed  # noqa: E402
import dmath  # noqa: E402
import dnp  # noqa: E402
import mapgeom  # noqa: E402
import runguard  # noqa: E402

BASELINE = Path(__file__).parent / "fixtures" / "drivability_baseline.json"
MEASURED_ON = "_measured_on"    # the baseline's key for the commit its sites were measured on (not a site)
TIMEOUT_S = 1800        # an all-site run takes minutes
SITES_S, SLOWEST_S = 1591.0, 169.0  # s all the sites take one after another, and the slowest (vienna_suedtiroler_1083): each
                        # site's time in one run at 6 workers, 294 s in all (3627b93, 2026-12-28, #1074)
SITES_MARGIN = 1.15     # of sites_s over what was measured
SITE_COMMIT_GB = 2.6    # GB a site's worker commits at its peak: the largest site's, vienna_a23_1083 2.55 GB (#564,
                        # 2026-12-14: each of the 33 sites in a fresh worker, 8 at once, PeakPagefileUsage; median 1.82,
                        # p90 1.98), any worker may build it
STEPS_TOL = 2           # metres of wheel track over the limit (a sample beside the limit on another platform)
REL_TOL = 0.05          # of a value already over its limit, when more than the absolute tolerance: a crest of 22 g
                        # becoming 22.1 g is a road already broken shifting a little, not a new defect
SITES = {       # name: (fixture prefix, what was reported)
    "torbole_adige_tunnel": ("drive", "Torbole: the mountainside reaching onto the street over the Adige-Garda tunnel"),
    "riva_pontera_tunnel": ("drive", "Riva del Garda, Pontera nuova: a steep hill after a small tunnel"),
    "riva_gardesana": ("drive", "Riva del Garda, Via Gardesana: something on top of the road"),
    "casagranda_bridge": ("drive", "Galleria Casagranda: a large incline between the tunnels"),
    "casagranda_portal": ("drive", "Galleria Casagranda: a large incline before the tunnel"),
    "a5_underpass": ("drive", "A5 near Heidelberg: a gap in the autobahn over an underpass"),
    "compiegne_roundabout": ("drive", "Compiègne: a roundabout the railway crosses twice on bridges; every version a different mess"),
    "perth_mount_henry_520": ("drive", "GitHub #520, Perth: Mount Henry Bridge's crests launch the car"),
    "tamar_bridge_1112": ("drive", "GitHub #1112, Tamar Bridge: the ends droop, a drop and a bump onto the deck"),
    "vienna_suedtiroler_1083": ("drive", "GitHub #1083, Vienna: Südtiroler Platz falls into the trench of its lid"),
    "vienna_s1_rautenweg_1083": ("drive", "GitHub #1083, Vienna: Rautenweg over the S1's cover section"),
    "vienna_s1_breitenleer_1083": ("drive", "GitHub #1083, Vienna: Breitenleer Straße over the S1's cover section"),
    "vienna_a23_1083": ("drive", "GitHub #1083, Vienna: the A23 mapped on the ground over Erzherzog-Karl-Straße"),
    "vienna_kennedy_1083": ("drive", "GitHub #1083, Vienna: Kennedybrücke mapped on the ground over its underpass"),
    "vienna_mooslacken_1083": ("drive", "GitHub #1083, Vienna: Alois-Mock-Gasse over the Mooslackengasse lid"),
    "paris_maillot_1083": ("drive", "GitHub #1083, Paris: Avenue de Neuilly over the Périphérique at Porte Maillot"),
    "paris_maillot_ax_1083": ("drive", "GitHub #1083, Paris: Rue du Général Anselin over Voie AX at Porte Maillot"),
    "dc_capitol_crossing_1083": ("drive", "GitHub #1083, Washington DC: F Street over I-395 at Capitol Crossing"),
    "boston_bowker": ("drive", "Boston: the Bowker Overpass over Storrow Drive under its 3.2-3.35 m height limits"),
    "boston_storrow_massave": ("drive", "Boston: Storrow and Memorial Drives under Mass Ave, 2.74-3.66 m height limits"),
    "popoli_sr17_aldo_moro": ("drive", "GitHub #187, Popoli: the SR17's deck over Via Aldo Moro's tube, cliffs in its "
                                       "lanes at the deck's ends"),
    "fuji_subaru_235": ("drive", "#235, Mount Fuji's Subaru Line: a bit of earth over the road, on a bridge's deck at its end"),
    "marseille_vieux_port": ("drive", "Marseille, Vieux-Port: roads on the quays into the tunnels under the port, by the "
                                      "sea (fork #378: where the 3D solve's sea floor binds, #355)"),
    **{name: ("interchange", what) for name, (_issue, what) in interchanges.SITES.items()},
}
COUNTRY = interchanges.COUNTRY      # (each site's country: the side its roads are read on, interchanges.site_side, #341)
RADIUS_M = 200.0
KEEP_M = 600.0          # m of roads round a place the replay plans (interchanges.load keep_m): the planner plans whole
                        # cells (1.6 km and more), most of the time a site took; every site but these measured the same
                        # with only these roads as with all of them (within the tolerances), at a third of the time
KEEP_M_SITE = {         # ... these differed (2026-11-11, against the whole capture):
    "m1_ireland_960": 800.0,        # (691x the tolerance at 600 m, the same at 800 m)
    "tamar_bridge_1112": 1600.0,    # (12x at 600 m, 2.2x at 800 m, 1.2x at 1200 m)
    "a61_928": None,                # (144x even at 1600 m: a road there depends on map data farther off)
    "bologna_929": 800.0,           # (#155: at 600 m the 7 m road into Pertini's split node, 645 m out, was cut, and
                                    # the side street and the trench one path turning back 169 degrees there)
}
SPEED_MS = {"motorway": 36.0, "trunk": 28.0, "primary": 25.0, "secondary": 22.0}   # 130, 100, 90, 80 km/h
G = 9.81
GRADE_RUN = 4           # m
LIFT_HALF = 5           # m: half the chord of lift_g (shorter: the DEM's metre noise, not the road's shape)
TRACK_IN_M = 0.8        # m from the carriageway's edge to the outer wheel tracks
LEAD_M = 10             # m of the road measured before and after a deck or a tunnel
LEVEL_M = 1.0           # m: a surface this near a path's height is on its level (_surface_under)
END_M = 0.05            # m past a structure's end a wheel is still on it: both are read to the centimetre
TURN_M = 3              # m: half the stretch of path a car's heading is read over (its wheelbase; a path may bend at a joint)
TAPER = 0.1             # m a metre: the most a wheel moves across where the road narrows or widens (a lane's taper)
JOIN_M = 5.0            # m: a deck or tunnel end this near another's end goes on onto it (a deck runs ~3 m past its map end)
JOIN_SAME_M = 10.0      # ... this near for the same road's next part (Casagranda's tunnel ends 5.5 m from its bridge; a
                        # parallel carriageway's twin structure is another feature, 10 m or more off)


def driven(cls, kmh=None):
    """m/s a major road is driven at: its posted limit (the user, #791: the g is the posted speed's, or its class's typical
    speed where none is posted)."""
    return kmh / 3.6 if kmh else SPEED_MS[cls]


def _step(z, v=None):
    return np.abs(z[:-2] - 2 * z[1:-1] + z[2:]), 1


def _grade(z, v=None):
    return np.abs(z[GRADE_RUN:] - z[:-GRADE_RUN]) / GRADE_RUN, 0


def _lift(z, v):
    h = LIFT_HALF
    v = np.broadcast_to(v, len(z))[h:len(z) - h]
    return v * v * np.abs(z[:-2 * h] - 2 * z[h:-h] + z[2 * h:]) / (h * h) / G, h


# name: (limit, tolerance, f(z, m/s driven at each sample) -> (values, index of the first value's sample), on wheel tracks / centre only)
METRICS = {
    "step_m": (0.10, 0.02, _step, "tracks"),    # m: a smooth road's vertical curve bends a few mm per metre
    "grade": (0.15, 0.005, _grade, "centre"),   # steeper than any but the rarest real major road
    "lift_g": (0.20, 0.01, _lift, "centre"),    # a motorway crest built to the design rules: about 0.01 g
}


def measure(name, threads=1, approach=None, plans_format=None):
    """The site's drivability (the module's docstring). threads: cells planned at once (grading.PLAN_THREADS); approach:
    (east, north) m of a place graded first, as a session arriving from there would; plans_format: the number the plans'
    format (plancache.PLANS_FORMAT) is taken to be (test_drivability: none of them may change the result). Waits first
    while the machine can't commit the site's peak (heavylock.room, #572)."""
    heavylock.room(SITE_COMMIT_GB, "drivability site %s (pid %d)" % (name, os.getpid()))
    import grading
    import plancache
    import revisit
    import roads
    import roadsurf
    import seacarve
    prefix = SITES[name][0]
    # One planning thread by default. On main (1.9.1-beta) cells planned at once gave Silistra's bridge a 1.9 m step in
    # some runs only; dev gave the same result with 1 and 4 threads, but a race coming back must not make the ratchet
    # flaky: test_drivability checks threads and approach on their own.
    # The photo road-surface verdicts off: they live in the machine's own cache (~/.cache/beamng-earth/roadsurf, written by
    # whatever session last drove there), so with them the replay planned other roads on a machine that had visited a
    # site (2026-11-12: Vienna's and DC's cells got verdicts from a game session; the gate's test_drivability failed on
    # every commit, its steps 0.26 -> 0.34 m at S1 Rautenweg, while BNE_ROADSURF=off runs passed).
    with mock.patch.object(revisit, "ON", False), mock.patch.object(grading, "PLAN_THREADS", threads), \
            mock.patch.object(roadsurf, "ON", False), interchanges.site_side(name, COUNTRY), \
            mock.patch.object(plancache, "PLANS_FORMAT", plancache.PLANS_FORMAT if plans_format is None else plans_format):
        site = interchanges.load(name, prefix, keep_m=KEEP_M_SITE.get(name, KEEP_M))
        md = site.md
        _hook_cells(site, md, name)
        # (the sea as the game reads it, from the capture's water cells: earthd's and the block workers' SeaCarver,
        # with no lakes (they need the DEM's tiles); the Grader, the decks and the tunnels read it as the game's do)
        sea = seacarve.SeaCarver(md)
        store = grading.PlanStore(md, site.sample)
        store.frame_of = lambda region: site.frame
        grader = grading.Grader(site.frame, md, site.sample, store=store)
        grader.wet, grader.water = sea.depth, sea.water
        if approach is not None:
            _grade_around(grader, site.frame, approach)

        def elev(la, lo):
            return grader.apply(la, lo, site.sample(la, lo), grading.ROAD_LIFT)

        def ground(xy):
            la, lo, _ = site.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
            return np.asarray(elev(la, lo), np.float64)
        cells = [site.built(k) for k in site.cells]
        box = (-RADIUS_M, -RADIUS_M, RADIUS_M, RADIUS_M)
        tunnels = roads.TunnelProfiles(site.frame, site.built, elev)
        tunnels.raw = site.sample
        tunnels.wet, tunnels.water = sea.depth, sea.water
        bridges = roads.BridgeProfiles(site.frame, site.built, elev)
        bridges.wet = sea.depth
        bridges.water_fn = lambda key: md.cell(key, layers=("water",)).layers.get("water")
        # (as the game's: the ground read as the road's own level at a portal arrives as `base`, earthd / blockworker)
        tunnels.ends = lambda la, lo, base=None: grader.apply(la, lo, site.sample(la, lo) if base is None else base,
                                                               grading.ROAD_LIFT, roads_only=True)
        report = Report()
        nodes = map_nodes(cells, site.frame)
        corner = _corner_speeds(cells, site.frame, nodes, roads)
        _measure_ground(report, cells, site.frame, ground, roads, corner, site.replaced)
        structures = [s for fid, spec, xy, z, _lon in _drawn_decks(bridges, cells, box, site.frame, roads)
                      if _feature(str(fid)) not in site.replaced for s in [_structure("bridge", fid, spec, np.asarray(xy, np.float64)[:, :2], np.asarray(z, np.float64), ground)]
                      if s is not None] + _tunnel_chains(tunnels, cells, box, ground)
        lines = road_lines(cells, site.frame, roads)
        widths, cut_of = road_widths(cells, roads), roads.cut_fn(site.frame, False)
        _edges(structures, cells, site.frame, roads)
        for st in structures:
            _measure_structure(report, st, structures, ground, nodes, corner, lines)
            _measure_wheels(report, st, structures, ground, nodes, corner, lines, widths, cut_of)
    return {"site": name, **report.result()}


def _hook_cells(site, md, name):
    """Each replayed roads cell as MapData.cell hands it to the game (mapdata._decoded_layer): its eight neighbours
    (neighbours.neighbours_hook: lane flow, a road's home cell, regional classes). Without them a replay planned other roads than the game builds (2026-11-12: S1 Rautenweg 176.9
    against the game's 212.6). The cell id (_bnge_cell: roads._FACTS_MEM keeps a cell's facts by it) names the site and
    its roads (_roads_digest): a process may replay one site after another, or a site again with other roads."""
    import mapcells
    import neighbours
    tag = f"drivability:{name}:{_roads_digest(site.cells)}"
    for key, f in site.cells.items():
        k = mapcells.CellKey(*(int(v) for v in key.split("/")))
        f.__dict__.update(_bnge_cell=(key, "roads", tag), _bnge_neighbours=neighbours.neighbours_hook(md, k))


def _roads_digest(cells):
    """A name for the roads of all the cells ({key: Features}): the same for the same roads, another where anything of any
    cell's differs (a cell's facts read its neighbours' roads too). Named by the site alone, a second replay of Maillot
    with other lines in one process took the first one's facts: a road 1.76 m off (#1053)."""
    h = hashlib.sha256()
    for key in sorted(cells):
        for name, a in sorted(cells[key].to_arrays("").items()):
            a = np.asarray(a)
            h.update(repr((str(key), name, a.dtype.str, a.shape)).encode())
            h.update(repr(a.tolist()).encode() if a.dtype.hasobject else a.tobytes())
    return h.hexdigest()


APPROACH_HALF_M = 150.0  # m: the square graded first round an approach point


def _grade_around(grader, frame, at):
    """Grades a square round `at` (east, north m) first, so its cells are planned before the place's."""
    axis = np.arange(-APPROACH_HALF_M, APPROACH_HALF_M + 1, 25.0)
    x, y = np.meshgrid(axis + at[0], axis + at[1])
    la, lo, _ = frame.enu_to_geodetic(x.ravel(), y.ravel(), 0.0)
    grader.apply(la, lo, np.zeros(la.shape))


def site_jobs(most):
    """The workers of a pool building sites, most at the most (its sites, the caller's limit): heavylock.workers at
    SITE_COMMIT_GB each. Read under the heavy lock (#564: at a worker per CPU, drivability lost 6 of 33 sites to "The
    paging file is too small" with another program holding 43 GB)."""
    return heavylock.workers(most, SITE_COMMIT_GB)


def sites_s(workers):
    """The seconds a run of all the sites may take on that many workers: the longest a pool takes that hands a worker the next
    site as soon as it is free (while the last site to end runs alone, the others' work was shared by all the workers), at
    the sites' measured times and SITES_MARGIN."""
    return SITES_MARGIN * (SITES_S / workers + SLOWEST_S * (1 - 1 / workers))


def _out_of_memory(e):
    """True when e is a worker's failure to get memory: a MemoryError, or Windows' commit limit (ERROR_COMMITMENT_LIMIT,
    1455: "The paging file is too small", a DLL that could not load)."""
    return isinstance(e, MemoryError) or getattr(e, "winerror", None) == 1455 or \
        "paging file is too small" in str(e)


def measure_all(names, jobs=None):
    """measure() of each site, yielded in order; up to `jobs` sites at once (site_jobs: as many as the machine
    has room for), each in its own process (a site plans on one thread, so the results are the same at any number of jobs)."""
    names = list(names)
    jobs = min(len(names), jobs or int(os.environ.get("BNE_DRIVE_JOBS") or 0) or os.cpu_count() or 1)
    if jobs <= 1:
        with heavylock.held("drivability measure_all: %d sites, %s" % (len(names), _caller())):
            yield from map(measure, names)
        return
    with site_pool("drivability measure_all: %d sites" % len(names), jobs) as pool:
        yield from pool.map(measure, names)


def measure_guarded(names, jobs=None, timeout=None):
    """(name, measurement, error) of each site in the order they finish, each in its own process: error is None, or
    what the site raised (a crashed process: BrokenProcessPool; "out of memory: ..." when it could not get memory), or
    that the run passed `timeout` seconds (a number, or a function of the workers the pool starts), counted from when it has
    the lock, when the sites still measuring are stopped. Every site is yielded exactly once. Up to `jobs` sites at once, as many as the machine has room for (site_jobs)."""
    names = list(names)
    jobs = min(len(names), jobs or int(os.environ.get("BNE_DRIVE_JOBS") or 0) or os.cpu_count() or 1)
    with heavylock.held("drivability measure_guarded: %d sites, %s" % (len(names), _caller())):
        workers = site_jobs(jobs)
        yield from _guarded(names, workers, timeout(workers) if callable(timeout) else timeout)


@contextlib.contextmanager
def site_pool(what, most=None, **kwargs):
    """A ProcessPoolExecutor(site_jobs(most) workers, **kwargs) to build sites in, used
    under the machine's heavy-run
    lock (heavylock.held): every entry point that builds sites in worker processes, measure_all and the tests' own pools
    too. test_drivability's ~30 workers outside the lock, under a --changed run, left a locked drivability run 23 of 33
    sites dead of MemoryError (#455). Its workers crash silently and end with this process (runguard.guard: 32 workers
    of a dead parent lived on, #568)."""
    runguard.guard()
    with heavylock.held("%s, %s" % (what, _caller())):
        with ProcessPoolExecutor(site_jobs(most or os.cpu_count() or 1), **kwargs) as pool:
            yield pool


def _caller():
    """What started this process, for the heavy lock's waiters (a test module run by tools/run_tests.py, the script)."""
    return " ".join(os.path.basename(a) for a in sys.argv[:3])[:80]


def _guarded(names, jobs, timeout):
    deadline = time.monotonic() + timeout if timeout else None
    runguard.guard()            # (its workers crash silently and end with this process, #568)
    pool = ProcessPoolExecutor(max(1, jobs))
    site = {pool.submit(measure, n): n for n in names}
    pending = set(site)
    try:
        while pending:
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            done, pending = wait(pending, timeout=left, return_when=FIRST_COMPLETED)
            if not done:
                for f in sorted(pending, key=lambda f: names.index(site[f])):
                    yield site[f], None, f"timed out: still measuring after {timeout:.0f} s"
                return
            for f in sorted(done, key=lambda f: names.index(site[f])):
                try:
                    yield site[f], f.result(), None
                except Exception as e:
                    yield site[f], None, ("out of memory: " if _out_of_memory(e) else "") + f"{type(e).__name__}: {e}"
    finally:
        for proc in list((getattr(pool, "_processes", None) or {}).values()):
            proc.kill()         # a site still measuring holds the run open; its result is no longer wanted
        pool.shutdown(wait=False, cancel_futures=True)


class Report:
    """Per part the largest value of each metric and where; the metres of wheel track over the step limit."""

    def __init__(self):
        self.steps, self.parts = 0, {}
        self.tracks = []

    def add(self, where, xy, z, inside, centre, cap=np.inf):
        """A profile: z at xy (1 m apart) along a wheel track (centre: the centre line), inside: which samples lie
        within RADIUS_M; cap: the m/s the map's corners allow at each. where: its "surface", "part", "class" and "kmh",
        its posted limit (absent or None: none)."""
        major = where["class"] in SPEED_MS
        v = np.minimum(driven(where["class"], where.get("kmh")), cap) if major else None
        if np.any(inside):
            if not np.isfinite(z[inside]).all():
                raise ValueError(f"non-finite wheel track on {where}")
            samples = np.column_stack((xy[inside], z[inside])).astype("<f8", copy=False)
            self.tracks.append((where["surface"], where["part"], where["class"], bool(centre),
                                hashlib.sha256(samples.tobytes()).hexdigest()))
        for name, (limit, _tol, fn, on) in METRICS.items():
            if (on == "centre" and not centre) or (fn is not _step and not major):
                continue
            values, first = fn(z, v)       # (empty when the profile is shorter than the metric's window)
            sampled = inside[first:first + len(values)]
            if not np.isfinite(values[sampled]).all():
                raise ValueError(f"non-finite {name} on {where}")
            values = np.where(sampled, values, 0.0)
            if not len(values):
                continue
            if fn is _step:
                self.steps += int((values > limit).sum())
            k = int(np.argmax(values))
            part = self.parts.setdefault(f"{where['surface']}:{where['part']}", {"class": where["class"]})
            if values[k] > part.get(name, 0.0):
                part[name] = float(values[k])
                part[name + "_at"] = [round(float(xy[first + k][0]), 1), round(float(xy[first + k][1]), 1)]

    def result(self):
        bad = {}
        for key, part in sorted(self.parts.items()):
            if any(part.get(m, 0.0) > limit for m, (limit, *_r) in METRICS.items()):
                bad[key] = {k: round(v, 4) if isinstance(v, float) else v for k, v in part.items()}
        if not self.tracks:
            raise ValueError("site had no sampled wheel tracks")
        signature = hashlib.sha256(json.dumps(sorted(self.tracks)).encode()).hexdigest()
        return {"steps": self.steps, "parts": bad, "tracks": signature}


def _resample(xy):
    """Polyline xy every metre ((k, 2)), None when shorter than 3 m."""
    s = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))]
    if s[-1] < 3.0:
        return None
    ss = np.arange(0.0, s[-1], 1.0)
    return np.c_[dnp.interp(ss, s, xy[:, 0]), dnp.interp(ss, s, xy[:, 1])]


def _inside(xy):
    return dnp.hypot(xy[:, 0], xy[:, 1]) <= RADIUS_M


def _corner_speeds(cells, frame, nodes, roads):
    """(feature id, xy (k, 2)) -> m/s the map's corners let its road be driven at there (cornerspeed.caps, the solve's):
    each driven road's whole line, one that is all bridge or tunnel too, joined where the map has a node of both."""
    at, lines, half = {}, [], []
    for f in cells:
        for i, specs in enumerate(zip(roads.road_specs(f), roads.bridge_specs(f), roads.tunnel_specs(f))):
            fid, spec = str(f.ids[i]), next((sp for sp in specs if sp is not None), None)
            rings = [r for part in f.parts(i) for r in part if len(r) >= 2]
            if spec is None or fid in at or not rings or network.is_foot(spec.cls):
                continue
            at[fid] = len(lines)
            lines.append(np.c_[mapgeom.enu_xy(f, frame, rings[0])].astype(np.float64))
            half.append(spec.width / 2)
    held = {}
    for fid, k in at.items():
        for c, x, y in nodes.get(fid, ()):
            held.setdefault(c, []).append((k, float(_arcs(lines[k], np.array([[x, y]]))[0])))
    cap = cornerspeed.caps(lines, half, [a + b for on in held.values() for n, a in enumerate(on) for b in on[n + 1:]])
    return lambda fid, xy: cap(at[fid], _arcs(cap.xy[at[fid]], xy)) if fid in at else np.full(len(xy), np.inf)


def _arcs(line, xy):
    """(k,) the arc length of the polyline's point nearest each xy."""
    a, d = line[:-1], np.diff(line, axis=0)
    dd = np.maximum((d * d).sum(1), 1e-12)
    s = np.r_[0.0, np.cumsum(dnp.hypot(*d.T))]
    q = xy[:, None, :] - a[None]
    t = np.clip((q * d).sum(2) / dd, 0.0, 1.0)
    k = np.argmin(dnp.sq(q - t[..., None] * d).sum(2), axis=1)
    n = np.arange(len(xy))
    return s[k] + t[n, k] * (s[k + 1] - s[k])


def _owned_first(cells, specs):
    """[(cell, index, spec)] of every road specs(cell) has one for, the copies the cells own before their neighbours'."""
    return [(f, i, sp) for owned in (True, False) for f in cells for i, sp in enumerate(specs(f))
            if sp is not None and (f.own is None or bool(f.own[i])) == owned]


def road_lines(cells, frame, roads):
    """{feature id: its whole line (k, 2)}, where the road is solved, graded and drawn (its placement). A road that is a
    deck or a tube from end to end has no ground spec, only its deck's or its tube's (#967: the M1's bridge at a fork)."""
    placement, out = roads.placement_context(cells), {}

    def specs(f):
        return [g or b or t for g, b, t in zip(roads.road_specs(f), roads.bridge_specs(f), roads.tunnel_specs(f))]
    for f, i, spec in _owned_first(cells, specs):
        fid = str(f.ids[i])
        rings = [r for part in f.parts(i) for r in part if len(r) >= 2]
        if fid not in out and rings:
            ring = placement.ring(frame, f, i, np.asarray(rings[0], np.float64), spec, fid)
            out[fid] = np.c_[mapgeom.enu_xy(f, frame, ring)].astype(np.float64)
    return out


def road_widths(cells, roads):
    """{feature id: the narrowest of its ground's, its deck's and its tube's specs}."""
    out = {}
    for specs in (roads.road_specs, roads.bridge_specs, roads.tunnel_specs):
        own = {}
        for f, i, spec in _owned_first(cells, specs):
            own.setdefault(str(f.ids[i]), spec)
        for fid, spec in own.items():
            if fid not in out or spec.width < out[fid].width:
                out[fid] = spec
    return out


def _measure_ground(report, cells, frame, ground, roads, corner, replaced=frozenset()):
    """Every road on the ground near the place but the copies replaced, along three wheel tracks."""
    seen = set()
    placement = roads.placement_context(cells)      # (the line the road is solved, graded and drawn on, where
    # placement=* and its lanes put it: along the map's own, a trunk road's wheel tracks at Bologna lay 1.1-1.4 m off
    # its carriageway, on the slope beside it, #953)
    # (a road as the cell that owns it has it, the copy its road tile draws, before a neighbour's: a neighbour's copy
    # may lack its tags, a61's motorway b62acf67 3 lanes wide in 14/8509/5512 with no lane count where its own cell
    # and seven others have its 2 lanes, its wheel track measured 2 m out on the batter, #778)
    for feats, i, spec in _owned_first(cells, roads.road_specs):
        fid = str(feats.ids[i])
        for j, ring in enumerate(roads.ground_parts(feats, i) if fid not in replaced else ()):
            if (fid, j) in seen:
                continue
            seen.add((fid, j))
            ring = placement.ring(frame, feats, i, np.asarray(ring, np.float64), spec, fid)
            e, n = mapgeom.enu_xy(feats, frame, ring)
            centre = _resample(np.c_[e, n])
            if centre is None or dnp.hypot(centre[:, 0], centre[:, 1]).min() > RADIUS_M + spec.width:
                continue
            inside = _inside(centre)
            d = np.gradient(centre, axis=0)
            normal = np.c_[-d[:, 1], d[:, 0]] / np.maximum(dnp.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
            side = max(spec.width / 2 - TRACK_IN_M, 0.0)
            where = {"part": fid, "class": spec.cls, "kmh": spec.kmh, "surface": "ground"}
            # (each side's track TRACK_IN_M inside its carriageway's edge as drawn: narrowed where its shoulder
            # does not fit after the solve, roads.cut_fn: the user, #161, "Paint first, then merge")
            cut = roads.cut_fn(frame, False)(fid, spec, centre, (-RADIUS_M - side, -RADIUS_M - side,
                                                                 RADIUS_M + side, RADIUS_M + side)) if side else None
            right, left = (side, side) if cut is None else (np.maximum(side - cut[1], 0.0),
                                                             np.maximum(side - cut[0], 0.0))
            cap = corner(fid, centre)
            for off, mid in ((-right, False), (0.0, True), (left, False)) if side else ((0.0, True),):
                p = centre + np.reshape(off, (-1, 1)) * normal
                report.add(where, p, ground(p), inside, centre=mid, cap=cap)


def _structure(surface, fid, spec, xy, z, ground):
    """A bridge deck or a tunnel floor every metre: SimpleNamespace(surface, fid, spec, xy, z, tail), z the surface a car meets
    (tail: m it goes on past its last metre; a deck where the ground is higher: that ground). None when shorter than 3 m."""
    centre = _resample(xy)
    if centre is None:
        return None
    s = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(xy, axis=0).T))]
    arc = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(centre, axis=0).T))]
    zz = dnp.interp(arc, s, z)
    if surface == "bridge":
        zz = np.maximum(zz, ground(centre))
    return SimpleNamespace(surface=surface, fid=fid, spec=spec, xy=centre, z=zz, tail=float(s[-1] - arc[-1]))


def _drawn_decks(bridges, cells, box, frame, roads):
    """bridges.parts on the lines the tiles draw them on (roads.build_tile's deck_shift: a deck at a merge or a split and
    one placement=* puts beside its map line, #960)."""
    return roads.shifted_parts(bridges.parts(cells, box), roads.deck_shift_fn(frame, cells))


def _tunnel_chains(tunnels, cells, box, ground):
    """One structure per tunnel chain (roads.TunnelProfiles' "<feature>.<chain>") with a covered section near box: its
    whole line in section order on its floor, the covered sections' (parts) and the open ones' (open_parts: the road
    drawn at the floor, the ground graded to it, grading's _open_tunnels; the ground itself is measured as the ground's,
    _measure_ground). A tunnel road's profile is one curve between its two ends (the user, #412), and so it is
    measured. Measured section by section, a change
    that cut a tube into other sections renamed its parts and moved where each one's measure began and ended over the
    same floor: a crest of the A23's tube under its tracks went from a bad part's to a new part's, a 3 cm bump past a
    portal fell in or out of the measure with the sections' metre grid, a lead stopped after 1 m where another tube's
    section joined (#412)."""
    secs = {}
    for open_, parts in ((False, tunnels.parts(cells, box)), (True, tunnels.open_parts(cells, box))):
        for pid, spec, xy, z, _lon in parts:
            chain, _, n = str(pid).rpartition("#")
            xy = np.asarray(xy, np.float64)[:, :2]
            secs.setdefault(chain, []).append((int(n), spec, xy, np.asarray(z, np.float64), open_))
    out = []
    for chain, lst in sorted(secs.items()):
        lst.sort(key=lambda t: t[0])
        if all(t[4] for t in lst):          # (all of it open: a road on the ground, measured as the ground's)
            continue
        xy, z = [lst[0][2]], [lst[0][3]]
        for _n, _spec, sxy, sz, _open in lst[1:]:
            if len(sxy) and float(dnp.hypot(*(sxy[0] - xy[-1][-1]))) < 1e-6:     # (a section begins where the last ends)
                sxy, sz = sxy[1:], sz[1:]
            xy.append(sxy)
            z.append(sz)
        st = _structure("tunnel", chain, lst[0][1], np.concatenate(xy), np.concatenate(z), ground)
        if st is not None:
            out.append(st)
    return out


def _feature(fid):
    """The map feature of a part id: a tunnel's are "<feature>.<chain>" (_tunnel_chains)."""
    return re.split(r"[.#]", fid, maxsplit=1)[0]


def map_nodes(cells, frame):
    """{feature id: [(connector id, x, y)]}: each road's map nodes (Overture's connectors, the cells' "connectors" rule)
    where they lie along its line in frame, from every cell that has it."""
    out = {}
    for f in cells:
        tab = f.rules.get("connectors") if f is not None and len(f) else None
        if tab is None:
            continue
        for i in range(len(f)):
            fid = str(f.ids[i])
            rings = [r for part in f.parts(i) for r in part if len(r) >= 2]
            if fid in out or not rings:
                continue
            e, n = mapgeom.enu_xy(f, frame, rings[0])
            line = np.c_[np.asarray(e, np.float64), np.asarray(n, np.float64)]
            s = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(line, axis=0).T))]
            out[fid] = [(str(tab.value[r]), float(dnp.interp(float(tab.start[r]) * s[-1], s, line[:, 0])),
                         float(dnp.interp(float(tab.start[r]) * s[-1], s, line[:, 1]))) for r in tab.rows(i)]
    return out


def _joined_at(a, b, end, nodes):
    """Whether the map joins features a and b at a structure's end: a map node both hold, lying within JOIN_SAME_M of
    end on each (a structure is built past its map end: S1 Rautenweg's deck ends 5.2 m past the node it meets the next
    deck at, 2 m off that deck's start)."""
    at_a = {c for c, x, y in nodes.get(a, ()) if math.hypot(x - end[0], y - end[1]) <= JOIN_SAME_M}
    return any(c in at_a and math.hypot(x - end[0], y - end[1]) <= JOIN_SAME_M for c, x, y in nodes.get(b, ()))


def _past(st, start, nodes, lines):
    """(st's end, _onward's path and roads past it)."""
    end = st.xy[0] if start else st.xy[-1]
    d = st.xy[0] - st.xy[1] if start else st.xy[-1] - st.xy[-2]
    return end, *_onward(_feature(st.fid), end, d / dnp.hypot(*d), nodes, lines)       # (outwards from st's end)


def _lead(st, start, structures, ground, nodes, lines):
    """(xy, z) of LEAD_M before (start) or after st, ordered along the drive: along the roads a car drives on into there
    (_onward), on the first of them that is a deck or a tunnel at st's end (_joined), else on the ground. The road says
    which structure it is, not the least gap: at a fork the ramp's deck lies as near as the road's own next one, and
    Breitenleer Strasse's deck was read back along the ramp that joins it at 115 degrees, 33 m of it left out (#967)."""
    feature = _feature(st.fid)
    end, path, roads = _past(st, start, nodes, lines)
    best = next((j for j in (_joined(st, end, f, way, structures, nodes) for f, way in roads) if j is not None), None)
    if best is not None:
        xy, z = best
    elif _dead_end(feature, end, nodes):
        xy, z = np.zeros((0, 2)), np.zeros(0)
    else:
        xy, z = path, ground(path)
    return (xy[::-1], z[::-1]) if start else (xy, z)        # (from the joined end outwards: reversed before st)


def _joined(st, end, feature, way, structures, nodes):
    """(xy, z) of LEAD_M of the deck or tunnel on which road `feature` goes on from st's end in direction way, from its
    point nearest that end (the map joins a branch to a tube's middle: an 11 m gallery off the Galleria Casagranda to
    its cliff face, #468); None without one. Another road's joins st only where the map joins the two roads (a map node
    of both at st's end: _joined_at, nodes from map_nodes), the same road's next part where it lies (#143): a
    structure's end lying within JOIN_M of another's in plan, at any height, was taken for its road going on. Paris's
    deck over the Porte Maillot went on into a tube 8 m under it, a spike no car drives, and whether it did hung on a
    4.8 m against a 5.1 m gap. Of one road's, the nearest: a spiral's turns lie over each other (Kawazu)."""
    own = _feature(st.fid)
    best = None
    for other in structures:
        if other is st or _feature(other.fid) != feature:
            continue
        if feature != own and not _joined_at(own, feature, end, nodes):
            continue
        near = dnp.hypot(other.xy[:, 0] - end[0], other.xy[:, 1] - end[1])
        k = int(np.argmin(near))
        gap = float(near[k])
        if gap > (JOIN_SAME_M if feature == own else JOIN_M) or (best is not None and gap >= best[0]):
            continue
        for xy, z in ((other.xy[k:], other.z[k:]), (other.xy[k::-1], other.z[k::-1])):      # (either way along it)
            if len(xy) < 2 or float(np.dot(xy[min(LEAD_M, len(xy) - 1)] - xy[0], way)) <= 0:
                continue
            if float(np.dot(xy[0] - end, xy[1] - xy[0])) <= 0:      # (its nearest metre at the end or just short of it)
                xy, z = xy[1:], z[1:]
            best = (gap, xy[:LEAD_M], z[:LEAD_M])
    return None if best is None else best[1:]


def _ways(line, at):
    """(line, arc length of each vertex, arc length at `at`) along a polyline from its point nearest xy `at`, both ways."""
    for way in (line, line[::-1]):
        yield way, np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(way, axis=0).T))], float(_arcs(way, at[None])[0])


def _on(way, s, t):
    """(k, 2) polyline way (s: its vertices' arc lengths) at arc lengths t."""
    return np.c_[dnp.interp(t, s, way[:, 0]), dnp.interp(t, s, way[:, 1])]


def _onward(feature, end, out, nodes, lines):
    """((LEAD_M, 2) every metre of road on from a structure's end, [(feature id, unit direction)] of the roads it runs
    along) outwards (out: its direction there): its own road's line (road_lines; None: straight on), and where that ends
    the straightest of the roads the map joins there (map_nodes), whatever its angle, and so on; straight on where the
    map tells of none. Straight on from the end of the deck over the Porte Maillot's tunnel, the lead left its 5.5 m
    wide road where that bends, and measured the bank beside it as a 0.33 m step in the road."""
    path, roads, at, done = [], [(feature, out)], end, 0.0
    ways = [w for w in _ways(lines[feature], end) if float(np.dot(_heading(*w), out)) >= 0][:1] if feature in lines else []
    while done < LEAD_M:
        if ways:
            way, s, a = ways[0]
            step = np.arange(math.floor(done) + 1.0, LEAD_M + 1.0) - done       # (m past `at` of the metres still to come)
            path.append(_on(way, s, a + step[step <= s[-1] - a]))
            done += s[-1] - a
            if s[-1] - a > 0:
                at, out = way[-1], _heading(way, s, s[-1])
        if done >= LEAD_M:
            break
        own = [(math.hypot(x - at[0], y - at[1]), c) for c, x, y in nodes.get(feature, ())]
        d, node = min(own, default=(math.inf, None))
        joined = [f for f, held in nodes.items() if f != feature and f in lines and any(c == node for c, _x, _y in held)] \
            if d <= JOIN_SAME_M else []
        found = []
        for f in joined:
            for way, s, a in _ways(lines[f], at):
                if s[-1] - a >= 1.0:
                    on = _on(way, s, np.array([a, min(a + LEAD_M, s[-1])]))
                    on = (on[1] - on[0]) / max(dnp.hypot(*(on[1] - on[0])), 1e-9)
                    found.append((-float(np.dot(on, out)), f, on, (way, s, a)))
        if not found:
            step = np.arange(math.floor(done) + 1.0, LEAD_M + 1.0) - done
            path.append(at + step[:, None] * out)
            break
        _turn, feature, on, way = min(found, key=lambda t: t[:2])
        roads.append((feature, on))
        ways = [way]
    return np.concatenate(path), roads


def _heading(way, s, a):
    """The unit direction of polyline way (s: its vertices' arc lengths) at arc length a."""
    k = min(max(int(np.searchsorted(s, a, side="right")) - 1, 0), len(way) - 2)
    d = way[k + 1] - way[k]
    return d / max(dnp.hypot(*d), 1e-9)


def _dead_end(feature, end, nodes):
    """Whether the map continues no road past a structure's end: its road's own map node there (within JOIN_SAME_M) is
    no other road's. A map's road has a node at each of its ends and where another road joins it, which that road holds
    too: a node of its own alone is where it stops. No car drives past it, and its lead (the ground past it) measured
    terrain no road is on: the mountain over the Galleria Adige-Garda's mapped end at Torbole, the cliff past an 11 m
    gallery off the Galleria Casagranda (#481). A road going on past the structure with no node there keeps its lead.
    Its node there is the nearest of its own: the 11 m gallery's other end, the junction, lies 10 m off too."""
    own = [(math.hypot(x - end[0], y - end[1]), c) for c, x, y in nodes.get(feature, ())]
    d, node = min(own, default=(math.inf, None))
    return d <= JOIN_SAME_M and not any(c == node for f, held in nodes.items() if f != feature for c, _x, _y in held)


def _onto_metres(st, start, xy, z):
    """A lead's xy and z ((k, 2), (k,): _lead's, outwards from st's start or its end) at the whole metres of road past
    that end. The first point's distance is the part of the gap that runs along the road (the mean direction of the two
    pieces there): two pieces that meet side by side, a deck moved beside the road it goes on into, are no further apart
    for it (#960). A gap shorter than a metre holds no sample, so a height difference across it is a step over one metre,
    whatever the gap."""
    if not len(xy):
        return xy, z
    line = st.xy[::-1] if start else st.xy
    d = line[-1] - line[-2]
    d = d / dnp.hypot(*d)
    if len(xy) > 1:
        on = xy[1] - xy[0]
        d = d + on / dnp.hypot(*on)
    gap = max(float(np.dot(xy[0] - line[-1], d / dnp.hypot(*d))), 0.0)
    s = np.r_[0.0, gap + np.arange(len(xy))]        # (a lead's points lie a metre of road apart, in a bend too)
    at = np.arange(1.0, s[-1] + 0.01)               # (0.01: a bend's chord across the gap is a hair under its metre)
    pxy, pz = np.concatenate([line[-1:], xy]), np.r_[st.z[0 if start else -1], z]
    return np.c_[dnp.interp(at, s, pxy[:, 0]), dnp.interp(at, s, pxy[:, 1])], dnp.interp(at, s, pz)


def structure_path(st, structures, ground, nodes, lines):
    """(xy, z) every metre of road along st with LEAD_M of what joins it before and after (nodes: map_nodes, lines:
    road_lines)."""
    bxy, bz = _lead(st, True, structures, ground, nodes, lines)
    bxy, bz = _onto_metres(st, True, bxy[::-1], bz[::-1])
    axy, az = _onto_metres(st, False, *_lead(st, False, structures, ground, nodes, lines))
    return np.concatenate([bxy[::-1], st.xy, axy]), np.concatenate([bz[::-1], st.z, az])


def _measure_structure(report, st, structures, ground, nodes, corner, lines):
    """A bridge deck or a tunnel floor on its profile, with LEAD_M of what joins it before and after (nodes: map_nodes, lines:
    road_lines)."""
    path, profile = structure_path(st, structures, ground, nodes, lines)
    report.add({"part": st.fid, "class": st.spec.cls, "kmh": st.spec.kmh, "surface": st.surface}, path, profile, _inside(path),
               centre=True, cap=corner(_feature(st.fid), path))


def _edges(structures, cells, frame, roads):
    """Gives each structure its .lean: (k,) the cross slope toward its left it is drawn at, and its .half: (k, 2) m from its line to its carriageway's left and right edge at each metre, as
    drawn (a deck tapering into another and narrowed where its shoulder does not fit: roads._deck_ws)."""
    width, cut_of = roads.deck_width_fn(frame, cells), roads.cut_fn(frame, True)
    for st in structures:
        st.half, st.lean = np.full((len(st.xy), 2), st.spec.width / 2.0), np.zeros(len(st.xy))
        if st.surface == "bridge":
            lean = roads.deck_lean(frame, st.fid, st.spec, st.xy)
            if lean is not None:
                st.lean = lean
            ws, cut = width(st.fid, st.xy), cut_of(st.fid, st.spec, st.xy)
            if ws is not None:
                st.half[:] = np.asarray(ws, np.float64)[:, None] / 2.0
            if cut is not None:
                st.half = np.maximum(st.half - np.c_[cut[0], cut[1]], 0.0)


def _top_of(st, p, h):
    """(z, m from its line, its height there over its line's) of structure st's surface at the points p (n, 2) it lies under, on the
    pass of it within LEVEL_M of the heights h there; nan and inf where it has none."""
    a, d = st.xy[:-1], np.diff(st.xy, axis=0)
    ln = np.maximum(dnp.hypot(*d.T), 1e-9)
    q = p[:, None] - a[None]
    raw = (q * d).sum(2) / ln                       # (m along each metre of it)
    t = np.clip(raw / ln, 0.0, 1.0)
    off = (d[:, 0] * q[..., 1] - d[:, 1] * q[..., 0]) / ln      # (m to its left)
    run = t.copy()                                  # (past its last metre it goes on at its grade, .tail m)
    run[:, -1] = np.clip(raw[:, -1] / ln[-1], 0.0, 1.0 + st.tail / ln[-1])
    far = dnp.hypot(q[..., 0] - run * d[:, 0], q[..., 1] - run * d[:, 1])
    half = np.where(off >= 0, st.half[:-1, 0], st.half[:-1, 1]) * (1 - t) + np.where(off >= 0, st.half[1:, 0], st.half[1:, 1]) * t
    z = st.z[:-1] * (1 - run) + st.z[1:] * run
    far = np.where(np.abs(z - h[:, None]) < LEVEL_M, far, np.inf)
    k, n = np.argmin(far, axis=1), np.arange(len(p))
    on = far[n, k] <= half[n, k] + 1e-6
    on &= ~((k == 0) & (raw[:, 0] < -END_M)) & ~((k == len(ln) - 1) & (raw[:, -1] > ln[-1] + st.tail + END_M))
    up = ((st.lean[:-1] * (1 - t) + st.lean[1:] * t) * off)[n, k]
    return np.where(on, z[n, k] + up, np.nan), np.where(on, far[n, k], np.inf), up


def _surface_under(p, path, h, structures, ground):
    """(n,) the height of what a wheel at the points p (n, 2) stands on, beside a path of the heights h: the deck or tube there
    on the path's level; of two, the higher, and from roadmesh.TRIM_DZ apart that whose line is the nearer, where their
    slabs are parted (roadmesh.trim_overlaps); on a deck, the ground where that is higher (_structure); with no
    structure there, the ground. The path's own height where its deck or tube does not reach (the outside of a bend at a
    joint, paved: roads.deck_pads) and over a gap to what it leads onto: a road on the ground is measured as the ground's."""
    import roadmesh
    box = np.minimum(p, path).min(0), np.maximum(p, path).max(0)
    near = [s for s in structures if (s.xy.min(0) - s.half.max() <= box[1]).all() and (s.xy.max(0) + s.half.max() >= box[0]).all()]
    g, n = ground(p), np.arange(len(p))
    land = np.where(np.abs(g - h) < LEVEL_M, g, h)
    if not near:
        return land
    z, far, up = (np.stack(v) for v in zip(*(_top_of(s, p, h) for s in near)))
    on = np.stack([_top_of(s, path, h)[1] for s in near])
    own = np.argmin(on, axis=0)
    short = np.isfinite(on[own, n]) & np.isnan(z[own, n])
    z[own[short], n[short]], far[own[short], n[short]] = (h + up[own, n])[short], dnp.hypot(*(p - path)[short].T)
    k = np.argmin(far, axis=0)
    first = z[k, n]
    top = np.fmax.reduce(np.where(np.abs(z - first) < roadmesh.TRIM_DZ[0], z, np.nan), axis=0)
    deck = np.array([s.surface == "bridge" for s in near])[k]
    return np.where(np.isfinite(first), np.where(deck, np.maximum(np.nan_to_num(top), g), top), land)


def _measure_wheels(report, st, structures, ground, nodes, corner, lines, widths, cut_of):
    """The two outer wheel tracks along st and what joins it before and after (structure_path), TRACK_IN_M inside its
    carriageway's edges, and no farther out than those of the narrowest road before or after it (widths: road_widths; the
    ground's as drawn, narrowed by cut_of: roads.cut_fn, _measure_ground's): a car keeps its place across, and comes in to a narrower road by TAPER."""
    path, h = structure_path(st, structures, ground, nodes, lines)
    first = int(np.argmin(dnp.hypot(*(path - st.xy[0]).T)))
    on = np.clip(np.arange(len(path)) - first, 0, len(st.xy) - 1)
    half = st.half[on]
    for start, part in ((True, slice(0, first)), (False, slice(first + len(st.xy), len(path)))):
        for spec in [widths[f] for f, _way in _past(st, start, nodes, lines)[2] if f in widths]:
            half = np.minimum(half, spec.width / 2)
        for f in {f for f, _way in _past(st, start, nodes, lines)[2] if f in widths} if part.stop - part.start >= 2 else ():
            cut = cut_of(f, widths[f], path[part])
            if cut is not None:
                half[part] = np.minimum(half[part], widths[f].width / 2 - np.c_[cut[0], cut[1]])
    k = np.arange(len(path))
    half = (half[None] + TAPER * np.abs(k[:, None] - k[None])[..., None]).min(1)
    d = path[np.minimum(k + TURN_M, k[-1])] - path[np.maximum(k - TURN_M, 0)]
    normal = np.c_[-d[:, 1], d[:, 0]] / np.maximum(dnp.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    where = {"part": st.fid, "class": st.spec.cls, "kmh": st.spec.kmh, "surface": st.surface}
    cap = corner(_feature(st.fid), path)
    for side in (0, 1):
        off = np.maximum(half[:, side] - TRACK_IN_M, 0.0) * (1.0 - 2.0 * side)      # (+: to the left)
        p = path + off[:, None] * normal
        report.add(where, p, _surface_under(p, path, h, structures, ground), _inside(path), centre=False, cap=cap)


def score(entry):
    """The module's docstring; entry: a measurement or a baseline entry."""
    return sum(dmath.log2(part[m] / limit) for part in entry["parts"].values()
               for m, (limit, *_r) in METRICS.items() if part.get(m, 0.0) > limit)


def _bad(entry):
    return sum(part.get(m, 0.0) > limit for part in entry["parts"].values() for m, (limit, *_r) in METRICS.items())


def score_table(rows):
    """Lines of a table of (site, entry, baseline entry or None) and their total."""
    lines = [f"{'site':28} {'score':>7} {'baseline':>9} {'change':>7} {'steps':>6} {'bad':>4}"]
    total, total_was = 0.0, 0.0
    for name, entry, was in rows:
        now = score(entry)
        total += now
        if was is None:
            lines.append(f"{name:28} {now:7.1f} {'':>9} {'':>7} {entry['steps']:6} {_bad(entry):4}")
            continue
        total_was += score(was)
        lines.append(f"{name:28} {now:7.1f} {score(was):9.1f} {now - score(was):+7.1f} {entry['steps']:6} {_bad(entry):4}")
    lines.append(f"{'total':28} {total:7.1f}" + (f" {total_was:9.1f} {total - total_was:+7.1f}" if total_was else ""))
    return lines


def _load():
    return json.loads(BASELINE.read_text()) if BASELINE.exists() else {}


def load_baseline():
    """{site: entry}"""
    return {k: v for k, v in _load().items() if k != MEASURED_ON}


def baseline_commit():
    """The commit the baseline was last written on (with "+dirty" when the tree had changes), or None."""
    return _load().get(MEASURED_ON)


def _head():
    return _commit(Path(__file__).resolve().parents[2])


def _commit(root):
    """The commit checked out at root, read from its files (no git binary: the shells here have none, and #476's
    --update wrote null, #477): .git (a worktree's file names its gitdir), HEAD, the ref it names, loose or in
    packed-refs (in the common dir a worktree's commondir names). 12 hex digits, or None when it cannot be read."""
    try:
        git = Path(root) / ".git"
        gitdir = git
        if git.is_file():
            line = git.read_text(encoding="utf-8").strip()
            gitdir = Path(line.split(":", 1)[1].strip())
            gitdir = gitdir if gitdir.is_absolute() else (Path(root) / gitdir).resolve()
        common = gitdir
        if (gitdir / "commondir").is_file():
            c = Path((gitdir / "commondir").read_text(encoding="utf-8").strip())
            common = c if c.is_absolute() else (gitdir / c).resolve()
        head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
        sha = head
        if head.startswith("ref:"):
            ref = head[4:].strip()
            loose = [d / ref for d in (gitdir, common) if (d / ref).is_file()]
            if loose:
                sha = loose[0].read_text(encoding="utf-8").strip()
            else:
                packed = (common / "packed-refs").read_text(encoding="utf-8").splitlines()
                sha = next(ln.split()[0] for ln in packed if ln.endswith(" " + ref) and not ln.startswith(("#", "^")))
    except (OSError, IndexError, StopIteration):
        return None
    return sha[:12] if re.fullmatch(r"[0-9a-f]{40}", sha) else None


def compare(result, base):
    """([worse], [better]) of a measurement against its baseline entry, each a line for whoever reads the failure."""
    worse, better = [], []
    steps_tol = _tolerance(base["steps"], 0, STEPS_TOL)
    if result["steps"] > base["steps"] + steps_tol:
        worse.append(f"steps {base['steps']} -> {result['steps']}")
    elif result["steps"] < base["steps"] - steps_tol:
        better.append(f"steps {base['steps']} -> {result['steps']}")
    for key in sorted(set(result["parts"]) | set(base["parts"])):
        now, was = result["parts"].get(key), base["parts"].get(key)
        for m, (limit, abs_tol, *_rest) in METRICS.items():
            was_m, now_m = (was or {}).get(m, 0.0), (now or {}).get(m, 0.0)
            tol = _tolerance(was_m, limit, abs_tol)
            if now_m > max(was_m, limit) + tol:
                worse.append(f"{key} ({now['class']}, at {now.get(m + '_at')}): {m} {was_m if was else 'ok'} -> {now_m}")
            elif was_m > limit and now_m < was_m - tol:
                better.append(f"{key}: {m} {was_m} -> {now_m if now_m > limit else 'ok'}")
    return worse, better


def _tolerance(was, limit, abs_tol):
    """How far a value may move before it counts: abs_tol, or REL_TOL of a value already over its limit."""
    return max(abs_tol, REL_TOL * was) if was > limit else abs_tol


def baseline_entry(result):
    """What the baseline keeps of a measurement: the steps and each bad part's metrics."""
    return {"steps": result["steps"],
            "parts": {k: {m: p.get(m, 0.0) for m in METRICS} for k, p in result["parts"].items()}}


def write_baseline(results, head):
    """The results into the baseline, measured on commit head (_head): a baseline names its commit, never None (#477)."""
    if not head:
        raise ValueError("the baseline must name the commit it was measured on")
    base = load_baseline()
    for r in results:
        base[r["site"]] = baseline_entry(r)
    base[MEASURED_ON] = head
    # (LF as the repository keeps it: on Windows write_text made every line CRLF, a 4,000-line diff, #220)
    BASELINE.write_text(json.dumps(dict(sorted(base.items())), indent=1) + "\n", newline="\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="sites (default: all)")
    ap.add_argument("--update", action="store_true", help="write the measurements to the baseline")
    ap.add_argument("--baseline", action="store_true", help="the baseline's scores, without measuring")
    ap.add_argument("--json", action="store_true", help="one JSON line per site on stdout (the rest on stderr)")
    ap.add_argument("--jobs", type=int, help="sites measured at once at the most (default: BNE_DRIVE_JOBS, else what the machine has room for)")
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("BNE_DRIVE_TIMEOUT") or TIMEOUT_S),
                    help=f"the run's limit in seconds (default: BNE_DRIVE_TIMEOUT, else {TIMEOUT_S})")
    a = ap.parse_args()
    unknown = sorted(set(a.names) - set(SITES))
    if unknown:
        ap.error(f"unknown sites: {', '.join(unknown)} (known: {', '.join(SITES)})")
    names, baseline = a.names or list(SITES), load_baseline()
    if a.baseline:
        print("\n".join(score_table((n, baseline[n], None) for n in names if n in baseline)))
        return 0
    head = _head()
    if a.update and not head:
        # (#477: git not on PATH, _head() None, and --update wrote "_measured_on": null)
        ap.error("--update needs the commit it measures, and git rev-parse HEAD failed (is git on PATH?)")
    report = sys.stderr if a.json else sys.stdout
    heavylock.take("drivability " + (" ".join(a.names) or "all sites"), report)
    print(f"baseline measured on {baseline_commit() or 'an unrecorded commit'}; measuring {head}", file=report,
          flush=True)
    results, failed, worse, better = {}, {}, {}, {}
    for name, result, error in measure_guarded(names, a.jobs, a.timeout):
        if error:
            failed[name] = error
            print(f"FAILED {name}: {error}", file=report, flush=True)
            continue
        results[name] = result
        if a.json:
            print(json.dumps(result), flush=True)
        if name in baseline:
            worse[name], better[name] = compare(result, baseline[name])
        print(f"measured {name} ({len(results) + len(failed)}/{len(names)})", file=sys.stderr, flush=True)
    ordered = [results[n] for n in names if n in results]
    print("\n".join(score_table((r["site"], r, baseline.get(r["site"])) for r in ordered)), file=report)
    for name in names:
        for line in worse.get(name, ()):
            print(f"WORSE {name}: {line}", file=report)
        for line in better.get(name, ()):
            print(f"better {name}: {line}", file=report)
    if a.update:
        write_baseline(ordered, head)
    n_worse = sum(bool(worse.get(n)) for n in results)
    n_better = sum(bool(better.get(n)) for n in results)
    new = [n for n in results if n not in baseline]
    print(f"drivability: {len(results)}/{len(names)} measured, {n_worse} worse, {n_better} better, "
          f"{len(new)} without a baseline, {len(failed)} failed" + (f" ({', '.join(failed)})" if failed else "")
          + ("; baseline written" if a.update else ""), file=report, flush=True)
    return 1 if failed or (n_worse and not a.update) else 0


if __name__ == "__main__":
    sys.exit(main())
