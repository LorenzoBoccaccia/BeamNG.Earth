"""Step 5 of the 3D solve: what each path may do and what moving it off the terrain costs.

    lay(network, samples, ground) -> Laws

Per sample, the grading law of the member it lies on, which no answer goes past: the steepest grade and the tightest
vertical curve of its class and speed (gradeshapes.max_grade, curve_radius: AASHTO's grades plus the game's, v^2 / a;
a major road's curve no tighter than a car drives it at its design speed, drive_radius). A road's vertical curves are
read at its design speed where it lies: the lowest of its class's speed, its signed limit and what its own curves allow
(curve_kmh: a ramp's loop is not driven at its motorway's 130 km/h; the user, #374), by the drive law and by the
drivability measure's lift_g alike (design_kmh). Each member keeps
its own along a path of several: a link going on into its motorway is a link up to where it joins it (Pregerson's HOV
connector, chained into the Century Freeway, climbed under the freeway's 844 m curves, its block with no answer). A
road lying on ground steeper than its grade follows that ground: the terrain's own grade round each segment, where
both its samples lie on the terrain, is allowed there.

Per sample, its earthwork: the terrain it lies on (its smoothed ground) and what a metre off it costs, its length times
its carriageway's width times (its speed / REF_KMH)^2, so the faster line moves least. A deck, a rail deck and a tunnel
cost nothing: they span or bore. Nor does a sample where two earth lines are stacked (a crossing at two layers with no
structure, STACK_M along each either side): the heightmap has one height there and does not say whose. Nor a line on a
tunnel's cover: the cover is the tunnel's (the square over a tunnel's trough). A road under a deck pays against its
heightmap: moving the ground costs more than moving the overpass, which raises and bends first (the user, #375).

Per sample, its floor: a road or a track on the ground by the sea is never under it. The sea's WaterBlock tiles flood
their whole square, and the tiles keep a square whole where it is mostly sea: seatiles splits the tiles away from a road
dug under the sea elsewhere (low_points), but not within seatiles.LOW_ROAD_SHORE_M of the sea (seatiles.near_sea, the
shore: the samples lay's shore marks). There, where its terrain stands at grading.UNDER_POLDER_M or higher, it stays at
the sea's surface plus grading.UNDER_SEA_M or its terrain, the lower (a road on a bank under that is not lowered); a
polder's, behind its dikes, has none. Its stacked samples too: the dip under a deck is where it went under. Away from
the sea there is no floor: a cutting, a basin behind a dam (Boston's Charles: its Storrow Drive links 1.3 to 2.6 m over
the sea), a polder's road.

- Tracks: OSM has no speed for a track. In a city (URBAN_ROADS_M of road within URBAN_R_M) a train runs at RAIL_CITY_KMH,
  its line bending as one that slow may (the curve's radius by that speed, RAIL_CITY_GRADE). Outside a city it runs at
  RAIL_KMH with RAIL_GRADE. A track's city is read where it is (cities: its places every CITY_STEP_M along it), not
  once for its whole path: Shanghai South's flyover track and the track it leaves, read at their paths' middles (one in
  the city, one in an empty yard 1.8 km off), were held to 3.5 % and 2.5 % under the same streets, and their 14.2 m
  over and under the Humin elevated 214 m from their switch had no answer (#267). layers.Reach reads the same grades:
  what the laws let two places part by decides whether the map's joins hold them together."""
from dataclasses import dataclass

import numpy as np

import dnp
import grading as _grading
import gradeshapes as _gsh
import seatiles as _seatiles
from . import network as _network
from . import problem as _problem

REF_KMH = 50.0              # km/h at which a metre of road a metre wide a metre off its terrain costs 1
STACK_M = 8.0               # m along each line either side of a crossing at two layers where the terrain is neither's
GROUND_GRADE_WIN = 5        # samples either side over which the terrain's own grade is read (a road may follow it)
RAIL_KMH = 120.0            # a track's speed outside a city
RAIL_CITY_KMH = 50.0        # ... and in one
RAIL_CITY_R_MIN_M = 300.0   # m: the tightest vertical curve of a track in a city (outside: gradeshapes.R_MIN_RAIL_M)
RAIL_GRADE = 0.025          # a track's grade outside a city (the survey's 99th percentile over 100 m)
RAIL_CITY_GRADE = 0.035     # ... and in one
URBAN_R_M = 250.0           # a track's place is in a city with URBAN_ROADS_M of road within this of it
URBAN_ROADS_M = 3000.0      # (streets 100 m apart: ~5000 m within 250 m; open country a few hundred)
CITY_STEP_M = 50.0          # m between a track's places where its city is read (a sample's: its nearest place's)
DRIVE_LIFT_G = 0.20         # the vertical acceleration a crest or a dip gives at the class's speed, at most (lift_g)
DRIVE_KMH = {"motorway": 130.0, "trunk": 100.0, "primary": 90.0, "secondary": 80.0}   # a major road's class speed
G = 9.81                    # m/s2
CORNER_EPS = 1e-6           # rad: a vertex of a line turning less is on a straight (a line made denser), not a corner
EARTH_KINDS = ("ground", "rail")


@dataclass
class Laws:
    """Per sample (N,): urban (a track's sample in a city, cities; False for roads); by the member it lies on (and its
    city): grade (its steepest), R (its vertical curve's least radius, m), kmh; t (its terrain), w (what a metre off it
    costs; 0: nothing), glim (the grade allowed from it to the next sample of its path; 0 at a path's last), lo (the
    least height it may have, the sea's floor; -inf: none)."""
    grade: np.ndarray
    R: np.ndarray
    kmh: np.ndarray
    urban: np.ndarray
    t: np.ndarray
    w: np.ndarray
    glim: np.ndarray
    lo: np.ndarray

    def chain(self, samples, p):
        """Path p's law as the solve reads it: t, w, xy (its samples' places), ds (m between its samples), glim (per
        segment), R (per sample), lo (per sample), step."""
        sl = samples.of(p)
        ds = np.maximum(np.diff(samples.s[sl]), 1e-3)
        return dict(t=self.t[sl], w=self.w[sl], xy=samples.xy[sl], ds=ds, glim=self.glim[sl][:len(ds)],
                    R=self.R[sl].copy(), lo=self.lo[sl], step=float(samples.h[p]))


def road_length_near(network, xy, r=URBAN_R_M):
    """m of road (ground, decks and tunnels; not tracks, not footpaths) within r of each point xy (k, 2): the members'
    segments by their midpoints, binned on a grid of r."""
    mids, lens = [], []
    for i, m in enumerate(network.members):
        line = network.net.lines[i]
        if _network.family(m.kind) != "road" or (m.cls or "") in _gsh.PATHS or len(line) < 2:
            continue
        mids.append((line[1:] + line[:-1]) / 2.0)
        lens.append(np.hypot(*np.diff(line, axis=0).T))
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    out = np.zeros(len(xy))
    if not mids:
        return out
    mid, ln = np.concatenate(mids), np.concatenate(lens)
    bins = {}
    for k, key in enumerate(map(tuple, np.floor(mid / r).astype(np.int64).tolist())):
        bins.setdefault(key, []).append(k)
    bins = {k: np.asarray(v) for k, v in bins.items()}
    for q, (a, b) in enumerate(np.floor(xy / r).astype(np.int64).tolist()):
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                ks = bins.get((a + da, b + db))
                if ks is not None:
                    out[q] += float(ln[ks][np.hypot(*(mid[ks] - xy[q]).T) <= r].sum())
    return out


def cities(network):
    """{path: city (k + 1,) bool} of each path with a track on it: its places at k even intervals of CITY_STEP_M at
    most along it, its two ends included, each in a city or not (URBAN_ROADS_M of road within URBAN_R_M of it). Read
    once per network (network.cities): the laws and layers' Reach read one answer."""
    if network.cities is not None:
        return network.cities
    from . import samples as _samples
    marks = {}
    for p, path in enumerate(network.paths):
        if any(_network.family(network.members[i].kind) == "rail" for i in path.members()):
            k = max(1, int(np.ceil(float(path.length) / CITY_STEP_M)))
            marks[p] = _samples._along(network.net, path, np.linspace(0.0, float(path.length), k + 1))[0]
    out = {}
    if marks:
        near = road_length_near(network, np.concatenate(list(marks.values()))) >= URBAN_ROADS_M
        at = np.cumsum([0] + [len(v) for v in marks.values()])
        out = {p: near[a:b] for p, a, b in zip(marks, at[:-1], at[1:])}
    network.cities = out
    return out


def _place(network, p, s, k):
    """The index of the nearest of path p's k + 1 places (cities') to each arc length s."""
    L, s = float(network.paths[p].length), np.asarray(s, np.float64)
    return np.clip(np.rint(s / L * k) if L > 0 else np.zeros(s.shape), 0, k).astype(np.int64)


def city_at(network, p, s):
    """bool per arc length s (m) of path p: whether its track is in a city there (its nearest place of cities')."""
    s = np.atleast_1d(np.asarray(s, np.float64))
    c = cities(network).get(p)
    return np.zeros(len(s), bool) if c is None else c[_place(network, p, s, len(c) - 1)]


def city_in(network, p, lo, hi):
    """Whether path p's track is in a city anywhere between arc lengths lo and hi (city_at of any sample there)."""
    c = cities(network).get(p)
    if c is None:
        return False
    i0, i1 = _place(network, p, [lo, hi], len(c) - 1)
    return bool(c[i0:i1 + 1].any())


def member_law(m, urban=False):
    """(grade, vertical curve radius m, km/h) of member m (a track's by urban)."""
    if _network.family(m.kind) == "rail":
        kmh = float(m.kmh) if m.kmh else (RAIL_CITY_KMH if urban else RAIL_KMH)
        v = kmh / 3.6
        r_min = RAIL_CITY_R_MIN_M if urban else _gsh.R_MIN_RAIL_M
        return (RAIL_CITY_GRADE if urban else RAIL_GRADE), max(r_min, v * v / _gsh.A_VERT_RAIL), kmh
    return float(_gsh.max_grade(m)), float(_gsh.curve_radius(m)), float(_gsh.speed(m))


def curve_kmh(line, at):
    """km/h a car drives line's (k, 2) curves at, at each point of at (n, 2) (its nearest place on the line):
    sqrt(DRIVE_LIFT_G g R), R the line's plan radius there (inf on a straight).

    R is the circle through each corner of the line (a vertex turning by more than CORNER_EPS) and the corners either
    side of it, 1 / R straight along the line between corners; at an open line's end its neighbour corner's (a line is
    a piece of its road, cut at a cell or where it goes onto a deck); a closed line's all round. Read from the corners,
    not over a chord: a mapped arc's corners lie on its circle, a line made denser along its segments has the same
    corners, and a lone kink between long segments reads as the gentle curve it maps. Over a chord of 5 m the M1's
    120 km/h motorway at Faughart, its 2 degree kinks 60 m apart, read curves of 100 m (50 km/h); from its corners, 750
    m and more (170 km/h)."""
    line = np.asarray(line, np.float64)[:, :2]
    at = np.asarray(at, np.float64).reshape(-1, 2)
    line = line[np.r_[True, dnp.hypot(*np.diff(line, axis=0).T) > 1e-9]]
    out = np.full(len(at), np.inf)
    if len(line) < 3 or not len(at):
        return out
    closed = bool(dnp.hypot(*(line[0] - line[-1])) <= 1e-6)
    if closed:
        line = line[:-1]
    n = len(line)
    end = np.r_[line[1:], line[:1]] if closed else line[1:]
    seg = end - line[:len(end)]
    s = np.r_[0.0, np.cumsum(dnp.hypot(seg[:, 0], seg[:, 1]))]
    # (the corners: each vertex turning more than CORNER_EPS from the last corner to the next vertex)
    corner = [0]
    for i in range(1, n if closed else n - 1):
        u, w = line[i] - line[corner[-1]], line[(i + 1) % n] - line[i]
        if abs(float(dnp.arctan2(u[0] * w[1] - u[1] * w[0], u[0] * w[0] + u[1] * w[1]))) > CORNER_EPS:
            corner.append(i)
    if not closed:
        corner.append(n - 1)
    c = np.asarray(corner)
    if len(c) < 3:
        return out
    # (each corner's circle through it and the corners either side: 1 / R = 4 area / (a b c))
    prev, mid, nxt = (np.roll(c, 1), c, np.roll(c, -1)) if closed else (c[:-2], c[1:-1], c[2:])
    a, b, d = line[prev], line[mid], line[nxt]
    ab, bd, ad = dnp.hypot(*(b - a).T), dnp.hypot(*(d - b).T), dnp.hypot(*(d - a).T)
    cross = np.abs((b - a)[:, 0] * (d - a)[:, 1] - (b - a)[:, 1] * (d - a)[:, 0])
    kap = 2.0 * cross / np.maximum(ab * bd * ad, 1e-12)
    if not closed:
        kap = np.r_[kap[0], kap, kap[-1]]
    # (each point's nearest place on the line, its arc length there)
    L2 = np.maximum((seg * seg).sum(axis=1), 1e-18)
    f = np.clip(((at[:, None, :] - line[None, :len(seg)]) * seg[None]).sum(axis=2) / L2[None], 0.0, 1.0)
    q = line[None, :len(seg)] + f[..., None] * seg[None]
    j = np.argmin(dnp.hypot(at[:, None, 0] - q[..., 0], at[:, None, 1] - q[..., 1]), axis=1)
    sa = s[j] + f[np.arange(len(at)), j] * np.sqrt(L2[j])
    if closed:
        kk = dnp.interp(sa, np.r_[s[c], s[-1]], np.r_[kap, kap[0]])
    else:
        kk = dnp.interp(sa, s[c], kap)
    return np.where(kk > 0.0, np.sqrt(DRIVE_LIFT_G * G / np.maximum(kk, 1e-300)) * 3.6, np.inf)


def design_kmh(cls, kmh, curve):
    """A major road's design speed (km/h, per value of curve): the lowest of its class's speed (DRIVE_KMH; a link's its
    road's), its signed limit kmh (None: none) and what its curves allow there (curve: curve_kmh); None for a class with
    no class speed here (a street: gradelaw's speed). The solve's drive law (drive_radius) and the drivability measure's
    lift_g read it alike: the user, 2026-12-04, #374 (Nanpu's spiral links, held to a trunk's 100 km/h curves, had no
    answer; M1's Faughart roundabout read 0.43 g at 90 km/h, about 0.05 g at a ring's 30)."""
    v = DRIVE_KMH.get(str(cls or "").replace("_link", ""))     # (a link driven as its road, as far as its curves let it)
    if v is None:
        return None
    v = min(v, float(kmh)) if kmh else v
    return np.minimum(v, np.asarray(curve, np.float64))


def drive_radius(m, curve=np.inf):
    """The vertical curve radius (m) a major road's member m is driven over at its design speed (design_kmh; curve:
    what its curves allow there, km/h, inf on a straight), v^2 / (DRIVE_LIFT_G g): a link as its road (Suedtiroler
    Platz's secondary links, 9 m decks, rose 2 m to a crest at 22 %), slower on its own curves; None for others (a
    street, a track)."""
    if _network.family(m.kind) != "road":
        return None
    v = design_kmh(m.cls, m.kmh, curve)
    if v is None:
        return None
    v = v / 3.6
    return v * v / (DRIVE_LIFT_G * G)


def law_of(m, urban=False):
    """(grade, vertical curve radius m, km/h) member m is held to on a straight: member_law's, its curve no tighter than
    drive_radius (curve_law: where it bends)."""
    grade, rad, kmh = member_law(m, urban)
    dr = drive_radius(m)
    return grade, (rad if dr is None else max(rad, float(dr))), kmh


def curve_law(m, curve):
    """The vertical curve radius (m, per value of curve) a road's member m (not a path) is held to where its curves
    allow curve km/h (curve_kmh): its own law's at the lower of its speed and curve (gradeshapes.road_curve_radius) and
    drive_radius's there, the larger."""
    rad = _gsh.road_curve_radius(np.minimum(float(_gsh.speed(m)), np.asarray(curve, np.float64)))
    dr = drive_radius(m, curve)
    return rad if dr is None else np.maximum(rad, dr)


def _crossed(network, samples, keep):
    """bool (N,): the samples of the crossings at two layers keep(upper member, lower member) takes ("both" sides, the
    "lower"'s or the "upper"'s; None: not this one), those its clearance holds (under or over the other's carriageway:
    problem._reach) and STACK_M along their path past them."""
    out = np.zeros(len(samples), bool)
    for pa, ia, pb, ib, lay in samples.crossings:
        if lay.upper is None:
            continue
        up, low = (lay.a, lay.b) if lay.upper == "a" else (lay.b, lay.a)
        side = keep(network.members[up], network.members[low])
        if not side:
            continue
        for (p, i, m), (o, j, mo) in (((pa, ia, lay.a), (pb, ib, lay.b)), ((pb, ib, lay.b), (pa, ia, lay.a))):
            if (side == "lower" and m != low) or (side == "upper" and m != up):
                continue
            sl = samples.of(p)
            s = samples.s[sl]
            k = _problem._reach(samples, p, i, o, j, float(network.members[mo].half) + _problem.CLEAR_PAD_M)
            out[sl.start + np.flatnonzero((s >= s[k[0]] - STACK_M) & (s <= s[k[-1]] + STACK_M))] = True
    return out


def stacked(network, samples):
    """bool (N,): the samples that cost nothing to move, STACK_M past their crossing's reach: both of two earth lines one
    over the other (no structure: the map has two ground roads, or a road and a track; the heightmap has one height
    there and does not say whose), and an earth line on a tunnel's cover (the cover is the tunnel's, which costs no
    earthwork: Vienna's S1 in its trench at Rautenweg and Breitenleer, the streets on its roof 5-6 m over the trench
    the heightmap reads, #375)."""
    return _crossed(network, samples, lambda up, low: "both" if up.kind in EARTH_KINDS and low.kind in EARTH_KINDS
                    else "upper" if up.kind in EARTH_KINDS and low.kind == "tunnel" else None)


def lay(network, samples, ground, shore=None):
    """The Laws of the network's paths (step 1) over their samples (step 3) and smoothed ground (step 4); shore (N,)
    bool: the samples by the sea (region.shore; None: none)."""
    N = len(samples)
    urban = np.zeros(N, bool)
    grade, R, kmh = np.zeros(N), np.zeros(N), np.zeros(N)
    t = np.asarray(ground, np.float64).copy()
    w, glim = np.zeros(N), np.zeros(N)
    kind = np.array([m.kind for m in network.members], dtype=object)
    half = np.array([float(m.half) for m in network.members])
    for p in cities(network):           # (a track's city: where each of its samples is)
        urban[samples.of(p)] = city_at(network, p, samples.s[samples.of(p)])
    earth = np.isin(kind[samples.member], EARTH_KINDS) & ~stacked(network, samples)
    for p, path in enumerate(network.paths):
        sl = samples.of(p)
        key = list(zip(samples.member[sl].tolist(), urban[sl].tolist()))
        law = {k: law_of(network.members[k[0]], k[1]) for k in set(key)}
        grade[sl], R[sl], kmh[sl] = (np.array([law[k][j] for k in key]) for j in range(3))
        mem = samples.member[sl]
        for k in set(mem.tolist()):     # (a road's vertical curves where it bends: at what its curves allow there)
            m = network.members[k]
            if _network.family(m.kind) == "road" and (m.cls or "") not in _gsh.PATHS:
                i = sl.start + np.flatnonzero(mem == k)
                R[i] = curve_law(m, curve_kmh(network.net.lines[k], samples.xy[i]))
        ds = np.diff(samples.s[sl])
        span = np.r_[ds, 0.0] / 2 + np.r_[0.0, ds] / 2 if len(ds) else np.ones(1)   # (m of the path each sample stands for)
        on = earth[sl]
        w[sl] = np.where(on, span * 2.0 * half[mem] * (kmh[sl] / REF_KMH) ** 2, 0.0)
        n = sl.stop - sl.start
        if n < 2:
            continue
        # (the terrain's own grade round each segment, where both its samples lie on the terrain; a segment across a
        # joint of two members, the joint inside it, the grade of either)
        s, g = samples.s[sl], t[sl]
        k = np.arange(n - 1)
        i0, i1 = np.maximum(0, k - GROUND_GRADE_WIN), np.minimum(n - 1, k + 1 + GROUND_GRADE_WIN)
        own = np.abs(g[i1] - g[i0]) / np.maximum(s[i1] - s[i0], 1e-3)
        seg = np.maximum(grade[sl][:-1], grade[sl][1:])
        glim[sl.start:sl.stop - 1] = np.maximum(seg, np.where(on[:-1] & on[1:], own, 0.0))
    # (the sea's floor: every sample by the sea of a line on the ground, stacked or not, whose terrain is no polder's)
    lo = np.full(N, -np.inf)
    dry = np.isin(kind[samples.member], EARTH_KINDS) & (t >= _grading.UNDER_POLDER_M)
    dry &= np.zeros(N, bool) if shore is None else np.asarray(shore, bool)
    lo[dry] = np.minimum(t[dry], _seatiles.SEA_E + _grading.UNDER_SEA_M)
    return Laws(grade, R, kmh, urban, t, w, glim, lo)


def summary(laws):
    """Counts of what the laws hold."""
    return dict(city_track_samples=int(laws.urban.sum()), on_terrain=int((laws.w > 0).sum()),
                free=int((laws.w == 0).sum()))
