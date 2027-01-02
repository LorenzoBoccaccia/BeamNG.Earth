"""grade3d/ribbons.py: one smooth surface for roads and where they meet (#1100)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fast  # noqa: E402
import grading  # noqa: E402
from grade3d import curves, outputs  # noqa: E402
from grade3d.ribbons import BAND_M, Ribbon, Surface, _off_ground, deck_lean, ground, surface  # noqa: E402

TRACK_IN_M = 0.8        # (tests/drivability.py's: the outer wheel tracks, from the carriageway's edge)
STEP_LIMIT = 0.01       # m: |z(s - 1) - 2 z(s) + z(s + 1)| at 1 m along a wheel track


def _line(*pts, step=4.0):
    """(xy, s) of a polyline sampled at most step apart, its own points among them."""
    pts = np.asarray(pts, np.float64)
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(np.hypot(*(b - a)) / step)), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    xy = np.concatenate(out)
    return xy, np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]


def _ray(angle, a, b, at=(0.0, 0.0)):
    """The two points a and b m from at along angle (degrees)."""
    d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    return np.asarray(at) + a * d, np.asarray(at) + b * d


def _curve(line, z):
    """(curves.Curve, its control heights) of line as the solve has them: a cubic B-spline with a breakpoint at each sample, on the heights z(s)."""
    c, at = curves.Curve(line[1]), np.linspace(0.0, line[1][-1], 4 * len(line[1]))
    return c, curves.fit(c, at, z(at))


def _solved(line, z):
    """(heights, grades) of that curve at line's samples."""
    c, control = _curve(line, z)
    return tuple(curves.basis(c, line[1], d) @ control for d in (0, 1))


def _seated(line, on, grade, lean, half):
    """The ribbon of line as the solve lays a road that joins the ribbon on: on that road's surface as far as its band reaches,
    then to its own grade (one before the join, one after) on a vertical curve of 500 m and to its own lean at 0.4 % a metre."""
    xy, s = line
    base = Surface([on])
    fine = np.linspace(0.0, s[-1], 8 * len(s))
    p = np.c_[np.interp(fine, s, xy[:, 0]), np.interp(fine, s, xy[:, 1])]
    d = np.gradient(p, fine, axis=0)
    d /= np.hypot(*d.T)[:, None]
    got = base.at(p)
    z, b = got.z.copy(), (got.grad * np.c_[-d[:, 1], d[:, 0]]).sum(1)
    inside = np.flatnonzero(np.isfinite(z))
    for i, way, g in ((inside[0], -1, grade[0]), (inside[-1], 1, grade[1])):
        g0, k = float(got.grad[i] @ d[i]), (np.arange(i - 1, -1, -1) if way < 0 else np.arange(i + 1, len(fine)))
        x = np.abs(fine[k] - fine[i])
        turn = min(abs(g - g0) * 500.0, 1e9)            # (m of the vertical curve)
        c = np.sign(g - g0) / 500.0
        z[k] = z[i] + way * (g0 * x + way * np.where(x < turn, c * x * x / 2.0, c * turn * (x - turn / 2.0)))
        b[k] = b[i] + np.clip(lean - b[i], -0.004 * x, 0.004 * x)
    c = curves.Curve(s)
    control = curves.fit(c, fine, z)
    return Ribbon(xy, s, tuple(curves.basis(c, s, d) @ control for d in (0, 1)), np.interp(s, fine, b), half)


def _steps(surface, i):
    """The largest step (m) on each of ribbon i's three wheel tracks, every metre from end to end, as that road has the surface."""
    rib = surface.ribbons[i]
    s = np.arange(0.0, rib.length + 1e-9, 1.0)
    side = rib.half(s) - TRACK_IN_M
    out = []
    for u in (-side, 0.0 * s, side):
        xy = surface.on(i, s, u)
        z = surface.at(xy, i).z
        assert np.isfinite(z).all()
        out.append(float(np.abs(z[:-2] - 2.0 * z[1:-1] + z[2:]).max()))
    return out


def _step_on(surface, path):
    """The largest step (m) of the surface each metre along the polyline path."""
    path = np.asarray(path, np.float64)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    at = np.arange(0.0, s[-1], 1.0)
    z = surface.at(np.c_[np.interp(at, s, path[:, 0]), np.interp(at, s, path[:, 1])]).z
    assert np.isfinite(z).all()
    return float(np.abs(z[:-2] - 2.0 * z[1:-1] + z[2:]).max())


def _drives(surface, limit=STEP_LIMIT):
    for i in range(len(surface.ribbons)):
        got = _steps(surface, i)
        assert max(got) < limit, (i, got)


def _is_c1(surface, lo, hi, n=20000, seed=3):
    """The height's slope is the gradient given, and the gradient has no jump: over 1 mm it changes by a bend's worth at the most, everywhere."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(lo, hi, (n, 2))
    way = rng.normal(size=(n, 2))
    way /= np.hypot(*way.T)[:, None]
    a = surface.at(p)
    on = (a.out < BAND_M / 2.0)
    assert on.sum() > 300
    p, way, own = p[on], way[on], a.own[on]
    h = 1e-3
    a, b = surface.at(p - h / 2 * way, own), surface.at(p + h / 2 * way, own)
    mid = surface.at(p, own)
    assert np.abs((b.z - a.z) / h - (mid.grad * way).sum(1)).max() < 2e-3
    jump = np.hypot(*(b.grad - a.grad).T)
    assert jump.max() < 2e-3, (jump.max(), p[jump.argmax()])        # (a bend of 2 m^-1; a crease of 1 % would be 1e-2)


# ---- one road ----

def test_a_ribbon_is_the_solve_s_curve_and_its_cross_slope():
    line = _line((0, 0), (200, 0))
    road = lambda s: 5.0 + 0.04 * s + 0.6 * np.sin(s / 25.0)
    h = _curve(line, road)
    lean = 0.03 * np.sin(line[1] / 40.0)
    sf = Surface([Ribbon(*line, _solved(line, road), lean, 4.0)])
    s, u = np.random.default_rng(1).uniform(1, 199, 500), np.random.default_rng(2).uniform(-4, 4, 500)
    got = sf.at(sf.on(0, s, u))
    want = curves.basis(h[0], s) @ h[1]
    assert np.allclose(got.z, want + sf.ribbons[0].lean(s) * u, atol=1e-9)
    assert np.allclose(got.grad[:, 0], curves.basis(h[0], s, 1) @ h[1] + sf.ribbons[0].lean(s, 1) * u, atol=1e-6)
    assert np.allclose(got.out, np.abs(u) - 4.0, atol=1e-9)


def test_an_edge_is_the_surface_at_the_half_width():
    line = _line((0, 0), (100, 0))
    sf = Surface([Ribbon(*line, (0.05 * line[1], 0.05), 0.02, np.linspace(3.0, 5.0, len(line[1])))])
    left, s = sf.edge(0, 1)
    assert np.allclose(left[:, 1], sf.ribbons[0].half(s)) and np.allclose(left[:, 2], 0.05 * s + 0.02 * left[:, 1])
    right, s = sf.edge(0, -1)
    assert np.allclose(right[:, 2], 0.05 * s + 0.02 * right[:, 1])


def test_a_bend_is_smooth_to_its_edges_and_its_line_is_kept():
    t = np.radians(np.arange(0.0, 271.0, 6.0))
    xy = 30.0 * np.c_[np.cos(t), np.sin(t)]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    sf = Surface([Ribbon(xy, s, (0.06 * s, 0.06), 0.04, 4.0)])
    assert len(sf.ribbons[0].legs) == 1 and len(sf.piece) == 3
    assert np.allclose(sf.at(xy).z, 0.06 * s, atol=1e-9)
    at, u = np.random.default_rng(4).uniform(0, s[-1], 3000), np.random.default_rng(5).uniform(-5.5, 5.5, 3000)
    assert np.allclose(sf.at(sf.on(0, at, u)).z, 0.06 * at + 0.04 * u, rtol=0, atol=1e-6)       # (each point's own foot is found)
    _is_c1(sf, -40, 40)
    _drives(sf)


# ---- roads that meet ----

def _merge(angle=8.0, half=(5.5, 3.0), mainlean=-0.02):
    main = _line((-150, 0), (150, 0))
    a = Ribbon(*main, _solved(main, lambda s: 0.03 * s), mainlean, half[0])
    ramp = _line(*_ray(-180.0 + angle, 150, 0))
    return a, _seated(ramp, a, (-0.05, 0.03), 0.03, half[1])


def test_a_ramp_merges_at_an_acute_angle():
    sf = Surface(_merge())
    _drives(sf)
    _is_c1(sf, (-90, -20), (20, 10))


@pytest.mark.parametrize("angle", [90.0, 60.0, 35.0])
def test_a_side_road_ends_at_a_skew(angle):
    main = _line((-100, 0), (100, 0))
    a = Ribbon(*main, _solved(main, lambda s: 0.05 * s), 0.025, 4.0)
    side = _seated(_line(*_ray(angle, 0, 90)), a, (0.0, -0.06), 0.0, 3.0)
    sf = Surface([a, side])
    _drives(sf)
    _is_c1(sf, (-25, -10), (25, 25))


def test_a_fork_of_three_ends():
    """No road goes through: three that end at one point, on the plane of the first."""
    a = _line(*_ray(180.0, 100, 0))
    first = Ribbon(*a, _solved(a, lambda s: 0.04 * s), 0.0, 4.0)
    b, c = (_seated(_line(*_ray(t, 0, 100)), first, (0.0, g), 0.0, 3.5) for t, g in ((25.0, 0.07), (-40.0, -0.03)))
    sf = Surface([first, b, c])
    _drives(sf)
    _is_c1(sf, (-20, -20), (25, 20))


@pytest.mark.parametrize("angle", [90.0, 55.0, 30.0])
def test_two_roads_cross_at_a_skew_with_other_grades_and_cross_slopes(angle):
    main = _line((-120, 0), (120, 0))
    a = Ribbon(*main, _solved(main, lambda s: 0.04 * s), -0.02, 5.0)
    d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * 110.0
    b = _seated(_line(-d, d), a, (-0.05, 0.07), 0.025, 4.0)
    sf = Surface([a, b])
    _drives(sf)
    _is_c1(sf, -25, 25)
    on = np.linspace(20.0, 220.0, 400)                      # (the first in rank keeps its own line through the crossing)
    assert np.allclose(sf.at(sf.on(0, on), 0).z, 0.04 * on, atol=1e-6)


def test_roads_the_solve_left_apart_are_still_one_smooth_surface():
    """A road 5 cm off the one it crosses, at another lean: no crease, and a step within what the blend adds (8 |d| / R^2)."""
    main, side = _line((-100, 0), (100, 0)), _line((0, -100), (0, 100))
    sf = Surface([Ribbon(*main, (0.0, 0.0), 0.0, 4.0), Ribbon(*side, (0.05, 0.0), 0.0, 4.0)])
    _is_c1(sf, -20, 20)
    _drives(sf, 8.0 * 0.05 / (4.0 + BAND_M) ** 2 + 1e-6)


def test_the_surface_is_the_road_s_own_where_no_other_reaches():
    a, b = _merge()
    both, alone = Surface([a, b]), Surface([b])
    p = both.on(1, np.linspace(0.0, 60.0, 200), 2.0)
    assert np.allclose(both.at(p, 1).z, alone.at(p).z, rtol=0, atol=1e-12)


# ---- a corner ----

@pytest.mark.parametrize("turn", [60.0, 90.0, 120.0])
def test_a_corner_tighter_than_its_lanes(turn):
    line = _line((-80, 0), (0, 0), 80.0 * np.array([np.cos(np.radians(turn)), np.sin(np.radians(turn))]))
    sf = Surface([Ribbon(*line, _solved(line, lambda s: 0.06 * s), 0.0, 3.5)])
    assert len(sf.ribbons[0].legs) == 2
    a, b = np.array([1.0, 0.0]), np.array([np.cos(np.radians(turn)), np.sin(np.radians(turn))])
    for u in (-2.7, 0.0, 2.7):                              # (each wheel's own way round: beside the one leg, then beside the other)
        n1, n2 = u * np.array([-a[1], a[0]]), u * np.array([-b[1], b[0]])
        turn_at = (n1 + n2) / (1.0 + float(a @ b))
        assert _step_on(sf, [n1 - 70.0 * a, turn_at, n2 + 70.0 * b]) < STEP_LIMIT, u
    _is_c1(sf, (-20, -8), (20, 20))
    assert np.allclose(sf.at(line[0]).z, 0.06 * line[1], atol=0.03)


def test_a_jog_in_the_map_s_line_leans_no_road():
    """3 m aside in 3 m (a digitising slip): the road goes on level across."""
    line = _line((-80, 0), (0, 0), (1.5, 1.0), (80, 1.0))
    sf = Surface([Ribbon(*line, _solved(line, lambda s: 0.06 * s), 0.0, 3.5)])
    x = np.linspace(-70.0, 70.0, 400)
    t = np.clip((x + 8.0) / 17.5, 0.0, 1.0)
    for u in (-2.7, 0.0, 2.7):                              # (a car goes from the one line to the other in 17 m)
        assert _step_on(sf, np.c_[x, t * t * (3.0 - 2.0 * t) + u]) < STEP_LIMIT, u
    _is_c1(sf, (-20, -8), (20, 10))


def test_a_line_that_steps_aside_where_its_lanes_change():
    """The middle of the carriageway moves 1.7 m aside in 0.1 m of road (Castlegar's 98eb5e61 at a side road's join)."""
    xy = np.r_[np.c_[np.arange(-80.0, 0.1, 4.0), np.zeros(21)], np.c_[np.arange(0.1, 80.2, 4.0), np.full(21, -1.7)]]
    s = np.r_[np.arange(0.0, 80.1, 4.0), 80.1 + np.arange(0.0, 80.1, 4.0)]
    sf = Surface([Ribbon(xy, s, (0.05 * s, 0.05), 0.02, np.r_[np.full(21, 2.4), np.full(21, 4.0)])])
    assert len(sf.ribbons[0].legs) == 2
    assert np.allclose(sf.on(0, [40.0, 120.1]), [(-40.0, 0.0), (40.1, -1.7)])
    x = np.linspace(-70.0, 70.0, 141)
    for y in (-1.6, 0.0, 1.6):
        assert _step_on(sf, np.c_[x, np.full(len(x), y)]) < STEP_LIMIT
    _is_c1(sf, (-20, -8), (20, 8))


# ---- a deck and the ground ----

def test_a_deck_and_the_ground_are_one_ribbon():
    """A bridge's ends are places on its path's curve like any other: the deck's piece and the road's are one surface there."""
    line = _line((0, 0), (300, 0))
    rise = lambda s: 6.0 / (1.0 + np.exp(-(s - 90.0) / 14.0)) - 6.0 / (1.0 + np.exp(-(s - 210.0) / 14.0))
    sf = Surface([Ribbon(*line, _solved(line, rise), 0.0, 4.0)])
    _drives(sf, 0.012)
    for end in (100.0, 200.0):
        a, b = (sf.at(sf.on(0, [end + e] * 3, [-4.0, 0.0, 4.0])) for e in (-1e-6, 1e-6))
        assert np.abs(a.z - b.z).max() < 1e-6 and np.abs(a.grad - b.grad).max() < 1e-6


def test_a_deck_that_is_a_ribbon_of_its_own_goes_on_into_the_ground():
    whole = _line((0, 0), (200, 0))
    h = _solved(whole, lambda s: 0.05 * s - 0.05 / 200.0 * s * s)
    k = 25
    parts = [(whole[0][a:b], whole[1][a:b] - whole[1][a], tuple(v[a:b] for v in h)) for a, b in ((0, k + 1), (k, None))]
    sf = Surface([Ribbon(xy, s, z, 0.02, w) for (xy, s, z), w in zip(parts, (4.0, 3.5))])
    _drives(sf)
    _is_c1(sf, (60, -5), (140, 5))
    s = np.arange(1.0, 200.0)                               # (one track over the joint)
    z = sf.at(np.c_[s, np.full(len(s), 2.0)]).z
    assert np.abs(z[:-2] - 2.0 * z[1:-1] + z[2:]).max() < STEP_LIMIT


def test_two_levels_are_two_surfaces():
    main, over = _line((-60, 0), (60, 0)), _line((0, -60), (0, 60))
    sf = Surface([Ribbon(*main, (0.0, 0.0), 0.0, 4.0), Ribbon(*over, (6.0, 0.0), 0.0, 4.0)])
    p = np.random.default_rng(0).uniform(-3, 3, (200, 2))
    assert np.allclose(sf.at(p, 0).z, 0.0) and np.allclose(sf.at(p, 1).z, 6.0)


def test_a_road_keeps_its_lanes_beside_and_under_one_at_another_level():
    """A side road 6.7 m over a motorway beside it, its band over the motorway's edge (Capitol Crossing, #775); and a small road
    under a motorway, where the map's bridge ends short of it (the A20)."""
    line = lambda y: _line((0, y), (100, y))
    sf = Surface([Ribbon(*line(0.0), (5.4, 0.0), 0.0, 7.0), Ribbon(*line(8.0), (12.1, 0.0), 0.0, 2.0)])
    y = np.r_[np.linspace(-6.9, 5.9, 65), 6.4, 6.6, 8.0, 9.9]
    assert np.allclose(sf.at(np.c_[np.full(len(y), 50.0), y]).z, np.where(y < 6.5, 5.4, 12.1))         # (as deep in both at 6.5 m)
    under = Surface([Ribbon(*line(1.0), (24.6, 0.0), 0.0, 1.75), Ribbon(*line(0.0), (34.0, 0.0), 0.0, 7.0)])
    assert np.allclose(under.at([(50.0, 0.0), (50.0, 1.0), (50.0, 2.0)]).z, 34.0)


def test_a_point_on_no_road_has_no_height():
    line = _line((0, 0), (50, 0))
    got = Surface([Ribbon(*line, (0.0, 0.0), 0.0, 3.0)]).at([(25.0, 3.0 + BAND_M + 0.1), (-9.0, 0.0), (25.0, 4.0)])
    assert np.isnan(got.z[:2]).all() and (got.own[:2] == -1).all() and abs(got.out[2] - 1.0) < 1e-9


# ---- the kernel ----

def test_the_answers_do_not_depend_on_the_threads_or_the_other_points():
    sf = Surface(_merge())
    xy = np.random.default_rng(7).uniform((-160, -30), (160, 30), (20000, 2))
    ef = fast._ef
    try:
        got = []
        for n in (1, 2, 8):
            ef.set_native_threads(n)
            got.append(sf.at(xy))
    finally:
        ef.set_native_threads(0)
    part = sf.at(xy[5000:5100])
    for name in ("z", "grad", "own", "out", "share", "count"):
        a, b, c = (getattr(g, name) for g in got)
        assert np.array_equal(a, b, equal_nan=True) and np.array_equal(a, c, equal_nan=True), name
        assert np.array_equal(a[5000:5100], getattr(part, name), equal_nan=True), name


def test_a_point_that_is_no_place_has_no_height():
    got = Surface(_merge()).at([(np.nan, 0.0), (0.0, np.inf), (1e9, -1e9)])
    assert np.isnan(got.z).all() and (got.own == -1).all() and np.isinf(got.out).all() and (got.count == 0).all()
    assert len(Surface(_merge()).at(np.zeros((0, 2))).z) == 0


def test_the_kernel_refuses_tables_and_points_that_do_not_fit():
    sf = Surface(_merge())
    with pytest.raises(ValueError):
        sf.at(np.zeros((5, 2)), [0, 1])
    one, i32 = np.zeros(1), np.zeros(1, np.int32)
    with pytest.raises(ValueError):                         # (a chord of a piece that is not there)
        fast._ef.RoadSurface(one, np.zeros((1, 8, 4)), np.zeros((1, 7)), i32 + 1, np.zeros((1, 6)), np.zeros(1, np.uint8), i32, i32, 16.0, 1.0)


# ---- what of the roads is ground ----

def _strip(z=0.0, parts=(("a", "set", 0),), length=200.0, y=0.0, rank=(50.0, 3.0, 200.0), half=3.0):
    """A level straight road along x at height z, a sample every 4 m."""
    s = np.arange(0.0, length + 0.1, 4.0)
    o = np.zeros(len(s))
    return outputs.Strip(np.c_[s, o + y, s, o + z, o, o, o + half], list(parts), rank)


def _plan(a, b, half=3.0, y=0.0, less=None, trench=False, step=4.0, shoulder=0.0):
    """The plan of a road from x = a to x = b (either way round), its carriageway half wide and its core the shoulder more, built narrower
    than its core by less (its left, its right)."""
    x = np.linspace(a, b, int(abs(b - a) / step) + 1)
    p = grading.Plan(np.c_[x, np.full(len(x), y)], np.zeros(len(x)), half + shoulder, road_half=half)
    p.tunnel_section = trench
    if less is not None:
        p.cut = np.full((len(x) - 1, grading.CUT_COLS), np.nan)
        p.cut[:, 8:10], p.cut[:, 10:12] = less
    return p


def test_a_bridge_is_not_ground_and_the_road_goes_on_a_band_past_its_end():
    st = _strip(parts=[("a", "set", 0), ("a", "deck", 15), ("a", "set", 35)])          # (a deck from 60 to 140 m)
    sf = ground([st], [("a", _plan(0.0, 60.0)), ("a", _plan(140.0, 200.0))])
    z = sf.at([(30.0, 0.0), (62.0, 0.0), (100.0, 0.0), (138.0, 0.0), (170.0, 0.0)]).z
    assert np.isfinite(z).tolist() == [True, True, False, True, True]


def test_past_its_end_a_road_yields_to_one_that_runs_on_there_at_another_level():
    """A road up to its deck's abutment, 6 m over one along the abutment's foot."""
    up = _strip(z=6.0, parts=[("a", "set", 0), ("a", "deck", 15)], rank=(90.0, 6.0, 200.0), half=6.0)
    foot = outputs.Strip(np.c_[np.full(41, 64.0), np.arange(-80.0, 81.0, 4.0), np.arange(0.0, 161.0, 4.0), np.zeros((41, 3)), np.full(41, 3.0)],
                         [("b", "set", 0)], (30.0, 3.0, 160.0))
    under = grading.Plan(foot.at[:, :2].copy(), np.zeros(41), 3.0)
    sf = ground([up, foot], [("a", _plan(0.0, 60.0, half=6.0)), ("b", under)])
    assert np.allclose(sf.at([(61.5, 0.0), (64.0, 0.0), (66.0, 0.0)]).z, 0.0) and np.allclose(sf.at([(59.0, 0.0)]).z, 6.0)


def test_a_road_that_leaves_a_road_and_comes_back_to_it_is_not_its_ground_between():
    """A side road from one end of a deck to the other, by the ground under it: its plan is on the deck's line at both its ends."""
    st = _strip(parts=[("a", "set", 0), ("b", "set", 14), ("a", "deck", 15), ("b", "set", 35), ("a", "set", 36)])
    x = np.r_[56.0, 60.0, np.arange(64.0, 137.0, 4.0), 140.0, 144.0]
    side = grading.Plan(np.c_[x, np.where((x > 60.0) & (x < 140.0), 12.0, 0.0)], np.zeros(len(x)), 3.0)
    sf = ground([st], [("a", _plan(0.0, 56.0)), ("b", side), ("a", _plan(144.0, 200.0))])
    z = sf.at([(30.0, 0.0), (58.0, 0.0), (80.0, 0.0), (100.0, 0.0), (142.0, 0.0), (170.0, 0.0)]).z
    assert np.isfinite(z).tolist() == [True, True, False, False, True, True]


@pytest.mark.parametrize("way", [1, -1])
def test_a_plan_beside_the_solve_s_line_has_its_edges_where_it_is_built(way):
    """Its last 20 m drift 2 m to the left of the line, as where the solve moved the road's end to a junction."""
    p = _plan(*((0.0, 200.0) if way > 0 else (200.0, 0.0)), half=4.0, shoulder=2.0)
    p.xy[:, 1] = np.interp(p.xy[:, 0], [180.0, 200.0], [0.0, 2.0])
    got = ground([_strip()], [("a", p)]).at([(100.0, 3.9), (100.0, -3.9), (196.0, 5.4), (196.0, -2.6)])
    assert np.isfinite(got.z).all()
    assert np.allclose(got.out, [-0.1, -0.1, -0.2, 0.2], atol=0.01)


def test_a_road_reaches_the_junction_the_solve_moved_its_end_to():
    """Its plan goes straight on where the solve's line turns aside to the node, 2 m off (Riva's 78010210)."""
    st = _strip(half=1.75)
    st.at[-1, outputs.Y] = -2.2
    st.at[:, outputs.S] = np.r_[0.0, np.cumsum(np.hypot(*np.diff(st.at[:, :2], axis=0).T))]
    p = _plan(0.0, 200.0, half=1.75, shoulder=1.0)
    sf = ground([st], [("a", p)])
    assert abs(sf.ribbons[0].length - st.at[-1, outputs.S]) < 1.5


def test_a_sharp_corner_the_solve_s_samples_cut_parts_no_road():
    x = np.r_[np.arange(0.0, 97.0, 4.0), np.full(25, 98.0)]
    y = np.r_[np.zeros(25), np.arange(2.0, 99.0, 4.0)]
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    o = np.zeros(len(s))
    st = outputs.Strip(np.c_[x, y, s, o, o, o, o + 2.0], [("a", "set", 0)], (30.0, 2.0, s[-1]))
    line = np.r_[np.c_[np.arange(0.0, 99.0, 2.0), np.zeros(50)], np.c_[np.full(49, 98.0), np.arange(2.0, 99.0, 2.0)]]
    assert len(ground([st], [("a", grading.Plan(line, np.zeros(len(line)), 2.0))]).ribbons) == 1


def test_a_wider_road_is_as_wide_from_its_start():
    """A road 2 m each side goes on as one 4 m each side."""
    st = _strip(parts=[("a", "set", 0), ("b", "set", 25)])
    sf = ground([st], [("a", _plan(0.0, 100.0, half=2.0, shoulder=1.0)), ("b", _plan(100.0, 200.0, half=4.0))])
    assert np.allclose(sf.at([(100.1, 3.9), (102.0, 3.9), (150.0, 3.9), (90.0, 2.5)]).out, [-0.1, -0.1, -0.1, 0.5], atol=0.01)


def test_a_road_holds_the_joint_at_a_tunnel_s_mouth():
    """Beside it a road 0.9 m higher, whose shoulder reaches the joint."""
    st = _strip(parts=[("a", "set", 0), ("a", "cut", 15)])
    sf = ground([st, _strip(z=0.9, y=6.0, parts=[("b", "set", 0)])], [("a", _plan(0.0, 60.0)), ("b", _plan(0.0, 200.0, y=6.0, shoulder=2.0))])
    assert np.allclose(sf.at([(59.0, 1.5), (60.0, 1.5), (61.0, 1.5)]).z, 0.0, atol=0.05)


def test_a_road_ending_at_a_tunnel_s_cover_leaves_no_ledge_across_the_road_beside_it():
    """The road beside it runs on 0.6 m higher, its lanes under the other's band (Bologna's b855a5bd: 0.29 m from one side of the line to
    the other)."""
    st = _strip(parts=[("a", "set", 0), ("a", "cut", 15)], rank=(90.0, 3.0, 200.0))
    sf = ground([st, _strip(z=0.6, y=6.0, parts=[("b", "set", 0)])], [("a", _plan(0.0, 60.0, shoulder=2.0)), ("b", _plan(0.0, 200.0, y=6.0, shoulder=2.0))])
    x = np.linspace(55.0, 65.0, 1001)
    z = sf.at(np.c_[x, np.full(len(x), 3.2)]).z
    assert z[0] < 0.4 and np.allclose(z[x > 61.5], 0.6)     # (it takes part before its end, and none past its reach)
    assert np.abs(np.diff(z)).max() < 0.01                  # (each cm)
    p = np.c_[np.linspace(60.05, 61.45, 57), np.full(57, 3.2)]
    slope = (sf.at(p + [5e-6, 0.0]).z - sf.at(p - [5e-6, 0.0]).z) / 1e-5
    assert np.allclose(sf.at(p).grad[:, 0], slope, atol=1e-4)


def test_a_road_ends_at_a_tunnel_s_cover():
    st = _strip(parts=[("a", "set", 0), ("a", "cut", 15), ("a", "set", 35)])
    sf = ground([st], [("a", _plan(0.0, 60.0)), ("a", _plan(140.0, 200.0))])
    z = sf.at([(59.0, 0.0), (61.4, 0.0), (61.6, 0.0), (138.4, 0.0), (138.6, 0.0)]).z
    assert np.isfinite(z).tolist() == [True, True, False, False, True]


@pytest.mark.parametrize("way", [1, -1])
def test_a_road_is_as_wide_as_its_plan_is_built_on_each_side(way):
    """Its left 1 m narrower, its right 0.5 m, of a core of 4 m; the plan read the other way has them the other way round."""
    ends, less = ((0.0, 200.0), (1.0, 0.5)) if way > 0 else ((200.0, 0.0), (0.5, 1.0))
    sf = ground([_strip()], [("a", _plan(*ends, half=4.0, less=less))])
    got = sf.at([(100.0, 3.2), (100.0, -3.2)])
    assert np.allclose(got.out, [0.2, -0.3], atol=1e-9)


def test_a_road_narrowed_on_one_side_is_smooth():
    p = _plan(0.0, 200.0, half=6.0, less=(2.0, 2.0), step=1.0, shoulder=2.0)
    x = 0.5 * (p.xy[1:, 0] + p.xy[:-1, 0])
    p.cut[:, 8] = p.cut[:, 9] = 2.0 + np.clip((x - 95.0) / 10.0, 0.0, 1.0) * 2.5
    side = _strip(y=9.0, z=0.05, parts=[("b", "set", 0)], rank=(50.0, 2.0, 200.0))
    _is_c1(ground([_strip(), side], [("a", p), ("b", _plan(0.0, 200.0, y=9.0, shoulder=2.0))]), (60, -8), (140, 14))


def test_the_cells_copies_of_a_plan_are_one_road():
    st = _strip()
    one, two = ground([st], [("a", _plan(0.0, 200.0))]), ground([st], [("a", _plan(0.0, 120.0)), ("a", _plan(80.0, 200.0)), ("a", _plan(0.0, 120.0))])
    assert len(two.ribbons) == 1
    p = np.random.default_rng(3).uniform((0, -4), (200, 4), (500, 2))
    assert np.allclose(one.at(p).z, two.at(p).z, equal_nan=True) and np.allclose(one.at(p).out, two.at(p).out)


def test_a_trench_yields_to_the_road_over_it_and_joins_the_one_at_its_level():
    """However deep in the trench the point lies, and whichever is first in rank."""
    trench = _strip(parts=[("t", "cut", 0)], rank=(90.0, 6.0, 200.0), half=6.0)
    plans = [("t", _plan(0.0, 200.0, half=6.0, trench=True)), ("a", _plan(0.0, 200.0, y=5.0))]
    over = ground([trench, _strip(z=6.0, y=5.0)], plans)
    assert np.allclose(over.at([(100.0, 0.0), (100.0, 3.0), (100.0, 5.0)]).z, [0.0, 6.0, 6.0])
    level = ground([trench, _strip(z=0.1, y=5.0)], plans).at([(100.0, 3.0)])
    assert level.count[0] == 2 and 0.0 < level.z[0] < 0.1


def test_a_tunnel_s_open_section_is_its_road_s_and_its_mouth_is_not():
    """Their plans are named for the tunnel's part and section. A mouth's goes in under the cover: the road ends at the joint before it."""
    st = _strip(parts=[("a", "set", 0), ("a", "cut", 15)])
    sf = ground([st], [("a", _plan(0.0, 60.0)), ("a.77#0:tunm0", _plan(60.0, 65.0, step=1.0)), ("a.77#1:tun", _plan(100.0, 200.0, trench=True))])
    assert [r.yields for r in sf.ribbons] == [False, True]
    z = sf.at([(61.4, 0.0), (61.6, 0.0), (98.4, 0.0), (98.6, 0.0), (150.0, 0.0)]).z
    assert np.isfinite(z).tolist() == [True, False, False, True, True]


def test_the_ground_is_the_road_s_to_its_wall_and_no_further():
    """All of it on the carriageway; from its edge the road's share falls to none, over a band or, where a wall stands nearer, there."""
    p = _plan(0.0, 200.0, less=(0.0, 0.0), shoulder=3.0)
    p.cut[:, 0] = 3.5                                       # (a wall on its left, half a metre past the carriageway)
    sf = ground([_strip()], [("a", p)])
    y = np.array([0.0, 2.99, 3.25, 3.49, 3.51, -2.99, -4.0, -4.99, -5.01])
    got = sf.at(np.c_[np.full(len(y), 100.0), y]).share
    assert np.allclose(got, [1.0, 1.0, 0.5, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0], atol=2e-3) and got[4] == got[8] == 0.0


def test_a_wall_is_on_its_own_side_whichever_way_the_plan_runs():
    p = _plan(200.0, 0.0, less=(0.0, 0.0), shoulder=3.0)
    p.cut[:, 0] = 3.5                                       # (its left: y < 0)
    got = ground([_strip()], [("a", p)]).at([(100.0, -4.0), (100.0, 4.0)])
    assert np.allclose(got.share, [0.0, 0.5], atol=1e-9)


def test_a_road_is_as_wide_as_built_up_to_where_the_next_wall_begins():
    """A wall 2 m from its line on its left from 100 m on: before it the road has its 4 m."""
    p = _plan(0.0, 200.0, half=4.0, less=(0.0, 0.0), shoulder=1.0)
    p.cut[25:, 0] = 2.0
    got = ground([_strip()], [("a", p)]).at([(97.0, 3.5), (99.5, 3.5), (100.5, 3.5), (103.0, 3.5)])
    assert np.allclose(got.share, [1.0, 1.0, 0.0, 0.0])


@pytest.mark.parametrize("back", [False, True])
def test_a_road_that_comes_back_to_its_own_start_reaches_it(back):
    """A slip road off its end, round a block and into the node the slip road left (Perth's 9d0aab9a into 6ced9292)."""
    a = np.arange(0.0, 60.1, 4.0)
    turn = np.radians(np.arange(-90.0, 180.1, 6.0))
    xy = np.r_[np.c_[a, 0.0 * a], np.c_[60.0 + 40.0 * np.cos(turn[1:]), 40.0 + 40.0 * np.sin(turn[1:])], np.c_[np.full(10, 20.0), np.linspace(36.0, 0.0, 10)]]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    o, k = np.zeros(len(s)), len(a) - 1
    st = outputs.Strip(np.c_[xy, s, o, o, o, o + 3.0], [("a", "set", 0), ("b", "set", k)], (30.0, 3.0, s[-1]))
    flat = lambda line: grading.Plan(line.copy(), np.zeros(len(line)), 3.0)
    sf = ground([st.back() if back else st], [("a", flat(xy[:k + 1])), ("b", flat(xy[k:]))])
    assert len(sf.ribbons) == 1 and abs(sf.ribbons[0].length - s[-1]) < 1e-6


def test_a_road_s_end_line_is_its_own_whichever_side_of_it_a_point_s_round_off_falls():
    """A side road square to a deck's end, the deck falling away at 10 % (Italy's 5d5e68dc): past its end by the round-off alone a wheel
    track's first point was held under the deck beside it, 0.1 m down."""
    st = _strip(z=10.0, length=100.0)
    roads = ground([st], [("a", _plan(0.0, 100.0, shoulder=2.0))])
    deck = np.c_[np.full(31, 100.0), np.linspace(-30.0, 0.0, 31), np.linspace(7.0, 10.0, 31)]
    x = np.array([100.0 - 1e-7, 100.0, 100.0 + 1e-7, 100.5])
    z, share = grading.road_ground(x, np.full(4, -2.5), roads, grading.ROAD_LIFT, grading.DeckPack([(deck, 4.35)]))
    assert (share > 0).all() and np.allclose(z, [10.0, 10.0, 10.0, 9.75])


def test_past_its_end_a_road_s_ground_is_no_higher_than_the_deck_it_goes_on_into():
    """Fuji's Subaru Line (#235): the deck falls at 10 % from its road. With no deck its last height goes on."""
    roads = ground([_strip(z=10.0, length=100.0)], [("a", _plan(0.0, 100.0, shoulder=2.0))])
    deck = np.c_[np.linspace(100.0, 123.0, 24), np.zeros(24), np.linspace(10.0, 7.7, 24)]
    x = np.array([98.0, 100.0, 100.5, 101.5])
    for decks, want in ((None, [10.0] * 4), (grading.DeckPack([(deck, 4.35)]), [10.0, 10.0, 9.95, 9.85])):
        z, share = grading.road_ground(x, np.zeros(4), roads, grading.ROAD_LIFT, decks)
        assert (share > 0).all() and np.allclose(z, want)


def test_a_road_with_no_plan_is_no_ground():
    st = _strip()
    assert len(ground([st], []).ribbons) == 0 and np.isnan(ground([st], []).at([(100.0, 0.0)]).z).all()


def _deck_strip(lean=0.0, **kw):
    st = _strip(parts=[("a", "deck", 0)], **kw)
    st.at[:, outputs.LEAN] = lean
    return st


def test_a_deck_leans_as_solved_whichever_way_its_line_runs():
    strips = [_deck_strip(0.05)]
    line = np.c_[np.arange(20.0, 181.0, 4.0), np.zeros(41)]
    np.testing.assert_allclose(deck_lean(strips, surface(strips), "a", line, 4.0), 0.05, atol=1e-9)
    np.testing.assert_allclose(deck_lean(strips, surface(strips), "a", line[::-1], 4.0), -0.05, atol=1e-9)
    np.testing.assert_allclose(deck_lean(strips, surface(strips), "b", line, 4.0), 0.0)        # (no deck of b's)


def test_a_deck_leans_onto_the_road_over_its_edge():
    main = _strip(z=0.2, y=5.0, rank=(90.0, 6.0, 200.0), parts=[("m", "deck", 0)])      # (its edge 1 m over the deck's left one, 0.2 m up)
    strips = [_deck_strip(), main]
    sf = surface(strips)
    line = np.c_[np.arange(20.0, 181.0, 4.0), np.zeros(41)]
    lean = deck_lean(strips, sf, "a", line, 3.0)
    edge = sf.at(line + [0.0, 3.0], 0).z - sf.at(line - [0.0, 3.0], 0).z
    np.testing.assert_allclose(6.0 * lean, edge, atol=1e-9)
    assert (lean > 0.02).all()


def test_the_ground_under_a_leaning_deck_leans_with_it():
    line = np.c_[np.arange(0.0, 101.0, 4.0), np.zeros(26), np.full(26, 10.0), np.full(26, 0.05)]
    x, y = np.full(3, 50.0), np.array([4.0, 0.0, -4.0])
    for ln in (line, np.c_[line[::-1, :3], -line[:, 3]]):        # (the same deck read from its other end)
        pack = grading.DeckPack([(ln, 4.0)])
        np.testing.assert_allclose(grading.under_decks(x, y, np.full(3, 20.0), pack), 10.0 - grading.DECK_UNDER_M + 0.05 * y)
        # (and the road it leads onto is no higher than its top there)
        np.testing.assert_allclose(grading.joined_tops(np.full(3, 0.5), y, np.zeros((3, 2)), pack), 10.0 + 0.05 * y)
    level = grading.DeckPack([(line[:, :3], 4.0)])
    np.testing.assert_allclose(grading.under_decks(x, y, np.full(3, 20.0), level), 10.0 - grading.DECK_UNDER_M)


def test_a_cell_keeps_the_solves_lean_of_its_decks():
    strips = [_deck_strip(np.linspace(0.0, 0.05, 51))]
    line = np.c_[np.arange(0.0, 201.0, 8.0), np.zeros(26)]
    np.testing.assert_allclose(grading._solved_lean(strips, "a", line), np.linspace(0.0, 0.05, 26))
    np.testing.assert_allclose(grading._solved_lean(strips, "a", line[::-1]), -np.linspace(0.05, 0.0, 26))
    np.testing.assert_allclose(grading._solved_lean(strips, "b", line), 0.0)


def test_a_road_s_verge_is_under_the_deck_beside_it():
    roads = ground([_strip(z=12.0)], [("a", _plan(0.0, 200.0, shoulder=2.0))])                # (3 m wide each side and its verge 2 m)
    deck = np.c_[np.arange(0.0, 201.0, 4.0), np.full(51, 8.5), np.full(51, 10.0), np.zeros(51)]     # (2 m lower, its slab from 4.5 m)
    x, y = np.full(3, 100.0), np.array([2.0, 3.5, 4.5])
    bare, share = grading.road_ground(x, y, roads, grading.ROAD_LIFT)
    z, _share = grading.road_ground(x, y, roads, grading.ROAD_LIFT, grading.DeckPack([(deck, 4.0)]))
    assert (share > 0).all() and (bare > 11.5).all()
    np.testing.assert_allclose(z, [bare[0], 10.0 - grading.DECK_UNDER_M, 10.0 - grading.DECK_UNDER_M])       # (the carriageway itself stays)


def test_a_road_on_the_ground_lies_on_the_one_surface_it_has_with_the_deck_it_overlaps():
    side = _strip(z=10.25)                                                              # (vienna_s1_rautenweg's 8cb325)
    deck = _strip(z=10.0, y=5.0, parts=[("d", "deck", 0)], rank=(90.0, 6.0, 200.0))     # (over its left metre, 0.25 m lower)
    both, alone = (ground(strips, [("a", _plan(0.0, 200.0, shoulder=BAND_M))]) for strips in ([side, deck], [side]))
    p = [(100.0, y) for y in (-2.0, 2.0, 2.5, 3.0)]
    np.testing.assert_allclose(both.at(p).z, surface([side, deck]).at(p, 0).z)
    np.testing.assert_allclose(both.at(p).share, alone.at(p).share)                     # (the ground's as far as the road's alone)
    assert abs(both.at(p[2:3]).z[0] - alone.at(p[2:3]).z[0]) > 0.05
    tube = _strip(z=10.0, y=5.0, parts=[("d", "cut", 0)], rank=(90.0, 6.0, 200.0))
    np.testing.assert_allclose(ground([side, tube], [("a", _plan(0.0, 200.0, shoulder=BAND_M))]).at(p).z, 10.25)


def test_a_deck_that_climbs_to_a_joint_lifts_no_road_past_it():
    # (italy_967: efd2f1's deck climbs 9 % to the node 5d5e68dc falls away from, which stood 0.23 m over itself 1 m past it)
    road = _strip()
    deck = _strip(parts=[("d", "deck", 0)], rank=(90.0, 3.0, 200.0))
    s = deck.at[:, outputs.S]
    deck.at[:, outputs.X] = s - 200.0
    deck.at[:, outputs.Z], deck.at[:, outputs.GRADE] = 0.09 * (s - 200.0), 0.09
    p = np.c_[np.arange(1.5, 8.5, 0.5), np.zeros(14)]        # (it goes on for its joint, roads.PORTAL_JOIN_M)
    np.testing.assert_allclose(ground([road, deck], [("a", _plan(0.0, 200.0))]).at(p).z, 0.0, atol=0.01)


def test_a_deck_of_several_parts_is_one():
    st = _strip(parts=[("a", "set", 0), ("a", "deck", 10), ("b", "deck", 20), ("c", "cut", 30), ("d", "deck", 40)])     # (samples 4 m apart)
    got = _off_ground(st, [(0.0, 40.0, False, None, None)])
    assert got == [(40.0, 120.0), (160.0, 200.0)]
