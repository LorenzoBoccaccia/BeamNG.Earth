"""Skewed abutments (#187, the user: "A deck's end runs parallel to the road under it ... as built skew bridges are"):
an approach plan's end onto a deck carries its end line (Plan.abut_k); the ground painter (gradebins) and lane_surface
end the road along that line, past it nothing is the road's, and on the side the line reaches past the end vertex the
road's band goes on to it. With no end line (abut_k 0) the end is square, as before."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grading  # noqa: E402
import roads  # noqa: E402


def _approach(k):
    """A road north along x = 0 from y = -30 to its abutment end at (0, 0), level at 10 m, core 7 m, lanes 5 m each
    side; its end line k (Plan.abut_k at its last vertex)."""
    xy = np.stack([np.zeros(16), np.linspace(-30.0, 0.0, 16)], axis=1)
    p = grading.Plan(xy, np.full(16, 10.0), 7.0, (False, True), road_half=5.0)
    p.rank, p.rid = 100, 1
    grading.set_abut_k(p, (0.0, k))
    return p


# (the road under the deck runs along (0.6, -0.8): 53 degrees off the approach's line; its left is west, so 3 m west the
# end line lies 4 m further north, 3 m east 4 m further south)
LINE = (0.6, -0.8)


def test_the_skew_is_along_the_road_under_the_deck():
    k = grading.abut_skew((0.0, 1.0), LINE)
    assert abs(k - 4.0 / 3.0) < 1e-12
    assert abs(grading.abut_skew((0.0, 1.0), (-0.6, 0.8)) - k) < 1e-12        # (either way along the line)
    assert grading.abut_skew((0.0, 1.0), (1.0, 0.0)) == 0.0                   # (a square end)
    # (a line nearly along the road: taken at the solve's least crossing angle, grade3d.problem.MIN_SIN)
    assert abs(grading.abut_skew((0.0, 1.0), (0.01, 1.0))) <= np.sqrt(1 - 0.25 ** 2) / 0.25 + 1e-9


def _under(k):
    """The road the deck spans: 5 m lower, along LINE through (4.8, 6.4) (6.5 m past the approach's end along its own
    line, 5.2 m from it square to LINE), its carriageway 4 m each side, its core 5.5 m; with the approach (end line k)."""
    u = np.array(LINE)
    mid = np.array([4.8, 6.4])
    xy = np.stack([mid - 40.0 * u, mid + 40.0 * u])
    q = grading.Plan(xy, np.full(2, 5.0), 5.5, road_half=4.0)
    q.rank, q.rid = 100, 2
    return [_approach(k), q]


def test_a_round_end_over_a_deck_holds_where_no_other_road_reaches():
    pts = np.array([[-3.0, 2.0], [0.0, 3.0], [3.0, -2.0]])
    for k in (0.0, grading.abut_skew((0.0, 1.0), LINE)):
        surf, share = grading.lane_surface(pts[:, 0], pts[:, 1], grading.PlanPack([_approach(k)]))
        assert (share > 0.0).all() and np.allclose(surf, 10.0), (k, share, surf)


def test_the_road_under_the_deck_keeps_its_lanes_past_the_end_line():
    for k in (0.0, grading.abut_skew((0.0, 1.0), LINE)):
        plans = _under(k)
        # (its centre line, 2 m off it either way, all within the approach's round end of 7 m)
        u = np.array(LINE)
        n = np.array([-u[1], u[0]])
        pts = np.array([[4.8, 6.4]]) + np.array([[0.0], [2.0], [-2.0]]) * n - 3.0 * u
        pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < 7.0]
        assert len(pts)
        surf, share = grading.lane_surface(pts[:, 0], pts[:, 1], grading.PlanPack(plans))
        assert np.allclose(surf, 5.0) and (share == 1.0).all(), (k, pts, surf, share)


def test_on_the_skewed_side_the_road_under_wins_where_the_square_end_reached():
    # (east of the approach, 1 m before its vertex but past its skewed end line: within the lower road's core)
    k = grading.abut_skew((0.0, 1.0), LINE)
    pt = np.array([[3.0, -1.0]])
    plans = _under(k)
    surf, share = grading.lane_surface(pt[:, 0], pt[:, 1], grading.PlanPack(plans))
    assert abs(surf[0] - 5.0) < 1e-9, surf


def test_the_ground_follows_the_end_line():
    skew = grading.grade_points(np.array([-3.0, 3.0]), np.array([2.0, -2.0]), np.zeros(2),
                                [_approach(grading.abut_skew((0.0, 1.0), LINE))])
    square = grading.grade_points(np.array([-3.0, 3.0]), np.array([2.0, -2.0]), np.zeros(2), [_approach(0.0)])
    # (skewed: the road's ground goes on to the line west, falls away past it east)
    assert abs(skew[0] - 10.0) < 0.05
    assert skew[1] < 9.6
    # (square: the other way round, past the vertex west, beside it east)
    assert square[0] < 9.6
    assert abs(square[1] - 10.0) < 0.05


def test_the_bucketed_and_binned_painters_agree_on_a_skewed_end():
    import fast
    p = _approach(grading.abut_skew((0.0, 1.0), LINE))
    pack = grading.PlanPack([p])
    ax = np.arange(-20.0, 20.01, 0.7)
    x, y = np.meshgrid(ax, ax)
    px, py = x.ravel(), y.ravel()
    base = np.zeros(len(px))
    f64 = np.float64
    args = (pack.a, pack.b, pack.za, pack.zb, pack.h, pack.rh, pack.rid, pack.rk, pack.ab, pack.cut, pack.ba, pack.bb,
            pack.st, pack.lk, float(grading.EXTRAP_M), 0.0, float(grading.SLOPE_RUN), float(grading.T_MIN),
            float(grading.T_MAX), float(grading.STEEP_RUN), float(grading.STEEP_T_MIN), float(grading.BLEND_R),
            float(grading.BUCKET), float(grading.WALL_CUT_M), float(grading.WALL_T_M), float(grading.WALL_FLAT_M),
            float(grading.WALL_AHEAD_M), float(grading.FILL_FLAT_M), bool(grading.SEP_ON), float(grading.SEP_FROM_M),
            float(grading.SEP_FULL_M), float(grading.CORE_FADE_M), float(grading.SIDE_FADE_M),
            float(grading.SHARP_STEP_M), float(grading.YIELD_RAMP_M), float(grading.RANK_SIDE_FADE_M),
            float(grading.RANK_HEIGHT_FADE_M), float(grading.ABUT_UNDER_GRADE), np.ascontiguousarray(pack.abd, f64))
    ref = fast._ef.grade_points(px, py, base, *args)
    keep = np.ones(len(pack.h), np.uint8)
    got = fast._ef.grade_points_binned(px, py, base, *args, keep, float(grading.GRADE_BIN_M))
    np.testing.assert_array_equal(got, ref)
    # (and each point alone as in the whole batch: the plan's box and the pairs' reach grown with the skew)
    for j in range(0, len(px), 97):
        one = grading.grade_points(px[j:j + 1], py[j:j + 1], base[j:j + 1], pack)
        assert one[0] == ref[j]


def test_the_approach_ribbon_ends_on_the_decks_skewed_end_row():
    # (a deck east from x 10, its start along (0.6, 0.8) (so 4 m left 3 m further on, 4 m right 3 m short), the
    # approach's asphalt on the ground before it: its end row the deck's, none of it past that line onto the deck)
    import roadmesh
    from test_roads import FRAME
    deck = {"m": "road_asphalt_2lane", "w": 8.0, "tl": 11.0, "p": 20, "deck": True, "fixed": True,
            "n": [[10.0, 0.0, 20.0], [50.0, 0.0, 20.0]], "sk0": [0.6, 0.8]}
    ground = {"m": "road_asphalt_2lane", "w": 8.0, "tl": 11.0, "p": 20,
              "n": [[-30.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]}
    res = roadmesh.build(FRAME, [deck, ground], lambda la, lo: np.full(len(la), 15.0), (0.0, 0.0, 0.0), lift=0.04)
    P = res[0]
    g = P[P[:, 2] < 18.0]                       # (the ground's vertices: draped at 15 m, the deck's at 20)
    assert len(g)
    past = (g[:, 0] - 10.0) - 0.75 * g[:, 1]    # (m past the deck's start line along x)
    assert past.max() < 0.05, past.max()
    for corner in ((13.0, 4.0), (7.0, -4.0)):
        assert np.hypot(g[:, 0] - corner[0], g[:, 1] - corner[1]).min() < 0.05, corner


def test_a_skewed_deck_chunk_takes_its_end_line_toward_its_left():
    line = np.array([[0.0, 0.0, 5.0], [0.0, 10.0, 5.0]])
    ch = {"n": line.tolist()}
    roads._skew_tag(ch, line, (None, np.array(LINE)))
    assert "sk0" not in ch
    np.testing.assert_allclose(ch["sk1"], [-0.6, 0.8])        # (the chunk runs north: its left is west)
