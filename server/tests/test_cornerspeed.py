"""cornerspeed: what a corner's shape on the map lets a car go at."""
import numpy as np
import pytest

import cornerspeed as cs


def _bend(R, deg, n):
    a = np.radians(np.linspace(0.0, deg, n + 1))
    p, t = np.c_[R * np.sin(a), R - R * np.cos(a)], np.array([np.cos(a[-1]), np.sin(a[-1])])
    return np.r_[[[-200.0, 0.0]], p, [p[-1] + 200.0 * t]]


@pytest.mark.parametrize("R,deg", [(20.0, 170.0), (100.0, 90.0), (300.0, 60.0)])
def test_a_bend_is_the_same_however_many_vertices_draw_it(R, deg):
    for n in (12, 40):
        line = _bend(R, deg, n)
        ((_at, r),) = cs.radii([line], [(0.0, float(np.hypot(*np.diff(line, axis=0).T).sum()))], [6.0])
        assert r.min() == pytest.approx(R, rel=0.1)


def test_a_vertex_a_few_degrees_off_straight_is_no_bend():
    a = np.radians(3.0)
    line = np.array([[0.0, 0.0], [100.0, 0.0], [100.0 + 100.0 * np.cos(a), 100.0 * np.sin(a)]])
    assert cs.caps([line], [3.0], [])(0, np.array([100.0]))[0] > cs.TOP_MS


def test_a_street_ending_at_a_road_turns_and_the_road_keeps_its_speed():
    # (the road's two members and the street: the street's end is a right-angled turn, slowed for from 100 m back)
    lines = [np.array([[0.0, 0.0], [100.0, 0.0]]), np.array([[100.0, -100.0], [100.0, 0.0]]), np.array([[100.0, 0.0], [100.0, 100.0]])]
    cap = cs.caps(lines, [3.0] * 3, [(0, 100.0, 1, 100.0), (0, 100.0, 2, 0.0), (1, 100.0, 2, 0.0)])
    v = cap(0, np.array([0.0, 50.0, 100.0]))
    assert v[2] == pytest.approx(np.sqrt(cs.CURVE_ACCEL * 6.0), rel=0.1)       # (a 6 m road's right angle: a 6 m arc)
    assert v[1] == pytest.approx(np.sqrt(v[2] ** 2 + 2 * cs.BRAKE_ACCEL * 50.0), rel=0.05) and v[0] > v[1]
    assert np.isinf(cap(1, np.array([0.0, 50.0, 100.0]))).all() and np.isinf(cap(2, np.array([0.0, 50.0]))).all()


def test_a_straight_beside_a_corner_is_slowed_by_braking_alone():
    # (Prague's trunk bee789df: a corner at its end held 570 m of nearly straight road at 40 to 75 km/h)
    x = np.linspace(0.0, 600.0, 61)
    line = np.r_[np.c_[x, 0.02 * np.sin(x)], [[600.0, 200.0]]]
    v = cs.caps([line], [6.6], [])(0, np.array([600.0, 500.0, 300.0]))
    assert v[0] < 7.0 and v[1] > np.sqrt(2 * cs.BRAKE_ACCEL * 95.0) and v[2] > cs.TOP_MS


def test_a_slip_road_going_on_into_its_road_keeps_its_speed():
    a = np.radians(5.0)
    lines = [np.array([[-200.0 * np.cos(a), -200.0 * np.sin(a)], [0.0, 0.0]]), np.array([[-300.0, 0.0], [300.0, 0.0]])]
    assert cs.caps(lines, [3.5, 7.0], [(0, 200.0, 1, 300.0)])(0, np.array([200.0]))[0] > cs.TOP_MS


def test_a_road_goes_on_into_the_one_ahead_though_their_lines_stand_apart():
    # (Prague's trunk deck bee789df: the next deck's line 1.8 m aside of its end, a loop ramp's leaving there too)
    a = np.radians(np.linspace(0.0, 180.0, 19))
    loop = np.c_[100.0 + 40.0 * np.sin(a), 1.8 - 40.0 + 40.0 * np.cos(a)]
    lines = [np.array([[0.0, 0.0], [100.0, 0.0]]), np.array([[100.0, 1.8], [400.0, 1.8]]), loop]
    assert np.isinf(cs.caps(lines, [5.6] * 3, [(0, 100.0, 1, 0.0), (0, 100.0, 2, 0.0)])(0, np.array([50.0, 100.0]))).all()
