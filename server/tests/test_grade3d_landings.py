"""grade3d.landings: a structure's landing line, read from the map alone (#941)."""
import numpy as np
import pytest

from gradeshapes import Member
from grade3d import landings


def _m(key, a, b, kind="deck", cls="motorway"):
    line = np.linspace(np.asarray(a, np.float64), np.asarray(b, np.float64), 21)
    return Member(key, line, kind, cls, None, 1.0 if kind == "deck" else 0.0, 4.0, None)


def _map(members, ground, read=None):
    """A Map of members in cells of 1000 m along x; read: the cells it loads."""
    def cells_of(line):
        return sorted(set(np.floor(line[:, 0] / 1000.0).astype(int).tolist()))

    def members_of(c):
        if read is not None:
            read.append(c)
        return [m for m in members if c in cells_of(m.line)]
    return landings.Map(cells_of, members_of, ground)


def _at(m, member, x):
    s, z = m.line(member)
    return float(np.interp(x - member.line[0, 0], s, z))


def test_a_viaduct_of_many_spans_is_one_straight_line_between_its_landings():
    spans = [_m("d%d" % k, (1000.0 * k, 0.0), (1000.0 * (k + 1), 0.0)) for k in range(4)]
    roads = [_m("w", (-500.0, 0.0), (0.0, 0.0), "ground"), _m("e", (4000.0, 0.0), (4500.0, 0.0), "ground")]
    m = _map(spans + roads, lambda xy: 10.0 if xy[0] < 2000.0 else 50.0)
    for k, d in enumerate(spans):
        assert _at(m, d, 1000.0 * k + 500.0) == pytest.approx(15.0 + 10.0 * k, abs=1e-6)


def test_a_structure_with_one_landing_is_level_and_with_none_has_no_line():
    d, alone = _m("d", (0.0, 0.0), (800.0, 0.0)), _m("alone", (0.0, 500.0), (800.0, 500.0))
    m = _map([d, alone, _m("w", (-500.0, 0.0), (0.0, 0.0), "ground")], lambda xy: 7.0)
    assert m.line(d)[1] == pytest.approx([7.0])
    assert m.line(alone) is None


def test_a_junction_of_three_stretches_is_the_mean_of_their_first_landings_by_nearness():
    a, b = _m("a", (0.0, 0.0), (100.0, 0.0)), _m("b", (100.0, 0.0), (400.0, 0.0))
    c = _m("c", (100.0, 0.0), (100.0, 600.0))
    roads = [_m("w", (-50.0, 0.0), (0.0, 0.0), "ground"), _m("e", (400.0, 0.0), (450.0, 0.0), "ground"),
             _m("n", (100.0, 600.0), (100.0, 650.0), "ground")]
    m = _map([a, b, c] + roads, lambda xy: 0.0 if xy[0] < 50.0 else 40.0 if xy[1] > 300.0 else 20.0)
    want = (0.0 / 100.0 + 20.0 / 300.0 + 40.0 / 600.0) / (1.0 / 100.0 + 1.0 / 300.0 + 1.0 / 600.0)
    assert _at(m, a, 100.0) == pytest.approx(want) and _at(m, b, 100.0) == pytest.approx(want)


def test_the_line_is_the_same_whichever_structure_is_asked_first_and_reads_no_further_than_the_first_landings():
    # (an elevated road 40 km long with a ramp to the ground every km: its line is read from the landings near it)
    spans = [_m("d%d" % k, (1000.0 * k, 0.0), (1000.0 * (k + 1), 0.0)) for k in range(40)]
    ramps = [_m("r%d" % k, (1000.0 * k, 0.0), (1000.0 * k + 200.0, 90.0)) for k in range(1, 40)]
    roads = [_m("g%d" % k, (1000.0 * k + 200.0, 90.0), (1000.0 * k + 260.0, 150.0), "ground") for k in range(1, 40)]
    every, ground = spans + ramps + roads, lambda xy: 3.0 + 2.0 * np.sin(xy[0] / 1700.0)
    read = []
    here = _map(every, ground, read)
    got = here.line(spans[20])
    assert set(read) <= set(range(16, 25)), read
    other = _map(every, ground)
    for d in spans[::-1]:
        other.line(d)
    assert np.array_equal(got[0], other.line(spans[20])[0]) and np.allclose(got[1], other.line(spans[20])[1], atol=1e-9)


def test_a_road_under_a_deck_and_a_path_joined_to_it_are_no_landings():
    d = _m("d", (0.0, 0.0), (800.0, 0.0))
    m = _map([d, _m("w", (-500.0, 0.0), (0.0, 0.0), "ground"), _m("street", (400.0, -300.0), (400.0, 300.0), "ground"),
              _m("steps", (800.0, 0.0), (800.0, 50.0), "ground", "footway")], lambda xy: 7.0 if xy[0] < 100.0 else 99.0)
    assert m.line(d)[1] == pytest.approx([7.0])
