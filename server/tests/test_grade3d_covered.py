"""grade3d.covered: the tunnels Earth does not build (a river's, the subway's) under a road whose ground the elevation reads in their
cutting (#993)."""
import numpy as np

import geodesy
import linenet
import mapcells
from gradeshapes import Member
from grade3d import covered, ground, layers, network, samples

FRAME = geodesy.EnuFrame(45.0, 7.0)
HOME = mapcells.cell_of(45.0, 7.0)
EAST = HOME._replace(x=HOME.x + 1)
EDGE = float(FRAME.geodetic_to_enu(np.array([45.0]), np.array([EAST.bounds()[0]]), 0.0)[0][0])      # (x of the edge between the two at y = 0)


def setup_function(_f):
    linenet.reset()


def _street(x, key="street"):
    return Member(key, np.array([[x, y] for y in range(-60, 61, 4)], np.float64), "ground", "secondary", 50, 0.0, 4.0, None, None, lane=4.0)


def _tunnel(x0, x1, y=0.0, half=6.0):
    """(id, kind, half, xy): a covered line along y."""
    return ("t%g" % y, 0), "rail", half, np.array([[x, y] for x in np.linspace(x0, x1, 5)], np.float64)


def _covered(cells, elev):
    """The Covered of {map cell: its tunnels}, and the cells asked for."""
    asked = []

    def read(key):
        asked.append(key)
        return cells.get(key, [])
    return covered.Covered(FRAME, read, elev), asked


def _raised(roads, elev, cov):
    net = network.build(roads)
    sm = samples.sample(net, layers.order(net))
    raw = ground.read(elev, sm)
    return sm, raw, ground.over_cuttings(net, sm, elev, raw, cov)


def _cutting(x, floor=lambda x: np.full(len(x), 3.0), bank=10.0):
    """bank, and 8 m to either side of y = 0 the floor along the tunnel."""
    return lambda xy: np.where(np.abs(xy[:, 1]) < 8.0, np.minimum(floor(xy[:, 0] - x), 60.0), bank)


def test_a_street_over_a_subway_in_its_open_cutting_has_the_ground_beside_it():
    # (Vienna's Kennedybruecke over the U4: 90 m covered, its open ends on the floor the elevation reads, 5.4 m under the square)
    elev = _cutting(0.0)
    sm, raw, got = _raised([_street(0.0)], elev, _covered({HOME: [_tunnel(-45, 45)]}, elev)[0])
    assert raw.min() == 3.0 and np.allclose(got, 10.0)
    assert np.array_equal(ground.over_cuttings(network.build([_street(0.0)]), sm, elev, raw), raw)      # (none known of: as read)


def test_a_road_in_a_cutting_over_a_subway_that_climbs_out_keeps_its_ground():
    # (Porte Maillot's 35f45a70: the road's own trench reads 32.5 m, line 1 under it comes out at 38.0 m, as high as the bank)
    elev = _cutting(0.0, lambda x: 3.0 + np.clip(np.abs(x) - 20.0, 0.0, None) * 0.28)
    _sm, raw, got = _raised([_street(0.0)], elev, _covered({HOME: [_tunnel(-45, 45)]}, elev)[0])
    assert raw.min() == 3.0 and np.array_equal(got, raw)


def test_a_road_over_a_subway_whose_way_out_is_higher_than_the_bank_keeps_its_ground():
    # (Suedtiroler Platz's 2cafff02: 194.3 m, the U1's ground 199.3 m where it is nearest and 199.4 m at its way out, 198.3 m beside it)
    elev = lambda xy: np.where(np.abs(xy[:, 1]) < 1.0, 11.0, np.where(np.abs(xy[:, 1]) < 8.0, 6.0, 10.0))
    _sm, raw, got = _raised([_street(0.0)], elev, _covered({HOME: [_tunnel(-45, 45)]}, elev)[0])
    assert raw.min() == 6.0 and np.array_equal(got, raw)


def test_a_road_only_beside_a_subway_keeps_its_ground():
    elev = _cutting(0.0)
    beside = Member("beside", np.array([[x, 14.0] for x in range(-40, 41, 4)], np.float64), "ground", "secondary", 50, 0.0, 4.0, None, None, lane=4.0)
    low = lambda xy: np.where(np.abs(xy[:, 1] - 14.0) < 1.0, 5.0, elev(xy))
    _sm, raw, got = _raised([beside], low, _covered({HOME: [_tunnel(-45, 45)]}, low)[0])
    assert np.array_equal(got, raw)


def test_a_tunnels_end_in_a_cell_without_it_is_not_known_to_be_open():
    x = EDGE - 30.0
    elev, line = _cutting(x), _tunnel(x - 2000.0, x + 60.0)
    whole = {c: [line] for c in (HOME, EAST, HOME._replace(x=HOME.x - 1), HOME._replace(x=HOME.x - 2))}
    _sm, raw, got = _raised([_street(x)], elev, _covered(whole, elev)[0])
    assert np.allclose(got, 10.0)
    _sm, raw, got = _raised([_street(x)], elev, _covered({HOME: [line]}, elev)[0])
    assert raw.min() == 3.0 and np.array_equal(got, raw)


def test_a_road_has_one_ground_whichever_cell_or_order_asks():
    # (the two cells' copies of the tunnel reach 150 m past the edge between them, as a map cell's may, neither to its open ends in
    # the other: each point is read from its own cell's)
    line = _tunnel(EDGE - 400.0, EDGE + 400.0)
    cut = lambda a, b: (*line[:3], np.array([[x, 0.0] for x in np.unique(np.clip(line[3][:, 0], EDGE + a, EDGE + b))]))
    other = _tunnel(EDGE - 40.0, EDGE + 40.0, 16.0)
    cells = {HOME: [cut(-400.0, 150.0), other], EAST: [other, cut(-150.0, 400.0)]}
    elev = lambda xy: np.where(np.abs(xy[:, 1]) < 8.0, 3.0 + 0.001 * (xy[:, 0] - EDGE), 10.0 + 0.003 * xy[:, 0])
    roads = {k: _street(EDGE + x, k) for k, x in (("west", -60.0), ("at", -1.0), ("over", 6.0), ("east", 70.0))}
    got = {}
    for asks in ((("west", "at", "over", "east"),), (("east", "over"), ("at", "west")), (("at",), ("over",), ("east",), ("west",))):
        cov, asked = _covered(cells, elev)
        for names in asks:
            sm, raw, z = _raised([roads[n] for n in names], elev, cov)
            assert (z > raw + 5.0).any()
            for p in range(len(sm.h)):
                sl = sm.of(p)
                name = next(n for n in names if abs(roads[n].line[0][0] - sm.xy[sl][0, 0]) < 1e-6)
                got.setdefault(name, []).append((sm.xy[sl].tobytes(), z[sl].tobytes()))
        assert len(asked) == len(set(asked))
    assert all(len(v) == 3 and len(set(v)) == 1 for v in got.values()), {k: len(set(v)) for k, v in got.items()}
