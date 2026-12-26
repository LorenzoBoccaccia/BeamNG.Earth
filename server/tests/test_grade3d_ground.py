"""grade3d.ground: the elevation at every sample in one call, holes filled along the path, each path smoothed with its
ends kept."""
import numpy as np

import linenet
from gradeshapes import Member
from grade3d import ground, layers, network, samples


def _m(key, line):
    return Member(key, np.asarray(line, np.float64), "ground", "secondary", 50, 0.0, 4.0, None, None, lane=4.0)


def setup_function(_f):
    linenet.reset()


def _sm():
    net = network.build([_m("a", [[0, 0], [400, 0]]), _m("b", [[0, 100], [400, 100]])])
    return samples.sample(net)


def test_one_call_and_holes_filled():
    sm = _sm()
    calls = []

    def elev(xy):
        calls.append(len(xy))
        z = xy[:, 0] * 0.05
        z[(xy[:, 0] > 100) & (xy[:, 0] < 120)] = np.nan
        return z
    raw = ground.read(elev, sm)
    assert calls == [len(sm)] and np.isfinite(raw).all()
    assert np.allclose(raw, sm.xy[:, 0] * 0.05, atol=1e-9)


def test_a_spike_is_taken_out_and_the_ends_kept():
    sm = _sm()
    raw = ground.read(lambda xy: np.where(np.abs(xy[:, 0] - 200) < 3, 30.0, xy[:, 0] * 0.02), sm)
    g = ground.smooth(sm, raw)
    want = sm.xy[:, 0] * 0.02
    assert np.abs(g - want).max() < 0.2           # (the 30 m spike, a car on the DEM, gone)
    for p in range(2):
        sl = sm.of(p)
        assert abs(g[sl][0] - raw[sl][0]) < 1e-9 and abs(g[sl][-1] - raw[sl][-1]) < 1e-9


def _over(roads, elev):
    """(net, sm, the ground read, over_cuttings') of the roads over a tunnel 12 m wide along y = 0, 160 m long."""
    tube = _m("tube", [[x, 0] for x in range(-80, 81, 4)])._replace(kind="tunnel", level=-1.0, half=6.0, under=True)
    net = network.build([tube] + roads)
    sm = samples.sample(net, layers.order(net))
    raw = ground.read(elev, sm)
    return net, sm, raw, ground.over_cuttings(net, sm, elev, raw)


def _on(net, sm, key):
    return np.array([str(m.key) == key for m in net.members])[sm.member]


def _pit(xy):
    """10 m, and the tunnel's cutting read down to its floor at 3 m."""
    return np.where(np.abs(xy[:, 1]) < 8, 3.0, 10.0)


def _across(key, x, a=-60, b=60):
    return _m(key, [[x, y] for y in range(a, b + 1, 4)])


def test_a_street_over_a_tunnels_cutting_has_the_ground_beside_it():
    # (#957: the streets over Vienna's S1 at Rautenweg were held to the motorway's own floor)
    net, sm, raw, got = _over([_across("street", 0)], _pit)
    on = _on(net, sm, "street")
    assert raw[on].min() == 3.0 and np.allclose(got[on], 10.0)
    assert np.array_equal(got[~on], raw[~on])


def test_a_street_ending_over_the_cutting_goes_on_at_the_street_it_joins():
    net, sm, raw, got = _over([_across("street", 0), _m("end", [[0, 4], [20, 0], [40, -30], [40, -60]])], _pit)
    on = _on(net, sm, "end")
    assert raw[on].min() == 3.0 and np.allclose(got[on], 10.0)


def test_a_street_on_a_slope_over_a_tunnel_keeps_its_ground():
    # (Goeschenen: a hillside climbing 1 in 2 across the tunnel; the line between the two sides moved its streets up to 12.5 m)
    net, sm, raw, got = _over([_across("street", 0), _m("along", [[-70, 5], [70, 5]])], lambda xy: 0.5 * xy[:, 1] + 0.01 * np.maximum(xy[:, 1], 0) ** 2)
    assert np.allclose(got, raw, atol=1e-9)


def test_an_approach_in_the_cutting_keeps_its_ground():
    # (Porte Maillot's trunk 71e37f88, open between two tunnels of its own and over another: its ground is the cutting)
    trunk = [_m("w", [[-60, 40], [-30, 4]])._replace(kind="tunnel", level=-1.0), _m("open", [[-30, 4], [30, 4]]),
             _m("e", [[30, 4], [60, 40]])._replace(kind="tunnel", level=-1.0)]
    net, sm, raw, got = _over(trunk, _pit)
    assert np.array_equal(got, raw)


def test_a_ramp_from_a_road_in_the_cutting_keeps_its_ground():
    # (Porte Maillot's ramp 0b436258 leaves the trunk in the cutting and climbs out: the ground it is read at is its own)
    ramp = [_m("trunk", [[-80, 7], [-40, 7], [0, 7], [80, 7]]), _m("ramp", [[-40, 7], [0, 4], [30, 7], [60, 30], [60, 60]])]
    net, sm, raw, got = _over(ramp, _pit)
    assert raw[_on(net, sm, "ramp")].max() == 10.0 and np.array_equal(got, raw)


def test_a_street_over_two_tunnels_has_the_higher_of_their_banks():
    # (Porte Maillot's 0415c1f3: beside one of the tunnels under it lies the next one's open cutting, beside the other the street)
    other = _m("other", [[k, k + 1] for k in range(-45, 46, 6)])._replace(kind="tunnel", level=-1.0, half=6.0, under=True)
    net, sm, raw, got = _over([_across("street", 0), other], lambda xy: np.where(np.hypot(xy[:, 0] - 16, xy[:, 1] + 16) < 7, 5.0, _pit(xy)))
    on = _on(net, sm, "street")
    assert raw[on].min() == 3.0 and np.allclose(got[on], 10.0)
