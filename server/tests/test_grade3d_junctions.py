"""grade3d.junctions: which stretch of each road an intersection holds, and the heights where it hands a road over (#791)."""
import numpy as np

import linenet
from gradeshapes import Member, TRAIN_HALF_M
from grade3d import curves, ground, junctions, laws, layers, network, problem, samples


def _line(x0, y0, x1, y1, step=10.0):
    n = max(2, int(round(np.hypot(x1 - x0, y1 - y0) / step)) + 1)
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


def _m(key, line, kind="ground", cls="secondary", level=0.0):
    return Member(key, np.asarray(line, np.float64), kind, "rail" if kind.startswith("rail") else cls, None, level,
                  4.0, None, None, node_xy=None, lane=TRAIN_HALF_M if kind.startswith("rail") else 4.0)


def setup_function(_f):
    linenet.reset()


def _hills(xy):
    return 10.0 + 1.5 * np.sin(xy[:, 0] / 90.0) + 1.2 * np.cos(xy[:, 1] / 70.0)


def _solve(ms, elev=_hills):
    net = network.build(ms)
    lay = layers.order(net)
    sm = samples.sample(net, lay)
    g = ground.smooth(sm, ground.read(elev, sm))
    pr = problem.pose(net, sm, laws.lay(net, sm, g, None, ground.over_tunnels(net, sm, elev, g)))
    js = junctions.Junctions(net, sm, pr)
    assert js.shape(np.ones(len(sm), bool), lambda _at: True)
    z = js.place()
    assert not js.failed, js.failed
    assert np.isfinite(z).all()
    return net, sm, pr, js, z


def _of(net, sm, key):
    return sm.of(net.at[[str(m.key) for m in net.members].index(key)][0])


def _bridge(x, tag):
    """A road over the line y = 0 at x, on a bridge 60 m long."""
    return [_m("s" + tag, _line(x, -400, x, -30)), _m("deck" + tag, _line(x, -30, x, 30), "deck", level=1.0),
            _m("n" + tag, _line(x, 30, x, 400))]


def _cleared(net, sm, pr, z):
    ge = [c for c in pr.couplings if c[4] == "ge"]
    assert ge
    off = np.asarray(sm.off)
    for pu, iu, pl, il, _k, need, *_r in ge:
        assert z[off[pu] + iu] - z[off[pl] + il] >= need - 1e-5


def test_a_street_under_a_bridge_is_in_the_intersection_for_its_segment_there_alone():
    # (the user, 2026-12-24: "if a road is ground level, only road segment under the bridge or over a tunnel are part of the
    # intersection")
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0))] + _bridge(0.0, "a"))
    p = net.at[[str(m.key) for m in net.members].index("street")][0]
    (_first, a, b), = [c for c in js.cores if c[0] == p]
    x = sm.xy[sm.of(p)][:, 0]
    assert js.seg[[c[0] for c in js.cores].index(p)]
    assert abs(x[a]) < 15.0 and abs(x[b]) < 15.0, (x[a], x[b])
    _cleared(net, sm, pr, z)
    # (the street keeps its ground, the bridge makes the room)
    under = np.abs(x) < 6.0
    assert (z[_of(net, sm, "street")][under] >= _hills(sm.xy[sm.of(p)])[under] - 3.0 * curves.FIT_TOL_M).all()


def test_two_bridges_over_one_street_are_two_intersections_however_near():
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0))] + _bridge(-30.0, "a") + _bridge(30.0, "b"))
    of = {k: {int(js.of[q]) for q, (p, _a, _b) in enumerate(js.cores) if p == net.at[[str(m.key) for m in net.members].index(k)][0]}
          for k in ("decka", "deckb", "street")}
    assert of["street"] == of["decka"] | of["deckb"] and not of["decka"] & of["deckb"], of
    _cleared(net, sm, pr, z)
    assert max(js.cuts) < 1e-6                              # (both sides of the cut between them at one height)


def test_a_bridge_far_down_the_road_does_not_change_the_intersection_under_this_one():
    # (M1 Ireland, #791: a road counted as at its ground or as an approach by a bridge 1.26 km on, so by how much of the map was
    # read)
    near = [_m("street", _line(-600, 0, 600, 0))] + _bridge(0.0, "a")
    far = [_m("street", _line(-600, 0, 600, 0)), _m("over", _line(600, 0, 700, 0), "deck", level=1.0),
           _m("on", _line(700, 0, 1300, 0)), _m("low", _line(650, -300, 650, 300))] + _bridge(0.0, "a")
    got = []
    for ms in (near, far):
        net, sm, pr, js, z = _solve(ms)
        k = _of(net, sm, "street")
        at = np.abs(sm.xy[k][:, 0]) < 200.0
        got.append((sm.xy[k][at, 0], z[k][at], z[_of(net, sm, "decka")]))
    assert np.allclose(got[0][0], got[1][0])
    # (the street is cut at another place on that side, so its curve has other breakpoints: the same to a curve's tolerance)
    assert max(np.abs(got[0][k] - got[1][k]).max() for k in (1, 2)) < curves.FIT_TOL_M


def test_a_street_s_junction_beside_a_bridge_is_not_the_bridge_s():
    # (a side street 25 m from the bridge: its junction and the bridge's are two, the street between them held at the cut)
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0)), _m("side", _line(29, 0, 29, 300))] + _bridge(0.0, "a"))
    at = {k: net.at[[str(m.key) for m in net.members].index(k)][0] for k in ("side", "decka")}
    of = {k: {int(js.of[q]) for q, (p, _a, _b) in enumerate(js.cores) if p == v} for k, v in at.items()}
    assert not of["side"] & of["decka"], of
    _cleared(net, sm, pr, z)
    assert max(js.cuts) < 1e-6


def test_a_street_over_a_tunnel_is_in_the_tunnel_s_intersection_for_its_segment_alone():
    net, sm, pr, js, z = _solve([_m("w", _line(-600, 0, -150, 0)), _m("tube", _line(-150, 0, 150, 0), "tunnel", level=-1.0),
                                 _m("e", _line(150, 0, 600, 0)), _m("street", _line(0, -300, 0, 300), cls="residential")])
    p = net.at[[str(m.key) for m in net.members].index("street")][0]
    (_first, a, b), = [c for c in js.cores if c[0] == p]
    y = sm.xy[sm.of(p)][:, 1]
    assert abs(y[a]) < 15.0 and abs(y[b]) < 15.0
    _cleared(net, sm, pr, z)


def test_a_road_that_passes_under_itself_and_then_over_is_lifted_once():
    # (each time round, its bridge stood higher over its own approach, for ever: the walk never ended)
    turn = np.linspace(-0.5 * np.pi, np.pi, 40)
    loop = np.c_[60.0 + 60.0 * np.cos(turn), 60.0 + 60.0 * np.sin(turn)]
    ms = [_m("in", np.r_[_line(-300, 0, 50, 0), loop, _line(0, 50, 0, 30)]),
          _m("deck", _line(0, 30, 0, -30), "deck", level=1.0), _m("out", _line(0, -30, 0, -300))]
    net = network.build(ms)
    sm = samples.sample(net, layers.order(net))
    g = ground.smooth(sm, ground.read(_hills, sm))
    pr = problem.pose(net, sm, laws.lay(net, sm, g, None, ground.over_tunnels(net, sm, _hills, g)))
    assert any(c[4] == "ge" and c[0] == c[2] for c in pr.couplings), "the road clears itself"
    far = np.hypot(*sm.xy.T) > 280.0
    assert pr.off.any() and not pr.off[far].any()