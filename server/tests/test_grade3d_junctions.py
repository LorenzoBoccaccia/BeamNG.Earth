"""grade3d.junctions: which stretch of each road an intersection holds, and the heights where it hands a road over (#791)."""
from types import SimpleNamespace

import numpy as np

import linenet
from gradeshapes import Member, TRAIN_HALF_M
from grade3d import curves, ground, junctions, laws, layers, network, plan, problem, samples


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
    plan.laws(net, sm, pr)                                  # (as region poses it: the room's couplings after the map's)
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


def _path(net, key):
    return net.at[[str(m.key) for m in net.members].index(key)][0]


def _holds(js, p):
    """The junctions path p has a stretch in."""
    return {int(js.of[q]) for q, (r, _a, _b) in enumerate(js.cores) if r == p}


def test_a_street_under_a_bridge_is_solved_by_itself_and_the_bridge_clears_it():
    # (the user, 2026-12-24: "if a road is ground level, only road segment under the bridge or over a tunnel are part of the
    # intersection". It is never lowered for the bridge, AGENTS.md 3: its heights are those it has without one)
    street = _m("street", _line(-600, 0, 600, 0))
    net, sm, pr, js, z = _solve([street] + _bridge(0.0, "a"))
    assert not _holds(js, _path(net, "street"))
    _cleared(net, sm, pr, z)
    alone, sm1, _pr, _js, z1 = _solve([street, _m("far", _line(-600, 900, 600, 900)), _m("cross", _line(0, 800, 0, 1000))])
    k, k1 = sm.of(_path(net, "street")), sm1.of(_path(alone, "street"))
    assert np.abs(z[k] - np.interp(sm.xy[k][:, 0], sm1.xy[k1][:, 0], z1[k1])).max() < curves.FIT_TOL_M


def test_two_bridges_over_one_street_are_not_one_intersection_however_near():
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0))] + _bridge(-30.0, "a") + _bridge(30.0, "b"))
    assert not _holds(js, _path(net, "decka")) & _holds(js, _path(net, "deckb"))
    _cleared(net, sm, pr, z)


def test_a_ramp_off_a_street_that_goes_on_over_it_is_one_intersection_with_it():
    # (the road goes on to its end as the junction's own: the clearance is one of the junction's program)
    turn = np.linspace(np.pi, -0.5 * np.pi, 40)
    loop = np.c_[200.0 + 80.0 * np.cos(turn), 90.0 + 80.0 * np.sin(turn)]
    ms = [_m("street", _line(-600, 0, 600, 0)), _m("ramp", np.r_[[[60.0, 0.0]], loop[:1], loop[1:30]]),
          _m("deck", np.r_[loop[29:30], [[200.0, 30.0], [200.0, -40.0]]], "deck", level=1.0), _m("down", _line(200, -40, 200, -500))]
    net, sm, pr, js, z = _solve(ms)
    u, v = js.over[pr.first].T
    assert len(u) and (js.node[u] == js.node[v]).any()
    _cleared(net, sm, pr, z)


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


def test_a_street_s_junction_under_a_bridge_is_not_the_bridge_s():
    # (Yan'an: carriageways side by side for km under an elevated road tied every bridge over them)
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0)), _m("side", _line(2, 0, 300, 90))] + _bridge(0.0, "a"))
    assert _holds(js, _path(net, "side")) and not _holds(js, _path(net, "side")) & _holds(js, _path(net, "decka"))
    _cleared(net, sm, pr, z)


def test_a_street_over_a_tunnel_is_in_the_tunnel_s_intersection_for_its_segment_alone():
    net, sm, pr, js, z = _solve([_m("w", _line(-600, 0, -150, 0)), _m("tube", _line(-150, 0, 150, 0), "tunnel", level=-1.0),
                                 _m("e", _line(150, 0, 600, 0)), _m("street", _line(0, -300, 0, 300), cls="residential")])
    p = _path(net, "street")
    (_first, a, b), = [c for c in js.cores if c[0] == p]
    y = sm.xy[sm.of(p)][:, 1]
    assert abs(y[a]) < 15.0 and abs(y[b]) < 15.0
    _cleared(net, sm, pr, z)


def test_the_room_s_couplings_come_after_the_clearances_solved_first():
    # (plan.laws poses the room's after the problem's own, whose first clearances are counted by place)
    net, sm, pr, _js, _z = _solve([_m("street", _line(-600, 0, 600, 0)), _m("side", _line(2, 0, 300, 90))] + _bridge(0.0, "a"))
    pr.couplings.append((_path(net, "street"), 0, _path(net, "side"), 5, "within", 1.0))
    pr.why.append(("room", (0, 1)))
    js = junctions.Junctions(net, sm, pr)
    assert len(js.first) == len(pr.couplings) and js.first.sum() == pr.first.sum() > 0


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
    off = problem.off_ground(sm, pr.chains, pr.couplings, np.zeros(len(pr.couplings), bool))
    assert off.any() and not off[far].any()
    _net, _sm, _pr, _js, z = _solve(ms)
    _cleared(net, sm, pr, z)


def test_a_junction_takes_in_the_link_that_does_not_meet_its_middle_alone(monkeypatch):
    # (Dallas: one street with no room took all 47 bridge links of its junction in with it)
    street, bridge = (junctions.Link(0, 0, 9, 5, 0, 1) for _ in range(2))
    bridge.deck = True
    js = junctions.Junctions.__new__(junctions.Junctions)
    prog = SimpleNamespace(chains=[0, 1])
    batch = SimpleNamespace(progs=[prog], shapes=[(np.zeros(1), [], {})], coffs=[{}], joins=[None],
                            chains=[dict(ends=(None, street)), dict(ends=(bridge, None))])
    monkeypatch.setattr(js, "_middles", lambda _links: None, raising=False)
    monkeypatch.setattr(js, "_core", lambda *_a: None, raising=False)
    result = SimpleNamespace(status="Infeasible", ray=np.array([2.0, 1.0]), groups=[("middle", 0, "tangent", 1), ("clear", 3)])
    monkeypatch.setattr(js, "_fit", lambda *_a: (result, None, []), raising=False)
    assert js._short(batch, 0) == [street]


def test_a_street_segment_held_at_both_ends_has_the_curve_between_them_for_its_ground():
    # (one piece between two held heights and grades is that curve: its ground's own fit, 0.24 m above it at Yan'an, was a
    # floor it could not reach, no answer)
    net, _sm, pr, _js, _z = _solve([_m("street", _line(-600, 0, 600, 0))] + _bridge(0.0, "a"), lambda xy: 10 + np.exp(-(xy[:, 0] / 25) ** 2))
    whole = pr.chains[_path(net, "street")]
    i, j = (int(np.abs(np.asarray(whole["xy"])[:, 0] - x).argmin()) for x in (-30.0, 30.0))
    ends = [(0.0, 0, (10.2, 0.0)), (float(whole["s"][j] - whole["s"][i]), 1, (10.4, 0.01))]
    ch = dict(problem.part(whole, i, j), line=None, segment=True, held=ends)
    problem.shape([ch])
    for s, _end, at in ends:
        assert np.allclose([float((curves.basis(ch["curve"], [s], d) @ ch["tau"])[0]) for d in (0, 1)], at, atol=1e-6)
    free = dict(problem.part(whole, i, j), line=None)
    problem.shape([free])
    assert not np.allclose(free["tau"], ch["tau"], atol=0.1)
