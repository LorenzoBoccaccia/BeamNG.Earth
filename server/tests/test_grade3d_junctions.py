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


def _posed(ms, elev=_hills):
    net = network.build(ms)
    lay = layers.order(net)
    sm = samples.sample(net, lay)
    g = ground.smooth(sm, ground.read(elev, sm))
    pr = problem.pose(net, sm, laws.lay(net, sm, g, None, ground.over_tunnels(net, sm, elev, g)))
    plan.laws(net, sm, pr)                                  # (as region poses it: the room's couplings after the map's)
    return net, sm, pr, junctions.Junctions(net, sm, pr)


def _solve(ms, elev=_hills):
    net, sm, pr, js = _posed(ms, elev)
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


def _stretches(js, sm, p):
    """[(junction, the first and the last place)] of path p's cores."""
    xy = sm.xy[sm.of(p)]
    return [(int(js.of[q]), xy[a], xy[b]) for q, (r, a, b) in enumerate(js.cores) if r == p]


def _holds(js, p):
    """The junctions path p has a stretch in."""
    return {int(js.of[q]) for q, (r, _a, _b) in enumerate(js.cores) if r == p}


def test_a_street_s_segment_under_a_bridge_is_in_the_bridge_s_junction_one_piece_and_the_rest_a_connection():
    # (the user, 2026-12-24: "if a road is ground level, only road segment under the bridge or over a tunnel are part of the
    # intersection"; "wouldn't that road under the bridge be one single bezier")
    street = _m("street", _line(-600, 0, 600, 0))
    net, sm, pr, js, z = _solve([street] + _bridge(0.0, "a"))
    p = _path(net, "street")
    (j, a, b), = _stretches(js, sm, p)
    assert {j} == _holds(js, _path(net, "decka")) and -15.0 < a[0] < -5.0 and 5.0 < b[0] < 15.0
    ch = pr.chains[p]
    x = np.asarray(ch["xy"])[:, 0]
    under = np.asarray(ch["s"])[ch["bridged"]]
    assert len(under) >= 3 and not ((ch["curve"].knots > under[0] + 1e-6) & (ch["curve"].knots < under[-1] - 1e-6)).any()
    _cleared(net, sm, pr, z)
    # (it is never lowered for the bridge, AGENTS.md 3, and past the segment's connections it is as with no bridge)
    alone, sm1, _pr, _js, z1 = _solve([street, _m("far", _line(-600, 900, 600, 900)), _m("cross", _line(0, 800, 0, 1000))])
    off = z[sm.of(p)] - np.interp(x, sm1.xy[sm1.of(_path(alone, "street"))][:, 0], z1[sm1.of(_path(alone, "street"))])
    assert off[ch["bridged"]].min() > -0.1 and np.abs(off[np.abs(x) > 400.0]).max() < 2 * curves.FIT_TOL_M


def test_a_long_tunnel_is_cut_between_the_streets_over_it():
    # (Yan'an: four tunnels of 2.8 to 5.3 km, 540 to 1,049 m of each with nothing over it, were each one piece)
    street = lambda k, x: _m(k, _line(x, -300, x, 300), cls="residential")
    net, sm, pr, js, z = _solve([_m("w", _line(-900, 0, -600, 0)), _m("tube", _line(-600, 0, 600, 0), "tunnel", level=-1.0),
                                 _m("e", _line(600, 0, 900, 0)), street("one", -350.0), street("two", 350.0)])
    one, two = _holds(js, _path(net, "one")), _holds(js, _path(net, "two"))
    assert len(one) == len(two) == 1 and one != two and one | two <= _holds(js, _path(net, "tube"))
    _cleared(net, sm, pr, z)
    # (its entrances where the map and the ground put them, invariant 1)
    k = sm.of(_path(net, "tube"))
    for x in (-600.0, 600.0):
        i = int(np.abs(sm.xy[k][:, 0] - x).argmin())
        assert abs(z[k][i] - _hills(sm.xy[k][i:i + 1])[0]) < 0.5


def _beside(a, b):
    """Two bridges 9 m apart over the street y = 0, each with a ramp at its level at the two places along it."""
    ms = [_m("street", _line(-600, 0, 600, 0))]
    for k, x, way, at in (("a", 0.0, -1.0, a), ("b", 9.0, 1.0, b)):
        ms += [_m("s" + k, _line(x, -600, x, -200)), _m("deck" + k, _line(x, -200, x, 200), "deck", level=1.0), _m("n" + k, _line(x, 200, x, 600))]
        ms += [_m("%s%d" % (k, n), _line(x, y, x + way * 60.0, y), "deck", level=1.0) for n, y in enumerate(at)]
    return ms


def test_bridges_over_one_place_of_a_street_are_tied_there_where_one_is_a_junction_s():
    # (Yan'an: the two carriageways overhead cut at different places, the street between was in both junctions)
    net, sm, _pr, js = _posed(_beside((-20.0, 20.0), (-180.0, 100.0)))
    at = [(y0[1], y1[1]) for _j, y0, y1 in _stretches(js, sm, _path(net, "deckb"))]
    assert any(y0 <= 0.0 <= y1 for y0, y1 in at), at
    assert _holds(js, _path(net, "a0")) & _holds(js, _path(net, "deckb"))


def test_a_street_under_two_junctions_bridges_makes_them_one():
    # (neither bridge clears a height the other's junction can change; a's middle is north of the street, b's south of it)
    net, _sm, _pr, js = _posed(_beside((-60.0, 100.0), (-100.0, 60.0)))
    south, north = _holds(js, _path(net, "a0")), _holds(js, _path(net, "b1"))
    assert south == north and south <= _holds(js, _path(net, "street"))
    assert not south & (_holds(js, _path(net, "a1")) | _holds(js, _path(net, "b0")))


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
    u, v = js.over[pr.under].T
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


def test_a_street_s_junction_under_a_bridge_is_the_bridge_s_and_not_the_next_bridge_s():
    # (a side street joins it under the first bridge: solved together. The next bridge, 300 m on, has the street's segment there)
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0)), _m("side", _line(2, 0, 300, 90))] + _bridge(0.0, "a") + _bridge(320.0, "b"))
    first, second = _holds(js, _path(net, "decka")), _holds(js, _path(net, "deckb"))
    assert _holds(js, _path(net, "side")) >= first and not first & second and first | second <= _holds(js, _path(net, "street"))
    _cleared(net, sm, pr, z)


def test_a_street_over_a_tunnel_is_in_the_tunnel_s_intersection_for_its_segment_alone():
    net, sm, pr, js, z = _solve([_m("w", _line(-600, 0, -150, 0)), _m("tube", _line(-150, 0, 150, 0), "tunnel", level=-1.0),
                                 _m("e", _line(150, 0, 600, 0)), _m("street", _line(0, -300, 0, 300), cls="residential")])
    p = _path(net, "street")
    (_first, a, b), = [c for c in js.cores if c[0] == p]
    y = sm.xy[sm.of(p)][:, 1]
    assert abs(y[a]) < 15.0 and abs(y[b]) < 15.0
    _cleared(net, sm, pr, z)


def test_the_room_s_couplings_come_after_the_clearances_over_the_streets():
    # (plan.laws poses the room's after the problem's own, whose clearances over the streets are counted by place)
    net, sm, pr, _js, _z = _solve([_m("street", _line(-600, 0, 600, 0)), _m("side", _line(2, 0, 300, 90))] + _bridge(0.0, "a"))
    pr.couplings.append((_path(net, "street"), 0, _path(net, "side"), 5, "within", 1.0))
    pr.why.append(("room", (0, 1)))
    js = junctions.Junctions(net, sm, pr)
    assert len(js.under) == len(pr.couplings) and js.under.sum() == pr.under.sum() > 0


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


def test_a_street_cut_on_a_bank_too_steep_for_it_is_held_there_within_its_laws():
    # (the M1 at Dundalk: a motorway cut 50 m from its segment under a railway, on the heightmap's 4 m bank there, was held to
    # the bank's 12 % and went 1.7 g past its drive limit)
    street = _m("street", _line(-600, 0, 600, 0), cls="motorway")
    bank = lambda xy: 10.0 + 2.0 * np.tanh((xy[:, 0] - 150.0) / 12.0)
    net, sm, pr, js, z = _solve([street] + _bridge(0.0, "a") + _bridge(300.0, "b"), bank)
    held = [ln for _i, lns in js.of_path.values() for ln in lns if ln.held]
    assert any(abs(sm.xy[int(js.off[ln.path]) + ln.k][0] - 150.0) < 20.0 for ln in held)
    assert not [q for q in js.past if q["g"] > 0.06], js.past
    _cleared(net, sm, pr, z)


def test_a_link_with_a_bridge_shorter_than_a_piece_of_curve_is_a_link_on_the_ground():
    # (the M1's railway at Dundalk: over 60 culverts of 1 to 6 m, each on the track's own path)
    def deck(length):
        a, b = 150.0 - length / 2.0, 150.0 + length / 2.0
        ms = [_m("w", _line(-600, 0, a, 0)), _m("culvert", _line(a, 0, b, 0), "deck", level=1.0), _m("e", _line(b, 0, 900, 0))]
        _net, _sm, _pr, js, _z = _solve(ms + _bridge(0.0, "a") + _bridge(300.0, "b"))
        return [ln.deck for _i, lns in js.of_path.values() for ln in lns
                if js.sm.xy[int(js.off[ln.path]) + ln.i][0] < 150.0 < js.sm.xy[int(js.off[ln.path]) + ln.j][0]]
    assert deck(4.0) == [False] and deck(40.0) == [True]
