"""grade3d.junctions: which stretch of each road an intersection holds, and the heights where it hands a road over (#791)."""
import numpy as np

import linenet
from gradeshapes import Member, TRAIN_HALF_M
from grade3d import curves, ground, junctions, laws, layers, network, outputs, problem, region, samples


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
    return net, sm, pr, junctions.Junctions(net, sm, pr)


def _solve(ms, elev=_hills):
    net, sm, pr, js = _posed(ms, elev)
    assert js.extent(np.ones(len(sm), bool)).all()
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


def test_two_bridges_over_one_place_of_a_street_are_one_intersection():
    # (Yan'an: the street under both carriageways; neither bridge clears a height the other's junction can change)
    net, _sm, _pr, js = _posed(_beside((-20.0, 20.0), (-180.0, 100.0)))
    both = _holds(js, _path(net, "decka")) & _holds(js, _path(net, "deckb")) & _holds(js, _path(net, "street"))
    assert len(both) == 1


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
    over = [c for c in pr.couplings if c[4] == "ge"]
    assert over and all(js.of[js.core[js._flat(c[0], c[1])]] == js.of[js.core[js._flat(c[2], c[3])]] for c in over)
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
    off = problem.starts(sm, pr.chains, pr.couplings, np.zeros(len(pr.couplings), bool))[0]
    assert off.any() and not off[far].any()
    _net, _sm, _pr, _js, z = _solve(ms)
    _cleared(net, sm, pr, z)


def _met(js, sm):
    """The most a connector's height and grade are off its junctions' at its ends, read off the heights either side."""
    dz, dq = [], []
    for ln in js.all:
        o, s = int(js.off[ln.path]), sm.s[sm.of(ln.path)]
        for q, end, i, way in ((ln.a, 1, ln.i, 1), (ln.b, 0, ln.j, -1)):
            z, grade, _lean = js.ends[q, end]
            dz.append(abs(js.z[o + i] - z))
            dq.append(abs((js.z[o + i + way] - js.z[o + i]) / (s[i + way] - s[i]) - grade))
    return max(dz), max(dq)


def _stack(gap):
    """A road on a deck from x = 0 to gap, over three levels at the one end and over one at the other."""
    ms = [_m("w", _line(-900, 0, -60, 0)), _m("up", _line(-60, 0, gap + 60, 0), "deck", level=3.0), _m("e", _line(gap + 60, 0, gap + 900, 0))]
    for k, x, level in (("one", 0.0, 1.0), ("two", 0.0, 2.0), ("low", gap, 1.0)):
        ms += [_m(k + "s", _line(x, -700, x, -60)), _m(k, _line(x, -60, x, 60), "deck", level=level), _m(k + "n", _line(x, 60, x, 700))]
    # (three roads at one place: the two under it cross there at an angle)
    ms[3:6] = [_m("ones", _line(-300, -700, -26, -60)), _m("one", _line(-26, -60, 26, 60), "deck", level=1.0), _m("onen", _line(26, 60, 300, 700))]
    return ms


def test_a_deck_between_two_heights_is_one_junction_only_where_it_has_no_room_to_climb():
    # (the user: "level 4 on one side level 1 in the other side ... a large jump to join")
    for gap, apart in ((60.0, False), (600.0, True)):
        net, sm, pr, js, z = _solve(_stack(gap), lambda xy: np.full(len(xy), 10.0))
        a, b = _holds(js, _path(net, "two")), _holds(js, _path(net, "low"))
        assert (not a & b) == apart, gap
        _cleared(net, sm, pr, z)
        assert not [q for q in js.past if q["g"] > 0.02], js.past


def test_a_connector_starts_and_ends_at_its_junctions_heights_and_grades():
    # (the user: "there is no space for jumps anywhere")
    _net, sm, _pr, js, _z = _solve(_stack(600.0) + _bridge(-300.0, "a"))
    dz, dq = _met(js, sm)
    assert js.links and dz < 1e-9 and dq < 0.01, (dz, dq)


def test_a_short_stretch_of_ground_between_two_bridges_is_in_their_junction():
    # (the M1's railway: 13 to 74 m of ground between bridges, 300 to 800 m to come down and go up again)
    def track(gap):
        ms, x = [_m("t0", _line(-1500, 0, -20, 0), "rail")], 0.0
        for k in ("a", "b"):
            ms += [_m("b" + k, _line(x - 20, 0, x + 20, 0), "rail_deck", level=1.0), _m("low" + k, _line(x, -300, x, 300))]
            x += gap
        ms += [_m("t1", _line(20, 0, gap - 20, 0), "rail"), _m("t2", _line(gap + 20, 0, gap + 1500, 0), "rail")]
        net, _sm, _pr, js, _z = _solve(ms, lambda xy: np.full(len(xy), 10.0))
        return bool(_holds(js, _path(net, "lowa")) & _holds(js, _path(net, "lowb")))
    assert track(90.0) and not track(1600.0)


def test_what_is_asked_later_meets_what_was_solved():
    # (one junction and its connectors alone, then the rest, its heights and cross slopes given: the same world)
    ms = _stack(600.0) + _bridge(-300.0, "a")
    net, sm, pr, js, z = _solve(ms)
    want = np.abs(sm.xy[:, 0] - 600.0) < 80.0
    js1 = junctions.Junctions(net, sm, pr)
    ext = js1.extent(want)
    z1 = js1.place()
    assert ext[want].all() and not ext.all() and np.isfinite(z1[want]).all() and not js1.failed
    js2 = junctions.Junctions(net, sm, pr, z1, np.where(np.isfinite(z1), js1.lean, np.nan))
    js2.extent(np.ones(len(sm), bool))
    z2 = js2.place()
    got = np.where(np.isfinite(z1), z1, z2)
    assert not js2.failed and np.isfinite(got).all() and np.abs(got - z).max() < 0.05


def test_a_street_between_two_bridges_on_a_bank_too_steep_for_it_keeps_its_laws():
    # (the M1 at Dundalk: a motorway cut 50 m from its segment under a railway, on the heightmap's 4 m bank there, was held to
    # the bank's 12 % and went 1.7 g past its drive limit)
    street = _m("street", _line(-600, 0, 600, 0), cls="motorway")
    bank = lambda xy: 10.0 + 2.0 * np.tanh((xy[:, 0] - 150.0) / 12.0)
    net, sm, pr, js, z = _solve([street] + _bridge(0.0, "a") + _bridge(300.0, "b"), bank)
    assert not [q for q in js.past if q["g"] > 0.06], js.past
    _cleared(net, sm, pr, z)


def test_a_street_s_one_sample_solved_earlier_is_where_its_connector_starts():
    # (Tamar, Italy, the A61: a road's last sample in a junction is in no segment, so what was solved there was lost)
    ms = [_m("street", _line(-600, 0, 0, 0)), _m("on", _line(0, 0, 600, 0))] + _bridge(-400.0, "a") + _bridge(400.0, "b")
    ms += [_m("side", _line(0, 0, 0, 300)), _m("other", _line(0, 0, 0, -300))]
    net, sm, pr, js = _posed(ms)
    js.extent(np.abs(sm.xy[:, 0]) < 5.0)
    z = js.place()
    assert not js.failed
    part = region.Part({}, region._segments(outputs.profiles(net, sm, z)), 0.0, {}, ends=region._ends(net, sm, js))
    known = region._given(net, sm, [part])
    for (q, end), (h, grade, _lean) in js.ends.items():
        p, a, b = js.cores[q]
        v = int(js.off[p]) + (b if end else a)
        assert abs(known[0][v] - h) < 1e-9 and abs(known[2][v] - grade) < 1e-9
    later = junctions.Junctions(net, sm, pr, *known)
    later.extent(np.ones(len(sm), bool))
    z2 = later.place()
    assert not later.failed, later.failed
    assert np.isfinite(np.where(np.isfinite(known[0]), known[0], z2)).all()


def test_a_road_s_far_end_is_not_a_second_height_where_its_junction_leaves_it():
    # (Vienna, the S1 at Rautenweg: the motorway runs 530 m to a fork and on into a tunnel. Its one sample in the fork's
    # junction was kept at two heights, the fork's and its far end's; the tunnel, solved later, began at the far end's)
    ms = [_m("in", _line(-500, 0, 0, 0)), _m("on", _line(0, 0, 600, 0), "tunnel", level=-1.0), _m("ramp", _line(0, 0, 300, -400)),
          _m("out", _line(600, 0, 900, 0)), _m("over", _line(400, -300, 400, 300))]
    net, sm, pr, js = _posed(ms, lambda xy: 10.0 - 0.02 * np.minimum(xy[:, 0], 0.0))
    p = _path(net, "in")
    assert p == _path(net, "on")
    v = int(sm.off[p]) + int(np.abs(sm.xy[sm.of(p)][:, 0]).argmin())
    q = int(js.core[v])
    js.extent(np.arange(len(sm)) == v)
    z = js.place()
    assert not js.failed and {e for c, e in js.ends if c == q} == {int(sm.xy[v + 1][0] > 0.0)}
    part = region.Part({}, region._segments(outputs.profiles(net, sm, z)), 0.0, {}, ends=region._ends(net, sm, js))
    known = region._given(net, sm, [part])
    assert abs(known[0][v] - z[v]) < 1e-9, (known[0][v], z[v])
    later = junctions.Junctions(net, sm, pr, *known)
    later.extent(np.ones(len(sm), bool))
    got = later.place()
    assert not later.failed, later.failed
    got = np.where(np.isfinite(known[0]), known[0], got)[sm.of(p)]
    grade = np.abs(np.diff(got)) / np.diff(sm.s[sm.of(p)])
    assert (grade <= np.asarray(pr.chains[p]['glim']) + 1e-3).all(), (grade.max(), np.max(pr.chains[p]['glim']))


def test_a_connector_starts_where_the_heights_of_a_junction_solved_earlier_end():
    # (the M1's railway: more of the map read, its core was a sample longer than what was solved)
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0))] + _bridge(-300.0, "a") + _bridge(300.0, "b"))
    ln = next(ln for ln in js.all if ln.path == _path(net, "street"))
    o = int(js.off[ln.path])
    first = junctions.Junctions(net, sm, pr)
    first.extent((js.core >= 0) & (js.of[js.core] == js.of[ln.a]))
    given = first.place()
    assert np.isfinite(given[o + ln.i]) and np.isnan(given[o + ln.i + 1])
    given[o + ln.i] = np.nan
    later = junctions.Junctions(net, sm, pr, given)
    assert next(k for k in later.all if k.path == ln.path).i == ln.i - 1
    later.extent(np.ones(len(sm), bool))
    got = later.place()
    assert not later.failed and np.isfinite(np.where(np.isfinite(given), given, got)).all()
    assert abs(got[o + ln.i - 1] - z[o + ln.i - 1]) < 1e-6


def test_a_road_solved_through_a_place_it_is_cut_at_later_goes_on_from_there():
    # (Popoli, the A25: solved up to a cut's one sample and on past it, then asked before it: one sample has no grade of
    # its own, and the road before it had no end to start from, "a junction with no answer")
    ms = [_m("long", _line(0, 0, 4000, 0))] + _bridge(3500.0, "a")
    net, sm, pr, _js = _posed(ms)
    whole = junctions.Junctions(net, sm, pr)
    whole.extent(np.ones(len(sm), bool))
    z = whole.place()
    p = _path(net, "long")
    o, x = int(sm.off[p]), sm.xy[sm.of(p)][:, 0]
    i = int(np.abs(x - 1500.0).argmin())
    cuts, given = np.zeros(len(sm), bool), np.full(len(sm), np.nan)
    cuts[o + i] = cuts[o + int(np.abs(x - 700.0).argmin())] = True
    on = sm.of(p)
    given[on] = np.where(x >= x[i], z[on], np.nan)
    later = junctions.Junctions(net, sm, pr, given=given, cuts=cuts)
    later.extent(np.isin(np.arange(len(sm)), o + np.flatnonzero((x > 1000.0) & (x < x[i]))))
    got = later.place()
    assert not later.failed, later.failed
    s = sm.s[on]
    before, after = (got[o + i] - got[o + i - 1]) / (s[i] - s[i - 1]), (z[o + i + 1] - z[o + i]) / (s[i + 1] - s[i])
    assert abs(got[o + i] - z[o + i]) < 1e-6 and abs(before - after) < 5e-3, (got[o + i] - z[o + i], before, after)

def test_a_road_that_meets_nothing_is_cut_where_the_map_cuts_it():
    # (Compiegne: a railway with no crossing was solved to its far end, 17 km on)
    ms = [_m("long", _line(0, 0, 6000, 0), "rail"), _m("street", _line(3000, -300, 3000, 300))]
    ms[1:] = _bridge(3000.0, "a")
    def cuts(sm):
        out = np.zeros(len(sm), bool)
        for x in (1000.0, 2800.0, 4000.0, 5000.0):
            out[np.hypot(sm.xy[:, 0] - x, sm.xy[:, 1]).argmin()] = True
        return out
    net, sm, pr, _js = _posed(ms)
    whole = junctions.Junctions(net, sm, pr, cuts=cuts(sm))
    p = _path(net, "long")
    xs = [sm.xy[sm.of(p)][a, 0] for q, a, _b in whole.cores if q == p]
    assert len(xs) == 4 and not [x for x in xs if abs(x - 2800.0) < 50.0], xs         # (2,800: 200 m from the bridge)
    want = np.hypot(sm.xy[:, 0] - 1200.0, sm.xy[:, 1]) < 30.0
    ext = whole.extent(want)
    assert ext[want].all() and sm.xy[ext][:, 0].max() < 3700.0
    whole.extent(np.ones(len(sm), bool))
    z = whole.place()
    assert not whole.failed and np.isfinite(z).all()
    dz, dq = _met(whole, sm)
    assert dz < 1e-9 and dq < 0.01


def test_the_cuts_asked_for_stay_as_they_are():
    # (Goeschenen's motorway 6e35eb8b, #791: region poses a cell's junctions twice off one array of cuts. The first dropped the cuts
    # the intersection of its two carriageways had grown from, the second had neither, and 394 m of the road had no height)
    ms = [_m("one", _line(0, 0, 4000, 0), cls="motorway")] + _bridge(300.0, "a")
    ms.append(_m("two", np.r_[_line(1300, 300, 1540, 6), _line(1550, 6, 2500, 6), _line(2510, 10, 2800, 300)], cls="motorway"))
    ms.append(_m("side", _line(2800, 300, 2800, 600)))
    net, sm, pr, _js = _posed(ms)
    cuts = np.zeros(len(sm), bool)
    for x, y in ((1500.0, 0.0), (2400.0, 0.0), (1600.0, 6.0)):
        cuts[np.hypot(sm.xy[:, 0] - x, sm.xy[:, 1] - y).argmin()] = True
    asked = cuts.copy()
    first, again = (junctions.Junctions(net, sm, pr, cuts=cuts) for _ in range(2))
    on = [(a[0], b[0]) for _j, a, b in _stretches(first, sm, _path(net, "one"))]
    assert any(a <= 1600.0 <= b for a, b in on), on
    assert (cuts == asked).all() and again.cores == first.cores and (again.of == first.of).all()


def test_the_road_past_what_was_solved_is_asked_for_and_never_left_out_in_silence():
    # (Goeschenen's motorway again: the map read ended before the road's next intersection, the one before it was solved already, and
    # the 260 m between had no height and nothing said so)
    net, sm, pr, _js = _posed([_m("long", _line(0, 0, 1200, 0))] + _bridge(300.0, "a"))
    k = sm.of(_path(net, "long"))
    _js.extent(np.ones(len(sm), bool))
    z = _js.place()
    given = np.where((np.arange(len(sm)) >= k.start) & (np.arange(len(sm)) < k.stop) & (sm.xy[:, 0] > 400.0), np.nan, z)
    js = junctions.Junctions(net, sm, pr, given=given)
    want = np.isnan(given) & (sm.xy[:, 0] < 500.0)
    assert want.sum() > 10 and js.extent(want)[k][sm.xy[k, 0] > 400.0].all()         # (as far as the road read goes)
    js.place()
    assert [at for at, _why in js.failed if want[at].any()]

def test_a_road_is_solved_the_same_to_the_last_bit_however_far_its_path_goes_on():
    # (Perth's railway 779a461b, #791: solved before its neighbour cell or with it, the map read 619 m further, 17 mm apart)
    got = []
    for before in (0.0, 619.1731123256264, 1337.7):
        linenet.reset()
        ms = [_m("long", _line(0, 0, 7001.3, 0), "rail")] + _bridge(3000.0, "a")
        if before:
            ms.append(_m("before", _line(-before, 0, 0, 0), "rail"))
        net, sm, pr, _js = _posed(ms)
        k, x = sm.of(_path(net, "long")), sm.xy[:, 0]
        cuts = np.zeros(len(sm), bool)
        for at in (1000.0, 2000.0, 4000.0, 5000.0, 6000.0):
            cuts[np.hypot(x - at, sm.xy[:, 1]).argmin()] = True
        js = junctions.Junctions(net, sm, pr, cuts=cuts)
        js.extent((x > 2100.0) & (x < 4900.0) & (np.abs(sm.xy[:, 1]) < 1.0))
        z = js.place()
        assert not js.failed, js.failed
        on = np.isfinite(z[k]) & (x[k] > 1500.0) & (x[k] < 5500.0)
        assert on.sum() > 600
        got.append(z[k][on].tobytes())
    assert got[0] == got[1] == got[2]


def test_a_junction_leaves_the_next_one_s_cross_slope_alone():
    # (Castlegar's trunk 98eb5e61: the junction before wrote its cross slope over its connector's far end too, the next
    # one's first sample, -0.08 beside that junction's own +0.02: the lanes' edge 0.16 m off the side road's)
    ms = [_m("main", _line(-600, 0, 600, 0), cls="trunk")]
    ms += [_m("side%d" % k, _line(x, 0, x + 60, 300 * up)) for k, (x, up) in enumerate(((-150.0, 1), (0.0, -1), (150.0, 1)))]
    net, sm, pr, js, z = _solve(ms, lambda xy: 10.0 + 0.05 * xy[:, 1] + 1.5 * np.sin(xy[:, 0] / 60.0))
    p = _path(net, "main")
    ch, o = pr.chains[p], int(js.off[p])
    cores = [q for q, (r, _a, _b) in enumerate(js.cores) if r == p]
    assert len({int(js.of[q]) for q in cores}) == 3 and np.ptp(js.lean[sm.of(p)]) > 0.01
    # (each junction alone: what all of them together leave at its own samples)
    for q in cores:
        _p, a, b = js.cores[q]
        alone = junctions.Junctions(net, sm, pr)
        alone.extent(js.of[np.maximum(js.core, 0)] * (js.core >= 0) + -1 * (js.core < 0) == js.of[q])
        got = alone.place()
        assert not alone.failed and np.abs(got[o + a:o + b + 1] - z[o + a:o + b + 1]).max() < 1e-6
        assert np.abs(alone.lean[o + a:o + b + 1] - js.lean[o + a:o + b + 1]).max() < 1e-6
    ease = np.asarray(ch["ease"])[:-1] * np.diff(ch["s"])
    assert (np.abs(np.diff(js.lean[sm.of(p)])) <= ease + 1e-3).all()


def test_a_road_s_cross_slope_eases_where_one_part_of_it_ends_and_the_next_has_its_own_bank():
    # (the M1, #791: only what the solve added to a road's own bank was eased, and that stopped dead with the part: from 0.5 % to
    # 6.8 % in 4 m, a wheel's step of 0.12 m; Boston's slip road from level to 8 %)
    turn = np.linspace(0.0, 1.2, 40)
    bend = np.c_[240.0 * np.sin(turn), 240.0 - 240.0 * np.cos(turn)]
    net, sm, pr, js, _z = _solve([_m("in", _line(-300, 0, 0, 0), cls="residential"), _m("bend", bend, cls="motorway")] + _bridge(-150.0, "a"))
    p = _path(net, "bend")
    assert p == _path(net, "in")
    ch, lean = pr.chains[p], js.lean[sm.of(p)]
    most = np.asarray(ch["ease"])[:-1] * np.diff(ch["s"])
    assert (np.abs(np.diff(ch["bank0"])) > 2.0 * most).any() and np.abs(lean).max() > 0.05
    assert (np.abs(np.diff(lean)) <= most + 1e-6).all()


def test_a_road_that_goes_on_from_another_s_last_point_has_its_cross_slope():
    # (Porte Maillot's 14fa10e8, from the end of 0de1ee05: 5.8 % across the one, 0 the other, a 0.16 m step under a wheel)
    # (all three end there: of a road that goes on past the place it is the other that has the cross slope)
    ms = [_m("fast", _line(-400, -90, 0, 0), cls="trunk"), _m("slow", _line(0, 0, 200, 346), cls="tertiary"),
          _m("side", _line(0, 0, 200, -346), cls="residential")]
    net, sm, pr, js, z = _solve(ms, lambda xy: 10.0 + 0.05 * xy[:, 1] + 1.5 * np.sin(xy[:, 0] / 60.0))
    assert len({_path(net, k) for k in ("fast", "slow", "side")}) == 3
    fast, slow = _path(net, "fast"), _path(net, "slow")
    last = len(sm.xy[sm.of(fast)]) - 1
    (row,) = [c for c in pr.couplings if c[4] == "on" and c[0] == slow and c[2] == fast and c[3] + c[6] == last]
    cos, sin = row[7]
    assert abs(np.hypot(cos, sin) - 1.0) < 1e-9
    a, b = js._flat(row[0], row[1]), js._flat(fast, last)
    s = sm.s[sm.of(fast)]
    grade = (z[b] - z[b - 1]) / (s[last] - s[last - 1])
    assert abs(js.lean[b]) > 0.005 and abs(js.lean[a] - cos * js.lean[b] - sin * grade) < 2e-3, (js.lean[a], js.lean[b], grade)


def _viaduct():
    """A road on a viaduct 1.8 km long over a street along it, with a side street of the street each 600 m."""
    ms = [_m("up0", _line(-1500, 0, -900, 0), cls="trunk"), _m("up", _line(-900, 0, 900, 0), "deck", cls="trunk", level=1.0),
          _m("up1", _line(900, 0, 1500, 0), cls="trunk"), _m("street", _line(-850, 2, 850, 2))]
    ms += [_m("side%d" % k, _line(x, 2, x, 400), cls="residential") for k, x in enumerate((-600.0, 0.0, 600.0))]
    return ms


def test_a_viaduct_and_the_street_along_under_it_are_one_connecting_road():
    # (Yan'an, the user, 2026-12-26: "we should probably handle parallels as a single connecting road")
    net, sm, pr, js, z = _solve(_viaduct())
    sides = [_holds(js, _path(net, "side%d" % k)) for k in range(3)]
    assert not (sides[0] & sides[1] or sides[1] & sides[2]) and all(len(j) >= 1 for j in sides)
    _cleared(net, sm, pr, z)
    street = sm.of(_path(net, "street"))
    assert np.abs(z[street] - _hills(sm.xy[street])).max() < 1.0          # (at its ground, AGENTS.md 3)


def test_two_carriageways_along_each_other_are_one_surface_between_their_intersections():
    # (one pavement, its two roads' lanes overlapping: an intersection of the one is cut square across both)
    ms = [_m("one", _line(-900, 0, 900, 0), cls="primary"), _m("two", _line(-900, 6, 900, 6), cls="primary")]
    ms += [_m("side%d" % k, _line(x, 6, x, 300), cls="residential") for k, x in enumerate((-600.0, 0.0, 600.0))]
    net, sm, pr, js, z = _solve(ms)
    one, two = _holds(js, _path(net, "one")), _holds(js, _path(net, "two"))
    sides = [_holds(js, _path(net, "side%d" % k)) for k in range(3)]
    assert not (sides[0] & sides[1] or sides[1] & sides[2]) and set.union(*sides) <= one & two
    on = [c for c in pr.couplings if c[4] == "on" and {c[0], c[2]} == {_path(net, "one"), _path(net, "two")}]
    assert len(on) > 100
    off = []
    for pa, ia, pb, jb, _k, d, t, *_r in on:
        a, b = js._flat(pa, ia), js._flat(pb, jb)
        b1 = min(b + 1, int(js.off[pb + 1]) - 1)
        off.append(abs(z[a] - (1 - t) * (z[b] + d * js.lean[b]) - t * (z[b1] + d * js.lean[b1])))
    assert max(off) < 0.02, max(off)


def test_a_fork_whose_roads_end_along_each_other_is_an_intersection_of_its_own():
    # (Kempttal, the A1 a001bb3b and 0a00eeca, #956: the lines of the fork's roads end 2 to 7 m apart, no join of the map. With a road
    # read that meets each of them, the fork was the bridges' far ends, and they were one junction, of which one was solved)
    fork = [_m("in", _line(-900, 0, 0, 0), cls="motorway"), _m("on", _line(-1, 3, 900, 3), cls="motorway"),
            _m("ramp", np.r_[_line(2, -3, 150, -8), _line(150, -8, 900, -200)[1:]], cls="motorway_link")]
    got = []
    for more in ([], _bridge(-500.0, "a"), _bridge(-500.0, "a") + _bridge(500.0, "b") + [_m("end", _line(900, -100, 900, -500))]):
        linenet.reset()
        net, sm, pr, js, z = _solve(fork + more)
        assert not [c for c in pr.couplings if c[4] == "eq" and {c[0], c[2]} <= {_path(net, k) for k in ("in", "on", "ramp")}]
        ends = {k: int(js.core[sm.of(_path(net, k))][e]) for k, e in (("in", -1), ("on", 0), ("ramp", 0))}
        assert min(ends.values()) >= 0 and len({int(js.of[q]) for q in ends.values()}) == 1, ends
        own = int(js.of[ends["in"]])
        assert not [k for k in ("a", "b") if "deck" + k in map(str, (m.key for m in net.members)) and own in _holds(js, _path(net, "deck" + k))]
        got.append(sorted({str(net.members[int(sm.member[v])].key) for v in np.flatnonzero(js.core >= 0) if js.of[js.core[v]] == own}))
    assert got[0] == got[1] == got[2]


def test_a_road_that_ends_at_a_junction_with_no_answer_says_what_contradicts_there():
    # (#956: "ends at a junction with no answer", and nothing of why)
    net, sm, pr, _js = _posed([_m("street", _line(-600, 0, 600, 0))] + _bridge(-300.0, "a") + _bridge(300.0, "b"))
    k = next(k for k, c in enumerate(pr.couplings) if c[4] == "ge" and c[0] == _path(net, "decka"))
    pu, iu, pl, il, kind, need = pr.couplings[k][:6]
    pr.couplings.append((pl, il, pu, iu, kind, need))
    pr.why.append(pr.why[k])
    pr.under, pr.along = np.r_[pr.under, False], np.r_[pr.along, False]
    js = junctions.Junctions(net, sm, pr)
    js.extent(np.ones(len(sm), bool))
    js.place()
    (at,) = [why for _at, why in js.failed if why.startswith("the junction of")]
    ends = [why for _at, why in js.failed if why.startswith("the road ")]
    assert "clearance" in at and ends and all(at in why for why in ends), js.failed


def test_a_corner_tighter_than_its_lanes_is_one_height_at_its_inside_edge():
    # (Tamar, Silistra, Vienna's Kennedybruecke: an inside wheel climbed 0.11 to 0.18 m from the one leg to the other in a metre)
    line = np.concatenate([_line(-300, 0, 0, 0)[:-1], _line(0, 0, 0, 300)])
    net, sm, pr, js, z = _solve([_m("bend", line, cls="residential"), _m("side", _line(-200, 300, 200, 300), cls="residential")],
                                lambda xy: 10.0 + 0.08 * xy[:, 0])
    p = _path(net, "bend")
    (a, b, d), = pr.chains[p]["corners"]
    s, k = sm.s[sm.of(p)], sm.of(p)
    assert abs(b - a - 8.0) < 0.6 and abs(d) == 4.0
    edge = np.interp([a, b], s, z[k]) + d * np.interp([a, b], s, js.lean[k])
    assert abs(edge[0] - edge[1]) < 0.03, edge


def _window(ms, elev=_hills):
    """The heights and the cross slopes of the roads of ms within 800 m of the origin, solved with the junctions of those within
    400 m: {member key: (its samples' places, heights, cross slopes toward its line's left)}, read the way it is drawn."""
    linenet.reset()
    net, sm, pr, _js = _posed(ms, elev)
    cuts = np.zeros(len(sm), bool)
    for x in (-1500.0, -900.0, 900.0, 1500.0):
        cuts[np.hypot(sm.xy[:, 0] - x, sm.xy[:, 1]).argmin()] = True
    js = junctions.Junctions(net, sm, pr, cuts=cuts)
    js.extent((np.abs(sm.xy[:, 0]) < 400.0) & (np.abs(sm.xy[:, 1]) < 400.0))
    z = js.place()
    assert not js.failed, js.failed
    out = {}
    for p, path in enumerate(net.paths):
        for i, forward in path.parts:
            on = np.flatnonzero((sm.member == i) & np.isfinite(z) & (np.hypot(*sm.xy.T) < 800.0))
            on = on if forward else on[::-1]
            if len(on):
                out[str(net.members[i].key)] = sm.xy[on], z[on], js.lean[on] * (1.0 if forward else -1.0), forward
    return out, pr


def _same(a, b):
    """The members of both (_window), none of whose heights or cross slopes differ in a bit."""
    keys = sorted(set(a) & set(b))
    for k in keys:
        for what, x, y in zip(("places", "heights", "cross slopes"), a[k], b[k]):
            assert x.shape == y.shape and np.array_equal(x, y), (k, what, np.abs(x - y).max() if x.shape == y.shape else (x.shape, y.shape))
    return keys


def _bend(cls):
    """A road with a bend, narrower from its middle on, on a deck over a street and in a tunnel under another, two side roads and
    a third running into it, and a bridge over it."""
    x = np.linspace(-1700, 1700, 341)
    main = np.c_[x, 40.0 * np.sin(x / 260.0)]
    at = lambda v: (v, 40.0 * np.sin(v / 260.0))
    k = [0, 125, 129, 176, 234, 254, 340]           # (x = -450, -410, 60, 640, 840)
    parts = [_m("main%d" % n, main[i:j + 1], ("deck" if n == 1 else "tunnel" if n == 4 else "ground"), cls, (n == 1) - (n == 4))
             for n, (i, j) in enumerate(zip(k, k[1:]))]
    parts = [m._replace(half=3.0, lane=3.0) if n > 2 else m for n, m in enumerate(parts)]
    parts += [_m("under", _line(-430, -300, -430, 300), cls="residential"), _m("above", _line(740, -300, 740, 300), cls="residential")]
    a, b, c = at(-150.0), at(40.0), at(130.0)
    ms = parts + [_m("side", _line(*a, a[0] + 70, a[1] + 300), cls="residential"),
          _m("tight", np.r_[_line(*b, b[0] + 20, b[1] - 60), _line(b[0] + 35, b[1] - 62, b[0] + 300, b[1] - 90)], cls="residential"),
          _m("into", _line(c[0] - 260, c[1] - 45, *c), cls="tertiary")]
    return ms + _bridge(300.0, "a")


def test_a_road_is_solved_the_same_to_the_last_bit_whichever_way_its_path_runs():
    # (the A61's 92f5130b: a path runs the way most of its length is drawn, the other way once a longer way of it was read)
    for cls in ("secondary", "residential"):
        ms = _bend(cls)
        end = ms[0].line[0]             # (the longer way of it is drawn away from there)
        there, _p = _window(ms)
        back, _p = _window(ms + [_m("on", _line(*end, end[0] - 4000.0, end[1]), cls=cls)])
        assert there["main2"][3] and not back["main2"][3]
        assert {"main1", "main2", "main3", "side", "tight", "into", "under"} <= set(_same(there, back))


def test_what_a_junction_aims_at_is_read_off_its_own_stretch_of_the_road(monkeypatch):
    # (the A61, #791: the line a connector's far end aims at was the whole path's, solved as far as it had been read: here 36 m
    # higher with a hill read that starts past the last intersection)
    ms = [_m("main", _line(-1700, 0, 1560, 0), cls="primary")] + _bridge(0.0, "a")
    hill = lambda xy: _hills(xy) + 60.0 * np.tanh((xy[:, 0] - 1575.0) / 25.0)
    part, aims = junctions.Junctions._part, []

    def seen(self, p, i0, i1, *a, **k):
        o = int(self.off[p])
        aims[-1].update({(*self.sm.xy[o + i0], *self.sm.xy[o + i1]): k["aim"]} if k.get("aim") else {})
        return part(self, p, i0, i1, *a, **k)
    monkeypatch.setattr(junctions.Junctions, "_part", seen)
    for more in ([], [_m("on", _line(1560, 0, 2900, 0), cls="primary")]):
        aims.append({})
        _window(ms + more, hill)
    assert len(aims[0]) >= 3 and aims[0] == aims[1]


def test_both_junctions_of_a_connector_aim_along_the_road_that_goes_on_past_it(monkeypatch):
    # (Vienna's Kennedybruecke, #791: 43 m between two intersections over an 8 m dip of the ground; the road each aimed along ended
    # at the other's first sample, so nothing held its end there: 1.7 m low and climbing at 15 %, and the road built went 17 %)
    dip = lambda xy: 10.0 - 8.0 * np.exp(-((xy[:, 0] - 70.0) / 14.0) ** 2)
    street = _m("street", _line(-600, 0, 700, 0))
    _net, sm1, _pr, _js, z1 = _solve([street], dip)
    linenet.reset()
    part, aims = junctions.Junctions._part, []

    def seen(self, p, i0, i1, *a, **k):
        if k.get("aim") and p == _path(self.net, "street"):
            aims.extend((float(self.sm.xy[self.off[p] + i0, 0] + at * np.sign(self.sm.xy[self.off[p] + i1, 0] - self.sm.xy[self.off[p] + i0, 0])), z)
                        for at, z, _g, _far in k["aim"])
        return part(self, p, i0, i1, *a, **k)
    monkeypatch.setattr(junctions.Junctions, "_part", seen)
    _solve([street] + [_m("x%d" % x, _line(x, -300, x, 300)) for x in (0, 90)], dip)
    aims = [(x, z) for x, z in aims if -30.0 < x < 120.0]
    assert len(aims) == 2, aims
    line = sm1.of(_path(_net, "street"))
    o = np.argsort(sm1.xy[line][:, 0])
    off = [z - float(np.interp(x, sm1.xy[line][o, 0], z1[line][o])) for x, z in aims]
    assert np.abs(off).max() < 0.25, (aims, off)      # (0.1: a road of another length has its curve's pieces elsewhere)


def test_the_order_of_the_roads_at_a_place_is_read_there():
    # (#791: the faster first, read over the whole path, changed when a road was read as far as where it is a trunk road; two as
    # fast and as wide were ordered by how far each had been read)
    from grade3d import surfaces
    ms = [_m("a", _line(-300, 0, 0, 0), cls="tertiary"), _m("b", _line(0, -300, 0, 300), cls="tertiary")]
    on = [_m("a1", _line(-300, 0, -1500, 0), cls="tertiary"), _m("a2", _line(-1500, 0, -2600, 0), cls="trunk")]
    first = []
    for more in ([], on[:1], on):
        linenet.reset()
        net, sm, pr, _js = _posed(ms + more)
        rank = surfaces.order(net, sm, pr.chains)
        at = {k: rank[int(np.flatnonzero(sm.member == [str(m.key) for m in net.members].index(k))[
            np.hypot(*sm.xy[sm.member == [str(m.key) for m in net.members].index(k)].T).argmin()])] for k in "ab"}
        assert min(at.values()) >= 0 and at["a"] != at["b"]
        first.append(min(at, key=at.get))
    assert len(set(first)) == 1, first


def _first(ms, keys, at=(0.0, 0.0)):
    """The one of the roads keys that comes first of them at the place."""
    from grade3d import surfaces
    linenet.reset()
    net, sm, pr, _js = _posed(ms)
    rank, by = surfaces.order(net, sm, pr.chains), {}
    for k in keys:
        i = np.flatnonzero(sm.member == [str(m.key) for m in net.members].index(k))
        by[k] = int(rank[i[np.hypot(*(sm.xy[i] - at).T).argmin()]])
    assert min(by.values()) >= 0 and len(set(by.values())) == len(by), by
    return min(by, key=by.get)


def test_a_road_that_goes_on_past_a_place_comes_before_one_that_ends_there():
    # (Marseille's old port, #791: a street leaned 8 % along the fall of a yard's way that ends on it, the wider of the two)
    through, ends = _line(-300, 0, 300, 0), _line(0, -300, 0, 0)
    for a, b in (("tertiary", "primary"), ("residential", "residential")):      # (whatever the class of the other)
        assert _first([_m("z", through, cls=a), _m("a", ends, cls=b)], "za") == "z"
    # (of two that go on, and of two that end, the faster; of two as fast, the map's names)
    cross = _line(0, -300, 0, 300)
    assert _first([_m("z", through, cls="tertiary"), _m("a", cross, cls="primary")], "za") == "a"
    assert _first([_m("z", through, cls="tertiary"), _m("a", cross, cls="tertiary")], "za") == "a"
    two = [_m("on", through, cls="residential"), _m("z", ends, cls="primary"), _m("a", _line(150, -260, 0, 0), cls="tertiary")]
    assert _first(two, ["on", "z", "a"]) == "on" and _first(two, "za") == "z"
    two[1] = _m("z", ends, cls="tertiary")
    assert _first(two, "za") == "a"
    # (Marseille's own: the one that goes on ends 10 m further, on the next, and all that is one place)
    short = [_m("z", _line(-300, 0, 10, 0), cls="residential"), _m("a", ends, cls="primary"), _m("on", _line(10, -300, 10, 300))]
    assert _first(short, "za") == "z" and _first(short, ["on", "z"], (10.0, 0.0)) == "on"


def test_which_road_goes_on_past_a_place_is_read_there():
    ms = [_m("z", _line(-300, 0, 300, 0), cls="tertiary"), _m("a", _line(0, -300, 0, 0), cls="primary")]
    far = [_m("z2", _line(300, 0, 1900, 0), cls="tertiary"), _m("a2", _line(0, -300, 0, -1900), cls="trunk"),
           _m("x", _line(700, -300, 700, 300))]
    assert [_first(ms + far[:n], "za") for n in range(4)] == ["z"] * 4


def test_a_ring_s_first_and_last_samples_are_not_told_apart_by_what_else_was_read():
    # (the A61's 41f2e992 round a ring, #791: which of its two samples at the node a road runs into it at was the first found, by
    # what else was on the map: 0.50 m)
    turn = np.linspace(0.0, 2.0 * np.pi, 60)
    ring = np.c_[60.0 * np.sin(turn), 60.0 - 60.0 * np.cos(turn)]
    ring[-1] = ring[0]

    def feet(line, far):
        linenet.reset()
        ms = [_m("ring", line, cls="tertiary")] + [_m("in%d" % k, _line(30.0 * k, -300, 0, 0), cls="residential") for k in range(2)]
        net, sm, pr, _js = _posed(ms + [_m("far%d" % k, _line(900 + 40 * k, -300, 900 + 40 * k, 300)) for k in range(far)])
        ring_, off, out = _path(net, "ring"), sm.off, []
        for c in pr.couplings:
            if c[4] == "on" and c[2] == ring_ and c[6] == 0:
                b = int(off[ring_]) + c[3]
                out.append((*sm.xy[int(off[c[0]]) + c[1]], *(sm.xy[max(b - 1, off[ring_])] + sm.xy[min(b + 1, off[ring_ + 1] - 1)])))
        return sorted(out)
    want = feet(ring, 0)
    assert len(want) == 2
    for line in (ring, ring[::-1]):
        for far in (0, 1, 3, 7, 20):
            assert feet(line, far) == want, far
