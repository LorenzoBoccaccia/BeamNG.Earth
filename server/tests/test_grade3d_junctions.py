"""grade3d.junctions: which stretch of each road an intersection holds, and the heights where it hands a road over (#791)."""
import numpy as np
from scipy.interpolate import CubicHermiteSpline

import linenet
from gradeshapes import Member, TRAIN_HALF_M
from grade3d import curves, ground, junctions, laws, layers, network, outputs, problem, region, samples, surfaces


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


def test_a_road_s_heights_and_grades_at_its_samples_are_its_whole_curve(monkeypatch):
    # (#1100: the ribbons' heights. Every breakpoint is at a sample, in a junction, in a connector and along a road alone)
    laid, solved = [], junctions.Junctions._solved
    monkeypatch.setattr(junctions.Junctions, "_solved", lambda js, chains, cps, why, n, what, log, *hard: laid.append((what if log is not None else "line", solved(
        js, chains, cps, why, n, what, log, *hard))) or laid[-1][1])
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0)), _m("alone", _line(-600, 900, 600, 900))] + _bridge(-300.0, "a") + _bridge(300.0, "b"))
    assert np.isfinite(js.slope).all()
    seen = set()
    for what, got in laid:
        for ch, x, _z in got if what != "line" else ():
            seen.add(what)
            s = np.asarray(ch["s"])
            u, v = ch.get("own", (0, len(s) - 1))
            if v == u:
                continue
            assert np.abs(ch["curve"].knots[:, None] - s).min(1).max() == 0.0
            o = int(js.off[ch["path"]]) + ch["first"]
            fine = np.linspace(s[u], s[v], 400)
            hermite = CubicHermiteSpline(s[u:v + 1], z[o + u:o + v + 1], js.slope[o + u:o + v + 1])
            assert np.abs(hermite(fine) - curves.basis(ch["curve"], fine) @ x[:ch["curve"].n_control]).max() < 1e-6, what
    assert seen == {"junction", "connector", "road alone"}


def test_only_the_stretches_solved_get_a_curve():
    # (#721: every road read was fitted with a curve of its own, which no solve read: 21 s of a 292 s build of Casagranda)
    _net, _sm, pr, _js, _z = _solve(_bridge(0, "a") + [_m("low", _line(-400, 0, 400, 0))])
    assert pr.chains and not any("curve" in ch or "tau" in ch or "ref" in ch for ch in pr.chains)
    assert all("curve" in ch for ch in pr.shaped().chains)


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
    ch = pr.shaped().chains[p]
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


def test_joining_two_junctions_cuts_neither():
    # (Casagranda: the last sample of a fork's core, tied to the next junction, was a core of its own, and what lay between was in none)
    fork = _line(0, 0, 297, 41.7, 4.0)
    net, sm, pr, js = _posed([_m("street", _line(-600, 0, 600, 0)), _m("fork", fork), _m("side", _line(200, 0, 200, -300))])
    was, of = js.core.copy(), js.of.copy()
    (ln,) = [ln for ln in js.all if ln.path == _path(net, "street")]
    js.one = {(js._flat(ln.path, ln.i), js._flat(ln.path, ln.j))}
    js._cores()
    assert (js.core[was >= 0] >= 0).all()
    assert all(len(np.unique(js.of[js.core[(was >= 0) & (of[was] == g)]])) == 1 for g in np.unique(of))
    assert not [k for k in js.all if js.of[k.a] == js.of[k.b]]


def test_joining_goes_on_to_the_junctions_the_joined_ones_cannot_be_apart_from(monkeypatch):
    # (Suedtiroler: a junction was solved smaller than the next asking found it. Four bridges over one street, the first asked
    # for: it cannot be apart from the second, nor the second from the third; the third and the fourth can)
    places = (-900.0, -300.0, 300.0, 900.0)
    ms = [_m("street", _line(-1500, 0, 1500, 0))] + [m for x, t in zip(places, "abcd") for m in _bridge(x, t)]
    net, sm, pr, js = _posed(ms)
    links = sorted((k for k, ln in enumerate(js.all) if ln.path == _path(net, "street")), key=lambda k: js.all[k].i)
    of = {k: {int(js.of[js.all[k].a]), int(js.of[js.all[k].b])} for k in links}
    assert len(links) == 3
    asked = []

    def apart(self, roots):
        asked.append(set(roots))
        return {k for k in links[:2] if of[k] & set(roots)}
    monkeypatch.setattr(junctions.Junctions, "_apart", apart)
    at = [int(np.hypot(*(sm.xy - (x, 0.0)).T).argmin()) for x in places]
    js.extent(np.arange(len(sm)) == at[0])
    needs = js.settle()
    one = [int(js.of[js.core[v]]) for v in at]
    assert one[0] == one[1] == one[2] != one[3]
    assert needs[at[:3]].all() and len(set().union(*asked)) == 4       # (each tested, the fourth too, and once)
    assert sum(map(len, asked)) == 4


def test_a_junction_tested_for_an_earlier_asking_is_not_solved_again_for_the_next(monkeypatch):
    # (Prague: 154 tests of 102 junctions, a third of its solve's time)
    net, sm, pr, js = _posed(_stack(600.0) + _bridge(-300.0, "a"))
    solved, missed = [], junctions.Junctions._missed
    monkeypatch.setattr(junctions.Junctions, "_missed", lambda self, chains, *a: solved.append(len(chains)) or missed(self, chains, *a))
    roots = sorted(set(js.of.tolist()))
    first = js._apart(roots)
    later = junctions.Junctions(net, sm, pr, tested=js.tested)
    assert later._apart(roots) == first and len(solved) == 1
    # (another height asked of one road there: that junction's test alone is another)
    pr.chains[_path(net, "two")]["t"] = pr.chains[_path(net, "two")]["t"] + 1.0
    later._apart(roots)
    assert len(solved) == 2 and 0 < solved[1] < solved[0]


def test_what_is_asked_later_meets_what_was_solved():
    # (one junction and its connectors alone, then the rest, its heights and cross slopes given: the same world)
    ms = _stack(600.0) + _bridge(-300.0, "a") + _bridge(-900.0, "b") + [_m("w", _line(-1500, 0, -600, 0))]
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


def test_a_road_of_one_sample_is_read_back_the_way_its_road_runs():
    # (Perth, the primary's bridge 1b45ffde: 2 m of it before the ramp's bridge goes on, one sample. Read back it had no height, and the
    # connector it is in, solved whole, was solved again, up to 0.56 m off)
    ms = [_m("in", _line(-200, 0, 0, 0)), _m("bit", [(0, 0), (2.2, 0)], "deck", level=1.0), _m("on", _line(2.2, 0, 200, 0), "deck", level=1.0),
          _m("lane", [(-300, 0), (-297.8, 0)]), _m("past", _line(-297.8, 0, -200, 0))]
    net, sm, _pr, _js = _posed(ms)
    keys = [str(m.key) for m in net.members]
    assert {"bit", "lane"} <= {k for i, k in enumerate(keys) if (sm.member == i).sum() == 1}
    z, lean = 5.0 + 0.02 * sm.xy[:, 0], np.full(len(sm), 0.03)
    part = region.Part({}, region._segments(outputs.profiles(net, sm, z)), 0.0, {}, leans=region._leans(net, sm, z, lean))
    got, leans, _grades = region._given(net, sm, [part])
    assert np.abs(got - z).max() < 1e-9 and np.abs(leans[sm.member == keys.index("lane")] - 0.03).max() < 1e-9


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


def _left(js, z):
    """(heights, cross slopes, grades) the junctions js leave behind, as the next asking is given them (region._given)."""
    grades = np.full(len(z), np.nan)
    for (q, end), (_h, grade, _lean) in js.ends.items():
        p, first, last = js.cores[q]
        grades[js.off[p] + (last if end else first)] = grade
    return z.copy(), np.where(np.isfinite(z), js.lean, np.nan), grades


def test_a_road_whose_core_is_shorter_than_what_was_solved_of_it_starts_where_that_ends():
    # (Perth, a ramp of the Tonkin Highway, #1035: more of the map read, the road it joins was laid on it and no more it on that road, and
    # its core was its last sample alone, not the four solved before: no grade there, "a junction with no answer")
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0))] + _bridge(-300.0, "a") + _bridge(300.0, "b"))
    ln = next(ln for ln in js.all if ln.path == _path(net, "street"))
    o, x = int(js.off[ln.path]), sm.xy[sm.of(ln.path)][:, 0]
    for side, own in ((1, ln.a), (0, ln.b)):
        first = junctions.Junctions(net, sm, pr)
        first.extent((first.core >= 0) & (first.of[first.core] == first.of[own]))
        given = first.place()
        given, leans, grades = _left(first, given)
        end = o + (ln.i if side else ln.j)
        assert np.isfinite(given[end] + grades[end])
        # (what is solved goes 3 samples further than the core is now, and the next is read at its end's height)
        more = np.arange(end, end + 4) if side else np.arange(end - 3, end + 1)
        given[more], leans[more] = z[more], js.lean[more]
        far = more[-1] if side else more[0]
        given[far + (1 if side else -1)] = given[far]
        grades[end], grades[far] = np.nan, 0.0123
        later = junctions.Junctions(net, sm, pr, given, leans, grades)
        now = next(k for k in later.all if k.path == ln.path)
        assert o + (now.i if side else now.j) == far
        assert (later.home[more] == own).all() and (later.core[more] == own).all() and (later.link[more] == -1).all()
        assert later._end(own, side) == (given[far], 0.0123, leans[far])
        later.extent(np.ones(len(sm), bool))
        got = later.place()
        assert not later.failed and np.isfinite(np.where(np.isfinite(given), given, got)).all()
        assert got[far] == given[far] and np.isnan(got[more[1:-1]]).all()     # (what is solved is not solved again)
        s = sm.s[sm.of(ln.path)]
        v = far - o
        step = (got[far + 1] - got[far]) / (s[v + 1] - s[v]) if side else (got[far] - got[far - 1]) / (s[v] - s[v - 1])
        assert abs(step - 0.0123) < 5e-3 and x[v] == sm.xy[far][0]


def test_two_junctions_and_the_road_solved_between_them_stay_two():
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0))] + _bridge(-300.0, "a") + _bridge(300.0, "b"))
    given, leans, grades = _left(js, z)
    later = junctions.Junctions(net, sm, pr, given, leans, grades)
    assert [(k.i, k.j, k.a, k.b) for k in later.all] == [(k.i, k.j, k.a, k.b) for k in js.all] and later.cores == js.cores


def test_a_road_a_junction_solved_before_left_no_height_says_so():
    # (#1035: it said "a junction with no answer", of one that had its answer)
    net, sm, pr, js, z = _solve([_m("street", _line(-600, 0, 600, 0))] + _bridge(-300.0, "a") + _bridge(300.0, "b"))
    ln = next(ln for ln in js.all if ln.path == _path(net, "street"))
    given, o = np.where((js.core >= 0) & (js.of[js.core] == js.of[ln.a]), z, np.nan), int(js.off[ln.path])
    given[sm.of(ln.path)] = np.nan
    later = junctions.Junctions(net, sm, pr, given)
    later.extent(np.ones(len(sm), bool))
    later.place()
    (why,) = {w for at, w in later.failed if o + ln.i + 1 in at}
    assert "solved before" in why and "(%.1f, %.1f)" % tuple(sm.xy[o + ln.i]) in why, why


def test_a_place_with_a_road_on_either_side_has_one_height_and_grade_for_both():
    # (a cut's one sample, a connector before it and one after: each starts from what the place was left with)
    net, sm, pr, _js = _posed([_m("long", _line(0, 0, 4000, 0))] + _bridge(3500.0, "a") + _bridge(500.0, "b"))
    p = _path(net, "long")
    o, x = int(sm.off[p]), sm.xy[sm.of(p)][:, 0]
    at, cuts = o + int(np.abs(x - 2000.0).argmin()), np.zeros(len(sm), bool)
    cuts[at] = True
    first = junctions.Junctions(net, sm, pr, cuts=cuts.copy())
    q = int(first.core[at])
    assert first.cores[q] == (p, at - o, at - o)
    first.extent(np.arange(len(sm)) == at)
    given, leans, grades = _left(first, first.place())
    assert first.ends[q, 0] == first.ends[q, 1] and np.isfinite(given[on := sm.of(p)]).sum() == 1
    later = junctions.Junctions(net, sm, pr, given, leans, grades, cuts.copy())
    assert later.cores[q] == (p, at - o, at - o) and later._end(q, 0) == later._end(q, 1) == first.ends[q, 0]
    later.extent(np.ones(len(sm), bool))
    got = later.place()
    assert not later.failed and got[at] == given[at] and np.isfinite(got[on]).all()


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
    asked = cuts(sm)
    whole = junctions.Junctions(net, sm, pr, cuts=asked)
    assert (asked == cuts(sm)).all() and whole.cuts.sum() == 3         # (the caller's cuts stay as they are, #1032)
    p = _path(net, "long")
    xs = [sm.xy[sm.of(p)][a, 0] for q, a, _b in whole.cores if q == p]
    assert len(xs) == 4 and not [x for x in xs if abs(x - 2800.0) < 50.0], xs         # (2,800: 200 m from the bridge)
    want = np.hypot(sm.xy[:, 0] - 1200.0, sm.xy[:, 1]) < 30.0
    ext = whole.extent(want)
    assert ext[want].all() and sm.xy[ext][:, 0].max() < 4100.0     # (as far as the next cut)
    whole.extent(np.ones(len(sm), bool))
    z = whole.place()
    assert not whole.failed and np.isfinite(z).all()
    dz, dq = _met(whole, sm)
    assert dz < 1e-9 and dq < 0.01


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


def test_a_road_that_goes_on_from_another_s_last_point_has_its_cross_slope():
    # (Porte Maillot's 14fa10e8, from the end of 0de1ee05: 5.8 % across the one, 0 the other, a 0.16 m step under a wheel)
    ms = [_m("fast", _line(-400, -90, 0, 0), cls="trunk"), _m("slow", _line(-400, 0, 400, 0), cls="tertiary")]
    net, sm, pr, js, z = _solve(ms, lambda xy: 10.0 + 0.05 * xy[:, 1] + 1.5 * np.sin(xy[:, 0] / 60.0))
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


def test_a_connector_beside_another_s_end_is_solved_the_same_to_the_last_bit_with_it_or_after_it():
    # (Goeschenen's track 27c34985, #992: it ends beside the primary's connector. Where one call laid both they were one piece, the
    # track's laws priced by the primary's earthwork; laid after the primary's, the track was 0.29 m off that)
    ms = [_m("main", _line(0, 0, 700, 0), cls="primary"), _m("track", _line(0, 0, 230, 193), cls="track"), _m("in", _line(-400, 0, 0, 0)),
          _m("side", _line(500, -300, 500, 300), cls="residential"), _m("far", _line(100, 348, 360, 38), cls="residential")]
    net, sm, pr, js = _posed(ms, lambda xy: 10.0 + 0.09 * xy[:, 1] + 4.0 * np.sin(xy[:, 0] / 25.0))
    main, track = (js.of_path[_path(net, k)][1][0] for k in ("main", "track"))
    # (a tie no height here can break: it only makes them neighbours)
    pr.couplings.append((track.path, track.j, main.path, main.j - 2, "lean", 100.0, 0.0))
    pr.why.append(("ground", len(pr.why)))
    pr.under, pr.along = np.r_[pr.under, False], np.r_[pr.along, True]
    js = junctions.Junctions(net, sm, pr)
    js.extent(np.ones(len(sm), bool))
    z = js.place()
    assert not js.failed, js.failed
    k, m = (int(js.link[js.off[ln.path] + ln.i + 3]) for ln in (track, main))
    a, b = js._flat(track.path, track.j), js._flat(main.path, main.j - 2)
    assert js.link[a] < 0 and js.link[b] == m and m not in js.beside.get(k, ((), ()))[0]
    grades = np.full(len(sm), np.nan)
    for (q, end), (_h, grade, _lean) in js.ends.items():
        p, first, last = js.cores[q]
        grades[js.off[p] + (last if end else first)] = grade
    on = js.link == k
    later = junctions.Junctions(net, sm, pr, np.where(on, np.nan, z), np.where(on, np.nan, js.lean), grades)
    later.extent(on)
    got = later.place()
    assert not later.failed and np.array_equal(got[on], z[on]), np.abs(got - z)[on].max()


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


def _looping():
    """A road along y = 0 whose bridge at x = 0 it passes under itself, southward along x = 0, after a loop of 100 m radius."""
    turn = np.radians(np.linspace(-90.0, 180.0, 60))
    round_ = np.stack([100.0 + 100.0 * np.cos(turn), 100.0 + 100.0 * np.sin(turn)], axis=1)
    down = np.concatenate([_line(40, 0, 100, 0)[:-1], round_[:-1], _line(0, 100, 0, -300)])
    return [_m("loop", _line(-300, 0, -40, 0)), _m("over", _line(-40, 0, 40, 0), "deck", level=1.0), _m("loop", down)]


def _feet(net, sm, pr, key, on):
    """[(the place of a sample of road key, its foot's on the road on, that foot's station)] of its rows on that road's surface."""
    p, q = _path(net, key), _path(net, on)
    a, b, s = sm.xy[sm.of(p)], sm.xy[sm.of(q)], sm.s[sm.of(q)]
    return [(a[c[1]], b[c[3]] + c[6] * (b[min(c[3] + 1, len(b) - 1)] - b[c[3]]), s[c[3]] + c[6] * (s[min(c[3] + 1, len(s) - 1)] - s[c[3]]))
            for c in pr.couplings if c[4] == "on" and c[0] == p and c[2] == q]


def test_a_road_joining_a_bridge_that_its_road_loops_back_under_is_on_the_bridge_s_surface_to_its_end():
    # (#968, Zurich's Europabruecke: 8afc499e ends on the ramp 4b40ebb6 half a metre past where the ramp's own ground passes under it. Its
    # last sample but one, over that ground's line, was held to it: 6.35 m in half a metre, and the bridge stood 98 m up)
    ms = _looping() + [_m("on", _line(-300, -150.25, -60, -30.25)), _m("on", _line(-60, -30.25, 0.5, 0), "deck", level=1.0)]
    net, sm, pr, js, z = _solve(ms, lambda xy: np.full(len(xy), 10.0))
    assert _path(net, "over") == _path(net, "loop")
    feet = _feet(net, sm, pr, "on", "over")
    assert any(abs(a[0]) < 0.3 for a, _f, _s in feet) and max(st for _a, _f, st in feet) < 320.0, feet
    _cleared(net, sm, pr, z)
    on = sm.of(_path(net, "on"))
    assert np.abs(np.diff(z[on]) / np.diff(sm.s[on])).max() < 0.15 and z.max() < 20.0, (z[on], z.max())


def test_a_road_joining_the_ground_under_a_bridge_of_the_same_road_is_on_the_ground_s_surface():
    # (#958, Zurich's Duttweilerbruecke: 3c8491b7 joins the tertiary 4f448495 by the bridge that tertiary comes back over itself on. Its first
    # sample past the pavement is nearer the bridge than the ground it joined, and was held to it, which must clear it: no answer)
    ms = _looping() + [_m("on", np.array([[0.0, -7.2], [25.0, -7.2], [200.0, -150.0]]))]
    net, sm, pr, js, z = _solve(ms, lambda xy: np.full(len(xy), 10.0))
    feet = _feet(net, sm, pr, "on", "loop")
    assert any(a[0] > 7.5 for a, _f, _s in feet) and min(st for _a, _f, st in feet) > 600.0, feet
    on = sm.of(_path(net, "on"))
    assert np.abs(z[on] - 10.0).max() < 0.1, z[on]


def test_a_road_joining_a_roundabout_where_its_line_begins_is_on_its_surface_either_side_of_there():
    turn = np.radians(np.linspace(0.0, 360.0, 49))
    ring = 25.0 * np.stack([np.cos(turn), np.sin(turn)], axis=1)
    for side in (1.0, -1.0):                # (from either side of the place the ring's line begins and ends; it leaves the ring and comes back)
        linenet.reset()
        slip = np.stack([25.0 * np.cos(np.radians([4.0, -8.0, -25.0, -50.0, -62.0])) * np.array([1.0, 1.08, 1.7, 1.08, 1.0]),
                         side * 25.0 * np.sin(np.radians([4.0, -8.0, -25.0, -50.0, -62.0])) * np.array([1.0, 1.08, 1.7, 1.08, 1.0])], axis=1)
        net, sm, pr, js, z = _solve([_m("ring", ring), _m("slip", slip, cls="residential"), _m("out", _line(-25, 0, -200, 0))])
        feet = _feet(net, sm, pr, "slip", "ring")
        assert len(feet) > 4 and max(np.hypot(*(a - f)) for a, f, _s in feet) < 25.0
        line = sm.xy[sm.of(_path(net, "ring"))]
        for a, f, _s in feet:               # (each at the ring's nearest place: it has no other pass)
            assert np.hypot(*(a - f)) < np.hypot(*(line - a).T).min() + 1e-6, (a, f)


def test_a_foot_on_a_line_s_pass_goes_over_the_first_point_of_a_closed_line_and_past_no_end_of_an_open_one():
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
    foot = surfaces._foot_on_pass
    assert foot(ring, 0, 5.0, np.array([-1.0, 3.0])) == (3, 0.7) and foot(ring, 3, 5.0, np.array([4.0, -1.0])) == (0, 0.4)
    assert foot(ring, 0, 50.0, np.array([-1.0, -1.0]))[1] in (0.0, 1.0)
    assert foot(ring[:4], 0, 5.0, np.array([-1.0, 3.0])) is None and foot(ring[:4], 2, 5.0, np.array([-1.0, 9.0])) is None
    # (a bend that swings away and back is one pass; a loop that goes farther than reach is not, though its end is nearer)
    bend = np.array([[0.0, 0.0], [4.0, 0.0], [5.0, -3.0], [6.0, 0.0], [7.0, 1.5], [12.0, 1.5]])
    assert foot(bend, 0, 8.0, np.array([7.0, 4.0])) == (3, 1.0)
    assert foot(np.array([[0.0, 0.0], [4.0, 0.0], [40.0, -30.0], [6.0, 3.0], [0.0, 3.0]]), 0, 8.0, np.array([2.0, 2.5]))[0] == 0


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


def _loop(turn, cuts=(), cls="residential"):
    """A ring of 40 m radius through the places turn (degrees, the first where it closes), in ways of its own between the cuts."""
    at = (0, *cuts, len(turn) - 1)
    ring = 40.0 * np.stack([np.cos(np.radians(turn)), np.sin(np.radians(turn))], axis=1)
    return [_m("ring%d" % k, ring[a:b + 1], cls=cls) for k, (a, b) in enumerate(zip(at, at[1:]))]


def _seam(net, sm, js, z):
    """((height, slope (2,)) of the ring's surface at its first sample, at its last, m between the two)."""
    p = _path(net, "ring0")
    xy, z, lean = (v[sm.of(p)] for v in (sm.xy, z, js.lean))
    grade = np.gradient(z, sm.s[sm.of(p)], edge_order=2)
    out = []
    for i, j, k in ((0, 0, 1), (-1, -2, -1)):
        way = xy[k] - xy[j]
        ds = np.hypot(*way)
        out.append((z[i], grade[i] * way / ds + lean[i] * np.array([-way[1], way[0]]) / ds))
    return (*out, float(np.hypot(*(xy[0] - xy[-1]))))


def _hill(xy):
    return 10.0 + 0.05 * xy[:, 0] + 0.03 * xy[:, 1] + 1.0 * np.sin(xy[:, 1] / 15.0)


def test_a_road_that_ends_where_it_begins_is_one_surface_there():
    # (Popoli's service ring, 0.10 m between its two ends, #1045)
    even, square = np.linspace(0.0, 360.0, 49), np.linspace(0.0, 360.0, 5)
    for turn, cuts in ((even, ()), (even, (20,)), (even, (12, 24, 36)), (square, ()), (square, (2,))):
        linenet.reset()
        net, sm, pr, js, z = _solve(_loop(turn, cuts), _hill)
        (h0, slope0), (h1, slope1), apart = _seam(net, sm, js, z)
        assert apart < 0.01 and abs(h0 - h1) < 1e-6 and np.abs(slope0 - slope1).max() < 5e-3, (len(turn), cuts, h1 - h0, slope0, slope1)
        assert np.abs(z - _hill(sm.xy)).max() < 0.7, (len(turn), cuts, np.abs(z - _hill(sm.xy)).max())


def test_a_ring_that_closes_where_another_road_joins_it_is_on_one_surface_with_it():
    for turn, cuts in ((np.linspace(0.0, 360.0, 49), (20,)), (np.linspace(0.0, 360.0, 5), ())):
        linenet.reset()
        net, sm, pr, js, z = _solve(_loop(turn, cuts) + [_m("street", _line(40, -300, 40, 300), cls="tertiary")], _hill)
        (h0, slope0), (h1, slope1), _apart = _seam(net, sm, js, z)
        assert abs(h0 - h1) < 1e-3 and np.abs(slope0 - slope1).max() < 5e-3, (h1 - h0, slope0, slope1)


def test_a_road_whose_ends_are_apart_is_not_held_to_itself():
    net, sm, pr, _js = _posed(_loop(np.linspace(0.0, 345.0, 24)), _hill)
    assert not [c for c in pr.couplings if c[0] == c[2]]


def _laid(ms, box=None):
    """{key of a road laid on another's surface} of the members ms, read over box."""
    linenet.reset()
    net = network.build(ms, box=box)
    sm = samples.sample(net, layers.order(net))
    pr = problem.pose(net, sm, laws.lay(net, sm, ground.smooth(sm, ground.read(_hills, sm)), None, None))
    return {str(net.members[int(sm.member[int(sm.off[c[0]]) + c[1]])].key).split("~")[0] for c in pr.couplings if c[4] == "on"}


def test_a_road_that_ends_on_another_is_on_the_surface_of_the_one_that_goes_on():
    # (#999: of two of one speed and width the longer path was first, as far as it was read; by their ids alone 12 of Popoli's 28
    # such joins had the road that goes on laid on the one ending there)
    for name in ("a", "z"):
        linenet.reset()
        net, _sm, pr, _js = _posed([_m("road", _line(-100, 0, 100, 0)), _m(name, np.array([[0.0, 0.0], [30.0, 6.0], [600.0, 300.0]]))])
        assert {c[0] for c in pr.couplings if c[4] == "on"} == {_path(net, name)}


def test_a_road_that_goes_on_past_where_its_way_ends_is_no_road_ending_there():
    # (the coordinator, #999: "ends" is the road itself at that map node. Then the id decides, whichever way: "a" before "b" before "z")
    road, side = _m("b", _line(-100, 0, 100, 0)), np.array([[0.0, 0.0], [30.0, 6.0], [600.0, 300.0]])
    for name in ("a", "z"):
        first = name == "a"                 # (then b is laid on it, else it is on b)
        assert _laid([road, _m(name, side)]) == {name}, "it ends there"
        assert ("b" in _laid([road, _m(name, side), _m(name + "2", -side)])) == first, "another way of it goes on"
        assert ("b" in _laid([road, _m(name + "~lanes0-5", side), _m(name + "~lanes5-10", np.array([[0.0, 0.0], [10.0, -30.0], [40.0, -300.0]]))])) == first, "a lane section"
        assert ("b" in _laid([road, _m(name, side)], lambda q: np.asarray(q)[:, 0] > 5.0)) == first, "the edge of what was read"


def test_a_way_that_turns_onto_its_own_bridge_at_a_road_does_not_end_there():
    net = network.build([_m("b", _line(-100, 0, 100, 0)), _m(("a", "ground", "0"), _line(0, 0, 300, 150)),
                         _m(("a", "deck", "0"), np.array([[0.0, 0.0], [10.0, -30.0], [40.0, -300.0]]), "deck", level=1.0)])
    p, q = net.at[1][0], net.at[2][0]
    assert p != q and len([e for e in net.ends if e[0] in (p, q)]) == 2, net.ends


def test_a_roundabout_of_one_way_ends_nowhere():
    turn = np.radians(np.linspace(0.0, 360.0, 49))
    net = network.build([_m("ring", 25.0 * np.stack([np.cos(turn), np.sin(turn)], axis=1)), _m("in", _line(200, 0, 25, 0))])
    assert net.ends == {(_path(net, "in"), 0), (_path(net, "in"), 1)}


def test_a_road_whose_speed_changes_beside_another_is_on_one_side_of_one_surface():
    # (each the first in the order on its side of the change: a's sample on b's surface by a foot that is on a's)
    on = {0: {4: (1, 4, 0.5), 5: (1, 5, 0.5)}, 1: {5: (0, 4, 0.5), 6: (0, 6, 0.0)}}
    rank = np.r_[np.full(20, 1), np.where(np.arange(20) < 5, 0, 2)]
    got = surfaces._one_sided(on, [0, 20, 40], rank)
    assert got == {0: {4: (1, 4, 0.5)}, 1: {6: (0, 6, 0.0)}}


def test_which_of_two_roads_lies_on_the_other_is_the_same_however_far_each_is_read():
    # (#999: a road's place in the order was its path's fastest and widest and its length, as far as it was read: at the A61 the
    # motorway was 4 m a side over the 2984 m of one read and 6 m over the 6702 m of another, and the two roads there changed places)
    road, side = [_m("m", _line(-300, 0, 300, 0))], [_m("k", np.array([[0.0, 0.0], [30.0, 6.0], [400.0, 200.0]]))]
    road_on = [_m("m2", _line(300, 0, 3000, 0), cls="motorway")._replace(lane=9.0, half=9.0)]
    side_on = [_m("k2", _line(400, 200, 4000, 2147), cls="motorway")._replace(lane=9.0, half=9.0)]
    got = [_laid(road + side + a + b) for a in ([], road_on) for b in ([], side_on)]
    assert got == [{"k"}] * 4, got


def test_a_wide_road_that_ends_on_a_narrower_one_is_on_its_surface():
    # (Marseille, #999: an 11 m stub, 2.5 m a side, on a street of 1.5 m that goes on)
    side = _m("a", np.array([[0.0, 0.0], [30.0, 6.0], [600.0, 300.0]]))._replace(lane=4.0, half=4.0)
    assert _laid([_m("road", _line(-100, 0, 100, 0))._replace(lane=2.5, half=2.5), side]) == {"a"}


def test_of_two_equal_roads_that_go_on_the_flatter_lies_on_the_one_that_climbs():
    # (Prague, #999: by their ids a crossing of residential streets on a hillside was 1.2 m under its ground)
    def hill(q):
        return 0.08 * np.asarray(q)[:, 1]
    for flat, steep in (("a", "z"), ("z", "a")):
        linenet.reset()
        net = network.build([_m(flat, _line(-200, 0, 200, 0)), _m(steep, _line(0, -200, 0, 200))])
        sm = samples.sample(net, layers.order(net))
        pr = problem.pose(net, sm, laws.lay(net, sm, ground.smooth(sm, ground.read(hill, sm)), None, None))
        assert {c[0] for c in pr.couplings if c[4] == "on"} == {_path(net, flat)}
