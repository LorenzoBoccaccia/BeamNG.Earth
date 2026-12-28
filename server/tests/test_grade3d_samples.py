"""grade3d.samples: each path at an even step, on the member it is on there; joins and crossings at their nearest
samples."""
import numpy as np

import linenet
from gradeshapes import Member, TRAIN_HALF_M
from grade3d import layers, network, samples


def _line(x0, y0, x1, y1, n=6):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


def _m(key, line, kind="ground", level=0.0):
    return Member(key, np.asarray(line, np.float64), kind, "rail" if kind.startswith("rail") else "secondary", 50,
                  level, 4.0, None, None, lane=TRAIN_HALF_M if kind.startswith("rail") else 4.0)


def setup_function(_f):
    linenet.reset()


def test_an_even_step_from_end_to_end_on_each_member():
    ms = [_m("a", _line(0, 0, 101, 0)), _m("b", _line(161, 0, 101, 0), "deck", 1.0), _m("c", _line(161, 0, 301, 0))]
    net = network.build(ms)
    sm = samples.sample(net)
    # (each member's own even step, STEP_M at most: 101 m in 26, the deck's 60 in 15, 140 in 35)
    xs = sm.xy[:, 0] if sm.xy[0, 0] < 1 else sm.xy[::-1, 0]
    even = np.r_[np.linspace(0, 101, 27), np.linspace(101, 161, 16)[1:], np.linspace(161, 301, 36)[1:]]
    assert len(sm) == len(even) and np.diff(even).max() <= samples.STEP_M + 1e-9
    assert np.allclose(xs, even, atol=1e-9) and np.allclose(sm.xy[:, 1], 0)
    on_deck = sm.member == 1
    x = sm.xy[on_deck, 0]
    assert x.min() >= 101 - 1e-9 and x.max() <= 161 + 1e-9 and on_deck.sum() >= 14


def test_a_crossing_and_a_join_at_their_nearest_samples():
    # (the T at a node of a's: its point at 150)
    ms = [_m("a", np.array([[0.0, 0.0], [40.0, 0.0], [80.0, 0.0], [150.0, 0.0], [200.0, 0.0]])),
          _m("x", _line(50, -100, 50, 100), "deck", 1.0), _m("t", _line(150, 0, 150, 80))]
    net = network.build(ms)
    sm = samples.sample(net, layers.order(net))
    (pa, ia, pb, ib, lay), = sm.crossings
    for p, i in ((pa, ia), (pb, ib)):
        assert np.hypot(*(sm.xy[sm.of(p)][i] - [50, 0])) <= sm.h[p] / 2 + 1e-9
    assert lay.upper is not None
    (pa, ia, pb, ib), = sm.joins
    for p, i in ((pa, ia), (pb, ib)):
        assert np.hypot(*(sm.xy[sm.of(p)][i] - [150, 0])) <= sm.h[p] / 2 + 1e-9


def test_the_flat_arrays_are_the_paths_in_order():
    ms = [_m("a", _line(0, 0, 40, 0)), _m("b", _line(0, 50, 0, 90)), _m("p", np.array([[500.0, 500.0]]))]
    net = network.build(ms)
    sm = samples.sample(net)
    assert sm.off[-1] == len(sm) == len(sm.xy) == len(sm.member)
    assert [sm.of(p).stop - sm.of(p).start for p in range(3)] == [11, 11, 1]
    assert sm.h[2] == 0.0


def test_a_join_and_a_crossing_are_exactly_at_a_sample():
    # (a T 61.3 m along a road (a node of both there), a deck crossing it at 137.9 m: neither on the even 4 m grid)
    a = _line(0, 0, 301, 0, 31)
    a = np.insert(a, np.searchsorted(a[:, 0], 61.3), [61.3, 0.0], axis=0)
    ms = [_m("a", a), _m("t", _line(61.3, 0, 61.3, 120, 13)),
          _m("x", _line(137.9, -60, 137.9, 60, 13), "deck", 1.0)]
    net = network.build(ms)
    sm = samples.sample(net, layers.order(net))
    (pa, ia, pb, ib), = sm.joins
    for p, i in ((pa, ia), (pb, ib)):
        assert np.hypot(*(sm.xy[sm.of(p)][i] - [61.3, 0])) < 1e-6
    (pa, ia, pb, ib, _lay), = sm.crossings
    for p, i in ((pa, ia), (pb, ib)):
        assert np.hypot(*(sm.xy[sm.of(p)][i] - [137.9, 0])) < 1e-6
    for p in range(len(sm.h)):
        d = np.diff(sm.s[sm.of(p)])
        assert (d > 0).all() and d.max() <= 1.5 * sm.h[p] + 1e-9          # (a sample moved half a step at most)


def test_grid_moves_the_nearest_sample_or_puts_one_in():
    s = samples.grid(40.0, [9.0, 9.02, 21.9, 40.0])
    at = network.placed(21.9)
    assert abs(at - 21.9) <= network.PLACE_M / 2
    assert np.allclose(s, [0, 4, 9.0, 12, 16, 20, 21.9, 28, 32, 36, 40][:len(s)]) or (9.0 in s and at in s)
    assert 9.0 in s and at in s and np.all(np.diff(s) > 0) and s[0] == 0 and s[-1] == 40.0


def test_a_road_s_samples_are_the_same_to_the_last_bit_whatever_its_path_goes_on_over():
    # (Perth's railway 779a461b, #791: its path began 358.7 m or 977.9 m before with how much of the map was read, its samples
    # 1e-12 m apart: a breakpoint half way between two of them was put on the one or the other, 17 mm of height)
    x = np.linspace(0.0, 1300.7, 140)
    road = _m("road", np.c_[x, 60.0 * np.sin(x / 210.0)], "rail")
    got = []
    for before in ((), (358.7452575780506,), (358.7452575780506, 619.1731123256264)):
        linenet.reset()
        ms, at = [road], 0.0
        for k, m in enumerate(before):
            ms.append(_m("b%d" % k, _line(at - m, 0.0, at, 0.0), "rail"))
            at -= m
        net = network.build(ms + [_m("t", _line(x[70], road.line[70, 1], x[70], 300.0), "rail")])
        sm = samples.sample(net, layers.order(net))
        p, k = net.at[0]
        assert len(net.paths[p].parts) == 1 + len(before) and net.paths[p].parts[k][1]
        sl = sm.of(p)
        on = sm.xy[sl][:, 0] >= 0.0
        s = sm.s[sl][on]
        got.append((sm.xy[sl][on].tobytes(), (s - s[0]).tobytes()))
    assert got[0] == got[1] == got[2]


def test_a_road_the_map_joins_to_a_bridge_s_span_is_on_its_approach_and_no_pavement_with_the_road_under():
    # (#722, La Defense: car park storey roads (OSM level=1) entered from Rue Michel-Ange's bridge, read as ground, were one
    # pavement with the service road running under the bridge beside them, held 6.35 m under the bridge 80 m on)
    ms = [_m("w", _line(-300, 0, -100, 0, 21)), _m("bridge", _line(-100, 0, 100, 0, 21), "deck", 1.0),
          _m("e", _line(100, 0, 300, 0, 21)),
          _m("spur", _line(0, 0, 0, 40, 9)),                   # (off the span's middle)
          _m("under", _line(6, 60, 6, -100, 33))]              # (beside the spur, then under the bridge)
    net = network.build(ms)
    sm = samples.sample(net, layers.order(net))
    app = samples.approaches(net, sm)
    p = net.at[3][0]
    sl = sm.of(p)
    assert app[sl][np.hypot(*(sm.xy[sl] - [0.0, 0.0]).T) > 1.0].all()     # (all but the join's own sample)
    q = net.at[4][0]
    assert not any((a == p and b == q) or (a == q and b == p) for a, _i, b, _j, _t, _d, _c in sm.shared)


def test_the_along_window_matches_the_whole_line_bit_for_bit():
    # (#721: _along reads a bracketing window for a few arc lengths; it must give the same bits as np.interp on the
    # whole line, also at its ends and with the two points a tangent reads)
    line = np.stack([np.linspace(0.0, 3000.0, 3001), 40.0 * np.sin(np.linspace(0.0, 12.0, 3001))], axis=1)
    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]

    class _Net:
        lines = [line]
        s = [cum]
        L = [float(cum[-1])]

    class _Path:
        start = np.array([0.0])
        parts = [(0, True)]

    for q in (np.array([0.0, 10.0]), np.array([1499.5, 1500.5]), np.array([cum[-1] - 1.0, cum[-1]]),
              np.array([-5.0, 0.0]), np.array([cum[-1], cum[-1] + 5.0]),
              np.array([0.0, 1234.5, 2000.0, cum[-1]]), np.array([777.7, 777.7, 777.7, 777.7, 777.7])):
        xy, mem = samples._along(_Net(), _Path(), q)
        ref = np.stack([np.interp(q, cum, line[:, 0]), np.interp(q, cum, line[:, 1])], axis=1)
        assert np.array_equal(xy, ref)
        assert (mem == 0).all()

    short = line[:5]
    scum = cum[:5]

    class _Short:
        lines = [short]
        s = [scum]
        L = [float(scum[-1])]

    for q in (np.array([0.0, scum[-1]]), np.array([scum[1], scum[3], scum[3]])):
        xy, mem = samples._along(_Short(), _Path(), q)
        ref = np.stack([np.interp(q, scum, short[:, 0]), np.interp(q, scum, short[:, 1])], axis=1)
        assert np.array_equal(xy, ref)
        assert (mem == 0).all()


def test_a_ramp_climbing_out_from_under_a_bridge_is_no_pavement_with_it():
    # (a street under a viaduct goes on as a ramp beside it, a bridge of the same level after 40 m, the two never joined)
    ramp = np.array([[200.0, 0.0], [220.0, -5.0], [240.0, -6.0]])
    net = network.build([_m("viaduct", _line(-20, 0, 600, 0), "deck", 1.0), _m("street", _line(0, 0, 200, 0)), _m("ramp", ramp),
                         _m("ramp", _line(240, -6, 400, -6), "deck", 1.0)])
    sm = samples.sample(net, layers.order(net))
    assert any(lay.upper is not None for *_p, lay in sm.volumes + sm.crossings), "the viaduct clears the street"
    assert not sm.shared


def test_a_ramp_out_from_under_a_bridge_is_one_pavement_with_it_where_it_joins_it():
    deck = np.array([[-20.0, 0.0], [200.0, 0.0], [400.0, 0.0], [600.0, 0.0]])
    net = network.build([_m("viaduct", deck, "deck", 1.0), _m("street", _line(0, -30, 200, -30)),
                         _m("ramp", np.array([[200.0, -30.0], [240.0, -20.0]])),
                         _m("ramp", np.array([[240.0, -20.0], [320.0, -5.0], [400.0, 0.0]]), "deck", 1.0)])
    sm = samples.sample(net, layers.order(net))
    assert sm.shared


def test_a_ramp_that_crosses_under_a_bridge_and_joins_it_further_on_is_one_pavement_with_it_near_the_join_alone():
    # (Nanpu's c58a60cb: off the street, under the trunk's line, then a bridge beside it up to their join 260 m on)
    deck = np.array([[-100.0, 0.0], [300.0, 0.0], [600.0, 0.0]])
    ramp = np.array([[0.0, 60.0], [20.0, 20.0], [40.0, -4.0]])
    net = network.build([_m("trunk", deck, "deck", 1.0), _m("ramp", ramp),
                         _m("ramp", np.array([[40.0, -4.0], [60.0, -7.0], [200.0, -6.0], [300.0, 0.0]]), "deck", 1.0)])
    sm = samples.sample(net, layers.order(net))
    x = [float(sm.xy[int(sm.off[a]) + i, 0]) for a, i, *_c in sm.shared]
    assert any(c[-1].upper is not None for c in sm.crossings), "the trunk clears the ramp where they cross"
    assert x and min(x) > 100 and max(x) > 280, "one pavement near the join, not where the ramp is still under it"


def test_a_track_that_leaves_a_line_on_a_bridge_and_merges_into_it_further_on_is_held_over_it_by_no_crossing():
    # (the M1's tracks 788 and 789: a bridge 4 m long whose end lies on the other track's line, the two merging 233 m on)
    net = network.build([_m("line", _line(0, 0, 360, 0, 60), "rail"), _m("side", _line(123, 0, 127, 0.02, 60), "rail_deck", 1.0),
                         _m("side", _line(127, 0.02, 360, 0, 60), "rail"), _m("on", _line(360, 0, 560, 4, 60), "rail")])
    net.open_ends = {}      # (the map goes on past their ends)
    sm = samples.sample(net, layers.order(net))
    at = {(c[0], c[1], c[2], c[3]) for c in sm.volumes if c[-1].why == "merge"}
    assert any(c[:4] in at for c in sm.crossings), "a crossing where the one merges into the other"
    assert all(c[-1].upper is None for c in sm.crossings)


def test_a_ramp_down_beside_a_bridge_leaves_its_surface_before_the_street_the_bridge_clears():
    # (Nanpu's trunk 0b9cdf88, its ramp e48b11a7 off it at x 0, its bridge ending at x 240, and the street it comes down onto at 360)
    net = network.build([_m("trunk", _line(-200, 0, 700, 0, 60), "deck", 1.0), _m("ramp", np.array([[0.0, 0.0], [40.0, -4.0], [240.0, -5.0]]), "deck", 1.0),
                         _m("ramp", np.array([[240.0, -5.0], [360.0, -5.0]])), _m("street", np.array([[60.0, -1.0], [200.0, -1.0], [360.0, -5.0]])),
                         _m("on", np.array([[360.0, -5.0], [700.0, -60.0]]))])
    sm = samples.sample(net, layers.order(net))
    samples.grounded(net, sm, np.zeros(len(sm)))
    name = [{net.members[int(m)].key for m in sm.member[sm.of(p)]} for p in range(len(net.paths))]
    trunk, ramp, street = (next(p for p, n in enumerate(name) if k in n) for k in ("trunk", "ramp", "street"))

    def x(p, i):
        return float(sm.xy[sm.of(p)][i, 0])
    clear = [x(trunk, i if a == trunk else j) for a, i, b, j, lay in sm.volumes if {a, b} == {trunk, street} and lay.upper is not None]
    one = [x(a, i) for a, i, b, *_c in sm.shared if {a, b} == {trunk, ramp}]
    assert clear and max(clear) > 300, "the trunk clears the street nearly up to the ramp's end"
    assert one and max(one) < 340, "the ramp has left the trunk's surface where it must be down on the street"


def test_a_clearance_a_ramp_cannot_climb_from_its_join_with_the_street_at_its_ground_is_none():
    # (Nanpu's ramp e48b11a7: its bridge drawn over the lane of the street e56195a3 to 50 m from their join, a clearance only
    # with the street dug down)
    def m(key, line, kind="ground", level=0.0):
        return Member(key, np.asarray(line, np.float64), kind, "trunk_link", 50, level, 4.0, None, None, lane=4.0)
    net = network.build([m("ramp", _line(0, 0, 350, 0, 35), "deck", 1.0), m("ramp", _line(350, 0, 400, 0, 5)), m("on", _line(400, 0, 700, 0, 40)),
                         m("street", [[0.0, 40.0], [150.0, 3.0], [370.0, 3.0], [400.0, 0.0]])])
    sm = samples.sample(net, layers.order(net))
    held = [c for c in sm.volumes if c[-1].upper is not None]
    lay = held[0][-1]
    sm.volumes = [c if c[0] == c[2] or c[-1].upper is not None or c[-1].why == "merge" else c[:4] + (lay,) for c in sm.volumes]

    def over():
        return max(float(sm.xy[int(sm.off[p]) + i, 0]) for p, i, _q, _j, x in sm.volumes if x.upper is not None)
    assert over() > 340
    samples.grounded(net, sm, np.zeros(len(sm)))
    assert 300 < over() < 330


def test_a_ramp_s_bridge_back_across_the_road_it_left_is_over_it_however_near_they_part():
    # (Prague's 0dcf4de6: it leaves d03c2a1d at its ground and its bridge crosses it 73 m on)
    def m(key, line, kind="ground", level=0.0):
        return Member(key, np.asarray(line, np.float64), kind, "trunk_link", 50, level, 4.0, None, None, lane=4.0)
    net = network.build([m("road", _line(-300, 0, 300, 0, 61)), m("ramp", [[0.0, 0.0], [15.0, -12.0], [30.0, -18.0]]),
                         m("ramp", [[30.0, -18.0], [45.0, -13.0], [60.0, 0.0], [90.0, 30.0]], "deck", 1.0), m("ramp", [[90.0, 30.0], [300.0, 200.0]])])
    sm = samples.sample(net, layers.order(net))

    def crossed():
        return [c[:4] for c in sm.crossings if c[-1].upper is not None], {c[:4] for c in sm.volumes if c[-1].upper is not None}
    was = crossed()
    assert was[0], "the map has the bridge over the road"
    samples.grounded(net, sm, np.zeros(len(sm)))
    assert crossed() == was


def test_two_ramps_that_fork_just_before_their_bridges_are_one_surface_from_their_fork():
    # (Boston's 80110548 and c657c3d8, both over one street 80 m past their fork: the ground at the fork is both's)
    net = network.build([_m("road", _line(-300, 0, 0, 0, 31)), _m("a", _line(0, 0, 40, 0, 5)), _m("a", _line(40, 0, 160, 0, 13), "deck", 1.0),
                         _m("b", _line(0, 0, 40, 6, 5)), _m("b", np.array([[40.0, 6.0], [160.0, 24.0]]), "deck", 1.0), _m("street", _line(70, -60, 70, 60, 13))])
    sm = samples.sample(net, layers.order(net))
    a, b = net.at[1][0], net.at[3][0]
    assert a != b

    def one():
        return [x for x in sm.shared if {x[0], x[2]} == {a, b} and 0.0 < sm.xy[int(sm.off[x[0]]) + x[1], 0] <= 40.0]
    was = one()
    assert was and sum(c[-1].upper is not None for c in sm.crossings) == 2, "side by side, each over the street"
    samples.grounded(net, sm, np.zeros(len(sm)))
    assert one() == was


def test_two_roads_climbing_side_by_side_out_of_their_tunnels_are_one_surface_all_along():
    # (Porte Maillot, #953: the Peripherique 45599db9 and the ramp d089f4da out from under one street, their lanes over each
    # other to where they join; read as level where they met, neither could climb to the other, and they stood 1 m apart)
    net = network.build([_m("main", _line(-60, 0, 20, 0, 9), "tunnel", -1.0), _m("main", _line(20, 0, 160, 0, 15)),
                         _m("ramp", _line(-60, 7, 20, 7, 9), "tunnel", -1.0), _m("ramp", np.array([[20.0, 7.0], [120.0, 7.0], [160.0, 0.0]])),
                         _m("on", _line(160, 0, 400, 0, 25)), _m("street", _line(0, -60, 0, 60, 13))])
    sm = samples.sample(net, layers.order(net))
    a, b = net.at[1][0], net.at[3][0]
    assert a != b and sum(c[-1].upper is not None for c in sm.crossings) == 2, "both under the street"

    def one():
        return [x for x in sm.shared if {x[0], x[2]} == {a, b}]
    was = one()
    assert was
    samples.grounded(net, sm, np.zeros(len(sm)))
    assert one() == was


def test_a_road_that_splits_into_a_tunnel_and_a_ramp_is_one_surface_until_the_two_are_side_by_side():
    # (Vienna's S1 at Rautenweg, #791: the ramp left at the road's height alone, 0.6 m over the tunnel's road 4 m on)
    net = network.build([_m("road", _line(-300, 0, 0, 0, 31)), _m("road", _line(0, 0, 200, 0, 21), "tunnel", -1.0),
                         _m("ramp", np.array([[0.0, 0.0], [40.0, 14.0], [160.0, 50.0]]))])
    sm = samples.sample(net, layers.order(net))
    tube, ramp = net.at[1][0], net.at[2][0]
    assert tube != ramp
    x = [float(sm.xy[int(sm.off[a]) + i, 0]) for a, i, b, _j, _t, d, _c in sm.shared if (a, b) == (ramp, tube)]
    assert x and any(v > 3.0 for v in x), "one surface past the split"
    assert max(x) < 26.0, "and none once their lanes are side by side"


def test_a_road_that_leaves_another_and_comes_back_beside_it_in_a_tunnel_shares_no_surface_with_it_there():
    # (Porte Maillot's service road ab1594ff: 527 m round from its join with the trunk road, its tunnel 9 m off that road's
    # line was held to its surface, and also 5.85 m under it: no answer)
    net = network.build([_m("road", _line(-300, 0, 300, 0, 61)), _m("loop", np.array([[0.0, 0.0], [-30.0, 40.0], [10.0, 40.0], [4.0, 7.0]])),
                         _m("loop", _line(4, 7, 100, 7, 25), "tunnel", -1.0)])
    sm = samples.sample(net, layers.order(net))
    tube = [m.kind == "tunnel" for m in net.members]
    assert sm.shared, "one surface at their join"
    assert not [x for x in sm.shared if tube[sm.member[int(sm.off[x[0]]) + x[1]]] or tube[sm.member[int(sm.off[x[2]]) + x[3]]]]


def test_a_ramp_beside_a_tunnel_it_never_joins_shares_no_surface_with_it():
    net = network.build([_m("tube", _line(-100, 0, 100, 0, 21), "tunnel", -1.0), _m("ramp", _line(-100, 5, 100, 5, 21))])
    sm = samples.sample(net, layers.order(net))
    assert not sm.shared


def test_a_road_is_at_its_bridge_s_level_only_as_far_as_it_needs_to_come_down():
    # (#791, Dallas: US 75 on the ground 1.2 km from its own bridge, no join between, read at that bridge's level, was one
    # surface with the ramp on its own bridge beside it, which a branch of the ramp clears)
    ms = [_m("bridge", _line(-100, 0, 0, 0, 11), "deck", 1.0), _m("road", _line(0, 0, 2000, 0, 101)),
          _m("ramp", _line(1200, 6, 1400, 6, 11), "deck", 1.0)]
    net = network.build(ms)
    sm = samples.sample(net, layers.order(net))
    app = samples.approaches(net, sm)
    p = net.at[1][0]
    x = sm.xy[sm.of(p)][app[sm.of(p)], 0]
    assert x.min() < 5.0 and 60.0 < x.max() < 200.0
    s0 = net.path_s(1, 0.0)[1]
    s1 = net.path_s(1, float(x.max()))[1]
    assert abs(2.0 * sm.reach.eased(p, s0, 0.5 * (s0 + s1)) - 6.0) < 1.0          # (a clearance down, level at both ends)
    assert not sm.shared


def test_two_tracks_side_by_side_are_one_pavement_as_far_from_their_join_as_an_intersection_goes():
    # (Tamar, #999: two tracks level with each other for a join 3 km on, where it was read. 4.5 m apart: no train over the other's
    # track, no room for a wall between)
    net = network.build([_m("one", _line(-1500, 0, 0, 0, 151), "rail"), _m("two", np.r_[_line(-1500, 4.5, -60, 4.5, 145), [[0.0, 0.0]]], "rail"),
                         _m("on", _line(0, 0, 400, 0, 41), "rail")])
    sm = samples.sample(net, layers.order(net))
    x = [float(sm.xy[int(sm.off[a]) + i, 0]) for a, i, *_c in sm.shared]
    assert x and -samples.FAR_M - 5.0 < min(x) < -samples.FAR_M + 10.0
    # (their lanes over each other, they are for as long as they are)
    linenet.reset()
    net = network.build([_m("one", _line(-1500, 0, 0, 0, 151)), _m("two", np.r_[_line(-1500, 4.5, -60, 4.5, 145), [[0.0, 0.0]]]), _m("on", _line(0, 0, 400, 0, 41))])
    sm = samples.sample(net, layers.order(net))
    assert min(float(sm.xy[int(sm.off[a]) + i, 0]) for a, i, *_c in sm.shared) < -1490.0
