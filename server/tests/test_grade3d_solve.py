"""grade3d.problem and grade3d.solve: the network's chains and couplings, the least earthwork that holds every join,
clearance and law, the answer measured from the heights alone; with no answer, the contradiction named."""
import os

import numpy as np
import pytest
import scipy.sparse as sp

import gradeshapes as gsh
import linenet
from gradeshapes import Member, TRAIN_HALF_M
from grade3d import ground, laws, layers, network, problem, region, samples, solve


def _line(x0, y0, x1, y1, n=11):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


def _m(key, line, kind="ground", cls="secondary", level=0.0, kmh=None, nodes=None, node_xy=None):
    return Member(key, np.asarray(line, np.float64), kind, "rail" if kind.startswith("rail") else cls, kmh, level,
                  4.0, None, nodes, node_xy=node_xy, lane=TRAIN_HALF_M if kind.startswith("rail") else 4.0)


def setup_function(_f):
    linenet.reset()


def _pose(ms, elev=lambda xy: np.full(len(xy), 10.0), planner=None):
    net = network.build(ms)
    lay = layers.order(net)
    sm = samples.sample(net, lay)
    g = ground.smooth(sm, ground.read(elev, sm))
    lw = laws.lay(net, sm, g, None if planner is None else region.shore(planner, net, sm, g), ground.over_tunnels(net, sm, elev, g))
    return net, sm, lw, problem.pose(net, sm, lw)


def _run(ms, elev=lambda xy: np.full(len(xy), 10.0), planner=None):
    net, sm, lw, pr = _pose(ms, elev, planner)
    sol = solve.solve(pr)
    return net, sm, lw, pr, sol, solve.measure(pr, sol)


def _z(net, sm, sol, key, x=None, y=None):
    i = [str(m.key) for m in net.members].index(key)
    p = net.at[i][0]
    xy, z = sm.xy[sm.of(p)], sol.z[sm.of(p)]
    k = np.argmin(np.abs(xy[:, 0] - x)) if x is not None else np.argmin(np.abs(xy[:, 1] - y))
    return float(z[k])


def _held(got, sol=None):
    """Every law and clearance held. With sol, a vertical curve may be past its limit by the first LAW_KNEE_G, which is
    weighed against the earth it saves (#791, the user, 2026-12-23: g forces and earth moved are weighted)."""
    assert got["clear_short_max"] < 1e-5 and got["join_gap_max"] < 1e-6, got
    assert got["grade_excess_max"] < 1e-6, got
    if sol is None:
        assert got["curve_excess_max"] < 1e-6, got
    else:
        past = sol.diagnostics["past"]
        assert all(q["law"] == "curve" and q["g"] <= solve.LAW_KNEE_G + 1e-6 for q in past), past
    assert got["drive_excess_max"] < 1e-6 and got["grade_gap_max"] < 1e-6, got


def _measured_lift(net, sm, sol, key, cls):
    """The drivability measure's lift_g along a road's solved line (straight between its samples, read every metre)."""
    import drivability as dv
    i = [str(m.key) for m in net.members].index(key)
    p = net.at[i][0]
    s, z = sm.s[sm.of(p)], sol.z[sm.of(p)]
    return dv._lift(np.interp(np.arange(0.0, s[-1], 1.0), s, z), dv.driven(cls))[0]


def test_a_major_road_over_a_crest_holds_the_drive_law_as_the_measure_reads_it():
    # (#321: Vienna's Suedtiroler Platz primary, a city's 50 km/h street whose own curve is gentler than its drive
    # radius: its change of grade at each 4 m sample held to the step over the drive radius, measured 0.216 g on the
    # line between them; over the measure's 5 m chord a curve read at its samples is up to 7 x 4 / 25 = 1.12 times it)
    ms = [_m("road", _line(-200, 0, 200, 0, 101), cls="primary", kmh=50)]
    crest = lambda xy: 10.0 + 0.06 * np.maximum(0.0, 60.0 - np.abs(xy[:, 0]))      # (a 6 % crest, 3.6 m high)
    net, sm, lw, pr, sol, got = _run(ms, crest)
    _held(got)
    lift = _measured_lift(net, sm, sol, "road", "primary")
    assert lift.max() <= laws.DRIVE_LIFT_G + 1e-6, lift.max()
    # (the crest cut as tight as the law lets it)
    assert lift.max() > 0.5 * laws.DRIVE_LIFT_G, lift.max()


def test_a_bridge_over_a_road_clears_it_and_its_approaches_meet_the_ground():
    ms = [_m("w", _line(-400, 0, -100, 0)), _m("deck", _line(-100, 0, 100, 0), "deck", level=1.0),
          _m("e", _line(100, 0, 400, 0)), _m("under", _line(0, -300, 0, 300))]
    net, sm, _lw, pr, sol, got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    need = gsh.headroom(ms[3]) + gsh.deck_depth(200.0)
    assert _z(net, sm, sol, "deck", x=0.0) - _z(net, sm, sol, "under", y=0.0) >= need - 1e-5
    _held(got)
    assert abs(_z(net, sm, sol, "w", x=-400.0) - 10.0) < 1e-5      # (far off, the road on its terrain)
    assert abs(_z(net, sm, sol, "under", y=-300.0) - 10.0) < 1e-5


def test_the_faster_line_moves_least():
    # (a road deck over a track: the clearance is made by the road. Under the deck the terrain is neither's, so the
    # track may dip a little there where that saves the road's ramps; off it, it stays on its terrain)
    ms = [_m("deck", _line(-60, 0, 60, 0), "deck", level=1.0),
          _m("a", _line(-500, 0, -60, 0)), _m("b", _line(60, 0, 500, 0)),
          _m("rail", _line(0, -800, 0, 800), "rail")]
    net, sm, _lw, _pr, sol, got = _run(ms)
    _held(got)
    rail_move = abs(_z(net, sm, sol, "rail", y=0.0) - 10.0)
    deck_rise = _z(net, sm, sol, "deck", x=0.0) - 10.0
    assert deck_rise >= 5.0 and rail_move < 0.02 * deck_rise, (rail_move, deck_rise)
    assert abs(_z(net, sm, sol, "rail", y=-400.0) - 10.0) < 1e-5


def test_a_street_over_a_tunnel_stays_on_its_terrain_and_the_tunnel_goes_under():
    # (a street on the ground over a tunnel, its portals' approaches on either side: the slower street does not move)
    ms = [_m("w", _line(-600, 0, -150, 0, 46), cls="primary"), _m("tube", _line(-150, 0, 150, 0, 31), "tunnel",
                                                                    cls="primary", level=-1.0),
          _m("e", _line(150, 0, 600, 0, 46), cls="primary"), _m("street", _line(0, -300, 0, 300, 61), cls="residential")]
    net, sm, _lw, _pr, sol, got = _run(ms)
    _held(got)
    # (the tunnel's entrances may take a road that far off its ground, and no farther)
    assert max(abs(_z(net, sm, sol, "street", y=float(y)) - 10.0) for y in range(-300, 301, 10)) <= solve.ROAD_HOLD_M + 1e-5
    assert _z(net, sm, sol, "tube", x=0.0) <= 10.0 - gsh.headroom(ms[1]) - gsh.COVER_M + solve.ROAD_HOLD_M + 1e-5


def test_a_road_ending_near_a_tunnels_middle_is_not_joined_to_it():
    # (Suedtiroler Platz: a street ends 1.8 m off the line of the tunnel under it; the two share a map node, but at the
    # tunnel's portal, not there: no join, the street over the tunnel by its clearance. Its end meets a lane there: an
    # end the map joins to nothing driven would be open, layers' "open")
    portal = ("b", 150.0, 0.0)
    ms = [_m("w", _line(-600, 0, -150, 0, 46), cls="primary", nodes=frozenset({"a"}), node_xy=(("a", -150.0, 0.0),)),
          _m("tube", _line(-150, 0, 150, 0, 31), "tunnel", cls="primary", level=-1.0, nodes=frozenset({"a", "b"}),
             node_xy=(("a", -150.0, 0.0), portal)),
          _m("e", _line(150, 0, 600, 0, 46), cls="primary", nodes=frozenset({"b"}), node_xy=(portal,)),
          _m("street", _line(0, 1.8, 0, 300, 31), cls="residential", nodes=frozenset({"b", "s", "x"}),
             node_xy=(portal, ("s", 0.0, 300.0), ("x", 0.0, 1.8))),
          _m("lane", _line(0, 1.8, -200, 300, 31), cls="residential", nodes=frozenset({"x"}),
             node_xy=(("x", 0.0, 1.8),))]
    net = network.build(ms)
    keys = [str(m.key) for m in net.members]
    st, tu = keys.index("street"), keys.index("tube")
    assert not any({i, j} == {st, tu} for i, _si, j, _sj in net.joins)
    _net, sm, _lw, pr, sol, got = _run(ms)
    _held(got)
    assert any(w == "clear" for w, _k in pr.why)


def _under_then_over():
    # (a level-2 deck, and a road mapped under it at level 1 that turns and comes back over it at level 3 20 m on: the
    # two never joined, the road would climb 12.7 m in 40 m. Two decks joined to each other too near their one crossing
    # are a joint, layers' "joined"; this is no single crossing's joint: two clearances that cannot both hold)
    return [_m("mid", _line(-300, 0, 300, 0, 61), "deck", level=2.0),
            _m("lo", np.array([[-10.0, -300.0], [-10.0, 10.0], [10.0, 10.0]]), "deck", level=1.0),
            _m("hi", _line(10, 10, 10, -300, 63), "deck", level=3.0)]


def _contradicted(ms):
    """The problem of ms with a 5 m clearance put between two samples the map joins: two rows no height holds."""
    _net, _sm, _lw, pr = _pose(ms)
    k = next(j for j, c in enumerate(pr.couplings) if c[4] == "eq")
    return problem.Problem(pr.chains, list(pr.couplings) + [tuple(pr.couplings[k][:4]) + ("ge", 5.0)],
                           list(pr.why) + [("clear", 10 ** 6)], pr.names)


def test_the_laws_give_way_and_no_clearance_does_where_both_cannot_hold():
    # (#555, the user, 2026-12-23: a bridge's passing height never gives way; steepness and vertical curvature are weighted
    # in g beside the earthwork, "so eventually a solution is found". This place had no answer before. The laws given
    # way are named, by road, g and place)
    _net, _sm, _lw, pr, sol, got = _run(_under_then_over())
    assert got["clear_short_max"] < 1e-5 and got["join_gap_max"] < 1e-6, got
    past = sol.diagnostics["past"]
    assert past and past[0]["g"] == max(q["g"] for q in past) > 0.01, past
    assert all(q["law"] in ("grade", "curve", "drive") and "deck" in q["road"] for q in past), past
    assert all(abs(q["at"][0]) <= 300.0 and abs(q["at"][1]) <= 300.0 for q in past), past


def test_a_fast_road_gives_way_less_than_a_slow_one():
    # (#555, the user: "highway etc being naturally more resistant because a change in curvature at speed means we raise g
    # higher": two decks of one shape and one law, each to climb 5 m in the 20 m between its two joined ends)
    def most(v):
        deck = _chain(np.full(3, 10.0), [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]], 100.0, 0.5, 0.0, ground=False)
        slow = _chain(np.full(3, 10.0), [[0.0, 9.0], [10.0, 9.0], [20.0, 9.0]], 100.0, 0.5, 0.0, ground=False)
        deck["v"], slow["v"] = np.full(3, v), np.full(3, 10.0)
        end = _chain(np.full(2, 10.0), [[0.0, 5.0], [0.0, 105.0]], 0.0, 0.0, 1e6)
        pr = problem.Problem([deck, slow, end], [(0, 0, 2, 0, "eq", 0.0), (0, 2, 2, 0, "eq", 0.0), (1, 0, 2, 0, "eq", 0.0),
                                                 (1, 2, 2, 0, "eq", 0.0), (0, 1, 1, 1, "ge", 5.0)],
                             [("join", 0), ("join", 1), ("join", 2), ("join", 3), ("clear", 0)], ["deck", "slow", "end"])
        sol = solve.solve(pr)
        z = sol.z
        assert z[1] - z[4] >= 5.0 - 1e-6
        return z[1] - z[6], z[6] - z[4]           # (what each gave of the 5 m, off the end both are joined to)
    up, down = most(30.0)
    assert down > up + 1.0, (up, down)
    up, down = most(5.0)
    assert up > down + 1.0, (up, down)


def test_the_drive_law_gives_way_by_the_g_of_the_speed_it_is_written_at():
    # (#555: a major road posted at 36 km/h, its drive law written at its class's 90: priced at the posted speed, a g past
    # the law cost a fifth of it, and Casagranda's primary went to 0.35 g to save earthwork. The same place as above, both
    # decks slow and of one vertical curve law; the first has a drive law too, looser than that curve)
    deck = _chain(np.full(3, 10.0), [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]], 1000.0, 0.5, 0.0, ground=False)
    slow = _chain(np.full(3, 10.0), [[0.0, 9.0], [10.0, 9.0], [20.0, 9.0]], 1000.0, 0.5, 0.0, ground=False)
    R = 25.0 ** 2 / (laws.DRIVE_LIFT_G * laws.DRIVE_G)
    deck["drive"] = np.full(3, R)
    end = _chain(np.full(2, 10.0), [[0.0, 5.0], [0.0, 105.0]], 0.0, 0.0, 1e3)
    pr = problem.Problem([deck, slow, end], [(0, 0, 2, 0, "eq", 0.0), (0, 2, 2, 0, "eq", 0.0), (1, 0, 2, 0, "eq", 0.0),
                                             (1, 2, 2, 0, "eq", 0.0), (0, 1, 1, 1, "ge", 5.0)],
                         [("join", 0), ("join", 1), ("join", 2), ("join", 3), ("clear", 0)], ["deck", "slow", "end"])
    lp = solve.program(pr)
    rows = lp.lay["laws"]
    per = {k: {round(float(q), 6) for q, g in zip(rows["g"], rows["group"]) if g == k} for k in rows["group"]}
    assert per["drive", 0] == {round(25.0 ** 2 / laws.DRIVE_G, 6)}
    assert per["curve", 0] == per["curve", 1] == {round(10.0 ** 2 / laws.DRIVE_G, 6)}
    z = solve.solve(pr).z
    assert z[6] - z[4] > z[1] - z[6] + 1.0, z      # (the road with the drive law gives less of the 5 m)


def test_a_block_whose_laws_can_hold_keeps_them():
    # (#555: nothing is charged up to a limit, and past it the weight is over what any earthwork here saves)
    for ms in (_grid_with_bridges(), _street_and_ramp("deck", 1.0, (-300.0, -4.0), cls="trunk_link")):
        _net, _sm, _lw, _pr, sol, got = _run(ms)
        _held(got)
        assert sol.diagnostics["past"] == []


def test_a_contradiction_is_named_not_eased():
    # (the solve names where, the test side's search what contradicts: no player waits for the search, #210)
    far = [m._replace(line=m.line + np.array([5000.0, 5000.0])) for m in _grid_with_bridges()]
    pr = _contradicted(_street_and_ramp("deck", 1.0, (-300.0, -4.0)) + far)
    with pytest.raises(solve.NotSolved) as e:
        solve.solve(pr)
    assert "the area has no answer" in str(e.value) and "\n" not in str(e.value), str(e.value)
    named = solve.conflict(pr)
    # (only what contradicts: not the laws, which give way, nor the city round it)
    assert len(named) == 2 and any(ln.startswith("clearance 5.00 m") for ln in named) and \
        any(ln.startswith("join") for ln in named), named


def _chain(t, xy, R, glim, w, ground=True):
    """A hand-made chain: the samples' heights t at xy, one cubic segment over their length."""
    from grade3d import curves
    xy = np.asarray(xy, np.float64)
    s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    curve = curves.Curve([0.0, float(s_[-1])]) if s_[-1] > 0 else curves.Curve([0.0, 0.0])
    t = np.asarray(t, np.float64)
    return dict(s=s_, t=t, w=np.full(len(t), float(w)), xy=xy, R=np.full(len(t), float(R)), drive=np.zeros(len(t)), v=np.full(len(t), 10.0),
                ds=np.diff(s_), glim=np.full(len(t) - 1, float(glim)), lo=np.full(len(t), -np.inf), most=np.full(len(t), np.inf),
                tube=np.zeros(len(t), bool), ground=np.full(len(t), ground), starts=np.zeros(0), mouths=np.zeros(0), step=10.0,
                curve=curve, **dict.fromkeys(("tau", "ref"), curves.fit(curve, s_, t)))


def test_a_clearance_the_laws_cannot_make_is_held_and_each_law_that_gives_way_is_named_with_how_much():
    # (a deck 20 m long, a vertical curve of 100 m: its |z''| is 0.01 at most at the breakpoints; both ends joined to a
    # street's one sample, the middle 5 m over it needs 0.1. The joins and the clearance are the map's: the grade and the
    # curve give way, by what the deck's curve is past them)
    from grade3d import curves
    deck = _chain(np.full(3, 10.0), [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]], 100.0, 0.5, 0.0, ground=False)
    street = _chain(np.full(1, 10.0), [[10.0, 5.0]], 0.0, 0.0, 1.0)
    pr = problem.Problem([deck, street], [(0, 0, 1, 0, "eq", 0.0), (0, 2, 1, 0, "eq", 0.0), (0, 1, 1, 0, "ge", 5.0)],
                         [("join", 0), ("join", 1), ("clear", 0)], ["the deck", "the street"])
    sol = solve.solve(pr)
    assert sol.z[1] - sol.z[3] >= 5.0 - 1e-6
    assert abs(sol.z[0] - sol.z[3]) < 1e-6 and abs(sol.z[2] - sol.z[3]) < 1e-6
    past = {q["law"]: q for q in sol.diagnostics["past"]}
    assert set(past) == {"grade", "curve"} and all(q["road"] == "the deck" for q in past.values())
    c = sol.c[:deck["curve"].n_control]
    grade, bend = (np.abs(curves.basis(deck["curve"], [0.0, 20.0], d) @ c).max() for d in (1, 2))
    assert abs(past["grade"]["g"] - (grade - 0.5)) < 1e-3
    assert abs(past["curve"]["g"] - (bend - 1.0 / 100.0) * 10.0 ** 2 / 9.81) < 1e-2


def test_a_short_stricter_grade_stretch_is_held_at_its_midpoint_not_across_its_coefficient_s_span():
    # (#867, Compiegne: a car park ramp's 5 m landing at 5 % held the ramp's first 16 m to 5 %, a grade coefficient's
    # span taking the strictest law of every segment it covered. A coefficient whose span mixes laws takes the loosest
    # of them, and each stricter segment is held once more at its midpoint at its own limit: here a 4 m landing at 5 %
    # at a ramp's start, the ramp then climbing 12 m at its own 18 % grade; the strictest-over-span rule held the
    # coefficients over the whole 120 m to 5 % and could climb only 11.2 m)
    from grade3d import curves
    s = np.arange(0.0, 121.0, 4.0)
    xy = np.stack([s, np.zeros_like(s)], axis=1)
    curve = curves.Curve([0.0, 40.0, 80.0, 120.0])
    ramp = _chain(np.full(len(s), 10.0), xy, 0.0, 0.18, 0.0, ground=False)
    ramp["curve"] = curve
    ramp["glim"] = np.where(np.arange(len(s) - 1) < 1, 0.05, 0.18)      # (the first 4 m segment a 5 % landing)
    ramp["tau"] = ramp["ref"] = curves.fit(curve, s, np.full(len(s), 10.0))
    low = _chain(np.full(1, 10.0), [[0.0, 20.0]], 0.0, 0.0, 1e6)
    high = _chain(np.full(1, 22.0), [[120.0, 20.0]], 0.0, 0.0, 1e6)
    pr = problem.Problem([low, ramp, high],
                         [(0, 0, 1, 0, "eq", 0.0), (1, len(s) - 1, 2, 0, "eq", 0.0)],
                         [("join", 0), ("join", 1)], ["the low street", "the ramp", "the high street"])
    lim, mid, glm = solve._grade_span(ramp)
    assert np.allclose(lim, 0.18)                                        # (the loosest law of each mixed span)
    assert len(mid) == 1 and abs(float(mid[0]) - 2.0) < 1e-9 and abs(float(glm[0]) - 0.05) < 1e-12
    sol = solve.solve(pr)
    got = solve.measure(pr, sol)
    assert got["grade_excess_max"] < 1e-6 and got["join_gap_max"] < 1e-6, got
    g = curves.basis(curve, mid, 1) @ sol.c[1:1 + curve.n_control]
    assert abs(float(g[0])) <= 0.05 + 1e-6
    assert abs(float(sol.z[1:1 + len(s)][-1]) - 22.0) < 1e-4


def test_a_road_on_its_terrain_is_past_its_class_s_grade_the_way_the_ground_goes_alone():
    # (Vienna, Kennedybruecke's busway: tau rang where its pieces are short, 38 % at a place whose ground is flat, and the
    # limit read off it let the road climb at 19 % there. Here the ground is flat, then falls at 20 %; its class has 10 %)
    from grade3d import curves
    s = np.arange(0.0, 121.0, 4.0)
    road = _chain(10.0 - 0.2 * np.maximum(s - 60.0, 0.0), np.stack([s, np.zeros_like(s)], axis=1), 0.0, 0.10, 1.0)
    road["curve"] = curve = curves.Curve([0.0, 40.0, 80.0, 120.0])
    road["land"] = np.ones(len(s), bool)
    ringing = curves.fit(curve, s, road["t"]) + np.where(np.arange(curve.n_control) == 1, 6.0, 0.0)
    road["tau"] = road["ref"] = ringing
    rows = solve.program(problem.Problem([road], [], [], ["the road"])).lay["laws"]
    on = np.array([law == "grade" for law, _p in rows["group"]])
    assert rows["lim"][on].max() > 0.3                                   # (what tau alone would allow)
    assert np.allclose(rows["hi"][on], 0.10)                             # (it climbs nowhere: its class's)
    assert np.isclose(rows["lo"][on].min(), -0.20) and (rows["lo"][on] <= -0.10 + 1e-12).all()


def test_a_street_past_the_tunnel_it_crosses_goes_as_its_ground_however_long_its_curve_s_pieces():
    # (Goeschenen's 28da6d74, #957: an 11 % hill, its first 43 m over the Gotthard's tunnels and held to 8 % there. The curve's
    # pieces reach past that, and it climbed at 8 % for 100 m more, 1.3 m over its ground)
    from grade3d import curves
    s = np.arange(0.0, 241.0, 4.0)
    road = _chain(10.0 + 0.11 * s, np.stack([s, np.zeros_like(s)], axis=1), 0.0, 0.08, 1.0)
    road["curve"] = curve = curves.Curve(np.arange(0.0, 241.0, 40.0))
    road["land"] = s > 40.0
    road["tau"] = road["ref"] = curves.fit(curve, s, road["t"])
    lim, mid, glm = solve._grade_span(road)
    assert np.isclose(lim[0], 0.08) and np.allclose(lim[-3:], 0.11)
    assert (mid < 44.0).all() and np.allclose(glm, 0.08)                 # (each segment off its land: its class's)
    pr = problem.Problem([road], [], [], ["the street"])
    sol = solve.solve(pr)
    assert solve.measure(pr, sol)["grade_excess_max"] < 1e-6 and not sol.diagnostics["past"]
    grade = np.diff(sol.z) / np.diff(s)
    assert grade[s[1:] <= 40.0].max() < 0.08 + 2e-3 and np.allclose(grade[s[:-1] > 90.0], 0.11, atol=2e-3), grade


def test_a_road_whose_curve_is_its_ground_holds_its_grade_laws_there():
    # (AGENTS.md 3: no stricter than its terrain's own. The bounds are of the grade's control coefficients, which are past the
    # grades they stand for where those change: held to the steepest grade of the ground, a road down a bank and level at its
    # foot could not go as its ground, and stood 0.10 m over it at the foot, under a motorway's bridge)
    from grade3d import curves
    s = np.arange(0.0, 121.0, 4.0)
    road = _chain(3.0 - 1.35 * (1.0 + np.tanh((s - 60.0) / 12.0)), np.stack([s, np.zeros_like(s)], axis=1), 0.0, 0.10, 1.0)
    road["curve"] = curve = curves.Curve(np.arange(0.0, 121.0, 8.0))
    road["land"] = np.ones(len(s), bool)
    road["tau"] = road["ref"] = tau = curves.fit(curve, s, road["t"])
    assert np.abs(curves.basis(curve, s) @ tau - road["t"]).max() < curves.FIT_TOL_M
    rows = solve.program(problem.Problem([road], [], [], ["the road"])).lay["laws"]
    on = np.array([law == "grade" for law, _p in rows["group"]])
    at = (rows["M"][:, :curve.n_control] @ tau)[on]
    assert at.min() < np.diff(road["t"]).min() / 4.0 - 0.005             # (a coefficient past the ground's steepest grade)
    assert (at >= rows["lo"][on] - 1e-9).all() and (at <= rows["hi"][on] + 1e-9).all()
    assert rows["hi"][on].max() <= 0.10 + 1e-9                          # (it climbs nowhere: its class's)


def test_a_problem_with_an_answer_has_no_conflict():
    _net, _sm, _lw, pr = _pose(_grid_with_bridges())
    assert solve.conflict(pr) == []


def _hilly(xy):
    return 10.0 + 6.0 * np.sin(xy[:, 0] / 90.0) + 4.0 * np.cos(xy[:, 1] / 70.0)


def _grid_with_bridges():
    ms = []
    for k, y in enumerate(range(0, 1201, 200)):          # (east-west streets, each with a bridge over x = 600)
        ms += [_m("w%d" % k, _line(0, y, 520, y, 27)), _m("d%d" % k, _line(520, y, 680, y, 9), "deck", level=1.0),
               _m("e%d" % k, _line(680, y, 1200, y, 27))]
    ms.append(_m("mw", _line(600, -100, 600, 1300, 71), cls="motorway", kmh=100))
    return ms


def test_problem_holds_joins_equal_and_clearances_over():
    ms = [_m("a", _line(0, 0, 200, 0)), _m("x", _line(100, -100, 100, 100), "deck", level=1.0),
          _m("t", _line(200, 0, 200, 80)), _m("u", _line(200, 0, 300, -50))]
    _net, _sm, _lw, pr = _pose(ms)
    # (the two streets leaving the node at (200, 0) side by side are one pavement there, #690: each on the other's surface)
    assert {w for w, _k in pr.why} == {"join", "clear", "on"}
    for c, (what, _k) in zip(pr.couplings, pr.why):
        assert c[4] in {"join": ("eq", "grade"), "clear": ("ge",), "on": ("on",)}[what]
    clear = [c for c, (what, _k) in zip(pr.couplings, pr.why) if what == "clear"]
    assert len(clear) >= 3 and len({c[3] for c in clear}) >= 3     # (the lower held along the deck's width)


_THREADS_SCRIPT = r"""
import os, sys, threading
sys.path.insert(0, sys.argv[1])
import numpy as np
from grade3d import solve
def work():
    n = 20
    A = np.random.rand(30, n); b = np.random.rand(30)
    import scipy.sparse as sp
    lp = solve.LP(np.ones(n), sp.csr_matrix(A), b, np.full(30, np.inf), np.zeros(n), np.full(n, 10.0), [])
    assert solve.highs(lp).status == "Optimal"
for k in range(100):
    ts = [threading.Thread(target=work) for _ in range(4)]
    for t in ts: t.start()
    for t in ts:
        t.join(20)
        if t.is_alive():
            os._exit(2)
print("ok")
"""


def test_threads_that_solve_end_and_the_process_exits():
    # (a thread that ran HiGHS itself never ended on Windows, its join waiting for ever: every solve runs on the
    # process's own HiGHS threads, solve.highs. Run apart, under a limit: a hang is a failure, not a stuck suite)
    import os
    import subprocess
    import sys
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    got = subprocess.run([sys.executable, "-c", _THREADS_SCRIPT, here], capture_output=True, text=True, timeout=120)
    assert got.returncode == 0 and got.stdout.strip() == "ok", (got.returncode, got.stdout, got.stderr[-2000:])


def test_a_road_lying_along_under_a_deck_is_held_under_it_across_the_whole_intersection():
    # (#155, the user: a road is a volume as wide as its carriageway and as tall as its headroom; where two at two
    # levels intersect, the upper clears the lower. A busway along under the motorway's deck, as the A23's: their
    # centre lines never cross. Its ends join nothing driven, so within 20 m of them its height is unknown: "open")
    ms = [_m("w", _line(-700, 0, -300, 0, 41)), _m("deck", _line(-300, 0, 300, 0, 61), "deck", level=1.0),
          _m("e", _line(300, 0, 700, 0, 41)), _m("bus", _line(-100, 3, 100, 3, 21))]
    net, sm, _lw, pr, sol, got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    assert not any(lay.upper for *_x, lay in sm.crossings)              # (no line crosses another)
    need = max(lay.need for *_x, lay in sm.volumes if lay.upper is not None)
    for x in np.linspace(-75.0, 75.0, 7):
        assert _z(net, sm, sol, "deck", x=x) - _z(net, sm, sol, "bus", x=x) >= need - 1e-5
    _held(got)


def test_a_deck_crossing_a_road_at_a_shallow_angle_clears_it_along_their_overlap():
    # (#151, found at Kawazu's Nanadaru loop, #148: two roads crossing at about 3.4 deg and lying over each other for
    # 100 m and more were held apart only within the crossing's stencil, about 22 m round where their lines cross (four
    # half widths across MIN_SIN). The volumes (#155) hold the deck over the street all along where the deck's line
    # lies within the street's lanes: here 266 m, to x = +-133 m. x = +-150 m: the deck's line 4.5 m off the street's,
    # their lanes overlapping by 3.5 m, is the open question on #151, not asserted here)
    deck = np.concatenate([_line(-400, 100, -200, 6, 31), _line(-200, 6, 200, -6, 81)[1:],
                           _line(200, -6, 400, -100, 31)[1:]])
    ms = [_m("w", _line(-600, 100, -400, 100)), _m("deck", deck, "deck", level=1.0),
          _m("e", _line(400, -100, 600, -100)), _m("street", _line(-600, 0, 600, 0, 61))]
    net, sm, _lw, pr, sol, got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    _held(got)
    need = gsh.headroom(ms[3]) + gsh.deck_depth(float(np.hypot(*np.diff(deck, axis=0).T).sum()))
    for x in (-130.0, -100.0, -60.0, 0.0, 60.0, 100.0, 130.0):
        assert _z(net, sm, sol, "deck", x=x) - _z(net, sm, sol, "street", x=x) >= need - 1e-3, x


def test_twin_tracks_beside_each_other_s_short_bridges_are_no_volumes_over_each_other():
    # (Compiegne: two tracks 3.4 m apart, each over a stream on a 5 m bridge of its own, the two bridges 5 m apart: a
    # train is 3.15 m wide, so the one on its bridge is beside the other, not over it)
    def track(way, y, x0, x1):
        return [_m(way + "w", _line(-800, y, x0, y, 41), "rail"), _m(way + "b", _line(x0, y, x1, y, 3), "rail_deck",
                                                                   level=1.0),
                _m(way + "e", _line(x1, y, 800, y, 41), "rail")]
    ms = track("a", 0.0, -5.0, 0.0) + track("b", 3.4, 0.0, 5.0)
    _net, sm, _lw, pr, sol, got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    # (each track's bridge meets its own approach at its abutment: "joined", no clearance; none between the two)
    assert all(pa == pb and lay.why == "joined" for pa, _i, pb, _j, lay in sm.volumes)


def test_two_roads_side_by_side_whose_bridges_ends_are_offset_are_beside_each_other():
    # (#155, Porte Maillot: two tubes side by side, their portals 1 m apart along the road, each was asked 5.15 m over
    # the other a few metres apart and its block had no answer. One stretch of two roads overlapping holds one order;
    # asked both, the two are side by side ("beside"). Here two roads 3 m apart, each on a bridge of its own, the
    # bridges' ends 2 m apart along them: each comes off its structure onto the other's level within
    # layers.NEAR_END_M of where they overlap, so the near-end merge by the kinds decides it before beside does
    # ("merge", #318). Either way no order between them: no clearance)
    def road(way, y, x0, x1):
        return [_m(way + "w", _line(-800, y, x0, y, 41)), _m(way + "b", _line(x0, y, x1, y, 5), "deck", level=1.0),
                _m(way + "e", _line(x1, y, 800, y, 41))]
    ms = road("a", 0.0, -10.0, 10.0) + road("b", 3.0, -8.0, 12.0)
    _net, sm, _lw, pr, sol, _got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    between = [lay for pa, _i, pb, _j, lay in sm.volumes if pa != pb]
    assert between and all(lay.upper is None and lay.need == 0.0 and lay.why == "merge" for lay in between)


def test_a_tunnel_joined_to_nothing_sits_at_its_ground_where_its_clearance_lets_it():
    # (#155: a street mapped as a tunnel under a deck, joined to nothing, costs no earthwork and has no join: its height
    # was whatever vertex the LP reached, an open trench at 5.2 m under the 8 m marsh, then 0.0 m with four more rows
    # elsewhere. Among answers of one earthwork and grade change, a free piece's mean height is nearest its ground's:
    # under a deck the ground holds flat, as high as the deck's clearance lets it)
    ms = [_m("w", _line(-700, 0, -300, 0, 41)), _m("deck", _line(-300, 0, 300, 0, 61), "deck", level=1.0),
          _m("e", _line(300, 0, 700, 0, 41)), _m("tube", _line(0, -40, 0, 40, 21), "tunnel", level=-1.0)]
    net, sm, _lw, pr, sol, _got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    (p,) = [p for p, path in enumerate(net.paths) if str(net.members[path.parts[0][0]].key) == "tube"]
    need = max(lay.need for *_x, lay in sm.volumes if lay.upper is not None)
    assert np.allclose(sol.z[sm.of(p)], 10.0, atol=solve.PORTAL_HOLD_M + 1e-6)                       # (at its ground: flat 10 m)
    assert _z(net, sm, sol, "deck", x=0.0) - need >= 10.0 - 1e-3                  # (the deck clears it)


def _under_a_track(ground, planner=None):
    """(net, sm, sol, the clearance's need): a road in a 16 m tunnel under a track at ground level, flat ground with no
    cutting in it."""
    ms = [_m("rail", _line(0, -900, 0, 900, 181), "rail", cls="standard_gauge"),
          _m("tube", _line(-8, 0, 8, 0, 5), "tunnel", level=-1.0),
          _m("w", _line(-400, 0, -8, 0, 41)), _m("e", _line(8, 0, 400, 0, 41))]
    net, sm, _lw, pr, sol, _got = _run(ms, lambda xy: np.full(len(xy), ground), planner)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    need = max(float(c[5]) for c in pr.couplings if c[4] == "ge")
    assert _z(net, sm, sol, "rail", y=0.0) - _z(net, sm, sol, "tube", x=0.0) >= need - 1e-3
    return net, sm, sol, need


def test_a_tunnel_under_a_track_goes_down_for_it_and_the_track_stays_at_its_ground():
    # (Popoli's SR17: the heightmap has no cutting, and the railway stood 6 m up over the entrances kept at it)
    net, sm, sol, need = _under_a_track(10.0)
    assert abs(_z(net, sm, sol, "rail", y=0.0) - 10.0) < 0.1
    assert _z(net, sm, sol, "tube", x=0.0) < 10.0 - need + 0.2


def test_a_track_over_a_tunnel_takes_only_what_its_approaches_cannot_reach():
    # (by the sea the approaches go down to their floor, the track rises for the rest)
    import grading
    import seatiles
    floor = seatiles.SEA_E + grading.UNDER_SEA_M
    net, sm, sol, need = _under_a_track(3.0, _water_east_of(20.0))
    mouth, rail = _z(net, sm, sol, "e", x=8.0), _z(net, sm, sol, "rail", y=0.0)
    assert floor - 1e-6 <= mouth < floor + 0.2, mouth
    assert 3.0 + 0.5 < rail < 3.0 + need - 1.0, rail


def _under_a_bank(street=True):
    """(net, sm, sol): a road in a 16 m tunnel with a bank 7 m high over a part of it, and a street on the ground over the rest."""
    ms = [_m("tube", _line(-8, 0, 8, 0, 5), "tunnel", level=-1.0)._replace(under=True), _m("w", _line(-400, 0, -8, 0, 41)), _m("e", _line(8, 0, 400, 0, 41))]
    ms += [_m("street", _line(-4, -300, -4, 300, 61), cls="residential")] if street else []
    bank = lambda xy: np.where((np.abs(xy[:, 0] - 4.0) < 2.5) & (np.abs(xy[:, 1]) < 25.0), 17.0, 10.0)
    net, sm, _lw, _pr, sol, _got = _run(ms, bank)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    return net, sm, sol


def test_an_entrance_under_a_street_yields_and_the_street_stays_at_its_ground():
    # (#957, AGENTS.md 1 and 3: under the bank the tunnel has room at its entrances' height, under the street none. With the entrances
    # held first the street stood up over them, as the two carriageways of Italy's SS675 over a service road's, 3.8 m farther up)
    net, sm, sol = _under_a_bank()
    assert abs(_z(net, sm, sol, "street", y=0.0) - 10.0) < 0.1
    assert _z(net, sm, sol, "tube", x=-8.0) < 10.0 - 4.0


def test_an_entrance_with_nothing_in_the_way_is_at_its_roads_line():
    net, sm, sol = _under_a_bank(street=False)
    for x in (-8.0, 8.0):
        assert abs(_z(net, sm, sol, "tube", x=x) - 10.0) < 2 * solve.PORTAL_HOLD_M


def test_an_approach_stays_near_its_ground_where_its_mouth_reads_a_cliff():
    # (AGENTS.md 1, #386, #436: the last 25 m before the mouth read 12 m up. Free to, the approach stood 4.8 m over its ground 50 m out
    # for an entrance at the cliff's)
    ms = [_m("w", _line(-500, 0, 0, 0, 51)), _m("tube", _line(0, 0, 300, 0, 31), "tunnel", level=-1.0), _m("e", _line(300, 0, 700, 0, 41))]
    elev = lambda xy: np.where((xy[:, 0] > 12.0) & (xy[:, 0] < 288.0), 70.0, 10.0 + 12.0 * np.clip((xy[:, 0] + 29.0) / 4.0, 0.0, 1.0) * (xy[:, 0] < 150.0))
    net, sm, _lw, pr, sol, _got = _run(ms, elev)
    (p,) = {int(net.at[i][0]) for i in range(len(ms))}
    c, z = pr.chains[p], sol.z[sm.of(p)]
    lp = solve.program(pr)
    assert abs(lp.lay["portals"][0][2] - 22.0) < 0.1                  # (the entrance is asked for up there)
    lp.first, lp.held, lp.ahead = lp.ahead.first, lp.ahead.held, None  # (no entrance held)
    free = np.asarray(lp.lay["Z"] @ solve.highs(lp).x[:lp.lay["N"]]).ravel()
    on, t = np.asarray(c["ground"], bool), np.asarray(c["t"], float)
    assert (np.abs(z - t) - np.abs(free - t))[on].max() <= solve.ROAD_HOLD_M + 1e-5
    assert _z(net, sm, sol, "w", x=-70.0) < 10.5 and _z(net, sm, sol, "tube", x=0.0) < 22.0 - 3.0


def _alone_in_a_tunnel(elev, under=True, length=60.0):
    """(net, sm, sol): a road in a tunnel, nothing over it, its approaches 400 m long."""
    h = length / 2.0
    ms = [_m("tube", _line(-h, 0, h, 0, 13), "tunnel", level=-1.0)._replace(under=under),
          _m("w", _line(-400 - h, 0, -h, 0, 41)), _m("e", _line(h, 0, 400 + h, 0, 41))]
    net, sm, _lw, _pr, sol, _got = _run(ms, elev)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    return net, sm, sol


NEED = gsh.HEADROOM_M + gsh.HEADROOM_MARGIN_M + gsh.COVER_M


def test_a_tunnel_on_flat_ground_goes_down_with_its_entrances_until_its_roof_is_under_it():
    # (the user, 2026-12-24: "the road is marked as tunnel so has to be under the ground level")
    net, sm, sol = _alone_in_a_tunnel(lambda xy: np.full(len(xy), 10.0))
    for x in (-30.0, 0.0, 30.0):
        assert _z(net, sm, sol, "tube", x=x) < 10.0 - NEED + 0.2
    assert abs(_z(net, sm, sol, "w", x=-400.0) - 10.0) < 0.1          # (the approach is back on its ground)


def test_a_passage_through_a_building_stays_on_the_ground():
    # (OSM's tunnel=building_passage: a tunnel to Overture, at no layer under 0)
    net, sm, sol = _alone_in_a_tunnel(lambda xy: np.full(len(xy), 10.0), under=False)
    assert abs(_z(net, sm, sol, "tube", x=0.0) - 10.0) < 0.05


def test_a_tunnel_into_a_hill_or_in_a_cutting_the_heightmap_shows_keeps_its_entrances():
    # (a hill over it, 1 in 2 from its mouths; a hillside on one side alone, a snow shed's; and its own cutting 6 m deep,
    # the heightmap read with the lid off)
    for elev in (lambda xy: 10.0 + np.clip((30.0 - np.abs(xy[:, 0])) * 0.5, 0.0, 12.0),
                 lambda xy: 10.0 + np.clip((xy[:, 1] - 6.0) * 0.8, 0.0, 30.0),
                 lambda xy: np.where(np.abs(xy[:, 1]) < 9.0, 10.0, 16.0)):
        net, sm, sol = _alone_in_a_tunnel(elev)
        assert np.allclose(sol.z, _alone_in_a_tunnel(elev, under=False)[2].z, atol=0.02)


def test_a_tunnel_begins_at_its_roads_ground_where_a_viaduct_s_approach_costs_nothing():
    # (Popoli's two motorway tunnels, #957: 20 m of road between the viaduct over the valley's roads and the mouth, all of it within
    # the viaduct's reach and free, so no entrance was held there: they began 3.8 m under their road's ground)
    ms = [_m("w", _line(-700, 0, -200, 0, 51)), _m("deck", _line(-200, 0, -20, 0, 19), "deck", level=1.0),
          _m("approach", _line(-20, 0, 0, 0, 3)), _m("tube", _line(0, 0, 300, 0, 31), "tunnel", level=-1.0),
          _m("e", _line(300, 0, 700, 0, 41)), _m("street", _line(-100, -300, -100, 300, 61), cls="residential")]

    def elev(xy):
        x = xy[:, 0]
        return np.where((x > 12.0) & (x < 288.0), 50.0, np.interp(x, [-200.0, -190.0, -30.0, -20.0, 298.0, 320.0], [10.0, 0.0, 0.0, 14.0, 14.0, 4.0]))
    net, sm, lw, _pr, sol, _got = _run(ms, elev)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    p = net.at[[str(m.key) for m in net.members].index("approach")][0]
    k = np.flatnonzero(np.abs(sm.xy[sm.of(p)][:, 0] + 10.0) < 9.0)
    assert (lw.w[sm.of(p)][k] == 0).all()                       # (its earthwork costs nothing)
    assert abs(_z(net, sm, sol, "tube", x=0.0) - 14.0) < 0.1


def test_an_entrance_past_a_viaduct_gives_way_as_little_as_the_laws_need():
    # (AGENTS.md 1: the grade and curve laws can't bring the road from over the street back to its ground by the mouth, 45 m on. It
    # comes down on its curve, then as steep as its class may, and what is left is the entrance's: #957)
    ms = [_m("w", _line(-700, 0, -100, 0, 61)), _m("deck", _line(-100, 0, -20, 0, 9), "deck", level=1.0),
          _m("approach", _line(-20, 0, 0, 0, 3)), _m("tube", _line(0, 0, 300, 0, 31), "tunnel", level=-1.0),
          _m("e", _line(300, 0, 700, 0, 41)), _m("street", _line(-45, -300, -45, 300, 61), cls="residential")]
    elev = lambda xy: np.where((xy[:, 0] > 12.0) & (xy[:, 0] < 288.0), 60.0, 10.0)
    net, sm, _lw, pr, sol, got = _run(ms, elev)
    p = net.at[[str(m.key) for m in net.members].index("approach")][0]
    x, z, c = sm.xy[sm.of(p)][:, 0], sol.z[sm.of(p)], pr.chains[p]
    mouth = _z(net, sm, sol, "tube", x=0.0)
    lp = solve.program(pr)                                       # (the lowest the mouth can be with every law held)
    n = len(lp.lay["laws"]["lim"])
    base = lp.lay["base"]
    lp.col_hi[base:base + 4 * n] = 0.0
    row = np.asarray(lp.lay["Z"][int(lp.lay["off"][p]) + int(np.abs(x).argmin())].todense()).ravel()
    lp.cost[:] = 0.0
    lp.cost[:len(row)] = row
    lp.first, lp.held = None, []
    least = float(row @ solve.highs(lp).x[:len(row)])
    assert got["clear_short_max"] < 1e-5 and got["curve_excess_max"] < 1e-6, got
    # (the entrance buys no grade: the first solve, for the entrances, leaves none past its law. The second weighs a grade past its
    # law against the earth it saves, solve.LAW_W: 0.0024 g in the tube for the road's fill behind it. 0.003 is that and no more)
    first = solve.program(pr)
    first.cost, first.first, first.held = first.first, None, []
    assert solve.highs(first).x[base:base + 4 * n].max() < 1e-6 and got["grade_excess_max"] < 0.003, got
    assert 10.5 < mouth < 10.0 + max(float(q[5]) for q in pr.couplings if q[4] == "ge")
    assert abs(mouth - least) < 2 * solve.PORTAL_HOLD_M, (mouth, least)

def test_a_road_whose_leaning_moves_no_earth_stands_level_across():
    # (Tamar's link on its bridge's approach, #957: its cross slope there cost nothing and was 2 % one way or the other)
    ms = [_m("w", _line(-300, 0, -40, 0, 27)), _m("deck", _line(-40, 0, 40, 0, 9), "deck", level=1.0), _m("e", _line(40, 0, 300, 0, 27)),
          _m("under", _line(0, -300, 0, 300, 61)), _m("side", _line(60, 0, 300, 120, 25))]
    _net, _sm, _lw, pr = _pose(ms)
    lp = solve.program(pr)
    col = np.unique(lp.lay["E"].tocoo().col)
    cost = solve._scaled(lp.cost)[0]                              # (as HiGHS reads it, whose least is 1e-7)
    A = lp.A.tocsc()
    assert len(col)
    for c in col.tolist():                                       # (each cross slope's own off-level columns cost something)
        rows = A[:, [c]].tocoo().row
        ref = [r for r in rows.tolist() if lp.groups[r] is None and (A.getrow(r) if hasattr(A, "getrow") else A[[r]]).nnz == 3]
        assert any(cost[A[[r]].tocoo().col].max() > 1e-6 for r in ref), c

def _viaduct(ms, elev):
    """(net, sm, pr, sol, got) of a solved network whose laws and joins hold."""
    net, sm, _lw, pr, sol, got = _run(ms, elev)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    _held(got)
    return net, sm, pr, sol, got


def test_the_hill_over_a_tunnel_is_no_ground_of_the_road_before_its_mouth():
    # (Vienna's A23: its ground 3 m up before the mouth, and the entrance and the road with it)
    net = network.build([_m("w", _line(-300, 0, 0, 0, 31)), _m("t", _line(0, 0, 200, 0, 21), "tunnel", level=-1.0), _m("e", _line(200, 0, 500, 0, 31))])
    sm = samples.sample(net, layers.order(net))
    raw = np.where((sm.xy[:, 0] > 0.0) & (sm.xy[:, 0] < 200.0), 30.0, 10.0)
    inside = np.array([m.kind == "tunnel" for m in net.members], bool)[sm.member]
    g = ground.smooth(sm, raw, inside)
    assert np.allclose(g[~inside], 10.0, atol=1e-6)
    assert g[inside].max() > 29.0, "the hill is the tunnel's own ground"
    assert ground.smooth(sm, raw)[~inside].max() > 11.0, "it does reach the road where the two are smoothed as one"
    # (nor is the hillside the heightmap reads just before the mouth; an approach going down to it keeps its own ground)
    x = sm.xy[:, 0]
    face = np.where((x > -10.0) & (x <= 0.0), 14.0, raw)
    assert np.allclose(ground.smooth(sm, face, inside)[~inside], 10.0, atol=1e-6)
    down = np.where(x <= 0.0, 10.0 - 0.05 * np.clip(x + 100.0, 0.0, None), raw)
    assert ground.smooth(sm, down, inside)[(x > -9.0) & (x <= 0.0) & ~inside].max() < 5.8


def test_a_viaduct_with_one_ramp_to_the_ground_does_not_float():
    # (#941, Nanpu Bridge: one ramp down to a road took the millionth that holds a structure's height off the whole
    # viaduct, and its decks stood 109 m over the ground. The approach climbs 6 % to its landing: the terrain's curve,
    # going on at that slope past the last ground, is 36 m up at the deck's far end)
    ground_at = lambda xy: 10.0 + 0.06 * np.clip(xy[:, 0] + 300.0, 0.0, 300.0)
    ms = [_m("w", _line(-600, 0, 0, 0, 61)), _m("deck", _line(0, 0, 600, 0, 61), "deck", level=1.0)]
    net, sm, _pr, sol, _got = _viaduct(ms, ground_at)
    assert _z(net, sm, sol, "deck", x=600.0) < 28.0 + 3.0       # (level past its one landing, at 28 m, once eased)


def test_a_deck_between_two_landings_over_low_ground_follows_their_line():
    # (#941: over a valley 40 m deep, landings at 10 and 22 m: the deck's height is the line between them)
    ground_at = lambda xy: np.where(np.abs(xy[:, 0]) < 295.0, -30.0, 16.0 + 6.0 * np.sign(xy[:, 0]))
    ms = [_m("w", _line(-700, 0, -300, 0, 41)), _m("deck", _line(-300, 0, 300, 0, 61), "deck", level=1.0),
          _m("e", _line(300, 0, 700, 0, 41))]
    net, sm, _pr, sol, _got = _viaduct(ms, ground_at)
    for x in (-150.0, 0.0, 150.0):
        assert abs(_z(net, sm, sol, "deck", x=x) - (16.0 + 6.0 * x / 300.0)) < 1.0, x
    # (and back on it past the street it rises over: it stood 4.6 m over its line 250 m on)
    ms = ms + [_m("street", _line(-150, -300, -150, 300, 61))]
    net, sm, _pr, sol, _got = _viaduct(ms, lambda xy: np.full(len(xy), 10.0))
    assert _z(net, sm, sol, "deck", x=100.0) < 11.0


def test_a_ground_approach_between_two_decks_stays_at_its_terrain():
    # (#941, AGENTS.md 3: the road between two decks over streets may rise at no cost to clear them (laws.yields), but
    # its height is measured from its terrain, not from the line between the decks' landings: here a dip 3 m deep)
    dip = lambda xy: 10.0 - 3.0 * np.clip((200.0 - np.abs(xy[:, 0])) / 100.0, 0.0, 1.0)
    ms = [_m("w", _line(-900, 0, -420, 0, 49)), _m("d1", _line(-420, 0, -380, 0, 5), "deck", level=1.0),
          _m("mid", _line(-380, 0, 380, 0, 77)), _m("d2", _line(380, 0, 420, 0, 5), "deck", level=1.0),
          _m("e", _line(420, 0, 900, 0, 49)),
          _m("s1", _line(-400, -300, -400, 300, 61)), _m("s2", _line(400, -300, 400, 300, 61))]
    net, sm, pr, sol, _got = _viaduct(ms, dip)
    (ch,) = [c for c, path in zip(pr.chains, net.paths) if any(str(net.members[q[0]].key) == "mid" for q in path.parts)]
    assert (np.asarray(ch["w"])[ch["ground"]] == 0).any()       # (a stretch of it does cost nothing)
    assert abs(_z(net, sm, sol, "mid", x=0.0) - 7.0) < 0.3


def _street_and_ramp(kind, level, start, cls="service"):
    """A street on the ground along x, and a ramp of kind (a tunnel, a deck) and class cls from start (x, y) running into
    it at a shallow angle, up to its node on the street at (0, 0): its last 28 m inside the street's width."""
    line = [list(start), [-28.0, -4.0], [0.0, 0.0]]
    n = int(np.hypot(*np.diff(np.asarray(line), axis=0).T).sum() / 2.0) + 1
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(np.asarray(line), axis=0).T))]
    t = np.linspace(0.0, s[-1], n)
    ramp = np.stack([np.interp(t, s, np.asarray(line)[:, 0]), np.interp(t, s, np.asarray(line)[:, 1])], axis=1)
    return [_m("street", _line(-600, 0, 600, 0, 121), cls="primary", kmh=30),
            _m("ramp", ramp, kind, cls=cls, level=level)]


@pytest.mark.parametrize("kind,level", [("tunnel", -1.0), ("deck", 1.0)])
def test_a_ramp_is_not_held_under_or_over_the_street_it_merges_into(kind, level):
    # (#199, Issy's car park on Rue Aristide Briand: its exit, a tunnel up to its node on the street, runs inside the
    # street's width for its last 28 m. The pairs from 21 m out were held 5.15 m under the street, the street's own
    # 14 % counted with the ramp's 17 % as what parts them: 0.33 m more than the two can, and the block had no answer;
    # where they can, the street is bent for the room. Yokohama's link, a deck beside the motorway it joins 28 m on,
    # the same over it. Here the ramp comes from the side, 28 m of it inside the street: nowhere can its own grade
    # part them)
    ms = _street_and_ramp(kind, level, (-200.0, -60.0))
    net, sm, _lw, pr, sol, got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    between = [lay for pa, _i, pb, _j, lay in sm.volumes if pa != pb]
    assert between and all(lay.upper is None for lay in between)
    assert {lay.why for lay in between} == {"merge", "joined"}
    p = net.at[[str(m.key) for m in net.members].index("street")][0]
    assert np.abs(sol.z[sm.of(p)] - 10.0).max() < 1e-6         # (the street lies on its ground)
    _held(got)


def test_a_tunnel_long_under_the_street_it_joins_is_under_it_from_where_its_own_grade_gets_it_there():
    # (a tube 300 m under the street it surfaces into is under it: the merge is the last stretch only, as far as the
    # tube's own grade needs for the clearance)
    ms = _street_and_ramp("tunnel", -1.0, (-300.0, -4.0))
    net, sm, _lw, pr, sol, got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    g = gsh.max_grade(ms[1])
    held = [(lay, float(-sm.xy[sm.of(pa)][i][0])) for pa, i, pb, _j, lay in sm.volumes if pa != pb]
    need = max(lay.need for lay, _x in held)
    assert need > 0
    for lay, x in held:
        # (x: m back from the node along the street, the ramp's own way there a little longer; its other end is
        # joined to nothing driven: within 20 m of it "open")
        if need / g + 8.0 < x < 270.0:
            assert lay.upper is not None, (x, lay.why)
        elif x < need / g - 8.0:
            assert lay.upper is None and lay.why in ("merge", "joined"), (x, lay.why)
    assert _z(net, sm, sol, "street", x=-150.0) - _z(net, sm, sol, "ramp", x=-150.0) >= need - 1e-5
    _held(got, sol)


def test_a_link_deck_leaving_the_street_it_runs_along_climbs_onto_its_grade_on_its_drive_curve():
    # (#725, Shanghai: the trunk_link onto the Beiheng elevated leaves Tianmu West Road along the road's own line, a deck
    # from 54 m on. At its 12 % it climbs the 6.35 m clearance in 53 m, so the pairs from there were held over the road;
    # leaving the road level with it, on its 400 m drive curve, it climbs 3.6 m in 54 m, and the block had no answer.
    # The merge is as far as its grade, eased in on its curve, needs)
    from grade3d import laws as _laws
    ms = _street_and_ramp("deck", 1.0, (-300.0, -4.0), cls="trunk_link")
    net, sm, _lw, pr, sol, got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    g, rad, _kmh, drive = _laws.law_of(ms[1])
    r = max(rad, drive)
    held = [(lay, float(-sm.xy[sm.of(pa)][i][0])) for pa, i, pb, _j, lay in sm.volumes if pa != pb]
    need = max(lay.need for lay, _x in held)
    ease = need / g + g * r / 2.0         # (m from the node: need = g (x - g r / 2), its grade reached at g r)
    assert g * r < ease and ease > need / g + 15.0
    for lay, x in held:
        if ease + 8.0 < x < 270.0:
            assert lay.upper is not None, (x, lay.why)
        elif x < ease - 8.0:
            assert lay.upper is None and lay.why in ("merge", "joined"), (x, lay.why)
    _held(got)


def _one_surface(net, sm, sol, a, b, d, xs):
    """The cross slope between the lines of the roads a and b, d m apart along x, at each of xs: within the camber limit, and
    changing along them no faster than surfaces eases it."""
    import grading
    from grade3d import surfaces
    e = np.array([_z(net, sm, sol, b, x=x) - _z(net, sm, sol, a, x=x) for x in xs]) / d
    assert np.abs(e).max() <= grading.BANK_E_MAX + 1e-6, e
    assert np.abs(np.diff(e) / np.diff(xs)).max() <= max(surfaces.EASE_GRADE) + 1e-6, e
    return e


def test_two_roads_at_one_level_are_no_volumes_whatever_they_overlap():
    # (no clearance between them: one pavement, #690)
    ms = [_m("a", _line(-300, 0, 300, 0, 61)), _m("b", _line(-200, 4, 200, 4, 41))]
    net, sm, _lw, pr, sol, _got = _run(ms)
    assert sm.volumes == [] and pr.couplings and {c[4] for c in pr.couplings} == {"on"}
    _one_surface(net, sm, sol, "a", "b", 4.0, np.linspace(-190.0, 190.0, 20))


def test_two_roads_on_the_ground_whose_carriageways_overlap_are_one_pavement_and_two_apart_are_not():
    # (#690, #321: Perth's roundabout and the slip lane 7 m off, 1.6 m apart in height; the ground between them tilts 1.2 m
    # across 8 m, a 15 % lean the real road does not have: one height where they overlap)
    def tilted(xy):
        return 10.0 + 0.15 * (np.asarray(xy)[:, 1] - 0.0)
    ms = [_m("a", _line(-100, 0, 100, 0, 41)), _m("b", _line(-100, 6, 100, 6, 41))]
    net, sm, _lw, pr, sol, got = _run(ms, tilted)
    assert got["lean_excess_max"] < 1e-6 and {c[4] for c in pr.couplings} == {"on"}
    # (one surface within the banking limit, the coordinator's ruling on #690: no step between the two, one cross slope of
    # grading.BANK_E_MAX, not one height; the 15 % ground between them is not driveable)
    import grading
    e = _one_surface(net, sm, sol, "a", "b", 6.0, np.linspace(-90.0, 90.0, 19))
    assert np.allclose(e, grading.BANK_E_MAX, atol=1e-6)
    ms = [_m("a", _line(-100, 0, 100, 0, 41)), _m("b", _line(-100, 60, 100, 60, 41))]
    net, sm, _lw, pr, sol, got = _run(ms, tilted)
    assert pr.couplings == []
    assert _z(net, sm, sol, "b", x=0.0) - _z(net, sm, sol, "a", x=0.0) > 5.0      # (each on its ground)


def _ramp_beside_street(first):
    # (a ramp coming up the line x = 3 from 300 m south, beside a street that runs on north; it joins the street at its
    # node, 200 m on: its last 60 m on the ground, the first 240 m of the kind `first`)
    return [_m("street", _line(3, -300, 3, 600, 181), cls="primary", kmh=30),
            _m("ramp", _line(-5, -300, -5, -60, 49), first, cls="service", level=-1.0 if first == "tunnel" else 0.0),
            _m("up", np.r_[_line(-5, -60, -5, -2, 30), _line(3, 0, 3, 0, 1)], "ground", cls="service")]


def test_a_tunnel_s_ground_approach_is_not_one_pavement_with_the_street_it_climbs_beside():
    # (#708, Vienna block (0, 6): a tunnel's ground approach, held to within 0.1 m of the street it passes 3.95 m under
    # by #691's one pavement, could not climb out in the 16 m it had: no answer, HiGHS "Not Set". An approach is a path's
    # ground run from one of its tunnel or deck ends back to its nearest join: a pair with the street where exactly one of
    # the two is on an approach is none, a pair whose foot is on a tunnel or a deck is none)
    def pairs(first):
        net = network.build(_ramp_beside_street(first))
        sm = samples.sample(net, layers.order(net))
        ramp = net.at[[str(m.key) for m in net.members].index("up")][0]
        street = net.at[[str(m.key) for m in net.members].index("street")][0]
        return net, sm, ramp, [c for c in sm.shared if c[0] == ramp and c[2] == street]
    _n, _s, _r, ground_first = pairs("ground")
    net, sm, ramp, tunnel_first = pairs("tunnel")
    assert ground_first and len(tunnel_first) < len(ground_first)
    approach = samples.approaches(net, sm)
    assert approach[sm.of(ramp)].any() and not approach[sm.of(ramp)][-1]      # (not its join's own sample)
    assert all(not approach[sm.off[c[0]] + c[1]] for c in tunnel_first)
    _net, _sm, _lw, _pr, sol, _got = _run(_ramp_beside_street("tunnel"))
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics


def test_a_tunnel_leaving_one_carriageway_under_the_other_of_one_pavement_is_joined_there():
    # (#714, Marseille's Vieux-Port, drivability's block (-1, -1): a trunk's two carriageways 3 m apart, held as one
    # surface, and a service tunnel leaving a node of one of them under the other 3 m on. layers.Reach saw only the map's
    # joins and asked the other carriageway 5.85 m over the tunnel there: no answer. Two carriageways held as one pavement
    # are one road for anything joined to either: the crossing is "joined", no clearance)
    ms = [_m("a", _line(-200, 0, 200, 0, 81), cls="trunk"), _m("b", _line(-200, 3, 200, 3, 81), cls="trunk"),
          _m("svc", _line(0, 3, 0, -80, 18), "tunnel", "service", level=-1.0),
          _m("svc_up", _line(0, -80, 0, -200, 25), cls="service")]
    net = network.build(ms)
    keys = [str(m.key) for m in net.members]
    a, svc = keys.index("a"), keys.index("svc")
    lay = [x for x in layers.order(net) if {x.a, x.b} == {a, svc}]
    assert lay and all(x.upper is not None for x in lay), "the map's joins alone part them: a clearance"
    sm = samples.sample(net, layers.order(net))
    assert any(c[0] != c[2] for c in sm.shared), "the carriageways are one pavement"
    got = [x for *_r, x in sm.crossings if {x.a, x.b} == {a, svc}]
    assert got and all(x.upper is None and x.why == "joined" for x in got), got
    assert not [x for *_r, x in sm.volumes if {x.a, x.b} == {a, svc} and x.upper is not None]
    _net, _sm, _lw, _pr, sol, got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    _held(got)


_HELIX_UP = [(25.1, 26.3), (25.1, 26.4), (25.5, 28.1), (28.4, 31.0), (32.2, 31.0), (40.9, 24.8)]
_HELIX_DOWN = [(22.2, 24.8), (26.7, 30.6), (30.1, 31.8), (32.6, 31.8), (34.7, 29.8), (35.9, 26.9), (35.9, 23.1),
               (33.4, 20.6), (31.8, 20.2), (30.1, 19.8), (26.8, 21.4), (25.1, 24.3), (25.1, 26.3)]


def _helix():
    return [_m("lead", _line(140.9, 24.8, 40.9, 24.8, 21), "deck", "service", level=1.0),
            _m("up", _HELIX_UP, "deck", "service", level=2.0),
            _m("down", _HELIX_DOWN, "deck", "service", level=1.0),
            _m("away", _line(22.2, 24.8, -12.3, -20.1, 13), cls="service")]


def _sea_crossing(ground, planner=None):
    # (a motorway's short deck over a residential street, both on flat ground at the given height, the deck's ends at
    # junctions with other motorways. AGENTS.md 3: "a road that is neither an overpass nor a tunnel stays at ground level
    # ... it is not dug under its ground, nor lifted off it, to make room for another structure": the street keeps its
    # ground and the deck rises, its junctions' motorways with it (solve's "under" rows; the coordinator, #716: these
    # tests once had the street dip under it). The sea 20 m east of the street unless planner says where the water is)
    h = SEA_DECK_M / 2.0
    ms = [_m("w", _line(-400, 0, -h, 0), cls="motorway"), _m("deck", _line(-h, 0, h, 0, 7), "deck", "motorway", 1.0),
          _m("e", _line(h, 0, 400, 0), cls="motorway"), _m("street", _line(0, -300, 0, 300), cls="residential"),
          _m("w2", _line(-h, 0, -250, -220), cls="motorway"), _m("e2", _line(h, 0, 250, 220), cls="motorway")]
    return ms, _run(ms, lambda xy: np.full(len(xy), ground), _water_east_of(20.0) if planner is None else planner)


def _street_keeps_its_ground(ms, net, sm, sol, got, ground):
    """The street under _sea_crossing's deck on its ground (to the fit's tolerance), the deck over it by its need."""
    from grade3d import curves
    _held(got, sol)
    assert got["under_short_max"] < 1e-6, got
    street = _z(net, sm, sol, "street", y=0.0)
    assert street >= ground - curves.FIT_TOL_M - 1e-6, street
    need = gsh.headroom(ms[3]) + gsh.deck_depth(SEA_DECK_M)
    assert _z(net, sm, sol, "deck", x=0.0) - street >= need - 1e-5


def test_a_road_crossing_over_itself_is_held_over_its_other_pass_not_over_its_own_stretch():
    # (#226: the crossing's sample windows, extended across the angle as if both roads were straight, ran toward each
    # other along the one road, and every window sample was paired with the crossing's other sample: the level-2 piece
    # 5 m over the level-1 piece 20 m further along it, which no grade holds; every block round it had no answer, and
    # every road tile there failed)
    net, sm, _lw, pr, sol, got = _run(_helix())
    assert len(net.paths) == 1, "the helix is one road"
    assert any(pa == pb and lay.upper for pa, _ia, pb, _ib, lay in sm.crossings), "it crosses over itself"
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    _held(got)
    s = sm.s[sm.of(0)]
    for (_pu, iu, _pl, il, kind, _need), why in zip(pr.couplings, pr.why):
        if kind == "ge":
            assert abs(float(s[iu]) - float(s[il])) > 30.0, ("held over its other pass only", why, s[iu], s[il])


def test_a_crossing_holds_its_clearance_only_where_one_road_stands_over_the_other():
    # (#723, the coordinator on #803: two levels beside each other are side by side with a wall between, not stacked.
    # The crossing's windows assume both lines straight; a deck crossing a street at 20 deg and turning north 5 m past
    # it left its window samples up to 12 m beside the street, each asked over it: Compiegne's car park ramp turning
    # onto its ring 5 m beside its aisle's tunnel mouth was asked 2.6 m over it there, and its block had no answer)
    a = np.radians(20.0)
    bend = np.array([5.0, 5.0 * np.tan(a)])
    deck = np.vstack([np.stack([np.linspace(-60.0, bend[0], 14), np.linspace(-60.0 * np.tan(a), bend[1], 14)], axis=1),
                      np.stack([np.full(12, bend[0]), np.linspace(bend[1] + 5.0, 60.0, 12)], axis=1)])
    ms = [_m("street", _line(-100, 0, 100, 0, 41), cls="residential"), _m("deck", deck, "deck", "service", 1.0)]
    net, sm, _lw, pr = _pose(ms)
    assert any(lay.upper for *_x, lay in sm.crossings), "the deck crosses over the street"
    half = {str(m.key): float(m.half) + problem.CLEAR_PAD_M for m in net.members}
    lines = {p: sm.xy[sm.of(p)] for p in range(len(net.paths))}
    names = {net.at[i][0]: str(m.key) for i, m in enumerate(net.members)}
    pairs = [(c, w) for c, w in zip(pr.couplings, pr.why) if c[4] == "ge" and w[0] == "clear"]
    assert pairs, "the deck is held over the street"
    for (pu, iu, pl, il, _k, _need), why in pairs:
        # (within its half of the other's line, or the next sample out: the step across the footprint's edge)
        up, lo = lines[pu][iu], lines[pl][il]
        assert problem._off_line(lo, lines[pu])[0] <= half[names[pu]] + sm.h[pl] + 1e-6, ("the street under the deck",
                                                                                         why, lo)
        assert problem._off_line(up, lines[pl])[0] <= half[names[pl]] + sm.h[pu] + 1e-6, ("the deck over the street",
                                                                                         why, up)


def _hillside(xy):
    """Flat at 10 m south of y = 0, rising 10 % to the north."""
    return 10.0 + 0.1 * np.maximum(np.asarray(xy, np.float64)[:, 1], 0.0)


def _slip_road():
    """A motorway along x on flat ground and a slip road leaving its node at (0, 0) at 14 degrees, up a hillside."""
    return [_m("main", _line(-300, 0, 300, 0, 151), cls="motorway"),
            _m("slip", _line(0, 0, 194, 48.5, 51), cls="service")]


def _water_east_of(x0, level=0.0):
    """A planner whose water (seacarve.SeaCarver.water: depth, level) lies east of x0 m in its frame, at level (the
    sea's surface: seacarve.SEA_E)."""
    import geodesy
    from types import SimpleNamespace
    frame = geodesy.EnuFrame(45.0, 10.0)

    def water(la, lo):
        e, _n, _ = frame.geodetic_to_enu(np.asarray(la, np.float64), np.asarray(lo, np.float64), 0.0)
        wet = np.asarray(e) > x0
        return np.where(wet, 5.0, 0.0), np.where(wet, level, np.nan)
    return SimpleNamespace(frame=frame, water=water)


SEA_DECK_M = 60.0       # m: the held deck's length in _sea_crossing


def test_a_road_away_from_the_sea_has_no_floor():
    # (seatiles splits the tiles away from a road dug under the sea that has no sea within LOW_ROAD_SHORE_M: no water
    # over it, so no floor; nor by a basin over the sea: Boston's Charles behind its dam, the Storrow Drive links)
    for planner in (_water_east_of(300.0), _water_east_of(20.0, level=2.0)):
        ms, (net, sm, lw, _pr, sol, got) = _sea_crossing(1.5, planner)
        assert np.all(np.isneginf(lw.lo[sm.of(net.at[3][0])])), "no floor under the street"
        _street_keeps_its_ground(ms, net, sm, sol, got, 1.5)


def test_a_road_on_dry_ground_by_the_sea_is_never_dug_under_its_surface():
    # (#515, #518: Perth's freeways by the Swan River, on ground 1-3 m up, dug under the sea that floods the square)
    import grading
    import seatiles
    floor = seatiles.SEA_E + grading.UNDER_SEA_M
    ms, (net, sm, lw, _pr, sol, got) = _sea_crossing(1.5)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    assert got["floor_short_max"] < 1e-6, got
    street = sol.z[sm.of(net.at[3][0])]
    assert street.min() >= floor - 1e-6, street.min()
    _street_keeps_its_ground(ms, net, sm, sol, got, 1.5)
    lo = lw.lo[sm.of(net.at[3][0])]
    assert np.allclose(lo, floor)


def test_a_crest_by_the_sea_is_cut_by_its_laws_no_deeper_than_its_floor():
    # (the floor's own case, #716: a primary's drive law cuts a 1.5 m spike of its ground on land at the sea's level;
    # inland the cut goes 0.3 m and more under where the floor would be, by the sea the crest is held at the floor)
    import grading
    import seatiles
    floor = seatiles.SEA_E + grading.UNDER_SEA_M
    spike = lambda xy: 1.5 * np.maximum(0.0, 1.0 - np.abs(np.asarray(xy, np.float64)[:, 1]) / 10.0)
    top = {}
    for name, planner in (("sea", _water_east_of(20.0)), ("inland", _water_east_of(300.0))):
        linenet.reset()
        ms = [_m("road", _line(0, -300, 0, 300, 151), cls="primary", kmh=90)]
        net, sm, lw, _pr, sol, got = _run(ms, spike, planner)
        assert sol.diagnostics["status"] == "Solved", sol.diagnostics
        _held(got)
        assert got["floor_short_max"] < 1e-6, got
        top[name] = _z(net, sm, sol, "road", y=0.0)
    # (inland its laws cut the crest under where the sea's floor would stop it; how far under is the curve's, not the
    # rule's: the depth moved with the breakpoints, #755)
    assert top["inland"] < floor, top
    assert floor - 1e-6 <= top["sea"] < floor + 0.05, top


def test_a_road_on_ground_under_its_floor_is_not_lowered_and_a_polder_s_dips():
    import grading
    import seatiles
    floor = seatiles.SEA_E + grading.UNDER_SEA_M
    # (a bank under the floor, over a polder's: the road keeps its ground, it is not lowered)
    bank = (grading.UNDER_POLDER_M + floor) / 2
    ms, (net, sm, lw, _pr, sol, got) = _sea_crossing(bank)
    _held(got, sol)
    assert _z(net, sm, sol, "street", y=0.0) >= bank - 1e-6
    assert np.allclose(lw.lo[sm.of(net.at[3][0])], bank)
    # (a polder behind its dikes: no floor, the street keeps its ground under the deck as anywhere inland)
    polder = grading.UNDER_POLDER_M - 3.0
    ms, (net, sm, lw, _pr, sol, got) = _sea_crossing(polder)
    assert np.all(np.isneginf(lw.lo[sm.of(net.at[3][0])]))
    _street_keeps_its_ground(ms, net, sm, sol, got, polder)


def test_a_railway_over_a_road_on_the_ground_takes_the_clearance_the_road_keeps_its_ground():
    # (#487, AGENTS.md 3 and 5: Perth's Ellenbrook Line crosses the Tonkin Hwy roundabout on a 24 m deck, on the ground
    # either side; the ring, cheaper to move than the railway, was dug 2.9 m under it. The road keeps its ground, the
    # railway rises from its deck's ends within its grade, filled under)
    ms = [_m("road", _line(-300, 0, 300, 0, 121), cls="trunk"),
          _m("r1", _line(0, -400, 0, -12, 41), "rail"), _m("rd", _line(0, -12, 0, 12, 7), "rail_deck", level=1.0),
          _m("r2", _line(0, 12, 0, 400, 41), "rail")]
    net, sm, _lw, pr, sol, got = _run(ms)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    _held(got)
    key = [str(m.key) for m in net.members]
    road = sm.of(net.at[key.index("road")][0])
    assert np.abs(sol.z[road] - 10.0).max() < 0.02, sol.z[road].min()
    (pu, iu, pl, il, _k, need), = [c for c in pr.couplings if c[4] == "ge"][:1]
    assert sol.z[sm.of(pu)][iu] - sol.z[sm.of(pl)][il] >= need - 1e-6


def test_a_program_highs_presolve_broke_on_solves():
    # (#497: Popoli's block (-3, -2), its least-cost program as the solve posed it, 47,462 columns: HiGHS's presolve took
    # it to "Solve error" (Status 4) though it is feasible and solves in 2 s without it; solve.highs runs every program
    # without presolve. Saved by agent de0f6896)
    import os
    import scipy.sparse as sp
    d = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "highs_popoli_block.npz"), allow_pickle=False)
    A = sp.csr_matrix((d["ub_data"], d["ub_indices"], d["ub_indptr"]), shape=tuple(d["ub_shape"]))
    E = sp.csr_matrix((d["eq_data"], d["eq_indices"], d["eq_indptr"]), shape=tuple(d["eq_shape"]))
    lp = solve.LP(d["c"], sp.vstack([A, E], format="csr"), np.r_[np.full(A.shape[0], -np.inf), d["b_eq"]],
                  np.r_[d["b_ub"], d["b_eq"]], np.where(np.isfinite(d["lo"]), d["lo"], -np.inf),
                  np.where(np.isfinite(d["hi"]), d["hi"], np.inf), [])
    res = solve.highs(lp, dict(primal_feasibility_tolerance=1.0e-8, dual_feasibility_tolerance=1.0e-8))
    assert res.status == "Optimal", res.status


def test_an_order_of_solves_holds_the_first_s_least_whatever_the_second_costs():
    # (#728: invariant 1 is lexicographic. An entrance's offset x0 and the earthwork x1 share a row x0 + x1 >= 1. One
    # weighted cost moved the entrance wherever the earthwork cost more than its weight; the order takes x0's least first
    # (0), then x1's least with x0 held to within solve.PORTAL_HOLD_M of it)
    import scipy.sparse as sp
    lp = solve.LP(np.array([0.0, 1.0]), sp.csr_matrix(np.array([[1.0, 1.0]])), np.array([1.0]), np.array([np.inf]),
                  np.zeros(2), np.full(2, np.inf), [None])
    assert solve.highs(lp).x[1] < 1e-9                  # (one cost: the earthwork's least moves the entrance by 1 m)
    lp.first = np.array([1.0, 0.0])
    lp.held = [(lp.first, solve.PORTAL_HOLD_M)]
    res = solve.highs(lp)
    assert res.status == "Optimal" and res.first_s is not None
    assert res.x[0] <= solve.PORTAL_HOLD_M + 1e-9 and abs(res.x[0] + res.x[1] - 1.0) < 1e-9
    assert len(res.row_dual) == 1                      # (the held row is the order's own, not the program's)


def test_a_linear_form_is_posed_once_its_range_the_tightest_of_the_laws_on_it():
    # (#803, Nanpu's block (-1, 1): 7.2k of its 88k rows repeated another's form, a breakpoint's z'' under both its vertical
    # curve and its drive law, a join posed at both ends of a node, a pavement on a joined pair. On those parallel rows the
    # dual simplex's bases went singular: Markowitz up to 0.5, its first solve not done after 88 min. Posed once each, it
    # answers in seconds)
    import scipy.sparse as sp
    A = sp.csr_matrix(np.array([[1.0, -1.0, 0.0],      # 0: x0 - x1 in [-2, 2]
                                [-2.0, 2.0, 0.0],      # 1: the same form scaled, x0 - x1 in [-0.5, 0.5]: the tightest
                                [1.0, -1.0, 0.0],      # 2: x0 - x1 in [-0.5, 0.5] again: implied by 1
                                [1.0, -1.0, 1e-3],     # 3: another form
                                [0.0, 1.0, -1.0],      # 4: x1 - x2 in [0, 3]
                                [0.0, 1.0, -1.0]]))    # 5: x1 - x2 in [-1, 1]: neither holds the other, both stay
    lo = np.array([-2.0, -1.0, -0.5, -2.0, 0.0, -1.0])
    hi = np.array([2.0, 1.0, 0.5, 2.0, 3.0, 1.0])
    assert solve._implied(A, lo, hi).tolist() == [True, False, True, False, False, False]
    # (a posed program: the curve and drive laws at one breakpoint are one row, and no two of its rows are one form)
    _net, _sm, _lw, pr = _pose(_under_then_over())
    lp = solve.program(pr)
    assert not solve._implied(lp.A, lp.lo, lp.hi).any()
    rows = sp.csr_matrix(lp.A)
    rows.sort_indices()
    forms = {(tuple(rows.indices[a:b]), tuple(np.round(rows.data[a:b] / rows.data[a:b][np.argmax(np.abs(rows.data[a:b]))],
                                                       9))) for a, b in zip(rows.indptr[:-1], rows.indptr[1:]) if b > a}
    assert len(forms) == int((np.diff(rows.indptr) > 0).sum())


def test_the_map_s_joins_are_posed_as_a_forest_one_height_per_joined_set():
    # (#803, Nanpu's block (-1, 1): a join per pair of members at a node, and the same join from both its ends, made 1033 of
    # its 2634 join rows the sum of others; on that singular equality system its first solve was not done after 88 min)
    ab = np.array([[0, 1], [1, 2], [2, 0], [1, 0], [3, 4], [4, 5], [3, 5], [6, 6]])
    assert solve._forest(ab, list(range(len(ab)))) == [0, 1, 4, 5]
    assert solve._forest(ab, [2, 3, 0]) == [2, 3]


def test_a_contradiction_is_named_from_the_solver_s_own_certificate():
    # (#709: a block with no answer is named by the rows of HiGHS's infeasibility certificate, its dual ray, in the one
    # solve: Vienna's block (0, 6) with a 2 m clearance put between two samples the map joins, 62k rows, was named in
    # 9.6 s; its elastic program under IPM took 258 s. Here: the same, _contradicted)
    pr = _contradicted(_street_and_ramp("deck", 1.0, (-300.0, -4.0)))
    lp = solve.program(pr)
    res = solve.highs(lp)
    assert res.status == "Infeasible" and res.ray is not None, res.status
    held = solve._certificate(lp, res.ray)
    assert any(g[0] == "clear" for g in held), held
    with pytest.raises(solve.NotSolved, match="certificate.*clearance"):
        solve.solve(pr)


def test_a_deck_over_a_road_it_crosses_clears_it_and_the_road_stays_on_its_ground():
    # (#589: two roads crossing at 90 degrees: the deck over by its need, the ground road on its ground within 5 cm)
    ms = [_m("w", _line(-400, 0, -100, 0)), _m("deck", _line(-100, 0, 100, 0), "deck", level=1.0),
          _m("e", _line(100, 0, 400, 0)), _m("under", _line(0, -300, 0, 300))]
    net, sm, _lw, pr, sol, got = _run(ms)
    _held(got)
    under = sol.z[sm.of(net.at[3][0])]
    assert np.abs(under - 10.0).max() < 0.05, np.abs(under - 10.0).max()
    need = gsh.headroom(ms[3]) + gsh.deck_depth(200.0)
    assert _z(net, sm, sol, "deck", x=0.0) - _z(net, sm, sol, "under", y=0.0) >= need - 1e-5


def test_a_street_under_a_motorway_deck_near_its_landing_keeps_its_ground_the_deck_rises():
    # (#716: Popoli's A25 deck climbs 6 % from where OSM lands it; the four local streets under it, cheaper to dig than
    # the wide fast motorway's approaches to fill, were dug 4-6.5 m (6.0 m here). AGENTS.md 3: a road on the ground is
    # not dug under its ground for another structure; 5: the deck and its approaches rise from their landings instead.
    # The rows are lower bounds alone: lifting every height together holds them, so they never leave a block with no
    # answer)
    ms = [_m("w", _line(-600, 0, -40, 0, 57), cls="motorway"),
          _m("deck", _line(-40, 0, 100, 0, 15), "deck", cls="motorway", level=1.0),
          _m("e", _line(100, 0, 600, 0, 51), cls="motorway"), _m("street", _line(30, -300, 30, 300, 61), cls="residential")]
    hill = lambda xy: 10.0 + 0.06 * xy[:, 0]
    net, sm, _lw, pr, sol, got = _run(ms, hill)
    assert sol.diagnostics["status"] == "Solved", sol.diagnostics
    _held(got)
    assert got["under_short_max"] < 1e-5, got
    assert _z(net, sm, sol, "street", y=0.0) >= 10.0 + 0.06 * 30.0 - 0.05, _z(net, sm, sol, "street", y=0.0)
    need = [c for c in pr.couplings if c[4] == "ge"][0][5]
    assert _z(net, sm, sol, "deck", x=30.0) - _z(net, sm, sol, "street", y=0.0) >= need - 1e-5


def test_a_ramp_leaving_a_road_has_one_height_and_one_grade_at_the_gore():
    # (#589: the ramp leaves the road's interior at 15 degrees on a hillside: their heights are one there, and the grade
    # along the ramp is the cosine of the angle times the grade along the road)
    ms = [_m("road", _line(-300, 0, 300, 0, 61), cls="primary"),
          _m("ramp", np.stack([np.linspace(0.0, 290.0, 59), np.linspace(0.0, 290.0 * np.tan(np.radians(15.0)), 59)], 1),
             cls="primary")]
    hill = lambda xy: 10.0 + 0.04 * xy[:, 0] + 0.5 * np.sin(xy[:, 0] / 40.0)
    net, sm, _lw, pr, sol, got = _run(ms, hill)
    _held(got)
    grades = [c for c in pr.couplings if c[4] == "grade"]
    assert len(grades) == 1 and abs(abs(grades[0][5]) - np.cos(np.radians(15.0))) < 0.01, grades
    assert got["grade_gap_max"] < 1e-6 and got["join_gap_max"] < 1e-6, got


def test_the_heights_do_not_depend_on_the_order_the_members_come_in():
    # (#589: rows and columns in a canonical order: one problem, one answer)
    def heights(ms):
        net, sm, _lw, _pr, sol, _got = _run(ms, _hilly)
        out = {}
        for i, m in enumerate(net.members):
            for xy, z in zip(sm.xy[sm.member == i], sol.z[sm.member == i]):
                out[(str(m.key), round(float(xy[0]), 2), round(float(xy[1]), 2))] = float(z)
        return out
    ms = _grid_with_bridges()
    first = heights(ms)
    linenet.reset()
    rng = np.random.default_rng(7)
    second = heights([ms[k] for k in rng.permutation(len(ms))])
    assert first.keys() == second.keys()
    assert max(abs(first[k] - second[k]) for k in first) < 1e-3


def test_the_two_paths_of_a_road_cut_at_a_cells_edge_meet_at_one_height_and_one_grade():
    # (the cut is a join the solve holds as any smooth one: height and grade, #698)
    ms = [_m("a", _line(-400, 0, 400, 0, 81), cls="primary", kmh=50)]
    net = network.build(ms, cell_of=lambda xy: (np.asarray(xy)[:, 0] >= 0.0).astype(np.int64))
    sm = samples.sample(net, layers.order(net))
    lw = laws.lay(net, sm, ground.smooth(sm, ground.read(lambda xy: 10.0 + 0.04 * np.asarray(xy)[:, 0] + 3.0 * np.sin(np.asarray(xy)[:, 0] / 60.0), sm)))
    pr = problem.pose(net, sm, lw)
    assert {"eq", "grade"} <= {c[4] for c in pr.couplings}
    sol = solve.solve(pr)
    got = solve.measure(pr, sol)
    assert got["join_gap_max"] < 1e-6 and got["grade_gap_max"] < 1e-6


def test_no_wall_s_room_holds_two_roads_side_by_side_at_one_level():
    # (#953, the user: "the only wall we need is when quad from the tree would create these ugly triangles ... we don't
    # shuffle and we don't juggle roads": 1 m between their pavements and 4 m in height, each follows its own ground)
    ms = [_m("high", _line(-12, 0, 12, 0, 13), kmh=90.0), _m("low", _line(-12, 9, 12, 9, 13), kmh=90.0)]
    net, sm, _lw, pr = _pose(ms, lambda xy: np.where(np.asarray(xy)[:, 1] < 4.5, 14.0, 10.0))
    sol = solve.solve(pr)
    _held(solve.measure(pr, sol))
    assert abs(_z(net, sm, sol, "high", x=0.0) - _z(net, sm, sol, "low", x=0.0) - 4.0) < 0.05


def test_a_tie_no_map_makes_gives_way_to_a_clearance_the_map_makes():
    # (#555, Yan'an Road: a ramp leaves the primary at their join, 160 m on the ground beside it, then a deck across it.
    # A pavement tie holds the ramp within 2 m of the primary up to where the deck starts, 10 m from the clearance over it)
    prim = _m("prim", _line(-200, 0, 400, 0, 121))
    ramp = _m("ramp", np.array([[-160.0, 0.0], [-150.0, 6.0], [-140.0, 12.0]] + [[float(x), 12.0] for x in range(-135, 1, 5)]))
    deck = _m("deck", np.array([[0.0, 12.0], [10.0, 0.0], [60.0, -60.0], [160.0, -180.0]]), "deck", level=1.0)
    net = network.build([prim, ramp, deck])
    sm = samples.sample(net, layers.order(net))
    pr = problem.pose(net, sm, laws.lay(net, sm, np.full(len(sm), 10.0)))
    assert any(w[0] == "clear" for w in pr.why), pr.summary()
    p, q = (next(k for k, n in enumerate(pr.names) if key in n) for key in ("ramp", "prim"))
    xp, xq = np.asarray(pr.chains[p]["xy"]), np.asarray(pr.chains[q]["xy"])
    for i in np.flatnonzero((xp[:, 0] > -140.0) & (xp[:, 0] <= 0.0) & (xp[:, 1] > 0.0)).tolist():
        pr.couplings.append((p, i, q, int(np.hypot(*(xq - xp[i]).T).argmin()), "lean", 2.0, 0.0))
        pr.why.append(("ground", 0))
    sol = solve.solve(pr)
    got, parted = solve.measure(pr, sol), sol.diagnostics["parted"]
    assert got["clear_short_max"] < 0.05 and got["join_gap_max"] < 1e-6, got
    assert len(parted) == 1 and parted[0]["tie"] == "pavement" and abs(parted[0]["total"] - parted[0]["m"] - 2.0) < 1e-3, parted
    assert parted[0]["m"] > 1.0 and abs(parted[0]["at"][0]) < 10.0, parted      # (the most where the deck starts)
    assert abs(got["lean_excess_max"] - parted[0]["m"]) < 1e-2, (got, parted)
    # (nothing asks the two apart without the clearance: the tie holds)
    keep = [k for k, w in enumerate(pr.why) if w[0] != "clear"]
    pr.couplings, pr.why = [pr.couplings[k] for k in keep], [pr.why[k] for k in keep]
    sol = solve.solve(pr)
    assert not sol.diagnostics["parted"] and solve.measure(pr, sol)["lean_excess_max"] < 1e-6


def test_a_program_whose_costs_differ_by_eight_orders_is_solved():
    # (three streets at Bologna's 929, #791: feasible, and HiGHS's simplex stopped on it, "Not Set", with its costs up to 1e5)
    d = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "highs_bologna_929.npz"))
    lp = solve.LP(d["cost"], sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"])), d["lo"], d["hi"],
                  d["col_lo"], d["col_hi"], [])
    lp.first, lp.held = d["first"], [(d["held"], float(d["slack"]))]
    assert solve.highs(lp).status == "Optimal"


def test_an_order_of_solves_goes_on_from_the_answer_before_it():
    # (#957: a connector at Porte Maillot, dc99f761 and 339cedd8. With the dual simplex the third solve, for the entrances, ended "Not Set")
    d = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "order_of_solves_957.npz"))
    A = sp.csr_matrix((d["A_data"], d["A_ind"], d["A_ptr"]), shape=tuple(d["shape"]))
    M = sp.csr_matrix((d["M_data"], d["M_ind"], d["M_ptr"]), shape=(len(d["at"]), A.shape[1]))
    lp = solve.LP(d["cost"], A, d["lo"], d["hi"], d["col_lo"], d["col_hi"], [None] * A.shape[0])
    lp.first, lp.held = d["ahead_first"], list(zip(d["ahead_held"], d["ahead_slack"]))
    alone = solve.highs(lp)                             # (no entrance held)
    lp.ahead = solve.Ahead(lp.first, lp.held, M, d["at"])
    lp.first, lp.held = d["first"], list(zip(d["held"], d["slack"]))
    r = solve.highs(lp)
    assert (alone.status, r.status) == ("Optimal", "Optimal")
    assert d["first"] @ r.x < d["first"] @ alone.x - 0.1            # (the entrances come nearer their lines)
    assert (np.abs(M @ r.x - d["at"]) - np.abs(M @ alone.x - d["at"])).max() <= solve.ROAD_HOLD_M + 1e-5
