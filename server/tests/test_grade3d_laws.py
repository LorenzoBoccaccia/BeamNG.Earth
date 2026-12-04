"""grade3d.laws: each path's grade and vertical curve by class and speed (a track's by its city), and what moving each
sample off its terrain costs: its length, its width and its speed squared; nothing for a deck, a tunnel, or where two
lines are stacked."""
import numpy as np

import linenet
import gradeshapes
from gradeshapes import Member, TRAIN_HALF_M
from grade3d import laws, layers, network, samples


def _line(x0, y0, x1, y1, n=11):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


def _m(key, line, kind="ground", cls="secondary", kmh=None, level=0.0, half=4.0):
    return Member(key, np.asarray(line, np.float64), kind, "rail" if kind.startswith("rail") else cls, kmh, level,
                  half, None, None, lane=TRAIN_HALF_M if kind.startswith("rail") else half)


def setup_function(_f):
    linenet.reset()


def _lay(ms, elev=None):
    net = network.build(ms)
    sm = samples.sample(net, layers.order(net))
    g = np.full(len(sm), 10.0) if elev is None else elev(sm.xy)
    return net, sm, laws.lay(net, sm, g)


def _p(net, key):
    return net.at[[str(m.key) for m in net.members].index(key)][0]


def test_a_faster_road_has_the_gentler_laws_and_costs_more_to_move():
    net, sm, lw = _lay([_m("mw", _line(0, 0, 500, 0), cls="motorway", kmh=110),
                        _m("st", _line(0, 300, 500, 300), cls="residential", kmh=30)])
    mw, st = _p(net, "mw"), _p(net, "st")
    assert lw.grade[sm.of(mw)].max() < lw.grade[sm.of(st)].min() and lw.R[sm.of(mw)].min() > lw.R[sm.of(st)].max()
    # (a metre of road a metre off its terrain: its width times (speed / REF_KMH)^2)
    per_m = {p: lw.w[sm.of(p)][1:-1] / sm.h[p] for p in (mw, st)}
    assert np.allclose(per_m[mw], 8.0 * (110 / laws.REF_KMH) ** 2)
    assert np.allclose(per_m[st], 8.0 * (30 / laws.REF_KMH) ** 2)
    # (a major road driven over at its design speed, its class's or its limit's: its drive law; a street has none)
    v = min(laws.DRIVE_MS["motorway"], 110 / 3.6)
    assert np.allclose(lw.drive[sm.of(mw)], v * v / (laws.DRIVE_LIFT_G * laws.DRIVE_G))
    assert np.all(lw.drive[sm.of(st)] == 0.0)


def test_the_drive_law_is_the_drivability_measures():
    # (#321: one law, the solve's and the measure's: its speeds, its chord and its g)
    from types import SimpleNamespace
    import drivability as dv
    assert laws.DRIVE_CHORD_M == dv.LIFT_HALF and laws.DRIVE_G == dv.G
    straight = _line(0, 0, 100, 0, 101)
    for cls, v in laws.DRIVE_MS.items():        # (its speeds: the measure reads the solve's design speed, #374)
        assert np.allclose(dv.speed(SimpleNamespace(cls=cls, kmh=None), straight, straight), v)
    assert laws.DRIVE_LIFT_G == dv.METRICS["lift_g"][0]


def test_a_road_s_design_speed_is_the_lowest_of_its_class_its_limit_and_its_curves():
    # (#374, the user: what its own curves allow at DRIVE_LIFT_G, read from the corners of its line)
    th = np.linspace(0.0, np.pi / 2, 10)
    arc = np.stack([50.0 * np.cos(th), 50.0 * np.sin(th)], axis=1)
    g = laws.DRIVE_LIFT_G * laws.DRIVE_G
    v = np.sqrt(g * 50.0)
    assert np.allclose(laws.curve_ms(arc, arc[2:7]), v)
    dense = np.concatenate([np.linspace(arc[i], arc[i + 1], 7)[:-1] for i in range(9)] + [arc[-1:]])
    assert np.allclose(laws.curve_ms(dense, arc[2:7]), v)           # (the same corners, made denser)
    assert np.isinf(laws.curve_ms(_line(0, 0, 100, 0), [[50.0, 0.0]])).all()
    a = np.deg2rad(2.0)                     # (a lone kink between 60 m segments: the gentle curve it maps, 1720 m)
    kink = np.array([[-60.0, 0.0], [0.0, 0.0], [60.0 * np.cos(a), 60.0 * np.sin(a)]])
    assert np.allclose(laws.curve_ms(kink, [[0.0, 0.0]]), np.sqrt(g * 60.0 / a), rtol=1e-3)
    ring = np.stack([30.0 * np.cos(np.linspace(0, 2 * np.pi, 25)), 30.0 * np.sin(np.linspace(0, 2 * np.pi, 25))], axis=1)
    assert np.allclose(laws.curve_ms(ring, ring[[0, 5, 12]]), np.sqrt(g * 30.0))
    assert np.allclose(laws.design_ms("trunk_link", None, laws.curve_ms(arc, arc[2:4])), v)
    assert np.allclose(laws.design_ms("primary", 36.0, [np.inf, 5.0]), [10.0, 5.0])
    assert np.allclose(laws.design_ms("motorway", None, [np.inf]), laws.DRIVE_MS["motorway"])
    assert laws.design_ms("residential", 30.0, [10.0]) is None


def test_a_ramp_s_loop_is_held_to_the_vertical_curves_its_own_bends_allow():
    # (#374, Shanghai's Nanpu spiral: trunk links held to a trunk's 100 km/h vertical curves, 393 m, had no answer)
    th = np.linspace(0.0, 1.5 * np.pi, 49)
    loop = np.stack([60.0 * np.cos(th), 60.0 * np.sin(th)], axis=1)
    net, sm, lw = _lay([_m("loop", loop, cls="trunk_link"), _m("st", _line(0, 500, 600, 500), cls="trunk")])
    keys = [str(m.key) for m in net.members]
    lp, st = _p(net, "loop"), _p(net, "st")
    m = net.members[keys.index("loop")]
    g = laws.DRIVE_LIFT_G * laws.DRIVE_G
    v = np.sqrt(g * 60.0)                   # (m/s its 60 m bends allow)
    assert np.allclose(lw.drive[sm.of(lp)], v * v / g) and v * v / g < laws.drive_radius(m) / 3.0
    assert np.allclose(lw.R[sm.of(lp)], float(gradeshapes.road_curve_radius(min(gradeshapes.speed(m), v * 3.6))))
    st_law = laws.law_of(net.members[keys.index("st")])                     # (a straight: its class's)
    assert np.allclose(lw.drive[sm.of(st)], st_law[3]) and np.allclose(lw.R[sm.of(st)], st_law[1])


def test_a_link_going_on_into_its_motorway_keeps_its_own_laws():
    # (Pregerson's HOV connector chained into the Century Freeway: one path, the link's stretch held to the freeway's
    # 6.5 % and 844 m curves, its block with no answer)
    net, sm, lw = _lay([_m("link", _line(0, 0, 300, 0), cls="motorway_link"),
                        _m("mw", _line(300, 0, 900, 0), cls="motorway", kmh=110)])
    (p,) = range(len(net.paths))
    x = sm.xy[sm.of(p), 0]
    link, mw = x < 299.0, x > 301.0
    keys = [str(m.key) for m in net.members]
    want_link = laws.law_of(net.members[keys.index("link")])
    want_mw = laws.law_of(net.members[keys.index("mw")])
    assert want_link[0] > want_mw[0]
    assert np.allclose(lw.grade[sm.of(p)][link], want_link[0]) and np.allclose(lw.grade[sm.of(p)][mw], want_mw[0])
    assert np.allclose(lw.R[sm.of(p)][link], want_link[1]) and np.allclose(lw.R[sm.of(p)][mw], want_mw[1])
    gl = lw.glim[sm.of(p)][:-1]
    assert np.allclose(gl[x[:-1] < 298.0], want_link[0]) and np.allclose(gl[x[:-1] > 301.0], want_mw[0])


def test_a_track_in_a_city_bends_more_and_is_slower():
    # (the city round the whole track: its city is read where it runs)
    streets = [_m("s%d" % k, _line(-450, y, 450, y, 19), cls="residential") for k, y in enumerate(range(-200, 201, 50))]
    net, sm, lw = _lay([_m("city", _line(-200, 25, 200, 25), "rail")] + streets
                       + [_m("open", _line(5000, 0, 5400, 0), "rail")])
    c, o = _p(net, "city"), _p(net, "open")
    assert lw.urban[sm.of(c)].all() and not lw.urban[sm.of(o)].any()
    assert lw.R[sm.of(c)].max() < lw.R[sm.of(o)].min() and lw.grade[sm.of(c)].min() > lw.grade[sm.of(o)].max()
    assert lw.kmh[sm.of(c)].max() < lw.kmh[sm.of(o)].min()


def test_a_track_is_in_a_city_where_it_runs_not_where_its_path_is_in_the_middle():
    # (#267, Shanghai South: a track 3.6 km long, its middle in an empty yard, held to the open country's 2.5 % under the
    # station's streets, where the track beside it was held to 3.5 %)
    streets = [_m("s%d" % k, _line(-400, y, 400, y), cls="residential") for k, y in enumerate(range(-225, 226, 25))]
    net, sm, lw = _lay([_m("track", _line(-300, 10, 3000, 10, 34), "rail")] + streets)
    p = _p(net, "track")
    x = sm.xy[sm.of(p), 0]
    city, out = x < 100.0, x > 800.0
    assert np.median(x) > 1000.0 and city.any() and out.any()
    assert lw.urban[sm.of(p)][city].all() and not lw.urban[sm.of(p)][out].any()
    assert np.allclose(lw.grade[sm.of(p)][city], laws.RAIL_CITY_GRADE)
    assert np.allclose(lw.grade[sm.of(p)][out], laws.RAIL_GRADE)
    assert lw.kmh[sm.of(p)][city].max() < lw.kmh[sm.of(p)][out].min()


def test_a_deck_and_a_tunnel_cost_nothing_to_move():
    ms = [_m("a", _line(0, 0, 100, 0)), _m("d", _line(100, 0, 300, 0), "deck", level=1.0),
          _m("b", _line(300, 0, 400, 0)), _m("t", _line(400, 0, 700, 0), "tunnel", level=-1.0),
          _m("c", _line(700, 0, 800, 0))]
    net, sm, lw = _lay(ms)
    (p,) = range(len(net.paths))
    x = sm.xy[sm.of(p), 0]
    assert np.all(lw.w[sm.of(p)][((x > 100.5) & (x < 299.5)) | ((x > 400.5) & (x < 699.5))] == 0.0)
    assert np.all(lw.w[sm.of(p)][(x > 0.5) & (x < 99)] > 0.0)


def test_where_two_earth_lines_are_stacked_the_terrain_is_neithers():
    # (two ground roads one over the other, no structure: the heightmap has one height there and does not say whose)
    ms = [_m("over", _line(-300, 0, 300, 0, 61), level=1.0), _m("st", _line(0, -300, 0, 300, 61))]
    net, sm, lw = _lay(ms)
    st = _p(net, "st")
    y = sm.xy[sm.of(st), 1]
    w = lw.w[sm.of(st)]
    assert np.all(w[np.abs(y) <= 4.0 + laws.STACK_M] == 0.0)
    assert np.all(w[np.abs(y) > 4.0 + 1.5 + laws.STACK_M + 10.0] > 0.0)


def _deck_over_street(elev=None):
    ms = [_m("w", _line(-300, 0, -60, 0)), _m("deck", _line(-60, 0, 60, 0, 13), "deck", level=1.0),
          _m("e", _line(60, 0, 300, 0)), _m("st", _line(0, -300, 0, 300, 61))]
    return _lay(ms, elev)


def test_a_street_under_a_deck_costs_its_earthwork_against_its_terrain():
    # (#375, the user: moving the ground costs more than moving the overpass. Boston's Bowker merge cut the primaries
    # under it 2.8 m, free there)
    net, sm, lw = _deck_over_street(lambda xy: 10.0 + 0.01 * xy[:, 1])
    st = _p(net, "st")
    assert np.all(lw.w[sm.of(st)] > 0.0)
    assert np.allclose(lw.t[sm.of(st)], 10.0 + 0.01 * sm.xy[sm.of(st), 1])
    deck = [str(m.key) for m in net.members].index("deck")
    assert np.all(lw.w[sm.member == deck] == 0.0)          # (the deck's height is free)


def test_a_road_may_follow_ground_steeper_than_its_grade():
    net, sm, lw = _lay([_m("a", _line(0, 0, 400, 0, 41), cls="motorway", kmh=110)],
                       lambda xy: 10.0 + 0.2 * xy[:, 0])                   # (a 20 % slope under a motorway)
    p = _p(net, "a")
    gl = lw.glim[sm.of(p)][:-1]
    assert lw.grade[sm.of(p)].max() < 0.1 and np.allclose(gl, 0.2)


def test_a_road_on_the_ground_may_follow_its_terrain_s_own_curve_read_over_the_measure_s_chord():
    # (the user, 2026-12-04, #321: Plymouth's Normandy Hill, its class's 193 m curve tighter than nothing it drives, sank
    # 3.7 m into its hill; on a deck the class's laws hold, a major road keeps its drive law)
    hump = lambda xy: 10.0 - (xy[:, 0] - 200.0) ** 2 / (2.0 * 20.0)        # (a crest of radius 20 m)
    net, sm, lw = _lay([_m("st", _line(0, 0, 400, 0, 101), cls="residential", kmh=30),
                        _m("mw", _line(0, 300, 400, 300, 101), cls="motorway", kmh=110),
                        _m("dk", _line(0, 600, 400, 600, 101), "deck", cls="residential", kmh=30, level=1.0)], hump)
    st, mw, dk = _p(net, "st"), _p(net, "mw"), _p(net, "dk")

    def on_its_terrain(p):
        # (the road lying on its terrain, straight between its samples, within its grade and curve laws)
        sl = sm.of(p)
        ds = np.diff(sm.s[sl])
        g = np.diff(lw.t[sl]) / ds
        bend = np.abs(np.diff(g)) - (ds[:-1] + ds[1:]) / 2.0 / lw.R[sl][1:-1]
        return bool((np.abs(g) <= lw.glim[sl][:-1] + 1e-9).all() and (bend <= 1e-9).all())
    assert on_its_terrain(st) and on_its_terrain(mw)
    assert lw.R[sm.of(st)].min() < 20.0                                     # (tighter than its class's 35.7 m)
    assert lw.R[sm.of(dk)].min() > 35.0 and not on_its_terrain(dk)         # (a deck: its class's)
    v = min(laws.DRIVE_MS["motorway"], 110 / 3.6)                           # (its design speed, its limit's: #374)
    assert np.allclose(lw.drive[sm.of(mw)], v * v / (laws.DRIVE_LIFT_G * laws.DRIVE_G))


def test_the_chain_is_what_the_solve_reads():
    net, sm, lw = _lay([_m("a", _line(0, 0, 200, 0))])
    ch = lw.chain(sm, 0)
    assert set(ch) == {"t", "w", "xy", "ds", "glim", "R", "drive", "lo", "step"}
    assert len(ch["t"]) == len(ch["lo"]) == len(sm) and len(ch["ds"]) == len(ch["glim"]) == len(sm) - 1
    assert abs(ch["step"] - sm.h[0]) < 1e-12


def test_a_road_on_a_tunnel_s_cover_costs_nothing_to_move_there():
    # (#375, Vienna's S1 at Rautenweg and Breitenleer: the streets on the tube's roof, the heightmap 5 m lower in the
    # tube's trench; the cover is the tunnel's, which costs no earthwork)
    def trench(xy):
        return 10.0 - np.where((np.abs(xy[:, 1]) <= 30.0) & (np.abs(xy[:, 0]) <= 60.0), 5.0, 0.0)
    ms = [_m("w", _line(-300, 0, -60, 0)), _m("tube", _line(-60, 0, 60, 0, 13), "tunnel", level=-1.0),
          _m("e", _line(60, 0, 300, 0)), _m("st", _line(0, -300, 0, 300, 61))]
    net, sm, lw = _lay(ms, trench)
    st = _p(net, "st")
    y = sm.xy[sm.of(st), 1]
    w = lw.w[sm.of(st)]
    assert np.all(w[np.abs(y) <= 4.0 + laws.STACK_M] == 0.0)
    assert np.all(w[np.abs(y) > 4.0 + 1.5 + laws.STACK_M + 10.0] > 0.0)
