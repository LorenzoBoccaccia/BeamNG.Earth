"""grade3d.ground: the elevation at every sample in one call, holes filled along the path, each path smoothed with its
ends kept."""
import numpy as np

import linenet
from gradeshapes import Member
from grade3d import ground, network, samples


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


# ---- a road and its own deck (#1002) ----
def _road(line, cuts, ids=("r", "r", "r")):
    """(network, samples) of one road along line (k, 2), a deck between its arc lengths cuts, ids: its parts' ways."""
    line = np.asarray(line, np.float64)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    out = []
    for n, (a, b) in enumerate(zip((0.0, *cuts), (*cuts, s[-1]))):
        at = np.r_[a, s[(s > a) & (s < b)], b]
        part = np.stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])], axis=1)
        out.append(Member((ids[n], n), part, "deck" if n == 1 else "ground", "trunk", 80.0, int(n == 1), 5.0, None, None, lane=4.0))
    net = network.build(out)
    assert len(net.paths) == 1, "one road, whatever its ways"
    return net, samples.sample(net)


def _bend(shift=0.0):
    a = np.linspace(0.0, 0.5, 60)
    return np.stack([900.0 * np.sin(a) + shift, 900.0 * (1.0 - np.cos(a))], axis=1)


def _bank(sm, at):
    """A ground 6 m high within 25 m of each arc length of at, falling to 0 in 15 m more."""
    return 6.0 * np.clip((40.0 - np.abs(sm.s[:, None] - np.asarray(at)).min(1)) / 15.0, 0.0, 1.0)


def test_a_road_keeps_its_ground_beside_its_own_deck():
    # (a bridge on a bend: its line lies on its road's, and crosses it by rounding alone, here or 0.3 mm beside)
    for ids in (("r", "r", "r"), ("w1", "w2", "w3")):      # (one way, and the road cut into three at the bridge's ends)
        for shift in (0.0, 3e-4, 1e-3, 1e-2 / 3):
            net, sm = _road(_bend(shift), (180.0, 260.0), ids)
            raw = _bank(sm, (180.0, 260.0))
            assert ground.under_decks(net, sm, raw).tobytes() == raw.tobytes(), (ids, shift)


def test_a_loop_reads_its_ground_beside_its_deck_where_it_runs_under_it():
    line = [[-200.0, 0.0], [0.0, 0.0], [60.0, 0.0], [200.0, 0.0], [200.0, -150.0], [30.0, -150.0], [30.0, 150.0]]
    net, sm = _road(line, (200.0, 260.0))
    under = 200.0 + 60.0 + 140.0 + 150.0 + 170.0 + 150.0        # (the arc length at which it runs under its deck)
    raw = 6.0 * (np.abs(sm.s - under) < 8.0) + _bank(sm, (200.0, 260.0))
    got = ground.under_decks(net, sm, raw)
    low = np.abs(sm.s - under) < 60.0
    assert raw[low].max() == 6.0 and np.abs(got[low]).max() < 1e-9
    assert got[~low].tobytes() == raw[~low].tobytes()


def test_a_road_under_two_carriageways_reads_its_ground_beside_both_decks():
    def carriageway(n, y):
        xs = (-300.0, -20.0, 20.0, 300.0)
        return [Member((n, k), np.array([[a, y], [b, y]]), "deck" if k == 1 else "ground", "trunk", 80.0, int(k == 1), 5.0,
                       None, None, lane=4.0) for k, (a, b) in enumerate(zip(xs, xs[1:]))]
    under = Member(("u", 0), np.array([[0.0, -200.0], [0.0, 200.0]]), "ground", "tertiary", 50.0, 0, 3.0, None, None, lane=2.0)
    net = network.build([*carriageway("a", 0.0), *carriageway("b", 14.0), under])
    sm = samples.sample(net)
    of = np.array([net.members[i].key[0] == "u" for i in sm.member])
    raw = 6.0 * ((sm.xy[:, 1] > -8.0) & (sm.xy[:, 1] < 22.0))
    got = ground.under_decks(net, sm, raw)
    assert raw[of].max() == 6.0 and np.abs(got[of]).max() < 1e-9
    assert got[~of].tobytes() == raw[~of].tobytes()
