"""The cell solve's parts (#698): the order cells are solved in, a cell's network restricted to its paths and their ring's,
a path held at the curve a neighbouring cell solved it at, a cell's own paths and no others kept."""
import numpy as np

import linenet
from gradeshapes import Member
from grade3d import curves, ground, laws, layers, network, problem, region, samples, solve


def _line(x0, y0, x1, y1, n=11):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


def _m(key, line, kind="ground", cls="secondary", level=0.0):
    return Member(key, np.asarray(line, np.float64), kind, cls, None, level, 4.0, None, None, lane=4.0)


def setup_function(_f):
    linenet.reset()


def _pose(ms, elev=lambda xy: 10.0 + 0.01 * xy[:, 0] + 3.0 * np.sin(xy[:, 0] / 70.0)):
    net = network.build(ms)
    sm = samples.sample(net, layers.order(net))
    g = ground.smooth(sm, ground.read(elev, sm))
    return net, sm, problem.pose(net, sm, laws.lay(net, sm, g, None))


def _fork():
    # (a street going on east, a street leaving it south at x = 200, one north at x = 300: three paths, joins between)
    return [_m("a", _line(0, 0, 400, 0, 41)), _m("s", _line(200, 0, 200, -150, 16)), _m("n", _line(300, 0, 300, 150, 16))]


def test_the_cells_beside_each_other_are_of_different_classes_and_a_cell_waits_on_lower_ones_only():
    for x in range(-3, 4):
        for y in range(-3, 4):
            here = region.rank(x, y)
            for nx, ny in region.neighbourhood(x, y)[1:]:
                assert region.rank(nx, ny)[0] != here[0]                  # (no two cells beside each other of one class)
                assert (region.rank(nx, ny) < here) != (region.rank(x, y) < region.rank(nx, ny))   # (one waits on the other)
    assert region.neighbourhood(5, 7)[0] == (5, 7) and len(set(region.neighbourhood(5, 7))) == 9
    assert region.cell_of_id(region.cell_id(8820, 6071)) == (8820, 6071)


def test_a_network_restricted_to_paths_has_their_joins_and_crossings_only():
    net = network.build(_fork())
    names = [net.members[i].key for p in net.paths for i in p.members()]
    assert len(net.paths) == 3 and len(net.joins) >= 2, (names, net.joins)
    which = [p for p, path in enumerate(net.paths) if net.members[path.members()[0]].key in ("a", "s")]
    sub = network.restrict(net, which)
    assert len(sub.paths) == 2 and sub.members is net.members
    assert all(sub.at[i][0] < 2 for p in sub.paths for i in p.members())
    inside = {i for p in sub.paths for i in p.members()}
    assert sub.joins and all(a in inside and b in inside for a, _sa, b, _sb in sub.joins)
    assert len(sub.joins) < len(net.joins)


def test_a_cells_problem_keeps_the_couplings_of_its_own_paths_and_holds_a_neighbours_at_its_curve():
    net, sm, pr = _pose(_fork())
    whole = solve.solve(pr)
    owner = {int(sm.member[sm.of(p).start]): p for p in range(len(net.paths))}
    names = [str(m.key) for m in net.members]
    a, s, n = (owner[names.index(k)] for k in ("a", "s", "n"))
    # (the cell owns s; a is its partner, held at the curve a neighbouring cell solved it at; n is no partner of s here:
    # a coupling between two paths neither of which the cell owns is that other cell's)
    coff = np.r_[0, np.cumsum([c["curve"].n_control for c in pr.chains])]
    held = (pr.chains[a]["curve"].knots, whole.c[coff[a]:coff[a + 1]])
    sub = problem.restrict(pr, {s}, {a: held})
    assert all(c[0] == s or c[2] == s for c in sub.couplings) and 0 < len(sub.couplings) < len(pr.couplings)
    assert "pin" in sub.chains[a] and "pin" not in sub.chains[s] and "pin" not in sub.chains[n]
    got = solve.solve(sub)
    assert np.allclose(got.z[sm.of(a)], whole.z[sm.of(a)], atol=1e-6)            # (held)
    assert np.allclose(got.z[sm.of(s)], whole.z[sm.of(s)], atol=1e-3)            # (the owned path meets it where it was)


def test_a_path_held_at_a_curve_its_laws_are_not_asked_and_its_controls_are_fixed():
    net, sm, pr = _pose(_fork())
    base = solve.solve(pr)
    coff = np.r_[0, np.cumsum([c["curve"].n_control for c in pr.chains])]
    a = max(range(len(pr.chains)), key=lambda p: len(pr.chains[p]["t"]))
    up = base.c[coff[a]:coff[a + 1]] + 3.0                    # (a curve no law lets it: 3 m up from what the solve gave)
    sub = problem.restrict(pr, {p for p in range(len(pr.chains)) if p != a}, {a: (pr.chains[a]["curve"].knots, up)})
    got = solve.solve(sub)
    assert np.allclose(got.c[coff[a]:coff[a + 1]], up, atol=1e-9)      # (held, whatever its grade, even with no road to meet)


def test_a_path_is_known_by_its_places_whichever_way_or_under_whatever_keys_its_cells_read_it():
    one = network.build([_m("a", _line(0, 0, 100, 0, 11)), _m("b", _line(100, 0, 200, 0, 11))])
    linenet.reset()
    other = network.build([_m(("x", "copy", 3), _line(200, 0, 100, 0, 11)), _m(("y", "cell", 0), _line(100, 0, 0, 0, 11))])
    assert len(one.paths) == len(other.paths) == 1
    (key, back), (key2, back2) = region.path_key(one, 0), region.path_key(other, 0)
    assert key == key2 and back != back2
    knots, c = np.array([0.0, 60.0, 200.0]), np.arange(5.0)
    cell = region.Cell((np.zeros(2), np.ones(2)), {}, 0.0, {}, curves={key: (knots, c)})
    names = type("P", (), {"names": ["x"]})()
    got = [region._pin_of(net, names, 0, cell, "here") for net in (one, other)]
    (k1, c1), (k2, c2) = (got[0], got[1]) if not back else (got[1], got[0])      # (the one that runs the key's way, the other)
    assert np.allclose(k1, knots) and np.allclose(c1, c)
    assert np.allclose(k2, [0.0, 140.0, 200.0]) and np.allclose(c2, c[::-1])
    import pytest
    from grade3d.solve import NotSolved
    with pytest.raises(NotSolved, match="does not have"):
        region._pin_of(one, names, 0, region.Cell((np.zeros(2), np.ones(2)), {}, 0.0, {}), "here")
