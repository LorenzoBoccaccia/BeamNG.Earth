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
    return net, samples.sample(net)


def test_one_call_and_holes_filled():
    net, sm = _sm()
    calls = []

    def elev(xy):
        calls.append(len(xy))
        z = xy[:, 0] * 0.05
        z[(xy[:, 0] > 100) & (xy[:, 0] < 120)] = np.nan
        return z
    raw = ground.read(elev, net, sm)
    assert calls == [len(sm)] and np.isfinite(raw).all()
    assert np.allclose(raw, sm.xy[:, 0] * 0.05, atol=1e-9)


def test_a_spike_is_taken_out_and_the_ends_kept():
    net, sm = _sm()
    raw = ground.read(lambda xy: np.where(np.abs(xy[:, 0] - 200) < 3, 30.0, xy[:, 0] * 0.02), net, sm)
    g = ground.smooth(net, sm, raw)
    want = sm.xy[:, 0] * 0.02
    assert np.abs(g - want).max() < 0.2           # (the 30 m spike, a car on the DEM, gone)
    for p in range(2):
        sl = sm.of(p)
        assert abs(g[sl][0] - raw[sl][0]) < 1e-9 and abs(g[sl][-1] - raw[sl][-1]) < 1e-9


def test_a_road_into_a_tunnel_reads_its_own_grade_at_the_mouth_not_the_face():
    # (the elevation climbs the portal's face from 3 m before the mouth, 2 m a metre: the road's last metres read the
    # grade of its stretch out to MOUTH_FAR_M, as the road plans read it, roads.fill_mouth; test_tunnel_mouths)
    import roads
    ms = [Member("a", np.array([[-300.0, 0.0], [0.0, 0.0]]), "ground", "trunk", 80, 0.0, 4.0, None, None, lane=4.0),
          Member("b", np.array([[0.0, 0.0], [400.0, 0.0]]), "tunnel", "trunk", 80, -1.0, 4.0, None, None, lane=4.0)]
    net = network.build(ms)
    sm = samples.sample(net)

    def face(xy):
        x = xy[:, 0]
        return 1065.0 + 0.02 * x + 2.0 * np.clip(x + 3.0, 0.0, None)
    raw = ground.read(face, net, sm)
    road = 1065.0 + 0.02 * sm.xy[:, 0]
    kind = np.array([m.kind for m in net.members])[sm.member]
    out = kind == "ground"
    assert np.abs(raw[out] - road[out]).max() < 0.01, "the face is not the road's ground"
    far = out & (sm.xy[:, 0] < -roads.MOUTH_FAR_M)
    assert np.allclose(raw[far], face(sm.xy[far]), atol=1e-9), "away from the mouth the elevation as it is"
    assert np.allclose(raw[~out], face(sm.xy[~out]), atol=1e-9), "the tunnel's own samples as they are"
    g = ground.smooth(net, sm, raw)
    assert np.abs(g[out] - road[out]).max() < 0.01, "the smoothing does not carry the hill over the tube onto the road"
