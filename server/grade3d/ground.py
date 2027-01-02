"""Step 4 of the 3D solve: the ground under every sample, read once and smoothed along its path.

    read(elev, samples) -> raw (N,)       the elevation at every sample, in one call (NaN filled along the path)
    under_decks(network, samples, raw)    a road's or a track's ground where a deck crosses over it, read beside the deck
    over_tunnels(network, samples, elev, ground) -> over (N,)   the ground over each sample of a tunnel, inf elsewhere
    smooth(samples, raw) -> ground (N,)   each path's running median over MEDIAN_M, then a Gaussian of SIGMA_M

The median takes out what a road is not laid on (a wall, a tree, a car on the DEM: narrower than MEDIAN_M / 2), the
Gaussian the DEM's steps; the solve then lays each path to it at its laws, the cost of each metre off it the laws step's.
The smoothing is the road plans' own (grading._ground_line: median 12 m, sigma 6 m), per path, its ends kept (so paths
meeting at a fork read one height there).

elev(xy (k, 2)) -> z (k,): planner_elev(planner) is the build's (the planning frame's DEM, the bridges it holds under
mapped decks taken out)."""
import numpy as np

import grading as _grading

MEDIAN_M = 12.0
SIGMA_M = 6.0
FACE_M = 10.0               # m before a tunnel's mouth where the heightmap may read the hillside: of 109 mouths at 7 sites a quarter
                            # stand over 0.5 m above their approach's line at the mouth, 8 % of them 12 m out (#791)
LINE_M = 40.0               # m: an approach's line at its tunnel's mouth is read from FACE_M to this far out (roads.MOUTH_FAR_M)


def planner_elev(planner):
    """elev(xy) of a road planner: its elevation (with the decks taken out) at frame points."""
    def elev(xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if not len(xy):
            return np.zeros(0)
        la, lo, _ = planner.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
        return np.asarray(planner.elev(np.asarray(la, np.float64), np.asarray(lo, np.float64)), np.float64).ravel()
    return elev


def read(elev, samples):
    """The elevation at every sample (one call of elev); a sample with none takes its path's next ones' (linear), a
    path with none 0."""
    raw = np.asarray(elev(samples.xy), np.float64).ravel().copy()
    if raw.shape != (len(samples),):
        raise ValueError("elev gave %s heights for %d samples" % (raw.shape, len(samples)))
    bad = ~np.isfinite(raw)
    if bad.any():
        for p in range(len(samples.h)):
            sl = samples.of(p)
            z, ok = raw[sl], ~bad[sl]
            if ok.all():
                continue
            raw[sl] = np.interp(np.arange(len(z)), np.flatnonzero(ok), z[ok]) if ok.any() else 0.0
    return raw


def under_decks(network, samples, raw):
    """raw with the ground of every road and track on the ground (laws.EARTH_KINDS) capped where a deck or a rail deck
    of the network crosses over it, as the build's plan reads it (grading.deck_capped, UNDER_DECK_*: at most the
    straight line between its ground UNDER_DECK_SIDE_M past the deck's sides; never raised). The elevation can hold a
    short deck as ground (Assaku's Tartu mnt over Jarve tee, a 6 m hump in the road under it, #685): a road under a
    deck keeps its ground (AGENTS.md 3) and the deck yields to clear it (laws.yields), so the ground it keeps is the
    one beside the deck, not the deck. Read from the elevation, the street under a 20 m deck on its embankment kept the
    embankment's top and the deck rose 3.7 m to clear it (test_under_deck)."""
    from . import laws as _laws
    if not _grading.UNDER_DECK_ON or not len(samples):
        return raw
    decks = [(np.asarray(m.line, np.float64)[:, :2], float(m.half)) for m in network.members
             if m.kind in ("deck", "rail_deck") and len(m.line) >= 2]
    if not decks:
        return raw
    decks = _grading._Decks(decks)      # (their boxes and segments made once; deck_capped tests each road's boxes natively)
    earth = np.isin(np.array([m.kind for m in network.members], dtype=object), _laws.EARTH_KINDS)
    out = np.asarray(raw, np.float64).copy()
    for p in range(len(samples.h)):
        sl = samples.of(p)
        on = earth[samples.member[sl]]
        if sl.stop - sl.start < 2 or not on.any():
            continue
        z = out[sl].copy()
        capped = np.asarray(_grading.deck_capped(samples.xy[sl], z, decks), np.float64)
        out[sl] = np.where(on, np.minimum(capped, z), z)
    return out


BESIDE_M = (2.0, 5.0, 10.0, 15.0)   # m past a tunnel's edge, either side, where the ground over it is read, and along it: the
                            # cut slope over a mouth (1 in 2.5) rises the depth of a tube and its roof within the last


def _beside(xy, line):
    """(n,) bool: which points xy (n, 2) lie beside polyline line, not past its ends."""
    d = np.diff(line, axis=0)
    long = (d * d).sum(1)
    d, a, long = d[long > 0], line[:-1][long > 0], long[long > 0]
    if not len(d):
        return np.zeros(len(xy), bool)
    u = ((xy[:, None] - a) * d).sum(2) / long
    k = np.square(a + np.clip(u, 0.0, 1.0)[..., None] * d - xy[:, None]).sum(2).argmin(1)
    u = u[np.arange(len(xy)), k]
    return ~(((k == 0) & (u < -1e-9)) | ((k == len(d) - 1) & (u > 1.0 + 1e-9)))


def over_tunnels(network, samples, elev, ground):
    """(N,) the ground over each sample of a tunnel where the map has it under the ground (Member.under), inf elsewhere: what its
    roof stays under (laws.under_ground).

    It is the highest within BESIDE_M of the tube, on either side or along it. The heightmap over the
    line itself may read the tunnel's own cutting, its lid taken off (Vienna's Suedtiroler Platz: 5.5 m short over the line,
    0.8 m to spare beside it), and at a mouth in a hillside the ground has not risen yet."""
    over = np.full(len(samples), np.inf)
    on = np.zeros(len(samples), bool)
    for k, m in enumerate(network.members):
        if m.kind == "tunnel" and m.under:
            i = np.flatnonzero(samples.member == k)
            on[i] = np.any([_beside(samples.xy[i], line) for line in m.under], axis=0)
    if not on.any():
        return over
    half = np.array([float(m.half) for m in network.members])[samples.member]
    for p in range(len(samples.h)):
        sl = samples.of(p)
        i = np.flatnonzero(on[sl])
        if not len(i):
            continue
        xy, s = samples.xy[sl], samples.s[sl]
        t = np.gradient(xy, axis=0) if len(xy) > 1 else np.zeros((1, 2))
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        side = np.c_[-t[:, 1], t[:, 0]][i]
        at = np.concatenate([xy[i] + sign * (half[sl][i] + d)[:, None] * side for sign in (-1.0, 1.0) for d in BESIDE_M])
        z = np.nanmax(np.vstack([np.asarray(elev(at), np.float64).reshape(-1, len(i)), ground[sl][i]]), axis=0)
        for run in np.split(np.arange(len(i)), np.flatnonzero(np.diff(i) > 1) + 1):
            sr = s[i[run]]
            a, b = np.searchsorted(sr, sr - BESIDE_M[-1] - 1e-9), np.searchsorted(sr, sr + BESIDE_M[-1] + 1e-9)
            over[sl.start + i[run]] = [z[run][j:k].max() for j, k in zip(a.tolist(), b.tolist())]
    return over


def smooth(samples, raw, off=None, median_m=MEDIAN_M, sigma_m=SIGMA_M):
    """Each path's raw ground, its running median over median_m, then a Gaussian of sigma_m (paths of fewer than 5
    samples as they are). off (N,) bool: the samples not on their ground (in a tunnel). A road's ground is smoothed with
    its own alone, each approach by itself, its line going on into the tunnel; within FACE_M of the mouth it is no higher
    than that line (AGENTS.md 1: the approach road's line at that point, not the hillside the portal is cut into). The line
    is the straight one through its ground from FACE_M to LINE_M out: held level from there, an entrance stood under its
    approach by what the road climbs in FACE_M."""
    raw = np.asarray(raw, np.float64)
    out = raw.copy()

    def smoothed(v, h):
        return _grading.smooth_profile(_grading.median_profile(v, h, median_m), h, sigma_m)

    def approach(z, h, mouths):
        """An approach's ground z (k,), a sample every h m, smoothed; mouths: whether a tunnel begins at its start, at its end."""
        d, pads, z = np.arange(len(z)) * h, [], z.copy()
        for at_end in (False, True):
            u = d[-1] - d if at_end else d          # (m out of this mouth)
            far = np.flatnonzero((u > FACE_M) & (u <= LINE_M))
            if not mouths[at_end] or not len(far):
                pads.append(np.zeros(0))
                continue
            b, a = np.polyfit(u[far], z[far], 1) if len(far) > 1 else (0.0, float(z[far[0]]))
            z = np.where(u <= FACE_M, np.minimum(z, a + b * u), z)
            pads.append(a - b * h * np.arange(1, int(np.ceil(3.0 * sigma_m / h)) + 1))
        return smoothed(np.r_[pads[0][::-1], z, pads[1]], h)[len(pads[0]):len(pads[0]) + len(z)]
    for p, h in enumerate(samples.h):
        sl = samples.of(p)
        if sl.stop - sl.start >= 5 and h > 0:
            out[sl] = smoothed(raw[sl], h)
            on = np.zeros(0, bool) if off is None else ~off[sl]
            if on.any() and not on.all():
                edge = np.flatnonzero(np.diff(np.r_[False, on, False]))
                for i, j in zip(edge[::2].tolist(), edge[1::2].tolist()):       # (each approach: samples i .. j - 1)
                    out[sl.start + i:sl.start + j] = approach(raw[sl.start + i:sl.start + j], h, (i > 0, j < len(on)))
    return out
