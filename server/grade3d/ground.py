"""Step 4 of the 3D solve: the ground under every sample, read once and smoothed along its path.

    read(elev, network, samples) -> raw (N,)  the elevation at every sample, in one call (NaN filled along the path),
                                          a road's last metres into a tunnel on its own grade (mouths)
    smooth(network, samples, raw) -> ground (N,)   each path's running median over MEDIAN_M, then a Gaussian of SIGMA_M,
                                          in runs cut at its tunnels' mouths

Where a path goes from the ground into a tunnel, the elevation over the road's last MOUTH_NEAR_M is the portal's face
and its cutting, not the road: those samples read the straight grade of the road's stretch out to MOUTH_FAR_M
(roads.fill_mouth, the road plans' own rule), and the smoothing does not reach across the mouth: a tunnel's samples read
the hill over it, which the median and the Gaussian carried 3.9 m into the road's last sample (a trunk's plan stood 0.84 m
over its level at the mouth, test_tunnel_mouths).

The median takes out what a road is not laid on (a wall, a tree, a car on the DEM: narrower than MEDIAN_M / 2), the
Gaussian the DEM's steps; the solve then lays each path to it at its laws, the cost of each metre off it the laws step's.
The smoothing is the road plans' own (grading._ground_line: median 12 m, sigma 6 m), per path, its ends kept (so paths
meeting at a fork read one height there).

elev(xy (k, 2)) -> z (k,): planner_elev(planner) is the build's (the planning frame's DEM, the bridges it holds under
mapped decks taken out)."""
import numpy as np

import grading as _grading
import roads as _roads

MEDIAN_M = 12.0
SIGMA_M = 6.0


def planner_elev(planner):
    """elev(xy) of a road planner: its elevation (with the decks taken out) at frame points."""
    def elev(xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if not len(xy):
            return np.zeros(0)
        la, lo, _ = planner.frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
        return np.asarray(planner.elev(np.asarray(la, np.float64), np.asarray(lo, np.float64)), np.float64).ravel()
    return elev


def read(elev, network, samples):
    """The elevation at every sample (one call of elev); a sample with none takes its path's next ones' (linear), a
    path with none 0; a road's last samples into a tunnel on its own grade (mouths)."""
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
    return mouths(network, samples, raw)


def mouths(network, samples, raw):
    """raw with each run of a path's ground samples that ends at a tunnel (the path's next member a tunnel) read as
    roads.fill_mouth reads a road leading into one: its last MOUTH_NEAR_M on the grade of the run out to MOUTH_FAR_M
    (a run too short to read a grade from as it is)."""
    kind = _kinds(network, samples)
    out = np.asarray(raw, np.float64).copy()
    for p, h in enumerate(samples.h):
        sl = samples.of(p)
        k = kind[sl]
        if h <= 0 or not ((k == "tunnel").any() and (k == "ground").any()):
            continue
        ground = k == "ground"
        cut = np.flatnonzero(np.diff(ground.astype(np.int8))) + 1        # (the runs' bounds)
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(k)]):
            if not ground[a]:
                continue
            z = out[sl][a:b]
            if b < len(k) and k[b] == "tunnel":
                z = _roads.fill_mouth(z, True, float(h))
            if a > 0 and k[a - 1] == "tunnel":
                z = _roads.fill_mouth(z, False, float(h))
            out[sl.start + a:sl.start + b] = z
    return out


def smooth(network, samples, raw, median_m=MEDIAN_M, sigma_m=SIGMA_M):
    """Each path's raw ground, its running median over median_m, then a Gaussian of sigma_m (paths of fewer than 5
    samples as they are); a run of its ground samples that goes into a tunnel smoothed on its own (_mouth_cuts), the
    tunnel's samples as the whole path smooths them."""
    out = np.asarray(raw, np.float64).copy()
    kind = _kinds(network, samples)
    for p, h in enumerate(samples.h):
        sl = samples.of(p)
        if sl.stop - sl.start < 5 or h <= 0:
            continue
        whole = _grading.smooth_profile(_grading.median_profile(raw[sl], h, median_m), h, sigma_m)
        k = kind[sl]
        cut = _mouth_cuts(k)
        if len(cut):
            for a, b in zip(np.r_[0, cut], np.r_[cut, len(k)]):
                if k[a] == "ground" and b - a >= 5:
                    whole[a:b] = _grading.smooth_profile(_grading.median_profile(raw[sl][a:b], h, median_m), h, sigma_m)
        out[sl] = whole
    return out


def _kinds(network, samples):
    """(N,) the kind of the member each sample is on."""
    return np.array([m.kind for m in network.members], object)[samples.member] if len(samples) else np.zeros(0, object)


def _mouth_cuts(k):
    """The indices of a path's samples (its kinds k) where it goes from the ground into a tunnel or out of one: the
    first sample after each such change."""
    i = np.flatnonzero(((k[:-1] == "ground") & (k[1:] == "tunnel")) | ((k[:-1] == "tunnel") & (k[1:] == "ground")))
    return i + 1
