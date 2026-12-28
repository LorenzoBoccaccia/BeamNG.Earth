"""Where a road folds over itself: a corner tighter than its own lanes, read off its own line.

    read(xy, arc, half, ground) -> [(s1, s2, d)]
    headings(xy, arc) -> (places, headings)

On a tilted plane a road that turns changes its grade and its cross slope with no twist at all, so the laws of a fold
(solve._fold_rows) limit what they change beyond that. They read the slopes at the fold's two ends: samples.sample has a
sample at each."""
import numpy as np

FOLD_M = 0.5                # m of road from a corner to where its inside edge stops being over itself, at least: less is no step
FOLD_STEP_M = 0.25          # m: what that is read to
DRAWN_M = 0.5               # m: a line drawn for a curve lies this near it at most, else its vertices are corners
STRAIGHT = 1.0e-3          # rad: a straight line's vertex turns by less: the map's centimetre over 10 m


def read(xy, arc, half, ground):
    """[(s1, s2, d)] of the road whose own line is xy, its vertices at the arc lengths arc (samples.line), half its lanes'
    half width and ground whether it is a road on the ground, one a vertex: the two stations of each place where the inside
    edge of its lanes, d m to the left of the line, crosses itself. It does where the road turns (headings) tighter than its
    lanes, at one vertex or along a curve. Read on the chords between samples 4 m apart, every curve was a row of corners:
    Popoli's SR17, 3.3 m to a side on a curve of 13 m, had 15 where nothing folds (#1029)."""
    if len(xy) < 3:
        return []
    at, (where, way), half = arc[1:-1], headings(xy, arc), np.asarray(half, np.float64)[1:-1]
    turned = np.interp(at + FOLD_M, where, way) - np.interp(at - FOLD_M, where, way)
    bent = np.flatnonzero(np.asarray(ground, bool)[1:-1] & (half * np.tan(np.minimum(np.abs(turned), 3.0) / 2.0) > FOLD_M))
    out = []
    for run in np.split(bent, np.flatnonzero((np.diff(at[bent]) > FOLD_M) | (np.diff(np.sign(turned[bent])) != 0)) + 1):
        if not len(run):
            continue
        d = float(np.sign(turned[run[0]]) * half[run].max())
        a, b = max(at[run[0]] - 3.0 * abs(d), arc[0]), min(at[run[-1]] + 3.0 * abs(d), arc[-1])
        q = np.linspace(a, b, int(np.ceil((b - a) / FOLD_STEP_M)) + 1)
        h = np.interp(q, where, way)
        edge = np.column_stack([np.interp(q, arc, xy[:, 0]) - d * np.sin(h), np.interp(q, arc, xy[:, 1]) + d * np.cos(h)])
        for x, y in _crossed(q, edge):  # (the corners of one bend: the widest)
            if y - x > 2.0 * FOLD_M and x < at[run[-1]] and y > at[run[0]] and all(y <= p or x >= r for p, r, _d in out):
                out.append((x, y, d))
    return sorted(out)


def headings(xy, arc):
    """(places, headings (rad)) of the road the line xy, its vertices at arc, is drawn for, straight between them: along a
    curve it turns evenly from the middle of one piece to the middle of the next, however few vertices the curve has; at a
    vertex by itself, all at once. Two vertices one after the other are on one curve where both turn the same way
    (STRAIGHT) and neither is cut by more than DRAWN_M as the curve goes past it, from the middle of the piece between them."""
    d = np.diff(xy, axis=0)
    way = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    at, piece, turn = arc[1:-1], np.diff(arc), np.diff(way)
    sharp = np.abs(turn[:-1]), np.abs(turn[1:])
    curve = np.r_[False, (turn[:-1] * turn[1:] > 0.0) & (np.minimum(*sharp) > STRAIGHT) & (piece[1:-1] * np.maximum(*sharp) / 8.0 <= DRAWN_M), False]
    before, after = np.where(curve[:-1], piece[:-1] / 2.0, 0.0), np.where(curve[1:], piece[1:] / 2.0, 0.0)
    share = np.where(before + after > 0.0, before / np.maximum(before + after, 1e-12), 0.5)
    where = np.column_stack([at - np.maximum(before, 1e-6), at, at + np.maximum(after, 1e-6)]).ravel()
    return (np.maximum.accumulate(np.r_[arc[0], where, arc[-1]]),
            np.r_[way[0], np.column_stack([way[:-1], way[:-1] + share * turn, way[1:]]).ravel(), way[-1]])


def _crossed(q, line):
    """[(q1, q2)] where the line, read at the places q along it, crosses itself, the farthest apart first."""
    p, r = line[:-1], np.diff(line, axis=0)
    w = p[None] - p[:, None]            # ([i, j]: from piece i's start to piece j's)
    cross = r[:, None, 0] * r[None, :, 1] - r[:, None, 1] * r[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * r[None, :, 1] - w[..., 1] * r[None, :, 0]) / cross
        u = (w[..., 0] * r[:, None, 1] - w[..., 1] * r[:, None, 0]) / cross
        i, j = np.nonzero(np.triu((t >= 0.0) & (t < 1.0) & (u >= 0.0) & (u < 1.0), 2))
    step = np.diff(q)
    got = [(float(q[m] + t[m, n] * step[m]), float(q[n] + u[m, n] * step[n])) for m, n in zip(i.tolist(), j.tolist())]
    return sorted(got, key=lambda g: (g[0] - g[1], g))
