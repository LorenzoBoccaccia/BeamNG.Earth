"""The landing line of the map's structures (#941): the height a deck or a tunnel is measured from where it costs no
earthwork (problem.reference).

    Map(cells_of, members_of, ground)     what is read, and what has been: one per planner, kept
    Map.line(member) -> (s, z) | None     a structure's line: heights z at stations s along it, straight between; None: no
                                          landing is joined to it

A structure lands where the map joins it to a road (a track) on the ground, at that road's ground there. Between two
landings the line is straight. Where three or more stretches of structure meet, the place's height is the mean of the
first landing along each of them, by 1 / its distance: for a structure with one junction, the heights of least squared
grade. Past the last landing the line is level. So a place's height comes from the map alone, whichever block asks, and is
read as far as the first landings and no further: Shanghai's elevated roads are one structure of 1000 km."""
import heapq
import threading

import numpy as np

import gradeshapes as _gsh

from . import network as _network, samples as _samples

SAME_M = 0.6        # m of a member within which two of its joins are one place


class Map:
    """cells_of(line) -> the ids of the map cells a line passes; members_of(cell) -> their members; ground(xy (2,)) -> its
    height. A member is its longest copy among the cells its line passes."""

    def __init__(self, cells_of, members_of, ground):
        self.cells_of, self.members_of, self.ground = cells_of, members_of, ground
        self.cells, self.members, self.arcs = set(), {}, {}
        self.at_node, self.near_end = {}, {}        # {map node: {key}}, {grid square of JOIN_M: {(key, end 0 or 1)}}
        self._whole, self._joins, self._places, self._heights = set(), {}, {}, {}
        self._lock = threading.RLock()              # (a planner's blocks are solved on several threads)

    def _square(self, xy):
        return int(np.floor(xy[0] / _gsh.JOIN_M)), int(np.floor(xy[1] / _gsh.JOIN_M))

    def _take(self, m):
        old = self.members.get(m.key)
        if old is not None and len(m.line) <= len(old.line):
            return
        self.members[m.key] = m
        line = np.asarray(m.line, np.float64)[:, :2]
        self.arcs[m.key] = line, np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        self._joins.pop(m.key, None)
        for q in m.nodes or ():
            self.at_node.setdefault(q, set()).add(m.key)
        for e in (0, 1):
            self.near_end.setdefault(self._square(line[-e]), set()).add((m.key, e))

    def _read(self, key):
        """Member key whole: every cell its line passes read, again while a longer copy of it turns up."""
        while key not in self._whole:
            n = len(self.members[key].line)
            for c in self.cells_of(self.arcs[key][0]):
                if c not in self.cells:
                    self.cells.add(c)
                    for m in self.members_of(c):
                        self._take(m)
            if len(self.members[key].line) == n:
                self._whole.add(key)

    def _station(self, key, xy):
        """(arc length, distance) of the member's nearest place to xy."""
        line, s = self.arcs[key]
        a, d = line[:-1], np.diff(line, axis=0)
        u = np.clip(((xy - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
        r = np.hypot(*(a + d * u[:, None] - xy).T)
        k = int(r.argmin())
        return float(s[k] + u[k] * (s[k + 1] - s[k])), float(r[k])

    def joins(self, key):
        """[(station, the member joined, its station there)] of a structure, by station: at a map node of both, or their
        two ends within JOIN_M. A road's joins are roads, a track's tracks; a path on foot joins paths alone."""
        self._read(key)
        got = self._joins.get(key)
        if got is not None:
            return got
        m = self.members[key]
        line, s = self.arcs[key]
        found = {}

        def add(o, at, so):
            b = self.members[o]
            if o != key and _network.family(b.kind) == _network.family(m.kind) and len(b.line) > 1 \
                    and ((b.cls or "") not in _gsh.PATHS or (m.cls or "") in _gsh.PATHS):
                found.setdefault((o, round(at / SAME_M)), (at, o, so))
        for q, x, y in m.node_xy or ():
            xy = np.array([x, y], np.float64)
            at, off = self._station(key, xy)
            if off <= _gsh.JOIN_M:
                for o in self.at_node.get(q, ()):
                    so, off = self._station(o, xy)
                    if off <= _gsh.JOIN_M:
                        add(o, at, so)
        for e in (0, 1):
            i, j = self._square(line[-e])
            for q in ((i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
                for o, f in self.near_end.get(q, ()):
                    lo, so = self.arcs[o]
                    if np.hypot(*(lo[-f] - line[-e])) <= _gsh.JOIN_M:
                        add(o, float(s[-e]), float(so[-f]))
        got = self._joins[key] = sorted(found.values(), key=lambda j: (j[0], str(j[1])))
        return got

    def _place(self, key, at):
        """(the place's name, [(structure, station)] that meet there, [landing's height]) of a structure's place."""
        todo, here, lands = [(key, at)], {}, {}
        while todo:
            k, s = todo.pop()
            if (k, round(s / SAME_M)) in here:
                continue
            here[k, round(s / SAME_M)] = (k, s)
            for sj, o, so in self.joins(k):
                if abs(sj - s) <= SAME_M:
                    if self.members[o].kind in _gsh.STRUCTURES:
                        todo.append((o, so))
                    elif o not in lands:
                        line, arc = self.arcs[o]
                        # (an end of the road: a sample into it, not the abutment's edge, where the heightmap falls away)
                        so = min(max(so, _samples.STEP_M), arc[-1] - _samples.STEP_M) if arc[-1] > 2.0 * _samples.STEP_M \
                            else 0.5 * arc[-1]
                        xy = np.array([np.interp(so, arc, line[:, 0]), np.interp(so, arc, line[:, 1])])
                        lands[o] = float(self.ground(xy))
        return min(here, key=str), sorted(here.values(), key=str), [lands[o] for o in sorted(lands, key=str)]

    def _stretches(self, name):
        """Each stretch of structure leaving a place: (length, the place at its end)."""
        out = []
        for k, s in self._places[name][0]:
            sj = [j[0] for j in self.joins(k)]
            for side in ([x for x in sj if x > s + SAME_M][:1], [x for x in sj if x < s - SAME_M][-1:]):
                for x in side:
                    out.append((abs(x - s), self._name(k, x)))
        return out

    def _name(self, key, at):
        name, here, lands = self._place(key, at)
        self._places.setdefault(name, (here, lands))
        return name

    def _first(self, name, step, junctions):
        """(distance, height) of the first landing along the stretch step of a place; with junctions, of the first
        landing or junction; None: it has neither."""
        done, heap = {name}, [step]
        while heap:
            d, q = heapq.heappop(heap)
            if q in done:
                continue
            done.add(q)
            on = self._stretches(q)
            if self._places[q][1] or (junctions and len(on) > 2):
                h = self._height(q)
                if h is not None:
                    return d, h
            for w, o in on:
                if o not in done:
                    heapq.heappush(heap, (d + w, o))
        return None

    def _height(self, name):
        """A place's height, None where no landing is joined to it."""
        if name not in self._heights:
            lands = self._places[name][1]
            if lands:
                self._heights[name] = float(np.mean(lands))
            else:
                on = self._stretches(name)
                got = [g for g in (self._first(name, step, len(on) <= 2) for step in on) if g is not None]
                self._heights[name] = sum(h / d for d, h in got) / sum(1.0 / d for d, _h in got) if got else None
        return self._heights[name]

    def line(self, member):
        """The module's docstring; member: a structure as the caller has it (its copy may be a cell's)."""
        out = {}
        with self._lock:
            self._take(member)
            for s, _o, _so in self.joins(member.key):
                h = self._height(self._name(member.key, s))
                if h is not None:
                    out[s] = h
        return (np.array(sorted(out)), np.array([out[s] for s in sorted(out)])) if out else None

    def heights(self, member, xy):
        """The line's heights at points xy (k, 2) of the member; None: line's."""
        got = self.line(member)
        return None if got is None else np.interp([self._station(member.key, p)[0] for p in xy], *got)


CELL_STEP_M = 40.0      # m: a line's map cells are read at points this far apart at most


def of_planner(planner):
    """The planner's Map, made once: its map cells' members (grading._Planner._shape_members), its elevation."""
    import mapcells
    from . import ground
    elev = ground.planner_elev(planner)

    def cells_of(line):
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        at = np.r_[np.arange(0.0, s[-1], CELL_STEP_M), s[-1]]
        la, lo, _ = planner.frame.enu_to_geodetic(np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1]), 0.0)
        return sorted({mapcells.cell_of(a, b) for a, b in zip(np.ravel(la).tolist(), np.ravel(lo).tolist())}, key=str)
    with planner.lock:
        got = planner.__dict__.get("_grade3d_landings")
        if got is None:
            got = planner.__dict__["_grade3d_landings"] = Map(cells_of, planner._shape_members, lambda xy: elev(xy[None])[0])
    return got
