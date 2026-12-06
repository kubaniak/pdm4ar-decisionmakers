"""Local refinement of a robot polyline.

The router plans through goal centres and a few sampled delivery points. A pickup / delivery only requires the
robot centre to enter the goal / collection-point disc, so each event vertex may move anywhere inside its disc
(minus an inset). Moving it and string-pulling the polyline minimises the driving time
length / v_max + rotation / w_max (with reverse driving, every corner costs min(|d|, pi - |d|)).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pdm4ar.exercises.ex14.geometry import FreeSpace, seg_point_dist, turn_angle


@dataclass
class Event:
    centre: np.ndarray
    radius: float  # admissible radius for the vertex (disc radius - inset)
    own_goal: int  # goal index of this event (-1 for collection points)


def _dir(a, b):
    d = b - a
    return float(np.arctan2(d[1], d[0])) if np.hypot(*d) > 1e-9 else None


def _turn(d_in, d_out):
    if d_in is None or d_out is None:
        return 0.0
    return turn_angle(d_in, d_out)


class Refiner:
    def __init__(self, fs: FreeSpace, goal_centres: np.ndarray, avoid_radius: float, v_max: float, w_max: float):
        self.fs = fs
        self.gc = np.asarray(goal_centres, float).reshape(-1, 2)
        self.avoid = avoid_radius
        self.v = v_max
        self.w = w_max
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        self.ring = np.c_[np.cos(ang), np.sin(ang)]

    def segs_ok(self, a: np.ndarray, b: np.ndarray, allowed_goals=()) -> np.ndarray:
        """Vectorised: segments a[i]-b[i] are free and do not cross foreign goal discs."""
        ok = self.fs.segments_free(a, b)
        if len(self.gc) and ok.any():
            d = seg_point_dist(a[:, None, :], b[:, None, :], self.gc[None, :, :])
            cross = d < self.avoid
            for g in allowed_goals:
                if g >= 0:
                    cross[:, g] = False
            ok &= ~cross.any(axis=1)
        return ok

    def refine(self, pts: np.ndarray, events: list[Event | None], psi0: float, passes: int = 3):
        """pts: (n, 2) polyline; events[i] describes vertex i (None for free vertices). Returns new (pts, events)."""
        pts = np.asarray(pts, float).copy()
        events = list(events)
        for _ in range(passes):
            changed = False
            pts, events, c1 = self._shortcut(pts, events)
            changed |= c1
            for i in range(1, len(pts)):
                ev = events[i]
                if ev is None or ev.radius <= 1e-3:
                    continue
                c2 = self._move_event(pts, events, i, psi0)
                changed |= c2
            if not changed:
                break
        pts, events, _ = self._shortcut(pts, events)
        return pts, events

    def _allowed(self, events, i, j):
        return [e.own_goal for e in (events[i], events[j]) if e is not None and e.own_goal >= 0]

    def _shortcut(self, pts, events):
        """Remove free vertices whenever the straight connection is admissible and not slower."""
        changed = False
        out_p, out_e = [pts[0]], [events[0]]
        i = 0
        n = len(pts)
        while i < n - 1:
            # farthest j such that all vertices strictly between i and j are free vertices
            j_max = i + 1
            while j_max < n - 1 and events[j_max] is None:
                j_max += 1
            # try farthest first
            nxt = i + 1
            for j in range(j_max, i + 1, -1):
                ok = self.segs_ok(pts[i][None], pts[j][None], self._allowed(events, i, j))[0]
                if ok:
                    nxt = j
                    changed = True
                    break
            out_p.append(pts[nxt])
            out_e.append(events[nxt])
            i = nxt
        return np.asarray(out_p), out_e, changed

    def _local_time(self, pts, i, c, psi0):
        """Time of the polyline portion influenced by moving vertex i to c."""
        a = pts[i - 1]
        b = pts[i + 1] if i + 1 < len(pts) else None
        t = np.linalg.norm(c - a) / self.v
        d_ac = _dir(a, c)
        # turn at a
        if i - 1 == 0:
            t += turn_angle(psi0, d_ac) / self.w if d_ac is not None else 0.0
        else:
            t += _turn(_dir(pts[i - 2], a), d_ac) / self.w
        if b is not None:
            d_cb = _dir(c, b)
            t += np.linalg.norm(b - c) / self.v
            t += _turn(d_ac, d_cb) / self.w
            if i + 2 < len(pts):
                t += _turn(d_cb, _dir(b, pts[i + 2])) / self.w
        return t

    def _move_event(self, pts, events, i, psi0) -> bool:
        ev = events[i]
        a = pts[i - 1]
        b = pts[i + 1] if i + 1 < len(pts) else None
        cands = [pts[i], ev.centre]
        for f in (0.35, 0.7, 1.0):
            cands.extend(ev.centre + f * ev.radius * self.ring)
        if b is not None:
            # closest point of segment a-b to the centre, if inside the admissible disc
            ab = b - a
            den = float(ab @ ab)
            if den > 1e-12:
                t = np.clip((ev.centre - a) @ ab / den, 0, 1)
                q = a + t * ab
                dq = np.linalg.norm(q - ev.centre)
                if dq <= ev.radius:
                    cands.append(q)
                else:
                    cands.append(ev.centre + (q - ev.centre) * ev.radius / dq)
        cands = np.asarray(cands)
        own = [ev.own_goal] if ev.own_goal >= 0 else []
        prev_allowed = own + ([events[i - 1].own_goal] if events[i - 1] is not None else [])
        ok = self.segs_ok(np.repeat(a[None], len(cands), 0), cands, prev_allowed)
        if b is not None:
            nxt_allowed = own + ([events[i + 1].own_goal] if events[i + 1] is not None else [])
            ok &= self.segs_ok(cands, np.repeat(b[None], len(cands), 0), nxt_allowed)
        ok[0] = True  # current position is always admissible
        best, best_t = 0, self._local_time(pts, i, pts[i], psi0)
        for k in np.nonzero(ok)[0][1:]:
            t = self._local_time(pts, i, cands[k], psi0)
            if t < best_t - 1e-6:
                best, best_t = k, t
        if best != 0:
            pts[i] = cands[best]
            return True
        return False
