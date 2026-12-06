"""Free-space geometry for ex14: inflated obstacles, a visibility graph and shortest paths between key points.

The robot is a disc, so the configuration space of its centre is the map shrunk by the robot radius (plus a
margin). Shortest paths in a polygonal free space bend only at reflex vertices of the free region, so a
visibility graph over those vertices gives the exact (polygonal) shortest paths.

Goal discs are treated as soft obstacles: a path that is not meant to pick a goal up should not drive its
centre through that goal's polygon (the simulator would pick it up automatically).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union

INF = float("inf")


def wrap(a):
    """Wrap angle(s) to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def turn_angle(d_in: float, d_out: float) -> float:
    """Rotation needed between driving direction d_in and d_out when the robot may drive backwards.

    Driving direction d can be realised with heading d (forward) or d+pi (reverse), so the needed rotation
    is min(|delta|, pi - |delta|) in [0, pi/2].
    """
    d = abs(float(wrap(d_out - d_in)))
    return min(d, np.pi - d)


def _polys(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]


def seg_point_dist(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Distance between segments a-b (arrays (..., 2)) and points p (broadcast)."""
    ab = b - a
    ap = p - a
    den = np.maximum((ab * ab).sum(-1), 1e-12)
    t = np.clip((ap * ab).sum(-1) / den, 0.0, 1.0)
    proj = a + t[..., None] * ab
    return np.linalg.norm(p - proj, axis=-1)


@dataclass
class FreeSpace:
    """Configuration space of the robot centre."""

    boundary: Polygon
    obstacles: list[Polygon]
    clearance: float
    """robot radius + margin: minimal distance of the robot centre from static obstacles"""
    quad_segs: int = 3

    free: Polygon | MultiPolygon = field(init=False)
    nodes: np.ndarray = field(init=False)

    def __post_init__(self):
        r = self.clearance
        # inscribed polygonal buffers underestimate the true round buffer by the sagitta: compensate
        sag = 1.0 / np.cos(np.pi / (4 * self.quad_segs))
        infl = [o.buffer(r * sag, quad_segs=self.quad_segs) for o in self.obstacles if not o.is_empty]
        inner = self.boundary.buffer(-r, join_style="mitre")
        free = inner.difference(unary_union(infl)) if infl else inner
        self.free = free
        self.free_tol = free.buffer(1e-6)
        shapely.prepare(self.free_tol)
        self._raw_obstacles = unary_union(self.obstacles) if self.obstacles else Polygon()
        self._boundary_ring = self.boundary.exterior
        nodes = []
        for poly in _polys(free):
            poly = orient(poly, 1.0)
            for ring in [poly.exterior, *poly.interiors]:
                c = np.asarray(ring.coords)[:-1]
                n = len(c)
                if n < 3:
                    continue
                prv = c[np.arange(n) - 1]
                nxt = c[(np.arange(n) + 1) % n]
                e1 = c - prv
                e2 = nxt - c
                cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
                # free region on the left: a right turn is a reflex vertex of the free space
                nodes.extend(c[cross < -1e-9])
        self.nodes = np.asarray(nodes, dtype=float).reshape(-1, 2)

    # ------------------------------------------------------------------ queries
    def segments_free(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Vectorised: is each segment a[i]-b[i] inside the free space?"""
        a = np.asarray(a, float).reshape(-1, 2)
        b = np.asarray(b, float).reshape(-1, 2)
        if len(a) == 0:
            return np.zeros(0, bool)
        coords = np.stack([a, b], axis=1)
        same = np.linalg.norm(a - b, axis=1) < 1e-9
        lines = shapely.linestrings(coords[~same]) if (~same).any() else []
        out = np.zeros(len(a), bool)
        if (~same).any():
            out[~same] = shapely.covers(self.free_tol, lines)
        if same.any():
            out[same] = shapely.covers(self.free_tol, shapely.points(a[same]))
        return out

    def point_free(self, p) -> bool:
        return bool(self.free_tol.covers(Point(p)))

    def clearance_to_obstacles(self, p) -> float:
        """Exact distance of point p from the raw static obstacles and the boundary."""
        pt = Point(p)
        d = self._boundary_ring.distance(pt)
        if not self._raw_obstacles.is_empty:
            d = min(d, self._raw_obstacles.distance(pt))
        return d

    def snap(self, p) -> np.ndarray:
        """Nearest point of the free space (slightly inside)."""
        pt = Point(p)
        if self.free.covers(pt):
            return np.asarray(p, float)
        inner = self.free.buffer(-1e-3)
        geom = inner if not inner.is_empty else self.free
        q = nearest_points(geom, pt)[0]
        return np.array([q.x, q.y])


@dataclass
class Leg:
    """A shortest path between two key points."""

    pts: np.ndarray
    length: float
    turn: float  # sum of internal rotations (with reverse driving allowed)
    d0: float  # first driving direction
    d1: float  # last driving direction


def polyline_stats(pts: np.ndarray) -> tuple[float, float, float, float]:
    seg = np.diff(pts, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    keep = ln > 1e-9
    seg, ln = seg[keep], ln[keep]
    if len(seg) == 0:
        return 0.0, 0.0, 0.0, 0.0
    dirs = np.arctan2(seg[:, 1], seg[:, 0])
    turn = sum(turn_angle(dirs[i], dirs[i + 1]) for i in range(len(dirs) - 1))
    return float(ln.sum()), float(turn), float(dirs[0]), float(dirs[-1])


class Roadmap:
    """All-pairs shortest paths between key points, avoiding static obstacles and (softly) goal discs."""

    def __init__(
        self,
        fs: FreeSpace,
        keys: np.ndarray,
        goal_centres: np.ndarray,
        goal_key_idx: Sequence[int],
        goal_avoid_radius: float,
        detour_tolerance: float = 1e6,
    ):
        self.fs = fs
        keys = np.asarray(keys, float).reshape(-1, 2)
        self.keys_raw = keys
        self.K = len(keys)
        # snap key points into the free space (they are anchored to their raw location by a short segment)
        self.keys = np.array([fs.snap(k) for k in keys]) if len(keys) else keys
        self.goal_centres = np.asarray(goal_centres, float).reshape(-1, 2)
        self.goal_key_idx = list(goal_key_idx)
        self.goal_avoid_radius = goal_avoid_radius
        # key index -> goal index (or -1)
        self.key_goal = -np.ones(self.K, int)
        for gi, k in enumerate(self.goal_key_idx):
            self.key_goal[k] = gi
        nodes = fs.nodes
        self.nodes = nodes
        n = len(nodes)
        G = len(self.goal_centres)

        def crossing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            """(len(a), G) bool: segment crosses goal disc."""
            if G == 0:
                return np.zeros((len(a), 0), bool)
            d = seg_point_dist(a[:, None, :], b[:, None, :], self.goal_centres[None, :, :])
            return d < goal_avoid_radius

        # node-node visibility
        if n > 0:
            ii, jj = np.triu_indices(n, 1)
            vis = fs.segments_free(nodes[ii], nodes[jj])
            ii, jj = ii[vis], jj[vis]
            w = np.linalg.norm(nodes[ii] - nodes[jj], axis=1)
            cr = crossing(nodes[ii], nodes[jj]).any(axis=1) if G else np.zeros(len(ii), bool)
            self.D_loose, self.P_loose = self._apsp(n, ii, jj, w)
            keep = ~cr
            self.D_strict, self.P_strict = self._apsp(n, ii[keep], jj[keep], w[keep])
        else:
            self.D_loose = self.D_strict = np.zeros((0, 0))
            self.P_loose = self.P_strict = np.zeros((0, 0), int)

        # key-node visibility
        K = self.K
        if K and n:
            ka = np.repeat(np.arange(K), n)
            nb = np.tile(np.arange(n), K)
            vis = fs.segments_free(self.keys[ka], nodes[nb]).reshape(K, n)
            dist = np.linalg.norm(self.keys[:, None, :] - nodes[None, :, :], axis=2)
            self.V_loose = np.where(vis, dist, INF)
            if G:
                cr = crossing(self.keys[ka], nodes[nb]).reshape(K, n, G)
                own = np.zeros((K, G), bool)
                for gi, k in enumerate(self.goal_key_idx):
                    own[k, gi] = True
                cr = cr & ~own[:, None, :]
                self.V_strict = np.where(cr.any(axis=2), INF, self.V_loose)
            else:
                self.V_strict = self.V_loose.copy()
        else:
            self.V_loose = self.V_strict = np.full((K, n), INF)

        # key-key direct visibility
        if K:
            ia, ib = np.triu_indices(K, 1)
            vis = fs.segments_free(self.keys[ia], self.keys[ib])
            dd = np.linalg.norm(self.keys[ia] - self.keys[ib], axis=1)
            Dl = np.full((K, K), INF)
            Dl[ia[vis], ib[vis]] = dd[vis]
            Dl[ib[vis], ia[vis]] = dd[vis]
            np.fill_diagonal(Dl, 0.0)
            Ds = Dl.copy()
            if G:
                cr = crossing(self.keys[ia], self.keys[ib])  # (pairs, G)
                for gi, k in enumerate(self.goal_key_idx):
                    cr[(ia == k) | (ib == k), gi] = False
                bad = cr.any(axis=1)
                Ds[ia[bad], ib[bad]] = INF
                Ds[ib[bad], ia[bad]] = INF
            self.direct_loose, self.direct_strict = Dl, Ds
        self._legs: dict[tuple[int, int], Leg] = {}
        self._compute_key_distances(detour_tolerance)

    @staticmethod
    def _apsp(n, ii, jj, w):
        if len(ii) == 0:
            D = np.full((n, n), INF)
            np.fill_diagonal(D, 0)
            return D, -9999 * np.ones((n, n), int)
        m = csr_matrix((np.r_[w, w], (np.r_[ii, jj], np.r_[jj, ii])), shape=(n, n))
        D, P = shortest_path(m, method="D", directed=False, return_predecessors=True)
        return D, P

    def _key_dists(self, V, D, direct):
        K, n = V.shape
        if n == 0:
            return direct.copy(), np.zeros((K, K), int), np.zeros((K, K), int), np.ones((K, K), bool)
        # M[a, v] = min_u V[a,u] + D[u,v]
        M = np.empty((K, n))
        U = np.empty((K, n), int)
        for a in range(K):
            tot = V[a][:, None] + D
            U[a] = np.argmin(tot, axis=0)
            M[a] = tot[U[a], np.arange(n)]
        tot = M[:, None, :] + V[None, :, :]  # (a, b, v)
        Vb = np.argmin(tot, axis=2)
        via = np.take_along_axis(tot, Vb[..., None], axis=2)[..., 0]
        use_direct = direct <= via + 1e-9
        res = np.where(use_direct, direct, via)
        Ua = np.take_along_axis(U, Vb, axis=1)  # first node of path a->b
        return res, Ua, Vb, use_direct

    def _compute_key_distances(self, tol):
        Ds, Us, Vs, dirs = self._key_dists(self.V_strict, self.D_strict, self.direct_strict)
        Dl, Ul, Vl, dirl = self._key_dists(self.V_loose, self.D_loose, self.direct_loose)
        self.use_strict = Ds <= Dl + tol
        self._strict = (Us, Vs, dirs)
        self._loose = (Ul, Vl, dirl)
        anchor = np.linalg.norm(self.keys - self.keys_raw, axis=1)
        dist = np.where(self.use_strict, Ds, Dl)
        dist = dist + anchor[:, None] + anchor[None, :]
        np.fill_diagonal(dist, 0.0)
        self.dist = dist

    def path(self, a: int, b: int) -> np.ndarray:
        """Polyline (raw key a -> raw key b)."""
        if a == b:
            return np.array([self.keys_raw[a]])
        if not np.isfinite(self.dist[a, b]):
            raise ValueError(f"no path between key points {a} and {b}")
        if self.use_strict[a, b]:
            U, Vb, direct = self._strict
            P = self.P_strict
        else:
            U, Vb, direct = self._loose
            P = self.P_loose
        pts = [self.keys_raw[a], self.keys[a]]
        if not direct[a, b]:
            u, v = U[a, b], Vb[a, b]
            chain = [v]
            while chain[-1] != u:
                prv = P[u, chain[-1]]
                if prv < 0:
                    raise ValueError("broken predecessor chain")
                chain.append(prv)
            pts.extend(self.nodes[chain[::-1]])
        pts.extend([self.keys[b], self.keys_raw[b]])
        pts = np.asarray(pts)
        keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9]
        return simplify_collinear(pts[keep])

    def leg(self, a: int, b: int) -> Leg:
        key = (a, b)
        lg = self._legs.get(key)
        if lg is None:
            pts = self.path(a, b)
            length, turn, d0, d1 = polyline_stats(pts)
            lg = Leg(pts, length, turn, d0, d1)
            self._legs[key] = lg
        return lg

    def query(self, p, q, strict: bool = True) -> np.ndarray | None:
        """Shortest polyline between two arbitrary points (None if disconnected)."""
        fs = self.fs
        p = np.asarray(p, float)
        q = np.asarray(q, float)
        ps, qs = fs.snap(p), fs.snap(q)
        n = len(self.nodes)
        D = self.D_strict if strict else self.D_loose
        P = self.P_strict if strict else self.P_loose
        gc = self.goal_centres
        if strict and len(gc):
            # goal discs containing an end point are that leg's own pickup: they may be crossed
            own = (np.linalg.norm(gc - p, axis=1) < self.goal_avoid_radius) | (
                np.linalg.norm(gc - q, axis=1) < self.goal_avoid_radius
            )
            gc = gc[~own]
        strict_g = strict and len(gc) > 0

        def vis(a):
            if n == 0:
                return np.zeros(0)
            ok = fs.segments_free(np.repeat(a[None], n, 0), self.nodes)
            d = np.linalg.norm(self.nodes - a, axis=1)
            if strict_g:
                cr = seg_point_dist(a[None, None, :], self.nodes[:, None, :], gc[None, :, :])
                ok &= ~(cr < self.goal_avoid_radius).any(axis=1)
            return np.where(ok, d, INF)

        direct = INF
        if fs.segments_free(ps[None], qs[None])[0]:
            ok = True
            if strict_g:
                ok = not (seg_point_dist(ps, qs, gc) < self.goal_avoid_radius).any()
            if ok:
                direct = float(np.linalg.norm(qs - ps))
        best = direct
        chain = None
        if n:
            vp, vq = vis(ps), vis(qs)
            tot = vp[:, None] + D + vq[None, :]
            u, v = np.unravel_index(np.argmin(tot), tot.shape)
            if tot[u, v] < best - 1e-9:
                best = tot[u, v]
                chain = [v]
                while chain[-1] != u:
                    chain.append(P[u, chain[-1]])
                chain = chain[::-1]
        if not np.isfinite(best):
            return None
        pts = [p, ps]
        if chain is not None:
            pts.extend(self.nodes[chain])
        pts.extend([qs, q])
        pts = np.asarray(pts)
        keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9]
        return simplify_collinear(pts[keep])

    def crossed_goals(self, pts: np.ndarray, exclude: Sequence[int] = ()) -> list[int]:
        """Goal indices whose avoidance disc is crossed by the polyline."""
        if len(self.goal_centres) == 0 or len(pts) < 2:
            return []
        d = seg_point_dist(pts[:-1, None, :], pts[1:, None, :], self.goal_centres[None, :, :]).min(axis=0)
        return [g for g in np.nonzero(d < self.goal_avoid_radius)[0] if g not in exclude]


def simplify_collinear(pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = out[-1], pts[i], pts[i + 1]
        ab, bc = b - a, c - b
        cross = ab[0] * bc[1] - ab[1] * bc[0]
        if abs(cross) < tol * max(1e-9, np.linalg.norm(ab) * np.linalg.norm(bc)) and np.dot(ab, bc) > 0:
            continue
        out.append(b)
    out.append(pts[-1])
    return np.asarray(out)
