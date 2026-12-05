"""
Geometry helpers: circle cover of the ship, analytic obstacles (circles, dock capsules, boundary half-planes) with
gradients for the SCvx linearisation, and an exact shapely collision checker.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

from dg_commons.sim.models.spaceship_structures import SpaceshipGeometry


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class ShipCircles:
    """Ship footprint as circles of equal radius along the body x axis."""

    offsets: NDArray
    radius: float

    @property
    def n(self) -> int:
        """Number of circles."""
        return len(self.offsets)


def ship_circles(sg: SpaceshipGeometry, inflation: float = 1.25) -> ShipCircles:
    """Cover the hull [-l_r, l_f] x [-w, w] and the nose (up to l_f + l_c) with circles of radius inflation * w."""
    w = sg.w_half
    r = inflation * w
    h = np.sqrt(r**2 - w**2)  # half chord at |y| = w
    offsets = []
    c = -sg.l_r + h
    while True:
        offsets.append(c)
        if c + h >= sg.l_f:
            break
        c += 2 * h
    c_nose = sg.l_f + sg.l_c - r
    if c_nose > offsets[-1]:
        offsets.append(c_nose)
    return ShipCircles(offsets=np.array(offsets), radius=float(r))


def ship_footprints(sg: SpaceshipGeometry, states: NDArray):
    """Shapely ship polygons for states (N, >=3) [x, y, psi, ...]."""
    body = np.array(sg.outline)[:-1]
    c, s = np.cos(states[:, 2]), np.sin(states[:, 2])
    xs = states[:, 0:1] + c[:, None] * body[None, :, 0] - s[:, None] * body[None, :, 1]
    ys = states[:, 1:2] + s[:, None] * body[None, :, 0] + c[:, None] * body[None, :, 1]
    coords = np.stack([xs, ys], axis=-1)
    coords = np.concatenate([coords, coords[:, :1]], axis=1)
    return shapely.polygons(coords)


@dataclass
class ObstacleSet:
    """Analytic obstacles: moving circles, capsules and half-planes (free side n.q <= w - r)."""

    circ_c0: NDArray = field(default_factory=lambda: np.zeros((0, 2)))  # centres at t = 0
    circ_v: NDArray = field(default_factory=lambda: np.zeros((0, 2)))  # world velocities
    circ_r: NDArray = field(default_factory=lambda: np.zeros(0))
    seg_a: NDArray = field(default_factory=lambda: np.zeros((0, 2)))
    seg_b: NDArray = field(default_factory=lambda: np.zeros((0, 2)))
    seg_r: NDArray = field(default_factory=lambda: np.zeros(0))
    hp_n: NDArray = field(default_factory=lambda: np.zeros((0, 2)))  # outward unit normals
    hp_w: NDArray = field(default_factory=lambda: np.zeros(0))
    hp_r: NDArray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_obs(self) -> int:
        """Total number of obstacles."""
        return len(self.circ_r) + len(self.seg_r) + len(self.hp_w)

    def evaluate(self, X: NDArray, p: float, t0: float, tau: NDArray, ship: ShipCircles):
        """
        Signed clearances g (M, K), gradients dg/d[x, y, psi] (M, K, 3) and dg/dp (M, K) for M = n_obs * n_circles
        (obstacle-major). Node k is at absolute time t0 + p * tau[k].
        """
        K = X.shape[1]
        x, y, psi = X[0], X[1], X[2]
        c, s = np.cos(psi), np.sin(psi)
        b = ship.offsets[:, None]
        q = np.stack([x[None] + b * c[None], y[None] + b * s[None]], axis=-1)  # (n_c, K, 2)
        dq_dpsi = np.stack([-b * s[None], b * c[None]], axis=-1)
        t = t0 + p * tau
        rs = ship.radius
        gs, grads, gps = [], [], []

        def _pack(nrm, g, gp):
            """Append g, its (x, y, psi) gradient from nrm = dg/dq, and dg/dp."""
            gpsi = np.sum(nrm * dq_dpsi[None], axis=-1)
            grad = np.concatenate([nrm, gpsi[..., None]], axis=-1)
            gs.append(g.reshape(-1, K))
            grads.append(grad.reshape(-1, K, 3))
            gps.append(gp.reshape(-1, K))

        if len(self.circ_r):
            oc = self.circ_c0[:, None, :] + self.circ_v[:, None, :] * t[None, :, None]
            diff = q[None] - oc[:, None]
            dist = np.maximum(np.linalg.norm(diff, axis=-1), 1e-9)
            nrm = diff / dist[..., None]
            g = dist - (self.circ_r[:, None, None] + rs)
            gp = -np.sum(nrm * self.circ_v[:, None, None, :], axis=-1) * tau[None, None, :]
            _pack(nrm, g, gp)
        if len(self.seg_r):
            a = self.seg_a[:, None, None, :]
            ab = (self.seg_b - self.seg_a)[:, None, None, :]
            L2 = np.maximum(np.sum(ab**2, axis=-1), 1e-12)
            lam = np.clip(np.sum((q[None] - a) * ab, axis=-1) / L2, 0.0, 1.0)
            diff = q[None] - (a + lam[..., None] * ab)
            dist = np.maximum(np.linalg.norm(diff, axis=-1), 1e-9)
            nrm = diff / dist[..., None]
            g = dist - (self.seg_r[:, None, None] + rs)
            _pack(nrm, g, np.zeros_like(g))
        if len(self.hp_w):
            proj = np.einsum("od,ckd->ock", self.hp_n, q)
            g = (self.hp_w - self.hp_r - rs)[:, None, None] - proj
            nrm = -np.broadcast_to(self.hp_n[:, None, None, :], proj.shape + (2,))
            _pack(nrm, g, np.zeros_like(g))

        if not gs:
            return np.zeros((0, K)), np.zeros((0, K, 3)), np.zeros((0, K))
        return np.concatenate(gs), np.concatenate(grads), np.concatenate(gps)


def boundary_halfplanes(corners: NDArray) -> tuple[NDArray, NDArray]:
    """Outward normals n and offsets w (free side n.q <= w) of a convex polygon."""
    pts = np.asarray(corners, dtype=float)
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    centroid = pts.mean(axis=0)
    normals, offsets = [], []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        e = b - a
        if np.linalg.norm(e) < 1e-9:
            continue
        n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        if n @ (centroid - a) > 0:
            n = -n
        normals.append(n)
        offsets.append(n @ a)
    return np.array(normals), np.array(offsets)


def dock_segments(goal) -> tuple[NDArray, NDArray]:
    """Endpoints (a, b) of the dock base and its two arms."""
    _, B, C, A1, A2, _ = goal.get_landing_constraint_points()
    return np.array([A1, A1, A2]), np.array([A2, B, C])


@dataclass
class ExactCollisionChecker:
    """Exact clearance between the ship polygon and the true obstacle shapes."""

    sg: SpaceshipGeometry
    static_geoms: list[BaseGeometry]
    asteroid_c0: NDArray
    asteroid_v: NDArray
    asteroid_r: NDArray

    def clearance(self, states: NDArray, times: NDArray) -> NDArray:
        """Minimum distance to any obstacle per sample (negative distances are not resolved)."""
        polys = ship_footprints(self.sg, states)
        dmin = np.full(len(states), np.inf)
        for geom in self.static_geoms:
            dmin = np.minimum(dmin, shapely.distance(polys, geom))
        for c0, v, r in zip(self.asteroid_c0, self.asteroid_v, self.asteroid_r):
            pts = shapely.points(c0[None] + v[None] * np.asarray(times)[:, None])
            dmin = np.minimum(dmin, shapely.distance(polys, pts) - r)
        return dmin


def static_geometries(planets: dict, boundary_corners: NDArray | None, dock_geom: BaseGeometry | None):
    """Shapely geometries of planets, map boundary and dock."""
    geoms: list[BaseGeometry] = [Point(pl.center).buffer(pl.radius) for pl in planets.values()]
    if boundary_corners is not None:
        geoms.append(LineString(boundary_corners))
    if dock_geom is not None:
        geoms.append(dock_geom)
    return geoms
