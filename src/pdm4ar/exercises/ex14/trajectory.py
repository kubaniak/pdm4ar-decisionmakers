"""Nominal trajectories, the tracking controller and exact rollouts of the differential drive.

A nominal trajectory follows a polyline: at each vertex the robot turns in place (at most 90 degrees, since it
may drive backwards) and then drives straight at full speed. It is parameterised by its nominal time tau and
sampled every DT_S seconds. Coordination only changes the time-scaling tau(t) (wait / forward / backward).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pdm4ar.exercises.ex14.geometry import wrap

DT_CMD = 0.1  # simulator command period
DT_S = 0.05  # nominal sampling (two samples per command step)
SIM_DT = 0.01  # simulator integration step


@dataclass(frozen=True)
class Kin:
    """Differential drive kinematics."""

    wheelbase: float = 1.0
    wheelradius: float = 0.2
    omega_max: float = 10.0
    radius: float = 0.6

    @property
    def v_max(self) -> float:
        return self.omega_max * self.wheelradius

    @property
    def w_max(self) -> float:
        return 2 * self.omega_max * self.wheelradius / self.wheelbase

    def wheels(self, v: float, w: float) -> tuple[float, float]:
        r, L = self.wheelradius, self.wheelbase
        return (v - w * L / 2) / r, (v + w * L / 2) / r

    def unicycle(self, wl: float, wr: float) -> tuple[float, float]:
        r, L = self.wheelradius, self.wheelbase
        return r * (wl + wr) / 2, r * (wr - wl) / L


def nominal_from_polyline(
    pts: np.ndarray, psi0: float, kin: Kin, final_psi: float | None = None, align=None, grid: float = DT_CMD
):
    """Phases of a rotate-then-drive trajectory along pts, starting with heading psi0.

    Returns (times, poses) of the phase boundaries: piecewise linear interpolation of x, y and the *unwrapped*
    heading between consecutive boundaries reproduces the nominal trajectory exactly.
    Vertices flagged in `align` are reached exactly at a multiple of `grid` (the segment before is slowed
    down), so that the tracker, which only matches the reference every command step, really gets there.
    """
    pts = np.asarray(pts, float)
    times = [0.0]
    poses = [(pts[0, 0], pts[0, 1], psi0)]
    psi = psi0
    for k in range(len(pts) - 1):
        seg = pts[k + 1] - pts[k]
        ln = float(np.hypot(*seg))
        if ln < 1e-9:
            continue
        d = math.atan2(seg[1], seg[0])
        # heading d (forward) or d + pi (reverse), whichever needs less rotation
        df = float(wrap(d - psi))
        db = float(wrap(d + math.pi - psi))
        dpsi = df if abs(df) <= abs(db) else db
        forward = abs(df) <= abs(db)
        if abs(dpsi) > 1e-9:
            psi = psi + dpsi
            times.append(times[-1] + abs(dpsi) / kin.w_max)
            poses.append((pts[k, 0], pts[k, 1], psi))
        t_arr = times[-1] + ln / kin.v_max
        if align is not None and align[k + 1]:
            t_arr = math.ceil(t_arr / grid - 1e-9) * grid
        times.append(t_arr)
        poses.append((pts[k + 1, 0], pts[k + 1, 1], psi))
        _ = forward
    if final_psi is not None:
        dpsi = float(wrap(final_psi - psi))
        if abs(dpsi) > 1e-9:
            psi += dpsi
            times.append(times[-1] + abs(dpsi) / kin.w_max)
            poses.append((pts[-1, 0], pts[-1, 1], psi))
    return np.asarray(times), np.asarray(poses)


def sample_nominal(times: np.ndarray, poses: np.ndarray, dt: float = DT_S, pad_even: bool = True) -> np.ndarray:
    """Sample (x, y, psi) every dt of nominal time. The number of samples is odd (an even last index)."""
    T = times[-1]
    n = int(math.ceil(T / dt - 1e-9)) + 1
    if pad_even and (n - 1) % 2 == 1:
        n += 1
    tau = np.minimum(np.arange(n) * dt, T)
    out = np.empty((n, 3))
    for c in range(3):
        out[:, c] = np.interp(tau, times, poses[:, c])
    return out


def arc_step(x, y, psi, v, w, dt):
    """Exact unicycle integration with constant (v, w)."""
    if abs(w) < 1e-9:
        return x + v * dt * math.cos(psi), y + v * dt * math.sin(psi), psi
    psi1 = psi + w * dt
    R = v / w
    return x + R * (math.sin(psi1) - math.sin(psi)), y - R * (math.cos(psi1) - math.cos(psi)), psi1


POS_GAIN = 0.0  # blend between matching the target heading (0) and hitting the target position exactly (1)


def track_command(pose, target, kin: Kin, dt: float = DT_CMD, k_pos: float | None = None) -> tuple[float, float]:
    """Wheel speeds (omega_l, omega_r) that drive pose towards target in one step.

    The heading change is spread over the step and the speed matches the arc chord (dead-beat if the
    target is reachable by an arc). Part of the rotation is used to steer the chord through the target
    position, which removes lateral errors that a pure heading match would keep forever.
    """
    k = POS_GAIN if k_pos is None else k_pos
    x, y, psi = pose
    xt, yt, psit = target
    dx, dy = xt - x, yt - y
    dpsi = float(wrap(psit - psi))
    dist = math.hypot(dx, dy)
    if k > 0 and dist > 0.02:
        phi = math.atan2(dy, dx)
        half = float(wrap(phi - psi))
        if abs(half) > math.pi / 2:  # reverse driving
            half = float(wrap(phi + math.pi - psi))
        # only correct small lateral errors; large chord angles mean a deliberate turn (heading target rules)
        if abs(half - dpsi / 2) < 0.25:
            dpsi = dpsi + k * (2 * half - dpsi)
    psim = psi + dpsi / 2
    d_par = dx * math.cos(psim) + dy * math.sin(psim)
    h = dpsi / 2
    sinc = math.sin(h) / h if abs(h) > 1e-9 else 1.0
    v = d_par / (dt * sinc)
    w = dpsi / dt
    wl, wr = kin.wheels(v, w)
    m = max(abs(wl), abs(wr))
    if m > kin.omega_max:
        s = kin.omega_max / m
        wl, wr = wl * s, wr * s
    return wl, wr


def rollout(start, targets: np.ndarray, kin: Kin, n_steps: int | None = None, substeps: int = 10):
    """Closed-loop rollout of the tracker following targets[n+1] at command step n.

    Returns (poses at every SIM_DT (len n_steps*substeps+1, 3), commands (n_steps, 2)).
    After the last target the robot holds still.
    """
    N = len(targets) - 1 if n_steps is None else n_steps
    cmds = np.zeros((N, 2))
    step_poses = np.empty((N + 1, 3))
    x, y, psi = (float(v) for v in start)
    step_poses[0] = (x, y, psi)
    n_track = min(N, len(targets) - 1)
    for n in range(n_track):
        wl, wr = track_command((x, y, psi), targets[n + 1], kin)
        cmds[n] = (wl, wr)
        v, w = kin.unicycle(wl, wr)
        x, y, psi = arc_step(x, y, psi, v, w, DT_CMD)
        step_poses[n + 1] = (x, y, psi)
    step_poses[n_track + 1 :] = (x, y, psi)
    # sub-step poses (vectorised exact arcs from each step start)
    r, L = kin.wheelradius, kin.wheelbase
    v = r * (cmds[:, 0] + cmds[:, 1]) / 2
    w = r * (cmds[:, 1] - cmds[:, 0]) / L
    tau = (np.arange(1, substeps + 1) * (DT_CMD / substeps))[None, :]
    x0, y0, p0 = (step_poses[:-1, i][:, None] for i in range(3))
    vv, ww = v[:, None], w[:, None]
    small = np.abs(ww) < 1e-9
    wsafe = np.where(small, 1.0, ww)
    p1 = p0 + ww * tau
    xs = np.where(small, x0 + vv * tau * np.cos(p0), x0 + vv / wsafe * (np.sin(p1) - np.sin(p0)))
    ys = np.where(small, y0 + vv * tau * np.sin(p0), y0 - vv / wsafe * (np.cos(p1) - np.cos(p0)))
    poses = np.empty((N * substeps + 1, 3))
    poses[0] = step_poses[0]
    poses[1:, 0] = xs.ravel()
    poses[1:, 1] = ys.ravel()
    poses[1:, 2] = p1.ravel()
    return poses, cmds
