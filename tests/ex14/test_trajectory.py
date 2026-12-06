from decimal import Decimal

import numpy as np
import pytest

from pdm4ar.exercises.ex14.trajectory import (
    DT_CMD,
    arc_step,
    nominal_from_polyline,
    rollout,
    sample_nominal,
    track_command,
)


def test_kin_limits(kin):
    assert kin.v_max == pytest.approx(2.0)
    assert kin.w_max == pytest.approx(4.0)
    wl, wr = kin.wheels(1.0, 2.0)
    assert kin.unicycle(wl, wr) == pytest.approx((1.0, 2.0))


def test_nominal_time_is_length_over_v_plus_rotation_over_w(kin):
    pts = np.array([[0, 0], [4, 0], [4, 3]])
    times, poses = nominal_from_polyline(pts, 0.0, kin)
    assert times[-1] == pytest.approx(7 / 2 + (np.pi / 2) / 4)
    # reverse driving: going back costs no rotation
    times, _ = nominal_from_polyline(np.array([[0, 0], [4, 0], [1, 0]]), 0.0, kin)
    assert times[-1] == pytest.approx(7 / 2)


def test_alignment_of_event_vertices(kin):
    pts = np.array([[0, 0], [1.03, 0], [0, 0]])
    times, poses = nominal_from_polyline(pts, 0.0, kin, align=[False, True, False])
    # arrival at the event vertex is on the command grid, and the reference passes exactly through it
    assert (times[1] / DT_CMD) == pytest.approx(round(times[1] / DT_CMD))
    Q = sample_nominal(times, poses)
    assert (len(Q) - 1) % 2 == 0
    k = int(round(times[1] / DT_CMD))
    assert Q[2 * k, :2] == pytest.approx([1.03, 0.0])


def test_track_command_is_deadbeat_for_feasible_targets(kin):
    pose = (0.3, -0.2, 0.4)
    for v, w in [(2.0, 0.0), (0.0, 4.0), (1.0, 2.0), (-1.5, -0.5)]:
        target = arc_step(*pose, v, w, DT_CMD)
        wl, wr = track_command(pose, target, kin)
        assert kin.unicycle(wl, wr) == pytest.approx((v, w), abs=1e-9)


def test_track_command_saturates(kin):
    wl, wr = track_command((0, 0, 0), (1.0, 0, 0), kin)
    assert max(abs(wl), abs(wr)) <= kin.omega_max + 1e-9


def test_rollout_tracks_nominal_and_matches_dg_commons_model(kin):
    from dg_commons.sim.models.diff_drive import DiffDriveCommands, DiffDriveModel, DiffDriveState
    from dg_commons.sim.models.diff_drive_structures import DiffDriveGeometry, DiffDriveParameters

    pts = np.array([[0, 0], [3, 0], [3, 2.5], [-1, 4]])
    times, poses = nominal_from_polyline(pts, 1.0, kin)
    Q = sample_nominal(times, poses)
    targets = Q[0::2]
    traj, cmds = rollout(Q[0], targets, kin)
    # tracking error stays tiny
    err = np.linalg.norm(traj[::10][: len(targets), :2] - targets[: len(traj[::10]), :2], axis=1)
    assert err.max() < 0.02
    # the closed-form rollout matches the simulator's model integration
    model = DiffDriveModel(
        x0=DiffDriveState(*Q[0]), vg=DiffDriveGeometry.default(), vp=DiffDriveParameters.default(omega_limits=(-10, 10))
    )
    for n in range(len(cmds)):
        for _ in range(10):
            model.update(DiffDriveCommands(*cmds[n]), Decimal("0.01"))
        s = model.get_state()
        assert np.hypot(s.x - traj[10 * (n + 1), 0], s.y - traj[10 * (n + 1), 1]) < 1e-4
