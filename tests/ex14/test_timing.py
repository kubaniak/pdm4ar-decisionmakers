import numpy as np

from pdm4ar.exercises.ex14.timing import blocked_matrix, schedule
from pdm4ar.exercises.ex14.trajectory import nominal_from_polyline, sample_nominal


def nominal(kin, pts, psi0=0.0):
    t, p = nominal_from_polyline(np.asarray(pts, float), psi0, kin)
    return sample_nominal(t, p)


def test_no_others_follows_nominal(kin):
    Q = nominal(kin, [[0, 0], [5, 0]])
    seq = schedule(Q, [], 1.32)
    assert np.array_equal(seq, np.arange(len(Q)))


def test_crossing_robot_waits(kin):
    # robot A drives along x, robot B (higher priority) crosses its path at x=3
    QA = nominal(kin, [[0, 0], [6, 0]])
    QB = nominal(kin, [[3, -4], [3, 4]], psi0=np.pi / 2)
    seq = schedule(QA, [QB], 1.32)
    assert seq is not None
    exA = QA[seq]
    n = min(len(exA), len(QB))
    d = np.linalg.norm(exA[:n, :2] - QB[:n, :2], axis=1)
    assert d.min() >= 1.32 - 1e-9
    # parked B at the end must not block A
    d_end = np.linalg.norm(exA[n:, :2] - QB[-1, :2], axis=1) if len(exA) > n else np.array([10.0])
    assert d_end.min() >= 1.32 - 1e-9
    assert len(seq) > len(QA)  # it had to wait


def test_impossible_when_goal_permanently_blocked(kin):
    QA = nominal(kin, [[0, 0], [5, 0]])
    parked = np.array([[5.0, 0.5, 0.0]])
    assert schedule(QA, [parked], 1.32) is None


def test_backing_up_resolves_head_on(kin):
    # C forces A off its start early; then B comes head-on along A's path and leaves sideways close to A's start:
    # A must back up along its own path to let B turn away.
    QA = nominal(kin, [[-4, 0], [8, 0]])
    QC = nominal(kin, [[-4, -6], [-4, -1.0], [-4, -0.5], [-6, -0.5]], psi0=np.pi / 2)
    QB = nominal(kin, [[8, 0], [-1.0, 0], [-1.0, 6]], psi0=np.pi)
    seq = schedule(QA, [QC, QB], 1.32)
    assert seq is not None
    exA = QA[seq]
    for O in (QB, QC):
        n = min(len(exA), len(O))
        assert np.linalg.norm(exA[:n, :2] - O[:n, :2], axis=1).min() >= 1.32 - 1e-9


def test_blocked_matrix_shape(kin):
    Q = nominal(kin, [[0, 0], [1, 0]])
    B = blocked_matrix(Q, [np.array([[0.5, 0.0, 0.0]])], 1.0, 7)
    assert B.shape == (len(Q), 7) and B.all()
