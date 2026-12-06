"""Prioritised coordination by time-scaling (path-velocity decomposition).

Each robot keeps its geometric path; a robot planned later chooses, every command step, to advance one step of
nominal time, wait, or back up one step, such that it never comes closer than `d_safe` to robots planned
earlier (whose time-indexed trajectories are fixed). A breadth-first search over (time, progress) finds the
earliest arrival; the backtracking prefers waiting as late as possible (= progress as early as possible).
"""
from __future__ import annotations

import numpy as np


def blocked_matrix(Q: np.ndarray, others: list[np.ndarray], d_safe: float, n2: int) -> np.ndarray:
    """B[j, t2]: nominal sample j collides with some other robot at half-step t2 (t2 < n2)."""
    J1 = len(Q)
    B = np.zeros((J1, n2), bool)
    q = Q[:, :2]
    lo = q.min(axis=0) - d_safe
    hi = q.max(axis=0) + d_safe
    for O in others:
        P = O[:, :2]
        if len(P) < n2:
            P = np.vstack([P, np.repeat(P[-1:], n2 - len(P), axis=0)])
        else:
            P = P[:n2]
        inside = np.all((P >= lo) & (P <= hi), axis=1)
        if not inside.any():
            continue
        idx = np.nonzero(inside)[0]
        px, py = P[idx, 0], P[idx, 1]
        # rows of Q that can be close to any of these positions at all
        plo = np.array([px.min(), py.min()]) - d_safe
        phi = np.array([px.max(), py.max()]) + d_safe
        rows = np.nonzero(np.all((q >= plo) & (q <= phi), axis=1))[0]
        if len(rows) == 0:
            continue
        dx = q[rows, 0][:, None] - px[None, :]
        dy = q[rows, 1][:, None] - py[None, :]
        hit = dx * dx + dy * dy < d_safe * d_safe
        B[np.ix_(rows, idx)] |= hit
    return B


def schedule(
    Q: np.ndarray,
    others: list[np.ndarray],
    d_safe: float,
    extra_steps: int = 300,
    allow_back: bool = True,
) -> np.ndarray | None:
    """Time-scaling of the nominal samples Q (odd length, two samples per command step).

    Returns the nominal sample index at every half step (DT_S) of real time, ending at the last sample and
    staying there safely forever; None if impossible within the horizon.
    """
    J = len(Q) - 1
    assert J % 2 == 0
    Jh = J // 2
    n_other = max([len(o) for o in others], default=1)
    n_max = (n_other + 1) // 2 + Jh + extra_steps
    n2 = 2 * n_max + 3
    B = blocked_matrix(Q, others, d_safe, n2) if others else np.zeros((J + 1, n2), bool)
    # the final position must stay free for the rest of time (others are parked after their arrays end)
    end_free = ~B[J]
    suffix_ok = np.flip(np.logical_and.accumulate(np.flip(end_free)))
    if B[0, 0]:
        return None
    reach = np.zeros((n_max + 1, Jh + 1), bool)
    reach[0, 0] = True
    n_end = None
    for n in range(n_max):
        cur = reach[n]
        if cur[Jh] and suffix_ok[2 * n]:
            n_end = n
            break
        b1 = ~B[:, 2 * n + 1]
        b2 = ~B[:, 2 * n + 2]
        nxt = cur & b1[0::2] & b2[0::2]
        fwd_ok = b1[1::2] & b2[2::2]
        nxt[1:] |= cur[:-1] & fwd_ok
        if allow_back:
            back_ok = b1[1::2] & b2[0:-1:2]
            nxt[:-1] |= cur[1:] & back_ok
        reach[n + 1] = nxt
        if not nxt.any():
            return None
    if n_end is None:
        return None
    # backtrack
    seq = [Jh]
    for n in range(n_end, 0, -1):
        jj = seq[-1]
        a, b = 2 * (n - 1) + 1, 2 * n
        if reach[n - 1, jj] and not B[2 * jj, a] and not B[2 * jj, b]:
            seq.append(jj)
        elif jj >= 1 and reach[n - 1, jj - 1] and not B[2 * jj - 1, a] and not B[2 * jj, b]:
            seq.append(jj - 1)
        elif allow_back and jj + 1 <= Jh and reach[n - 1, jj + 1] and not B[2 * jj + 1, a] and not B[2 * jj, b]:
            seq.append(jj + 1)
        else:  # pragma: no cover - inconsistent reachability
            raise RuntimeError("backtracking failed")
    seq = seq[::-1]
    out = np.empty(2 * len(seq) - 1, int)
    out[0::2] = 2 * np.asarray(seq)
    out[1::2] = np.asarray(seq[:-1]) + np.asarray(seq[1:])
    return out
