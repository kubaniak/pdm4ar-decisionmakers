import itertools

import numpy as np
import pytest
from shapely.geometry import Polygon

from pdm4ar.exercises.ex14.geometry import FreeSpace, Roadmap
from pdm4ar.exercises.ex14.routing import Annealer, Problem, solve

BOUND = Polygon([(-10, -10), (-10, 10), (10, 10), (10, -10)])


def make_problem(starts, goals, values, owners, caps, cps, psi=None):
    fs = FreeSpace(BOUND, [], clearance=0.7)
    keys = list(starts) + list(goals) + list(cps)
    R, G = len(starts), len(goals)
    rm = Roadmap(fs, np.array(keys, float), np.array(goals, float), list(range(R, R + G)), 0.38)
    return Problem(
        rm=rm,
        robot_keys=list(range(R)),
        robot_psi=psi or [0.0] * R,
        robot_cap=caps,
        goal_keys=list(range(R, R + G)),
        goal_values=values,
        goal_owner=owners,
        cp_keys=list(range(R + G, len(keys))),
    )


def brute_force_batches(prob, r, route):
    """Best exact score over every batching of the route (exhaustive)."""
    m = len(route)
    best = -np.inf
    for cuts in itertools.product([0, 1], repeat=m - 1):
        parts, i = [], 0
        for k in range(m):
            if k == m - 1 or cuts[k]:
                parts.append((i, k))
                i = k + 1
        if any(j - i + 1 > prob.robot_cap[r] for i, j in parts):
            continue
        best = max(best, prob._exact(r, tuple(route), parts).score)
    return best


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_dp_batching_matches_brute_force(cap):
    rng = np.random.default_rng(cap)
    goals = rng.uniform(-8, 8, (6, 2))
    prob = make_problem([[0, 0]], goals, [10, 40, 100, 70, 20, 50], [-1] * 6, [cap], [[-8, -8], [8, 8]])
    for _ in range(5):
        route = tuple(rng.permutation(6).tolist())
        opts = prob.eval_route(0, route)
        assert max(o.score for o in opts) == pytest.approx(brute_force_batches(prob, 0, route), abs=1e-6)
        for o in opts:
            assert all(j - i + 1 <= cap for i, j in o.batches)


def test_assigned_goals_stay_with_their_robot():
    goals = [[-5, 5], [5, 5], [-5, -5], [5, -5], [0, 7]]
    owners = [0, 1, 0, 1, -1]
    prob = make_problem([[-1, 0], [1, 0]], goals, [50] * 5, owners, [2, 1], [[0, -8]])
    cands = solve(prob, time_budget=0.5)
    routes, _ = cands[0]
    for r, rt in enumerate(routes):
        for g in rt:
            assert owners[g] in (-1, r)
    assert sorted(g for rt in routes for g in rt) == list(range(5))


def test_annealing_beats_or_matches_greedy():
    rng = np.random.default_rng(3)
    goals = rng.uniform(-8, 8, (9, 2))
    prob = make_problem([[0, 0], [5, 5], [-6, 2]], goals, list(rng.integers(1, 11, 9) * 10), [-1] * 9, [1, 2, 2],
                        [[-8, -8], [8, -8]])
    an = Annealer(prob, seed=0)
    s_greedy, _ = prob.evaluate(an.greedy())
    cands = solve(prob, time_budget=1.0)
    assert cands[0][1] >= s_greedy - 1e-9


def test_single_robot_order_is_optimal_small_instance():
    goals = [[-6, 0], [6, 0], [0, 6]]
    prob = make_problem([[0, 0]], goals, [100, 10, 50], [-1] * 3, [1], [[0, -2]])
    best = max(prob.evaluate([list(p)])[0] for p in itertools.permutations(range(3)))
    cands = solve(prob, time_budget=0.5)
    assert cands[0][1] == pytest.approx(best)
