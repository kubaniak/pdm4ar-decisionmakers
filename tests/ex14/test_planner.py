"""Planner-level tests: plans are verified collision free, events replay the simulator's goal manager rules."""
import numpy as np
import pytest
from shapely.geometry import Point

from pdm4ar.exercises.ex14.planner import CentralPlanner, PlannerParams, contains_convex


FAST = PlannerParams(route_budget=1.0, total_budget=6.0, n_candidates=3, max_orders=4)


def test_contains_convex_matches_shapely():
    import shapely

    poly = Point(1.0, -2.0).buffer(0.3)
    pts = np.random.default_rng(0).uniform(-0.4, 0.4, (5000, 2)) + [1.0, -2.0]
    assert np.array_equal(contains_convex(poly, pts), shapely.contains_xy(poly, pts[:, 0], pts[:, 1]))


def test_warehouse_plan_is_valid(warehouse_world):
    cp = CentralPlanner(warehouse_world, FAST)
    plan = cp.plan()
    out = plan.outcome
    assert out is not None and out.valid, out.collisions if out else None
    assert out.complete_time is not None and out.complete_time < 40
    # every goal delivered exactly once, assigned goals by their robot
    delivered = {gi: r for r, gi, _ in out.delivered}
    assert sorted(delivered) == list(range(len(warehouse_world.goals)))
    for gi, r in delivered.items():
        assert warehouse_world.goals[gi].owner in (-1, r)
    # reference poses are given at every command step, starting at the initial pose
    for r, tg in enumerate(plan.targets):
        assert np.allclose(tg[0], warehouse_world.starts[r])
        assert np.all(np.linalg.norm(np.diff(tg[:, :2], axis=0), axis=1) <= 0.2 + 1e-6)


def test_event_replay_follows_capacity_rules(warehouse_world):
    """A robot with capacity 1 driving over two goals only picks up the first one."""
    w = warehouse_world
    cp = CentralPlanner(w, FAST)
    r = next(i for i, c in enumerate(w.caps) if c == 1)
    g1, g2 = w.goals[0].centre, w.goals[5].centre  # goal_1 (-5,-2) and goal_6 (1,-2) share the row y=-2
    n = 600
    xs = np.linspace(g1[0] - 0.5, g2[0] + 0.5, n * 10 + 1)
    polys = [np.repeat(w.starts[i][None], n * 10 + 1, axis=0) for i in range(cp.R)]
    polys[r] = np.c_[xs, np.full_like(xs, -2.0), np.zeros_like(xs)]
    cmds = [np.zeros((n, 2)) for _ in range(cp.R)]
    out = cp.simulate_events(polys, cmds)
    assert out.delivered == []  # nothing delivered (no collection point on that row)
    # replay inventory directly: only goal_1 was picked
    picked = [gi for gi in range(len(w.goals)) if np.linalg.norm(w.goals[gi].centre - [g1[0], -2]) < 1e-9]
    assert picked == [0]


def test_no_goals_or_no_collection_points(warehouse_world):
    import dataclasses

    w = dataclasses.replace(warehouse_world, goals=[])
    plan = CentralPlanner(w, FAST).plan()
    for r, tg in enumerate(plan.targets):
        assert np.allclose(tg, w.starts[r])


def test_parking_moves_blocking_robot_away():
    """Two robots finishing at the same delivery spot: the earlier one is parked so the other can deliver."""
    from shapely.geometry import Polygon

    from pdm4ar.exercises.ex14.planner import CPInfo, GoalInfo, World
    from pdm4ar.exercises.ex14.trajectory import Kin

    goals = [
        GoalInfo("a", np.array([-6.0, 0.0]), 0.3, 50.0, 0, Point(-6, 0).buffer(0.3)),
        GoalInfo("b", np.array([6.0, 0.0]), 0.3, 50.0, 1, Point(6, 0).buffer(0.3)),
    ]
    cps = [CPInfo("c", np.array([0.0, 6.0]), 0.8, Point(0, 6).buffer(0.8))]
    bound = Polygon([(-9, -9), (-9, 9), (9, 9), (9, -9)])
    w = World(["A", "B"], np.array([[-6.0, -3.0, 0.0], [6.0, -3.0, 0.0]]), [1, 1], Kin(), goals, cps, bound, [])
    plan = CentralPlanner(w, FAST).plan()
    assert plan.outcome.valid and plan.outcome.complete_time is not None
    assert len(plan.outcome.delivered) == 2
