import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from pdm4ar.exercises.ex14.geometry import FreeSpace
from pdm4ar.exercises.ex14.refine import Event, Refiner
from pdm4ar.exercises.ex14.trajectory import nominal_from_polyline

BOUND = Polygon([(-10, -10), (-10, 10), (10, 10), (10, -10)])
BOX = Polygon([(-1, -3), (-1, 3), (1, 3), (1, -3)])


def test_refine_moves_events_inside_discs_and_saves_time(kin):
    fs = FreeSpace(BOUND, [BOX], 0.7)
    goal = np.array([[-4.0, 4.0]])
    ref = Refiner(fs, goal, 0.38, kin.v_max, kin.w_max)
    cp = np.array([4.0, 4.0])
    pts = np.array([[-6.0, 0.0], [-4.0, 4.0], [-1.725, 3.725], [1.725, 3.725], [4.0, 4.0]])
    events = [None, Event(goal[0], 0.24, 0), None, None, Event(cp, 0.72, -1)]
    new, new_ev = ref.refine(pts, events, psi0=0.0)
    t0 = nominal_from_polyline(pts, 0.0, kin)[0][-1]
    t1 = nominal_from_polyline(new, 0.0, kin)[0][-1]
    assert t1 < t0
    # events still inside their admissible discs and the path is free
    for p, e in zip(new, new_ev):
        if e is not None:
            assert np.linalg.norm(p - e.centre) <= e.radius + 1e-9
    assert LineString(new).distance(BOX) >= 0.7 - 1e-3


def test_refine_never_crosses_foreign_goal(kin):
    fs = FreeSpace(BOUND, [], 0.7)
    goals = np.array([[0.0, 0.0], [4.0, 0.0]])
    ref = Refiner(fs, goals, 0.38, kin.v_max, kin.w_max)
    pts = np.array([[-4.0, 0.5], [0.0, 3.0], [4.0, 0.0]])  # detour around goal 0 towards goal 1
    events = [None, None, Event(goals[1], 0.24, 1)]
    new, _ = ref.refine(pts, events, psi0=0.0)
    assert LineString(new).distance(Point(0, 0)) >= 0.38 - 1e-9
