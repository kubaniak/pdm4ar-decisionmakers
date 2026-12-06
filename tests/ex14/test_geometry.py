import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from pdm4ar.exercises.ex14.geometry import FreeSpace, Roadmap, polyline_stats, seg_point_dist, turn_angle, wrap

BOUND = Polygon([(-10, -10), (-10, 10), (10, 10), (10, -10)])
BOX = Polygon([(-1, -3), (-1, 3), (1, 3), (1, -3)])


def test_wrap_and_turn_angle():
    assert wrap(3 * np.pi) == pytest.approx(np.pi) or wrap(3 * np.pi) == pytest.approx(-np.pi)
    assert turn_angle(0.0, 0.0) == pytest.approx(0.0)
    # reversing costs nothing: opposite direction
    assert turn_angle(0.0, np.pi) == pytest.approx(0.0)
    assert turn_angle(0.0, np.pi / 2) == pytest.approx(np.pi / 2)
    assert turn_angle(0.1, -0.1) == pytest.approx(0.2)
    assert turn_angle(0.0, 3 * np.pi / 4) == pytest.approx(np.pi / 4)


def test_seg_point_dist():
    a = np.array([0.0, 0.0])
    b = np.array([2.0, 0.0])
    assert seg_point_dist(a, b, np.array([1.0, 1.0])) == pytest.approx(1.0)
    assert seg_point_dist(a, b, np.array([3.0, 0.0])) == pytest.approx(1.0)
    assert seg_point_dist(a, a, np.array([0.0, 2.0])) == pytest.approx(2.0)


def test_free_space_nodes_and_visibility():
    fs = FreeSpace(BOUND, [BOX], clearance=0.7)
    # nodes are the corners of the inflated box, at distance >= 0.7 from it
    assert len(fs.nodes) >= 4
    for n in fs.nodes:
        assert BOX.distance(Point(n)) >= 0.7 - 1e-6
    ok = fs.segments_free(np.array([[-5, 0], [-5, -8]]), np.array([[5, 0], [5, -8]]))
    assert not ok[0] and ok[1]
    assert not fs.point_free([0, 0]) and fs.point_free([-5, 0])
    # points outside are snapped back into the free space
    q = fs.snap([0.0, 0.5])
    assert fs.point_free(q)


def _roadmap(obstacles, keys, goals=(), goal_keys=()):
    fs = FreeSpace(BOUND, obstacles, clearance=0.7)
    return Roadmap(fs, np.array(keys, float), np.array(goals, float).reshape(-1, 2), list(goal_keys), 0.38)


def test_roadmap_shortest_path_around_box():
    rm = _roadmap([BOX], [[-5, 0], [5, 0]])
    d = rm.dist[0, 1]
    assert d > 10.0 and d < 10.0 + 2 * 3.7
    assert rm.dist[1, 0] == pytest.approx(d)
    pts = rm.path(0, 1)
    length, _, _, _ = polyline_stats(pts)
    assert length == pytest.approx(d, abs=1e-6)
    # the path keeps the clearance (up to the polygonal buffer approximation)
    line = LineString(pts)
    assert line.distance(BOX) >= 0.7 - 1e-3


def test_roadmap_avoids_foreign_goal_discs():
    # a goal sits on the straight line between two keys: the path must go around its disc
    keys = [[-5, -6], [5, -6], [0, -6]]
    rm = _roadmap([BOX], keys, goals=[[0, -6]], goal_keys=[2])
    pts = rm.path(0, 1)
    assert LineString(pts).distance(Point(0, -6)) >= 0.38 - 1e-6
    # ... but of course it may drive to that goal
    assert rm.path(0, 2)[-1] == pytest.approx(np.array([0, -6]))


def test_roadmap_query_arbitrary_points():
    rm = _roadmap([BOX], [[-5, 0], [5, 0]])
    pts = rm.query([-5, 1], [5, 1])
    assert pts is not None
    assert LineString(pts).distance(BOX) >= 0.7 - 1e-3
    assert np.allclose(pts[0], [-5, 1]) and np.allclose(pts[-1], [5, 1])


def test_disconnected_keys_are_infinite():
    wall = Polygon([(-0.5, -10), (-0.5, 10), (0.5, 10), (0.5, -10)])
    rm = _roadmap([wall], [[-5, 0], [5, 0]])
    assert not np.isfinite(rm.dist[0, 1])
