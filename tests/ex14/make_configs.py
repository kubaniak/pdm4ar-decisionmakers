"""
Generate local ex14 test configurations resembling the three private topologies.

    python tests/ex14/make_configs.py                    # default set into tests/ex14/configs
    python tests/ex14/make_configs.py --n 20 --out DIR   # n per family (stress set)

Families
- free_*: freespace with random convex obstacles (official random_config generator), 2-5 robots
- wh_*:   warehouse shelves with 2 m aisles (layouts of config_1 / config_2), 2-5 robots
- single_*: one robot in a warehouse layout, 4-8 goals
- maze_*: one robot, one goal, zig-zag walls (like config_0)
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from shapely.geometry import Point, Polygon

from pdm4ar.exercises_def.ex14.test_cases.random_config import (
    DEFAULT_AGENT_COLORS,
    GenerationParams,
    generate_random_config,
    save_config_to_yaml,
)

HERE = Path(__file__).resolve().parent

SHELVES_6 = [
    [[-7, -7], [-7, -3], [-3, -3], [-3, -7], [-7, -7]],
    [[-1, -7], [-1, -3], [3, -3], [3, -7], [-1, -7]],
    [[5, -7], [5, -3], [9, -3], [9, -7], [5, -7]],
    [[-7, -1], [-7, 3], [-3, 3], [-3, -1], [-7, -1]],
    [[-1, -1], [-1, 3], [3, 3], [3, -1], [-1, -1]],
    [[5, -1], [5, 3], [9, 3], [9, -1], [5, -1]],
    [[-6, 5], [-5, 6], [-4, 6], [-5, 4], [-6, 5]],
    [[0, 5], [1, 7], [2, 6], [1, 4], [0, 5]],
    [[6, 5], [7, 7], [8, 6], [7, 4], [6, 5]],
]
SHELVES_4 = [
    [[-1, -7], [-1, -3], [3, -3], [3, -7], [-1, -7]],
    [[5, -7], [5, -3], [9, -3], [9, -7], [5, -7]],
    [[-1, -1], [-1, 3], [3, 3], [3, -1], [-1, -1]],
    [[5, -1], [5, 3], [9, 3], [9, -1], [5, -1]],
    [[-6, 5], [-5, 6], [-4, 6], [-5, 4], [-6, 5]],
    [[6, 5], [7, 7], [8, 6], [7, 4], [6, 5]],
]
# narrower variant: shelves 4.2 wide -> 1.8 m aisles
SHELVES_NARROW = [
    [[-7.1, -7], [-7.1, -3.1], [-2.9, -3.1], [-2.9, -7], [-7.1, -7]],
    [[-1.1, -7], [-1.1, -3.1], [3.1, -3.1], [3.1, -7], [-1.1, -7]],
    [[4.9, -7], [4.9, -3.1], [9.1, -3.1], [9.1, -7], [4.9, -7]],
    [[-7.1, -1.3], [-7.1, 2.9], [-2.9, 2.9], [-2.9, -1.3], [-7.1, -1.3]],
    [[-1.1, -1.3], [-1.1, 2.9], [3.1, 2.9], [3.1, -1.3], [-1.1, -1.3]],
    [[4.9, -1.3], [4.9, 2.9], [9.1, 2.9], [9.1, -1.3], [4.9, -1.3]],
]
MAZE = [
    [[-11, -6.3], [8.4, -6.3], [8.4, -5.7], [-11, -5.7], [-11, -6.3]],
    [[-8.4, 0.7], [11, 0.7], [11, 1.3], [-8.4, 1.3], [-8.4, 0.7]],
    [[-5, -11], [-3.5, -11], [-3.5, -8.8], [-5, -8.8], [-5, -11]],
    [[0, -8.2], [1.5, -7.1], [0.5, -5.9], [-0.8, -6.9], [0, -8.2]],
    [[4.5, -11], [6, -11], [6, -9], [4.5, -9], [4.5, -11]],
    [[6, -3.5], [7.5, -3.5], [7.5, -2], [6, -2], [6, -3.5]],
    [[2, -2.2], [3.5, -2.2], [3.5, 0.7], [2, 0.7], [2, -2.2]],
    [[-2.5, -5.7], [-1, -5.7], [-1, -3], [-2.5, -3], [-2.5, -5.7]],
    [[-6, 3.5], [-4.5, 5], [-6, 6.5], [-7.5, 5], [-6, 3.5]],
    [[-2, 1.3], [-0.5, 1.3], [-0.5, 4.5], [-2, 4.5], [-2, 1.3]],
    [[1.5, 6.5], [3, 6.5], [3, 11], [1.5, 11], [1.5, 6.5]],
    [[4.5, 4], [8, 4], [8, 5.5], [4.5, 5.5], [4.5, 4]],
]


def _sample_free(rng, boundary: Polygon, obstacles, clearance, others, sep, centre_inset=0.0, tries=5000):
    inner = boundary.buffer(-clearance)
    minx, miny, maxx, maxy = inner.bounds
    for _ in range(tries):
        p = Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
        if not inner.contains(p):
            continue
        if any(o.distance(p) < clearance for o in obstacles):
            continue
        if any(p.distance(q) < sep + r for q, r in others):
            continue
        return p
    raise RuntimeError("could not sample a free point")


def layout_config(
    name: str,
    obstacles_xy,
    boundary_half: float,
    n_agents: int,
    n_goals: int,
    n_cp: int,
    seed: int,
    goal_clear: float = 0.95,
    cp_radius: float | None = None,
    assigned_p: float = 0.5,
    caps=(1, 2),
):
    rng = random.Random(seed)
    b = boundary_half
    boundary_xy = [[-b, -b], [-b, b], [b, b], [b, -b], [-b, -b]]
    boundary = Polygon(boundary_xy)
    obstacles = [Polygon(o) for o in obstacles_xy]
    placed = []
    cps = []
    for i in range(n_cp):
        r = cp_radius if cp_radius is not None else rng.choice([0.8, 1.0])
        p = _sample_free(rng, boundary, obstacles, max(r * 0.5 + 0.7, 1.2), placed, r + 1.0)
        placed.append((p, r))
        cps.append({"id": f"collection_{i + 1}", "center": [p.x, p.y], "radius": r})
    goals = []
    for i in range(n_goals):
        p = _sample_free(rng, boundary, obstacles, goal_clear, placed, 0.9)
        placed.append((p, 0.3))
        goals.append({"id": f"goal_{i + 1}", "center": [p.x, p.y], "radius": 0.3})
    agents = {}
    apos = []
    for i in range(n_agents):
        p = _sample_free(rng, boundary, obstacles, 0.9, placed + apos, 1.0)
        apos.append((p, 0.6))
        agents[f"PDM4AR_{i + 1}"] = {
            "state": {"x": p.x, "y": p.y, "psi": rng.uniform(-math.pi, math.pi)},
            "color": DEFAULT_AGENT_COLORS[i % len(DEFAULT_AGENT_COLORS)],
        }
    names = list(agents)
    for g in goals:
        g["value"] = rng.choice(range(10, 101, 10))
        if rng.random() < assigned_p:
            g["assigned_robot"] = rng.choice(names)
    for a in agents.values():
        a["capacity"] = rng.choice(caps)
    return {
        "agents": agents,
        "shared_goals": goals,
        "collection_points": cps,
        "static_obstacles": obstacles_xy,
        "boundary": boundary_xy,
        "seed": seed,
        "config_name": name,
    }


def make(n: int, out: Path, seed0: int = 0):
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for k in range(n):
        rng = random.Random(1000 + seed0 + k)
        # freespace
        for attempt in range(20):
            try:
                cfg = generate_random_config(
                    num_agents=rng.choice([2, 3, 3, 4, 5]),
                    num_goals=rng.randint(8, 14),
                    num_collection_points=rng.choice([2, 3, 3, 4]),
                    num_obstacles=rng.randint(6, 11),
                    seed=seed0 * 100 + k * 7 + attempt,
                    params=GenerationParams(),
                    config_name=f"free_{seed0 + k}",
                )
                break
            except (RuntimeError, ValueError):
                continue
        save_config_to_yaml(cfg, out / f"free_{seed0 + k}.yaml")
        written.append(f"free_{seed0 + k}")
        # warehouse
        layout = [SHELVES_6, SHELVES_4, SHELVES_6, SHELVES_NARROW][k % 4]
        cfg = layout_config(
            f"wh_{seed0 + k}", layout, 11.0 if k % 2 == 0 else 10.0, rng.choice([2, 3, 4, 4, 5]), rng.randint(5, 9),
            rng.choice([2, 2, 3]), seed=seed0 * 100 + k,
        )
        save_config_to_yaml(cfg, out / f"wh_{seed0 + k}.yaml")
        written.append(f"wh_{seed0 + k}")
        # single robot
        cfg = layout_config(
            f"single_{seed0 + k}", [SHELVES_4, SHELVES_6][k % 2], 10.0 + (k % 2), 1, rng.randint(4, 8), 2,
            seed=seed0 * 100 + 50 + k, caps=(1, 2, 3),
        )
        save_config_to_yaml(cfg, out / f"single_{seed0 + k}.yaml")
        written.append(f"single_{seed0 + k}")
        # maze
        if k % 3 == 0:
            cfg = layout_config(f"maze_{seed0 + k}", MAZE, 11.0, 1, rng.randint(1, 3), 1, seed=seed0 * 100 + 70 + k,
                                cp_radius=0.8)
            save_config_to_yaml(cfg, out / f"maze_{seed0 + k}.yaml")
            written.append(f"maze_{seed0 + k}")
    return written




def make_hard(n: int, out: Path, seed0: int = 0):
    """Larger fleets / more goals than the public cases (robustness and planning-time checks)."""
    out.mkdir(parents=True, exist_ok=True)
    for k in range(n):
        rng = random.Random(5000 + seed0 + k)
        for attempt in range(30):
            try:
                cfg = generate_random_config(
                    num_agents=rng.randint(6, 8), num_goals=rng.randint(14, 20), num_collection_points=rng.choice([2, 3, 4]),
                    num_obstacles=rng.randint(8, 12), seed=seed0 * 100 + k * 13 + attempt,
                    config_name=f"hardfree_{seed0 + k}",
                )
                break
            except (RuntimeError, ValueError):
                continue
        save_config_to_yaml(cfg, out / f"hardfree_{seed0 + k}.yaml")
        layout = [SHELVES_6, SHELVES_NARROW][k % 2]
        cfg = layout_config(f"hardwh_{seed0 + k}", layout, 11.0, rng.randint(5, 6), rng.randint(8, 12), 3,
                            seed=seed0 * 100 + 90 + k)
        save_config_to_yaml(cfg, out / f"hardwh_{seed0 + k}.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="configs per family")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "configs")
    ap.add_argument("--hard", action="store_true", help="large fleets (6-8 robots, 14-20 goals) instead")
    args = ap.parse_args()
    if args.hard:
        make_hard(args.n, args.out, args.seed)
        print(f"wrote {2 * args.n} hard configs to {args.out}")
        return
    names = make(args.n, args.out, args.seed)
    print(f"wrote {len(names)} configs to {args.out}")


if __name__ == "__main__":
    main()
