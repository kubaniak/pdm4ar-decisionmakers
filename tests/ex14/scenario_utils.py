"""Helpers to run ex14 scenarios headless (no animation / report) and score them."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

from dg_commons.sim.simulator import SimContext

from pdm4ar.exercises_def.ex14.scoring.perf_metrics import ex14_metrics
from pdm4ar.exercises_def.ex14.simulation.simulator import Ex14Simulator
from pdm4ar.exercises_def.ex14.test_cases.utils_config import load_config, sim_context_from_config

EX14_DEF = Path(__file__).resolve().parents[2] / "src" / "pdm4ar" / "exercises_def" / "ex14" / "test_cases"
LOCAL_CONFIGS = Path(__file__).resolve().parent / "configs"
PUBLIC = [EX14_DEF / f"config_{i}.yaml" for i in range(4)]


def load(path) -> Mapping[str, Any]:
    return load_config(str(path))


def run_simulation(ctx: SimContext) -> SimContext:
    """Run the official ex14 simulator with fresh per-instance state.

    dg_commons keeps ``disabled_players``, ``last_commands`` and ``simlogger`` as *class* attributes of
    ``Simulator``: after a collision every later simulation in the same process would be broken.
    """
    sim = Ex14Simulator()
    sim.disabled_players = []
    sim.last_commands = {}
    sim.simlogger = {}
    sim.last_get_commands_ts = type(sim).last_get_commands_ts
    try:
        sim.run(ctx)
    finally:
        for p in ctx.players.values():
            close = getattr(p, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass
    return ctx


def run_config(config: Mapping[str, Any]):
    ctx = sim_context_from_config(config)
    t0 = time.perf_counter()
    run_simulation(ctx)
    wall = time.perf_counter() - t0
    avg, per = ex14_metrics(ctx)
    return ctx, avg, per, avg.reduce_to_score(), wall


def run(path, verbose=True):
    ctx, avg, per, score, wall = run_config(load(path))
    if verbose:
        print(f"{Path(path).name}: score={score:.1f} {summary(avg)} wall={wall:.1f}s")
    return ctx, avg, per, score


def summary(avg) -> str:
    return (
        f"deliv={avg.num_goals_delivered} rev={avg.total_revenue:.1f} coll={avg.num_collided_players} "
        f"T={avg.task_accomplishment_time:.2f} dist={avg.total_travelled_distance:.1f} "
        f"eff={avg.total_actuation_effort:.1f} comp={avg.avg_computation_time:.4f} "
        f"gp={avg.global_planning_time:.2f}"
    )


def world_from_config(config: Mapping[str, Any]):
    """Build the planner's World directly from a config (same geometry as the simulator, no processes)."""
    import numpy as np
    from shapely.geometry import Point, Polygon

    from pdm4ar.exercises.ex14.planner import CPInfo, GoalInfo, World
    from pdm4ar.exercises.ex14.trajectory import Kin

    names = list(config["agents"].keys())
    starts = np.array([[a["state"]["x"], a["state"]["y"], a["state"]["psi"]] for a in config["agents"].values()])
    caps = [a.get("capacity", 1) for a in config["agents"].values()]
    goals = []
    for g in config.get("shared_goals", []):
        poly = Point(g["center"]).buffer(g["radius"])
        own = g.get("assigned_robot")
        owner = -1 if own is None else (names.index(own) if own in names else -2)
        goals.append(GoalInfo(g["id"], np.array(g["center"], float), g["radius"], float(g["value"]), owner, poly))
    cps = [
        CPInfo(c["id"], np.array(c["center"], float), c["radius"], Point(c["center"]).buffer(c["radius"]))
        for c in config.get("collection_points", [])
    ]
    obstacles = [Polygon(o) for o in config.get("static_obstacles", [])]
    return World(names, starts, caps, Kin(1.0, 0.2, 10.0, 0.6), goals, cps, Polygon(config["boundary"]), obstacles)
