import math
import traceback
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np
from dg_commons import PlayerName
from dg_commons.sim import InitSimObservations
from dg_commons.sim.agents import Agent, GlobalPlanner
from dg_commons.sim.goals import PlanningGoal
from dg_commons.sim.models.diff_drive import DiffDriveCommands
from dg_commons.sim.models.diff_drive_structures import DiffDriveGeometry, DiffDriveParameters
from dg_commons.sim.models.obstacles import StaticObstacle
from pydantic import BaseModel

from pdm4ar.exercises.ex14.planner import CentralPlanner, PlannerParams, world_from_obs
from pdm4ar.exercises.ex14.trajectory import DT_CMD, Kin, track_command
from pdm4ar.exercises_def.ex14.simulation.simulator import Ex14InitSimGlobalObservations, Ex14SimObservations


class GlobalPlanMessage(BaseModel):
    """Broadcast plan: for every robot the reference pose (x, y, psi) at every command step (0.1 s)."""

    names: list[str]
    targets: dict[str, list[list[float]]]
    routes: dict[str, list[str]] = {}
    predicted_score: float | None = None
    mode: str = "exact"  # "exact": follow the time-indexed reference; "reactive": advance only when clear


@dataclass(frozen=True)
class Pdm4arAgentParams:
    safety_dist: float = 1.2 + 0.04  # centre distance below which a step towards another robot is refused
    deviation_tol: float = 0.25  # another robot this far from its own plan is considered off-plan


class Pdm4arAgent(Agent):
    """Tracks the reference trajectory computed by the global planner.

    The global plan already coordinates all robots in space and time, and the dynamics are deterministic,
    so each agent just follows its own reference with a one-step dead-beat tracker. A small safety layer stops
    the robot if another robot is observed off its plan and the next step would bring them too close.
    """

    name: PlayerName
    goal: PlanningGoal
    static_obstacles: Sequence[StaticObstacle]
    sg: DiffDriveGeometry
    sp: DiffDriveParameters

    def __init__(self):
        self.params = Pdm4arAgentParams()
        self.targets: np.ndarray | None = None
        self.others: dict[str, np.ndarray] = {}
        self.kin: Kin | None = None

    def on_episode_init(self, init_sim_obs: InitSimObservations):
        self.name = init_sim_obs.my_name
        self.sg = init_sim_obs.model_geometry
        self.sp = init_sim_obs.model_params
        self.kin = Kin(
            wheelbase=float(self.sg.wheelbase),
            wheelradius=float(self.sg.wheelradius),
            omega_max=float(min(abs(self.sp.omega_limits[0]), abs(self.sp.omega_limits[1]))),
            radius=float(self.sg.radius),
        )

    def on_receive_global_plan(self, serialized_msg: str):
        msg = GlobalPlanMessage.model_validate_json(serialized_msg)
        if self.name in msg.targets:
            self.targets = np.asarray(msg.targets[self.name], float).reshape(-1, 3)
        self.others = {n: np.asarray(t, float).reshape(-1, 3) for n, t in msg.targets.items() if n != self.name}
        self.mode = msg.mode
        self.rank = msg.names.index(self.name) if self.name in msg.names else 0
        self.names = list(msg.names)
        self.progress = 0

    def get_commands(self, sim_obs: Ex14SimObservations) -> DiffDriveCommands:
        try:
            return self._commands(sim_obs)
        except Exception:  # never let the agent crash the episode
            return DiffDriveCommands(omega_l=0.0, omega_r=0.0)

    def _commands(self, sim_obs: Ex14SimObservations) -> DiffDriveCommands:
        me = sim_obs.players[self.name].state
        pose = (float(me.x), float(me.y), float(me.psi))
        n = int(round(float(sim_obs.time) / DT_CMD))
        if getattr(self, "mode", "exact") == "reactive":
            return self._reactive(sim_obs, pose)
        if self.targets is None or n + 1 >= len(self.targets):
            return DiffDriveCommands(omega_l=0.0, omega_r=0.0)
        wl, wr = track_command(pose, self.targets[n + 1], self.kin)
        if self._unsafe(sim_obs, pose, wl, wr, n):
            return DiffDriveCommands(omega_l=0.0, omega_r=0.0)
        return DiffDriveCommands(omega_l=float(wl), omega_r=float(wr))

    def _reactive(self, sim_obs, pose) -> DiffDriveCommands:
        """Fallback without coordination: advance along the reference only if no robot is in the way.
        Ties are broken by rank (the higher ranked robot keeps going)."""
        k = self.progress
        if self.targets is None or k + 1 >= len(self.targets):
            return DiffDriveCommands(omega_l=0.0, omega_r=0.0)
        wl, wr = track_command(pose, self.targets[k + 1], self.kin)
        v, w = self.kin.unicycle(wl, wr)
        nx = pose[0] + v * DT_CMD * math.cos(pose[2] + w * DT_CMD / 2)
        ny = pose[1] + v * DT_CMD * math.sin(pose[2] + w * DT_CMD / 2)
        for other, obs in sim_obs.players.items():
            if other == self.name:
                continue
            ox, oy = float(obs.state.x), float(obs.state.y)
            d_now = math.hypot(ox - pose[0], oy - pose[1])
            d_next = math.hypot(ox - nx, oy - ny)
            o_rank = self.names.index(other) if other in self.names else 99
            limit = 1.45 if o_rank < self.rank else 1.3
            if d_next < limit and d_next <= d_now + 1e-9:
                return DiffDriveCommands(omega_l=0.0, omega_r=0.0)
        self.progress = k + 1
        return DiffDriveCommands(omega_l=float(wl), omega_r=float(wr))

    def _unsafe(self, sim_obs, pose, wl, wr, n) -> bool:
        """True if an off-plan robot is close and the commanded step would bring us closer to it."""
        p = self.params
        v, w = self.kin.unicycle(wl, wr)
        nx = pose[0] + v * DT_CMD * math.cos(pose[2] + w * DT_CMD / 2)
        ny = pose[1] + v * DT_CMD * math.sin(pose[2] + w * DT_CMD / 2)
        for other, obs in sim_obs.players.items():
            if other == self.name:
                continue
            ox, oy = float(obs.state.x), float(obs.state.y)
            d_now = math.hypot(ox - pose[0], oy - pose[1])
            if d_now > 3.0:
                continue
            plan = self.others.get(other)
            if plan is not None:
                k = min(n, len(plan) - 1)
                if math.hypot(plan[k, 0] - ox, plan[k, 1] - oy) < p.deviation_tol:
                    continue  # the other robot is on its plan: the plan is collision free
            d_next = math.hypot(ox - nx, oy - ny)
            if d_next < p.safety_dist + 0.3 and d_next < d_now:
                return True
        return False


class Pdm4arGlobalPlanner(GlobalPlanner):
    """Centralised planner: task allocation, routing and space-time coordination of the whole fleet."""

    def __init__(self):
        self.params = PlannerParams()

    def send_plan(self, init_sim_obs: Ex14InitSimGlobalObservations) -> str:
        world = world_from_obs(init_sim_obs)
        plan, planner = None, None
        # fall back to simpler settings if anything goes wrong
        for params in (self.params, replace(self.params, refine=False, total_budget=10.0)):
            try:
                planner = CentralPlanner(world, params)
                plan = planner.plan()
                break
            except Exception:
                traceback.print_exc()
        names = world.names
        if plan is None:
            return GlobalPlanMessage(
                names=names, targets={n: [list(map(float, world.starts[i]))] for i, n in enumerate(names)}
            ).model_dump_json()
        msg = GlobalPlanMessage(
            names=names,
            targets={n: np.round(plan.targets[i], 9).tolist() for i, n in enumerate(names)},
            routes={
                n: [world.goals[planner.active_goals[g]].gid for g in plan.routes[i]] if plan.routes else []
                for i, n in enumerate(names)
            },
            predicted_score=plan.outcome.score if plan.outcome else None,
            mode=plan.info.get("mode", "exact"),
        )
        return msg.model_dump_json()
