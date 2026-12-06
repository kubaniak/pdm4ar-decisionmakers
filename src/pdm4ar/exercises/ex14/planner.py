"""Centralised planning pipeline used by the global planner.

1. free space + visibility roadmap between key points (robot starts, goals, collection-point samples)
2. task allocation / sequencing by simulated annealing (routing.py)
3. per robot a nominal rotate-and-drive trajectory along its route
4. prioritised time-scaling so robots never come close to each other (timing.py)
5. closed-loop rollout of the very tracker the agents run, exact replay of the pickup / delivery rules and of
   the score; the best verified candidate is broadcast as a list of 0.1 s reference poses per robot.
"""
from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import shapely
from shapely.geometry import LinearRing, LineString, Point, Polygon

from pdm4ar.exercises.ex14.geometry import FreeSpace, Roadmap
from pdm4ar.exercises.ex14.refine import Event, Refiner
from pdm4ar.exercises.ex14.routing import DELIVERY_REWARD, Motion, Problem, solve
from pdm4ar.exercises.ex14.timing import schedule
from pdm4ar.exercises.ex14.trajectory import DT_CMD, DT_S, SIM_DT, Kin, nominal_from_polyline, rollout, sample_nominal


@dataclass
class PlannerParams:
    static_margin: float = 0.1  # extra clearance from static obstacles (on top of the robot radius)
    robot_margin: float = 0.12  # extra centre distance between robots (on top of 2 radii)
    goal_avoid_extra: float = 0.08  # paths not meant to pick a goal keep this far outside its polygon
    cp_inset: float = 0.12  # sampled delivery points lie this far inside the collection point
    refine: bool = True  # move pickup / delivery points inside their discs and string-pull the polylines
    goal_inset: float = 0.04  # refined pickup points stay this far inside the goal polygon
    cp_inset_refined: float = 0.05
    n_cp_samples: int = 16
    route_budget: float = 4.0  # seconds of simulated annealing
    total_budget: float = 15.0  # seconds for the whole global planning (no penalty below 60 s)
    n_candidates: int = 6
    max_orders: int = 24
    force_reactive: bool = False  # testing: skip coordination and use the reactive fallback
    hard_budget: float = 45.0  # keep searching until then if no valid plan was found
    seed: int = 0
    max_time: float = 60.0
    verify_static: float = 0.02
    verify_robot: float = 0.03


@dataclass
class GoalInfo:
    gid: str
    centre: np.ndarray
    radius: float
    value: float
    owner: int  # -1 any, -2 nobody earns, else robot index
    polygon: Polygon


@dataclass
class CPInfo:
    cid: str
    centre: np.ndarray
    radius: float
    polygon: Polygon


@dataclass
class World:
    names: list[str]
    starts: np.ndarray  # (R, 3)
    caps: list[int]
    kin: Kin
    goals: list[GoalInfo]
    cps: list[CPInfo]
    boundary: Polygon
    obstacles: list[Polygon]
    max_time: float = 60.0


def _disc_params(poly: Polygon) -> tuple[np.ndarray, float]:
    c = poly.centroid
    minx, miny, maxx, maxy = poly.bounds
    return np.array([c.x, c.y]), 0.25 * ((maxx - minx) + (maxy - miny))


def world_from_obs(obs) -> World:
    """Build a World from Ex14InitSimGlobalObservations."""
    names = list(obs.initial_states.keys())
    starts = np.array([[s.x, s.y, s.psi] for s in (obs.initial_states[n] for n in names)], float)
    caps = [int(obs.agent_capacities.get(n, 1)) if obs.agent_capacities else 1 for n in names]
    io = obs.players_obs[names[0]]
    g, p = io.model_geometry, io.model_params
    kin = Kin(
        wheelbase=float(g.wheelbase),
        wheelradius=float(g.wheelradius),
        omega_max=float(min(abs(p.omega_limits[0]), abs(p.omega_limits[1]))),
        radius=float(g.radius),
    )
    boundary, obstacles = scenario_geometry(obs.dg_scenario)
    goals = []
    for gid, goal in (obs.shared_goals or {}).items():
        c, r = _disc_params(goal.polygon)
        owner_name = getattr(goal, "assigned_robot", None)
        if owner_name is None:
            owner = -1
        elif owner_name in names:
            owner = names.index(owner_name)
        else:
            owner = -2
        goals.append(GoalInfo(gid, c, r, float(getattr(goal, "value", 0.0)), owner, goal.polygon))
    cps = []
    for cid, cp in (obs.collection_points or {}).items():
        c, r = _disc_params(cp.polygon)
        cps.append(CPInfo(cid, c, r, cp.polygon))
    return World(names, starts, caps, kin, goals, cps, boundary, obstacles)


def scenario_geometry(dg_scenario) -> tuple[Polygon, list[Polygon]]:
    boundary = None
    obstacles = []
    for so in dg_scenario.static_obstacles:
        shp = so.shape
        if isinstance(shp, LinearRing):
            poly = Polygon(shp)
            if boundary is None or poly.area > boundary.area:
                if boundary is not None:
                    obstacles.append(boundary.exterior.buffer(0.01))
                boundary = poly
            else:
                obstacles.append(shp.buffer(0.01))
        elif isinstance(shp, Polygon):
            obstacles.append(shp)
        elif isinstance(shp, LineString):
            obstacles.append(shp.buffer(0.01))
        else:
            obstacles.append(shp.buffer(0.01))
    if boundary is None:
        allg = shapely.unary_union([o for o in obstacles]) if obstacles else Point(0, 0)
        boundary = allg.envelope.buffer(50)
    return boundary, obstacles


def contains_convex(poly: Polygon, pts: np.ndarray) -> np.ndarray:
    """Vectorised strict point-in-polygon for convex polygons (falls back to shapely otherwise)."""
    if abs(poly.convex_hull.area - poly.area) > 1e-9 * max(1.0, poly.area) or poly.interiors:
        return shapely.contains_xy(poly, pts[:, 0], pts[:, 1])
    c = np.asarray(shapely.geometry.polygon.orient(poly, 1.0).exterior.coords)
    a, b = c[:-1], c[1:]
    e = b - a
    rel = pts[:, None, :] - a[None, :, :]
    cross = e[None, :, 0] * rel[..., 1] - e[None, :, 1] * rel[..., 0]
    return np.all(cross > 0, axis=1)


# ---------------------------------------------------------------------------------------------- results
@dataclass
class Outcome:
    score: float
    complete_time: float | None
    delivered: list  # (robot, goal index, time)
    collisions: list  # descriptions
    distance: float
    effort: float
    problems: list = field(default_factory=list)  # unplanned pickups etc.

    @property
    def valid(self) -> bool:
        return not self.collisions


@dataclass
class Plan:
    targets: list[np.ndarray]  # per robot, (N_r+1, 3) reference poses at every command step
    routes: list[list[int]]
    outcome: Outcome | None
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------- planner
class CentralPlanner:
    def __init__(self, world: World, params: PlannerParams | None = None):
        self.w = world
        self.p = params or PlannerParams()
        self.t0 = time.perf_counter()
        self.log: list[str] = []
        self.R = len(world.names)
        self.G = len(world.goals)

    def elapsed(self):
        return time.perf_counter() - self.t0

    # -------------------------------------------------------------------- geometry
    def build_roadmap(self, margin: float):
        w, p = self.w, self.p
        fs = FreeSpace(w.boundary, w.obstacles, w.kin.radius + margin)
        keys = [s[:2] for s in w.starts]
        goal_key = []
        for g in w.goals:
            goal_key.append(len(keys))
            keys.append(g.centre)
        cp_keys: list[list[int]] = []
        self.key_cp = {}
        for ci_, cp in enumerate(w.cps):
            ks = []
            cands = [cp.centre]
            rr = cp.radius - p.cp_inset
            if rr > 0.05:
                for th in np.linspace(0, 2 * np.pi, p.n_cp_samples, endpoint=False):
                    cands.append(cp.centre + rr * np.array([np.cos(th), np.sin(th)]))
            free = [c for c in cands if fs.point_free(c)]
            if not free:
                free = [cp.centre]
            for c in free:
                self.key_cp[len(keys)] = ci_
                ks.append(len(keys))
                keys.append(np.asarray(c, float))
            cp_keys.append(ks)
        rm = Roadmap(
            fs,
            np.asarray(keys),
            np.array([g.centre for g in w.goals]).reshape(-1, 2),
            goal_key,
            goal_avoid_radius=max([g.radius for g in w.goals], default=0.3) + p.goal_avoid_extra,
        )
        return fs, rm, goal_key, cp_keys

    def make_problem(self):
        w, p = self.w, self.p
        best = None
        for margin in (p.static_margin, 0.06, 0.03, 0.01):
            fs, rm, goal_key, cp_keys = self.build_roadmap(margin)
            flat_cp = [k for ks in cp_keys for k in ks]
            n_bad = 0
            for gi, g in enumerate(w.goals):
                allowed = [i for i in ([g.owner] if g.owner >= 0 else range(self.R)) if w.caps[i] > 0]
                ok_r = any(np.isfinite(rm.dist[i, goal_key[gi]]) for i in allowed)
                ok_c = any(np.isfinite(rm.dist[goal_key[gi], k]) for k in flat_cp)
                n_bad += not (ok_r and ok_c)
            if best is None or n_bad < best[0]:
                best = (n_bad, margin, fs, rm, goal_key, cp_keys)
            if n_bad == 0:
                break
        n_bad, margin, fs, rm, goal_key, cp_keys = best
        self.margin = margin
        self.log.append(f"roadmap margin={margin} unreachable={n_bad} nodes={len(fs.nodes)} t={self.elapsed():.2f}")
        flat_cp = [k for ks in cp_keys for k in ks]
        # goals that cannot be served are left out of the routing problem
        self.active_goals = []
        for gi, g in enumerate(w.goals):
            allowed = [i for i in ([g.owner] if g.owner >= 0 else range(self.R)) if w.caps[i] > 0]
            ok_r = any(np.isfinite(rm.dist[i, goal_key[gi]]) for i in allowed)
            ok_c = any(np.isfinite(rm.dist[goal_key[gi], k]) for k in flat_cp)
            if ok_r and ok_c:
                self.active_goals.append(gi)
        self.fs, self.rm, self.goal_key, self.cp_keys, self.flat_cp = fs, rm, goal_key, cp_keys, flat_cp
        self.refiner = Refiner(fs, rm.goal_centres, rm.goal_avoid_radius, w.kin.v_max, w.kin.w_max)
        prob = Problem(
            rm=rm,
            robot_keys=list(range(self.R)),
            robot_psi=[float(s[2]) for s in w.starts],
            robot_cap=list(w.caps),
            goal_keys=[goal_key[g] for g in self.active_goals],
            goal_values=[w.goals[g].value for g in self.active_goals],
            goal_owner=[w.goals[g].owner for g in self.active_goals],
            cp_keys=flat_cp,
            max_time=w.max_time,
            motion=Motion(w.kin.v_max, w.kin.w_max),
        )
        self.prob = prob
        return prob

    # -------------------------------------------------------------------- trajectories
    def robot_polyline(self, r: int, route: list[int], opt) -> np.ndarray:
        """Polyline of robot r for a route (problem goal indices) and the chosen batching option."""
        prob, rm, w, p = self.prob, self.rm, self.w, self.p
        if not route:
            return np.array([w.starts[r, :2]])
        pts = [np.array([w.starts[r, :2]])]
        events = [None]
        prev = prob.robot_keys[r]
        ends = {j: s for (i, j), s in zip(opt.batches, opt.vias)}

        def add(leg_pts, ev):
            mid = leg_pts[1:]
            pts.append(mid)
            events.extend([None] * (len(mid) - 1) + [ev])

        for k, g in enumerate(route):
            gk = prob.goal_keys[g]
            gw = self.active_goals[g]
            goal = w.goals[gw]
            add(rm.leg(prev, gk).pts, Event(goal.centre, goal.radius - p.goal_inset, gw))
            prev = gk
            if k in ends:
                sk = prob.cp_keys[ends[k]]
                cp = w.cps[self.key_cp[sk]]
                add(rm.leg(prev, sk).pts, Event(cp.centre, cp.radius - p.cp_inset_refined, -1))
                prev = sk
        poly = np.vstack(pts)
        if p.refine and len(poly) > 1:
            poly, _ = self.refiner.refine(poly, events, float(w.starts[r, 2]))
        return poly

    def event_flags(self, poly: np.ndarray) -> np.ndarray:
        """Vertices inside a goal or collection point disc (pickup / delivery points)."""
        flags = np.zeros(len(poly), bool)
        for d in [*self.w.goals, *self.w.cps]:
            flags |= np.linalg.norm(poly - d.centre, axis=1) < d.radius
        return flags

    def nominal(self, r: int, poly: np.ndarray) -> np.ndarray:
        times, poses = nominal_from_polyline(
            poly, float(self.w.starts[r, 2]), self.w.kin, align=self.event_flags(poly)
        )
        return sample_nominal(times, poses, DT_S)

    # -------------------------------------------------------------------- coordination
    def coordinate(self, polys: list[np.ndarray], order: Sequence[int]):
        """Schedule robots in priority order. Robots whose final pose blocks a later robot get a parking leg.

        Returns (executed half-step trajectories, final polylines) or (None, None).
        """
        d_safe = 2 * self.w.kin.radius + self.p.robot_margin
        polys = list(polys)
        Qs = [self._nominal_cached(r, polys[r]) for r in range(self.R)]
        parked: set[int] = set()
        evaded: set[int] = set()
        for _ in range(2 * self.R + 1):
            execd: dict[int, np.ndarray] = {}
            failed = None
            for r in order:
                seq = schedule(Qs[r], list(execd.values()), d_safe)
                if seq is None:
                    failed = r
                    break
                execd[r] = Qs[r][seq]
            if failed is None:
                return [execd[r] for r in range(self.R)], polys
            qk = Qs[failed][:, :2]
            blockers = [
                r
                for r in execd
                if r not in parked and np.min(np.linalg.norm(qk - polys[r][-1], axis=1)) < d_safe + 0.05
            ]
            if not blockers:
                # is the failed robot's start in the way of an earlier robot? then first evade to a clear spot
                start = Qs[failed][0, :2]
                in_way = any(np.min(np.linalg.norm(execd[r][:, :2] - start, axis=1)) < d_safe for r in execd)
                if not in_way or failed in evaded:
                    return None, None
                new = self.evade(failed, polys, d_safe)
                if new is None:
                    return None, None
                polys[failed] = new
                Qs[failed] = self._nominal_cached(failed, new)
                evaded.add(failed)
                continue
            for b in blockers:
                new = self.park(b, polys, d_safe)
                if new is None:
                    return None, None
                polys[b] = new
                Qs[b] = self._nominal_cached(b, new)
                parked.add(b)
        return None, None

    def evade(self, k: int, polys: list[np.ndarray], d_safe: float):
        """Robot k first drives to a spot clear of all other paths, then continues with its route."""
        start = polys[k][0]
        spot_path = self.park(k, [np.array([start])] + [pl for i, pl in enumerate(polys) if i != k], d_safe,
                              exclude_first=True)
        if spot_path is None:
            return None
        flags = self.event_flags(polys[k])
        ev = np.nonzero(flags)[0]
        if len(ev) == 0:
            return spot_path
        first = ev[0]
        cont = self.rm.query(spot_path[-1], polys[k][first], strict=True)
        if cont is None:
            return None
        return np.vstack([spot_path, cont[1:], polys[k][first + 1 :]])

    def _nominal_cached(self, r, poly):
        key = (r, poly.tobytes())
        cache = self.__dict__.setdefault("_nom_cache", {})
        if key not in cache:
            cache[key] = self.nominal(r, poly)
        return cache[key]

    def parking_candidates(self) -> np.ndarray:
        if getattr(self, "_park_cands", None) is None:
            free = self.fs.free.buffer(-0.05)
            minx, miny, maxx, maxy = free.bounds if not free.is_empty else (0, 0, 0, 0)
            xs = np.arange(minx, maxx, 0.35)
            ys = np.arange(miny, maxy, 0.35)
            X, Y = np.meshgrid(xs, ys)
            pts = np.c_[X.ravel(), Y.ravel()]
            ok = shapely.contains_xy(free, pts[:, 0], pts[:, 1]) if len(pts) else np.zeros(0, bool)
            # keep away from goals (an empty robot would pick them up)
            for g in self.w.goals:
                ok &= np.linalg.norm(pts - g.centre, axis=1) > g.radius + 0.3
            self._park_cands = pts[ok]
        return self._park_cands

    def park(self, b: int, polys: list[np.ndarray], d_safe: float, exclude_first: bool = False):
        """Append a parking leg to robot b: to the closest spot clear of every other robot's path.

        With exclude_first, polys[0] is b's own (start) polyline and polys[1:] are all the others.
        """
        key = (b, exclude_first, tuple(pl.tobytes() for pl in polys))
        cache = self.__dict__.setdefault("_park_cache", {})
        if key not in cache:
            if exclude_first:
                cache[key] = self._park(0, polys, d_safe)
            else:
                cache[key] = self._park(b, polys, d_safe)
        return cache[key]

    def _park(self, b: int, polys: list[np.ndarray], d_safe: float):
        from pdm4ar.exercises.ex14.geometry import seg_point_dist

        cands = self.parking_candidates()
        if len(cands) == 0:
            return None
        f = polys[b][-1]
        dmin = np.full(len(cands), np.inf)
        for s in range(len(polys)):
            if s == b:
                continue
            pl = polys[s]
            if len(pl) == 1:
                d = np.linalg.norm(cands - pl[0], axis=1)
            else:
                d = seg_point_dist(pl[:-1][None], pl[1:][None], cands[:, None, :]).min(axis=1)
            dmin = np.minimum(dmin, d)
        need = d_safe + 0.25
        ok = dmin >= need
        if not ok.any():
            ok = dmin >= dmin.max() - 1e-9
        idx = np.nonzero(ok)[0]
        eu = np.linalg.norm(cands[idx] - f, axis=1)
        best, best_len = None, np.inf
        for i in idx[np.argsort(eu)[:10]]:
            path = self.rm.query(f, cands[i], strict=True)
            if path is None:
                continue
            ln = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            if ln < best_len:
                best, best_len = path, ln
        if best is None:
            return None
        return np.vstack([polys[b], best[1:]])

    # -------------------------------------------------------------------- verification
    def verify(self, refs: list[np.ndarray]):
        """Closed-loop rollout of all robots and exact replay of pickups / deliveries / score."""
        w, p = self.w, self.p
        targets = [ref[0::2] for ref in refs]  # reference poses at command steps
        n_steps = int(round(w.max_time / DT_CMD)) + 1
        polys, cmds = [], []
        for r in range(self.R):
            pz, cm = rollout(w.starts[r], targets[r], w.kin, n_steps=n_steps)
            polys.append(pz)
            cmds.append(cm)
        out = self.simulate_events(polys, cmds)
        return targets, polys, cmds, out

    def simulate_events(self, polys, cmds) -> Outcome:
        w, p = self.w, self.p
        R = self.R
        n = len(polys[0]) - 1
        xy = [pz[1:, :2] for pz in polys]  # state after each sim step
        # inside flags
        def inside(poly, centre, radius, pts):
            res = np.zeros(len(pts), bool)
            near = np.nonzero(np.sum((pts - centre) ** 2, axis=1) < (radius + 1e-6) ** 2)[0]
            if len(near):
                res[near] = contains_convex(poly, pts[near])
            return res

        g_in = [[inside(g.polygon, g.centre, g.radius, xy[r]) for g in w.goals] for r in range(R)]
        c_in = [
            np.any([inside(c.polygon, c.centre, c.radius, xy[r]) for c in w.cps], axis=0)
            if w.cps
            else np.zeros(n, bool)
            for r in range(R)
        ]
        any_g = [np.any(g_in[r], axis=0) if w.goals else np.zeros(n, bool) for r in range(R)]
        steps = sorted(set(np.nonzero(np.any(any_g, axis=0) | np.any(c_in, axis=0))[0].tolist()))
        collected = [False] * len(w.goals)
        inventory = [[] for _ in range(R)]
        delivered = []
        n_deliv_goals = 0
        complete_step = None
        problems = []
        for i in steps:
            t = (i + 1) * SIM_DT
            if t > w.max_time + 1e-9:
                break
            for r in range(R):
                inv = inventory[r]
                for gi in range(len(w.goals)):
                    if len(inv) >= w.caps[r]:
                        break
                    if not collected[gi] and g_in[r][gi][i]:
                        collected[gi] = True
                        inv.append(gi)
                if inv and c_in[r][i]:
                    for gi in inv:
                        delivered.append((r, gi, t))
                    n_deliv_goals += len(inv)
                    inv.clear()
            if n_deliv_goals == len(w.goals) and len(w.goals) > 0:
                complete_step = i
                break
        # termination step
        if len(w.goals) == 0:
            end_step = 0
        elif complete_step is not None:
            end_step = complete_step + 1
        else:
            end_step = min(n, int(round(w.max_time / SIM_DT)) + 1)
        T_end = end_step * SIM_DT
        # collisions (static and between robots) up to the end
        collisions = []
        rad = w.kin.radius
        raw = shapely.unary_union(w.obstacles) if w.obstacles else None
        bnd = w.boundary.exterior
        for r in range(R):
            pts = shapely.points(polys[r][: end_step + 1, :2])
            d = shapely.distance(bnd, pts)
            if raw is not None:
                d = np.minimum(d, shapely.distance(raw, pts))
            thr = min(rad + p.verify_static, max(rad + 1e-3, float(d[0]) - 1e-3))
            if d.min() < thr:
                k = int(np.argmin(d))
                collisions.append(f"static r{r} t={k * SIM_DT:.2f} d={d.min():.3f}")
        for a, b in itertools.combinations(range(R), 2):
            d = np.linalg.norm(polys[a][: end_step + 1, :2] - polys[b][: end_step + 1, :2], axis=1)
            thr = min(2 * rad + p.verify_robot, max(2 * rad + 1e-3, float(d[0]) - 1e-3))
            if d.min() < thr:
                k = int(np.argmin(d))
                collisions.append(f"robots r{a}-r{b} t={k * SIM_DT:.2f} d={d.min():.3f}")
        # score
        score = 0.0
        n_ok = 0
        for r, gi, t in delivered:
            g = w.goals[gi]
            if g.owner == -1 or g.owner == r:
                n_ok += 1
                score += DELIVERY_REWARD + g.value * max(0.2, 1.0 - t / w.max_time)
        dist = 0.0
        eff = 0.0
        n_cmd = int(math.ceil(T_end / DT_CMD - 1e-9))
        for r in range(R):
            seg = np.diff(polys[r][: end_step + 1, :2], axis=0)
            dist += float(np.linalg.norm(seg, axis=1).sum())
            eff += float(np.abs(cmds[r][:n_cmd]).sum() * DT_CMD)
        score -= 0.5 * dist + 0.01 * eff
        if complete_step is not None:
            score += 10.0 * (w.max_time - T_end)
        score -= 500 * len({c.split()[1] for c in collisions})
        return Outcome(score, T_end if complete_step is not None else None, delivered, collisions, dist, eff, problems)

    # -------------------------------------------------------------------- main
    def plan(self) -> Plan:
        w, p = self.w, self.p
        if self.G == 0 or not w.cps:
            refs = [np.repeat(w.starts[r][None], 3, axis=0) for r in range(self.R)]
            return Plan([ref[0::2] for ref in refs], [[] for _ in range(self.R)], None, {"log": self.log})
        prob = self.make_problem()
        cands = solve(prob, time_budget=p.route_budget, seed=p.seed, keep=p.n_candidates)
        self.log.append(f"routing: {len(cands)} candidates, best predicted {cands[0][1]:.1f} t={self.elapsed():.2f}")
        rng = random.Random(p.seed)
        self.best_plan: Plan | None = None
        pool = []
        for ci, (routes, pred) in enumerate(cands):
            _, sel = prob.evaluate(routes)
            if sel is None:
                continue
            polys = [self.robot_polyline(r, routes[r], sel[r]) for r in range(self.R)]
            lens = [len(self._nominal_cached(r, polys[r])) for r in range(self.R)]
            pool.append({"ci": ci, "routes": routes, "pred": pred, "polys": polys,
                         "orders": self.orders(routes, lens, rng), "best": -np.inf, "done": False})
        if p.force_reactive:
            pool = []
        # phase 1: a few heuristic priority orders for every candidate
        for c in pool:
            for _ in range(min(3, math.factorial(self.R))):
                if self.elapsed() > p.total_budget and self.best_plan is not None:
                    break
                self._try_next_order(c)
        # phase 2: more orders for the most promising candidates (longer if nothing valid was found yet)
        def has_valid():
            return self.best_plan is not None and self.best_plan.outcome.valid

        while self.elapsed() < p.total_budget or (not has_valid() and self.elapsed() < p.hard_budget):
            live = [c for c in pool if not c["done"]]
            if not live:
                break
            c = max(live, key=lambda c: (c["best"], c["pred"]))
            self._try_next_order(c)
        best_plan = self.best_plan
        if best_plan is None:
            # no coordinated plan at all: every robot gets its uncoordinated route and the agents run in
            # "reactive" mode (they only advance along their reference when the next step is clear)
            routes, _ = cands[0]
            _, sel = prob.evaluate(routes)
            targets = []
            for r in range(self.R):
                Q = self._nominal_cached(r, self.robot_polyline(r, routes[r], sel[r]))
                targets.append(Q[0::2])
            best_plan = Plan(targets, routes, None, {"mode": "reactive"})
            self.log.append("no coordinated plan found: reactive fallback")
        best_plan.info["log"] = self.log
        self.log.append(
            f"chosen cand={best_plan.info.get('cand')} order={best_plan.info.get('order')} "
            f"score={best_plan.outcome.score if best_plan.outcome else None} t={self.elapsed():.2f}"
        )
        return best_plan

    def _try_next_order(self, c):
        order = next(c["orders"], None)
        if order is None:
            c["done"] = True
            return
        refs, _ = self.coordinate(c["polys"], order)
        if refs is None:
            return
        targets, _, _, out = self.verify(refs)
        sc = out.score if out.valid else out.score - 1e4
        c["best"] = max(c["best"], sc)
        bp = self.best_plan
        if bp is None or (out.valid, out.score) > (bp.outcome.valid, bp.outcome.score):
            self.best_plan = Plan(targets, c["routes"], out, {"order": list(order), "cand": c["ci"], "pred": c["pred"]})

    def orders(self, routes, lens, rng):
        R = self.R
        seen = set()
        base = [
            sorted(range(R), key=lambda r: (len(routes[r]) > 0, -lens[r])),  # idle first, then longest
            sorted(range(R), key=lambda r: (len(routes[r]) > 0, lens[r])),
            list(range(R)),
        ]
        for o in base:
            t = tuple(o)
            if t not in seen:
                seen.add(t)
                yield o
        if R <= 4:
            perms = list(itertools.permutations(range(R)))
            rng.shuffle(perms)
        else:
            perms = []
            for _ in range(self.p.max_orders):
                o = list(range(R))
                rng.shuffle(o)
                perms.append(tuple(o))
        for o in perms[: self.p.max_orders]:
            if o not in seen:
                seen.add(o)
                yield list(o)
        if R > 4:  # large fleets: keep sampling (the caller stops on time)
            for _ in range(5000):
                o = list(range(R))
                rng.shuffle(o)
                if tuple(o) not in seen:
                    seen.add(tuple(o))
                    yield o
