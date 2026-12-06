"""Task allocation and sequencing: which robot picks up which goals, in which order, and where it delivers.

A robot route is an ordered list of goals. Given the order, the choice of when to visit a collection point
(the "batching" of the sequence into consecutive groups of at most `capacity` goals) is solved exactly by a
dynamic program, because the time-linear revenue decay makes the cost of a batch independent of the other
batches. Simulated annealing searches over assignments and orders.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import numpy as np

from pdm4ar.exercises.ex14.geometry import INF, Roadmap, turn_angle, wrap

DELIVERY_REWARD = 100.0
COMPLETION_WEIGHT = 10.0
DIST_COST = 0.5 + 0.01 * 10.0  # distance penalty + actuation effort of straight driving (|wl|+|wr| = 10 v)
TURN_EFFORT_COST = 0.01 * 5.0  # effort per radian of in-place rotation
REVENUE_FLOOR = 0.2


@dataclass
class Motion:
    v_max: float = 2.0
    w_max: float = 4.0


@dataclass
class RouteResult:
    score: float  # deliveries + revenue - distance/effort costs of this robot
    t_end: float  # time of the last delivery (0 if idle)
    batches: list  # list of (i, j) index ranges of the route (inclusive)
    vias: list  # cp sample index (key index) used after each batch
    delivery_times: list
    dist: float


@dataclass
class Problem:
    """Everything the router needs, in key-point indices of a Roadmap."""

    rm: Roadmap
    robot_keys: list[int]
    robot_psi: list[float]
    robot_cap: list[int]
    goal_keys: list[int]
    goal_values: list[float]
    goal_owner: list[int]  # -1: anybody earns; r: only robot r earns; -2: nobody earns (unknown robot)
    cp_keys: list[int]  # all collection point sample keys
    max_time: float = 60.0
    motion: Motion = field(default_factory=Motion)
    time_margin: float = 1.0  # deliveries planned after max_time - margin are considered lost

    def __post_init__(self):
        rm, mo = self.rm, self.motion
        R, G, S = len(self.robot_keys), len(self.goal_keys), len(self.cp_keys)
        self.R, self.G, self.S = R, G, S
        gk, rk, ck = self.goal_keys, self.robot_keys, self.cp_keys

        def table(src, dst):
            T = np.full((len(src), len(dst)), INF)
            D = np.full((len(src), len(dst)), INF)
            A0 = np.zeros((len(src), len(dst)))
            A1 = np.zeros((len(src), len(dst)))
            TR = np.zeros((len(src), len(dst)))
            for i, a in enumerate(src):
                for j, b in enumerate(dst):
                    if not np.isfinite(rm.dist[a, b]):
                        continue
                    lg = rm.leg(a, b)
                    D[i, j] = lg.length
                    TR[i, j] = lg.turn
                    T[i, j] = lg.length / mo.v_max + lg.turn / mo.w_max
                    A0[i, j], A1[i, j] = lg.d0, lg.d1
            return T, D, A0, A1, TR

        self.T_gg, self.D_gg, self.a0_gg, self.a1_gg, self.tr_gg = table(gk, gk)
        self.T_rg, self.D_rg, self.a0_rg, self.a1_rg, self.tr_rg = table(rk, gk)
        self.T_gs, self.D_gs, self.a0_gs, self.a1_gs, self.tr_gs = table(gk, ck)
        self.T_sg, self.D_sg, self.a0_sg, self.a1_sg, self.tr_sg = table(ck, gk)
        # robot -> cp (robots carrying nothing never need it, kept for completeness)
        # best via cp sample between goal g and goal h
        self.via = np.zeros((G, G), int)
        self.via_pre = np.full((G, G), INF)  # time g -> sample (delivery time offset)
        self.via_post = np.full((G, G), INF)  # turn at sample + sample -> h
        self.via_dist = np.full((G, G), INF)
        self.via_turn = np.zeros((G, G))
        if S:
            for g in range(G):
                for h in range(G):
                    if g == h:
                        continue
                    turns = np.array(
                        [turn_angle(self.a1_gs[g, s], self.a0_sg[s, h]) for s in range(S)]
                    )
                    tot = self.T_gs[g] + turns / mo.w_max + self.T_sg[:, h]
                    s = int(np.argmin(tot))
                    self.via[g, h] = s
                    self.via_pre[g, h] = self.T_gs[g, s]
                    self.via_post[g, h] = turns[s] / mo.w_max + self.T_sg[s, h]
                    self.via_dist[g, h] = self.D_gs[g, s] + self.D_sg[s, h]
                    self.via_turn[g, h] = turns[s] + self.tr_gs[g, s] + self.tr_sg[s, h]
            self.end = np.argmin(self.T_gs, axis=1) if G else np.zeros(0, int)
        else:
            self.end = np.zeros(G, int)
        self.allowed = []  # per goal: robots allowed to carry it
        for g in range(G):
            o = self.goal_owner[g]
            cands = [o] if o >= 0 else list(range(R))
            self.allowed.append([r for r in cands if self.robot_cap[r] > 0])
        self.earn = [self.goal_owner[g] != -2 for g in range(G)]
        self._cache: dict = {}

    # ------------------------------------------------------------------ evaluation
    def turn_t(self, a, b):
        return turn_angle(a, b) / self.motion.w_max

    def _goal_reward(self, g, t):
        if not self.earn[g] or t > self.max_time - self.time_margin:
            return 0.0
        return DELIVERY_REWARD + self.goal_values[g] * max(REVENUE_FLOOR, 1.0 - t / self.max_time)

    def eval_route(self, r: int, route: tuple) -> list[RouteResult]:
        """Pareto options (by t_end) for robot r driving `route`."""
        key = (r, route)
        res = self._cache.get(key)
        if res is not None:
            return res
        if len(route) == 0:
            res = [RouteResult(0.0, 0.0, [], [], [], 0.0)]
        else:
            opts = {}
            for lam in (0.0, 3.0, COMPLETION_WEIGHT):
                parts = self._dp(r, route, lam)
                if parts is None:
                    continue
                rr = self._exact(r, route, parts)
                opts[tuple(parts)] = rr
            res = sorted(opts.values(), key=lambda x: x.t_end)
            # keep pareto front: increasing t_end must have increasing score
            front = []
            for o in res:
                if not front or o.score > front[-1].score + 1e-9:
                    front.append(o)
            res = front
        self._cache[key] = res
        return res

    def _in_leg(self, r, route, i):
        """(time, dist, dir_in, turn_effort) of the leg reaching route[i] when route[i] starts a batch."""
        g = route[i]
        if i == 0:
            d0 = self.a0_rg[r, g]
            tturn = turn_angle(self.robot_psi[r], d0)
            return (
                tturn / self.motion.w_max + self.T_rg[r, g],
                self.D_rg[r, g],
                self.a1_rg[r, g],
                tturn + self.tr_rg[r, g],
            )
        p = route[i - 1]
        s = self.via[p, g]
        return self.via_post[p, g], self.D_sg[s, g], self.a1_sg[s, g], 0.0

    def _batch(self, r, route, i, j):
        """Duration (from leaving the previous delivery to this delivery), distance, effort of batch i..j."""
        t, d, din, eff = self._in_leg(r, route, i)
        for k in range(i, j + 1):
            g = route[k]
            if k < j:
                h = route[k + 1]
                dout = self.a0_gg[g, h]
                tt = turn_angle(din, dout)
                t += tt / self.motion.w_max + self.T_gg[g, h]
                d += self.D_gg[g, h]
                eff += tt + self.tr_gg[g, h]
                din = self.a1_gg[g, h]
            else:
                if j + 1 < len(route):
                    h = route[j + 1]
                    s = self.via[g, h]
                    dout = self.a0_gs[g, s]
                    tt = turn_angle(din, dout)
                    t += tt / self.motion.w_max + self.via_pre[g, h]
                    d += self.D_gs[g, s]
                    eff += self.via_turn[g, h]
                else:
                    s = self.end[g]
                    dout = self.a0_gs[g, s]
                    tt = turn_angle(din, dout)
                    t += tt / self.motion.w_max + self.T_gs[g, s]
                    d += self.D_gs[g, s]
                    eff += tt + self.tr_gs[g, s]
        return t, d, eff

    def _dp(self, r, route, lam):
        m = len(route)
        cap = max(1, self.robot_cap[r])
        vals = [self.goal_values[g] if self.earn[g] else 0.0 for g in route]
        W = np.cumsum(vals[::-1])[::-1] / self.max_time
        f = [INF] * (m + 1)
        choice = [0] * (m + 1)
        f[m] = 0.0
        for i in range(m - 1, -1, -1):
            for j in range(i, min(m, i + cap)):
                t, d, eff = self._batch(r, route, i, j)
                if not np.isfinite(t):
                    continue
                c = (W[i] + lam) * t + DIST_COST * d + TURN_EFFORT_COST * eff + f[j + 1]
                if c < f[i]:
                    f[i], choice[i] = c, j
        if not np.isfinite(f[0]):
            return None
        parts, i = [], 0
        while i < m:
            parts.append((i, choice[i]))
            i = choice[i] + 1
        return parts

    def _exact(self, r, route, parts) -> RouteResult:
        t = 0.0
        dist = 0.0
        eff = 0.0
        score = 0.0
        dts, vias = [], []
        for i, j in parts:
            bt, bd, be = self._batch(r, route, i, j)
            t += bt
            dist += bd
            eff += be
            for k in range(i, j + 1):
                score += self._goal_reward(route[k], t)
            dts.append(t)
            g = route[j]
            vias.append(self.via[g, route[j + 1]] if j + 1 < len(route) else self.end[g])
            if j + 1 < len(route):
                t += 0.0  # post-delivery part is included in the next batch's in-leg
        score -= DIST_COST * dist + TURN_EFFORT_COST * eff
        return RouteResult(score, t, list(parts), vias, dts, dist)

    def evaluate(self, routes) -> tuple[float, list[RouteResult]]:
        """Total score of a joint plan (without coordination delays) and the chosen option per robot."""
        opts = [self.eval_route(r, tuple(rt)) for r, rt in enumerate(routes)]
        return self.combine(opts)

    def combine(self, opts):
        all_ok = True
        for o in opts:
            if not o:
                return -1e9, None
        cands = sorted({o.t_end for ol in opts for o in ol})
        best, best_sel = -INF, None
        for M in cands:
            tot = 0.0
            sel = []
            ok = True
            for ol in opts:
                b = None
                for o in ol:
                    if o.t_end <= M + 1e-9 and (b is None or o.score > b.score):
                        b = o
                if b is None:
                    ok = False
                    break
                sel.append(b)
                tot += b.score
            if not ok:
                continue
            if all_ok and M <= self.max_time - self.time_margin:
                tot += COMPLETION_WEIGHT * (self.max_time - M)
            if tot > best:
                best, best_sel = tot, sel
        return best, best_sel


# ---------------------------------------------------------------------- search
class Annealer:
    def __init__(self, prob: Problem, seed: int = 0):
        self.p = prob
        self.rng = random.Random(seed)

    def greedy(self, order=None) -> list[list[int]]:
        p = self.p
        routes = [[] for _ in range(p.R)]
        goals = list(range(p.G))
        if order is None:
            goals.sort(key=lambda g: (p.goal_owner[g] < 0, -p.goal_values[g]))
        else:
            goals = list(order)
        for g in goals:
            best, best_rt = -INF, None
            for r in p.allowed[g]:
                for pos in range(len(routes[r]) + 1):
                    cand = [list(x) for x in routes]
                    cand[r].insert(pos, g)
                    s, _ = p.evaluate(cand)
                    if s > best:
                        best, best_rt = s, cand
            routes = best_rt
        return routes

    def neighbour(self, routes):
        p, rng = self.p, self.rng
        new = [list(x) for x in routes]
        kind = rng.random()
        nonempty = [r for r in range(p.R) if new[r]]
        if not nonempty:
            return new, ()
        if kind < 0.45:
            # relocate one goal
            r = rng.choice(nonempty)
            i = rng.randrange(len(new[r]))
            g = new[r].pop(i)
            r2 = rng.choice(p.allowed[g])
            new[r2].insert(rng.randrange(len(new[r2]) + 1), g)
            return new, (r, r2)
        if kind < 0.7:
            # swap two goals (anywhere)
            r1 = rng.choice(nonempty)
            r2 = rng.choice(nonempty)
            i = rng.randrange(len(new[r1]))
            j = rng.randrange(len(new[r2]))
            g1, g2 = new[r1][i], new[r2][j]
            if r1 != r2 and (r2 not in p.allowed[g1] or r1 not in p.allowed[g2]):
                return routes, ()
            new[r1][i], new[r2][j] = g2, g1
            return new, (r1, r2)
        if kind < 0.85:
            # reverse a segment
            r = rng.choice(nonempty)
            n = len(new[r])
            if n < 2:
                return routes, ()
            i, j = sorted(rng.sample(range(n), 2))
            new[r][i : j + 1] = new[r][i : j + 1][::-1]
            return new, (r,)
        # move a block (or-opt) between/within robots
        r = rng.choice(nonempty)
        n = len(new[r])
        ln = rng.randint(1, min(3, n))
        i = rng.randrange(n - ln + 1)
        block = new[r][i : i + ln]
        del new[r][i : i + ln]
        targets = [r2 for r2 in range(p.R) if all(r2 in p.allowed[g] for g in block)]
        r2 = rng.choice(targets)
        if rng.random() < 0.5:
            block = block[::-1]
        pos = rng.randrange(len(new[r2]) + 1)
        new[r2][pos:pos] = block
        return new, (r, r2)

    def anneal(self, init, iters: int, t0: float = 30.0, t1: float = 0.3, deadline: float = INF, keep: int = 8):
        p = self.p
        cur = [list(x) for x in init]
        cur_s, _ = p.evaluate(cur)
        best, best_s = cur, cur_s
        elite: dict = {}

        def remember(rt, s):
            key = tuple(tuple(x) for x in rt)
            elite[key] = s
            if len(elite) > 4 * keep:
                for k in sorted(elite, key=elite.get)[: len(elite) - 2 * keep]:
                    del elite[k]

        remember(cur, cur_s)
        for it in range(iters):
            if it % 256 == 0 and time.perf_counter() > deadline:
                break
            T = t0 * (t1 / t0) ** (it / max(1, iters - 1))
            cand, changed = self.neighbour(cur)
            if not changed:
                continue
            s, _ = p.evaluate(cand)
            if s >= cur_s or self.rng.random() < math.exp((s - cur_s) / T):
                cur, cur_s = cand, s
                if s > best_s - 30:
                    remember(cur, s)
                if s > best_s:
                    best, best_s = cand, s
        remember(best, best_s)
        top = sorted(elite.items(), key=lambda kv: -kv[1])[:keep]
        return best, best_s, [([list(x) for x in k], v) for k, v in top]


def solve(prob: Problem, time_budget: float = 5.0, seed: int = 0, keep: int = 8):
    """Run greedy + several annealing restarts. Returns sorted list of (routes, predicted score)."""
    t_start = time.perf_counter()
    deadline = t_start + time_budget
    an = Annealer(prob, seed)
    pool: dict = {}
    init = an.greedy()
    s0, _ = prob.evaluate(init)
    pool[tuple(tuple(x) for x in init)] = s0
    if prob.G == 0:
        return [(init, s0)]
    n_iter = max(2000, 1500 * prob.G)
    restart = 0
    best = init
    while time.perf_counter() < deadline:
        start = best if restart % 2 == 0 else init
        if restart >= 2 and restart % 3 == 2:
            order = list(range(prob.G))
            an.rng.shuffle(order)
            start = an.greedy(order)
        _, _, top = an.anneal(start, n_iter, deadline=deadline, keep=keep)
        for rt, s in top:
            pool[tuple(tuple(x) for x in rt)] = s
        best = [list(x) for x in max(pool, key=pool.get)]
        restart += 1
        if restart >= 6 and time.perf_counter() - t_start > 0.5 * time_budget:
            break
    ranked = sorted(pool.items(), key=lambda kv: -kv[1])[:keep]
    return [([list(x) for x in k], v) for k, v in ranked]
