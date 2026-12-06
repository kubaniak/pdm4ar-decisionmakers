# Exercise 14 — Multi-agent goal collection: implementation summary

## Approach

The robots are kinematic differential drives and the simulator is deterministic. So the whole fleet is
planned **centrally, once**, in `Pdm4arGlobalPlanner.send_plan`, and each robot only tracks its own broadcast
reference trajectory. The plan includes task allocation, routes, and space-time coordination. Before
broadcasting, the planner simulates the plan with the agents' own controller and replays the pickup and
delivery rules exactly. Its predicted score matches the official simulator to within about 0.05 points.

```
send_plan
 ├─ geometry.py   free space + visibility roadmap between key points
 ├─ routing.py    who picks up what, in which order, where to deliver (DP + simulated annealing)
 ├─ refine.py     pickup/delivery points moved inside their discs, polylines string-pulled
 ├─ trajectory.py rotate-then-drive reference, tracking controller, exact rollout
 ├─ timing.py     prioritised time-scaling (wait / advance / back up along own path)
 └─ planner.py    candidates × priority orders, parking/evasion, verification, score replay
agent.py          GlobalPlanMessage, reference tracking, safety stop, reactive fallback
```

## Components

### Geometry (`geometry.py`)
- Free space of the robot centre: obstacles are inflated by robot radius + 0.1 m, and the boundary is shrunk by
  the same amount. The polygonal buffers are compensated for their sagitta.
- The visibility roadmap is built over the reflex vertices of the free space. All-pairs shortest paths
  (scipy Dijkstra) connect the key points: robot starts, goal centres, and 16 sample points inside each
  collection point.
- **Goal discs are soft obstacles.** The simulator auto-picks a goal whenever a robot centre enters it with spare
  capacity, so a leg may cross only the goal discs at its own ends. Only if no such path exists does it fall
  back to unrestricted paths.

### Task allocation (`routing.py`)
- The objective is the official score model: 100 + decaying revenue per correctly delivered goal, the
  completion bonus, and a distance + actuation cost of 0.6 per metre plus rotation effort.
- Given a route order, *when to visit a collection point* (batches of at most `capacity` goals) is solved
  **exactly by dynamic programming**. Because revenue decays linearly, each batch's cost depends only on where
  the batch starts. The DP runs with several weights on makespan, and the per-robot Pareto options are
  combined over candidate makespans.
- **Simulated annealing** searches over assignment and order. Its moves are relocate, swap, segment reversal,
  and block moves between robots. Goals assigned to a robot never leave that robot. It converges to the same
  optimum across seeds within about 1 s.

### Path refinement (`refine.py`)
A pickup or delivery only needs the robot centre to *enter* the disc. Each event vertex therefore moves inside
its disc, staying 0.04 m from a goal's edge and 0.05 m from a collection point's edge, and the polyline is
string-pulled. Both steps minimise `length / v_max + Σ rotation / ω_max`, which is the exact driving time for
this kinematic model.

### Trajectories and tracking (`trajectory.py`)
- The reference is rotate-in-place then drive straight at full speed. Since `v/2 + ω/4 ≤ 1`, this already
  meets the time lower bound for a polyline. Reverse driving is allowed, so no corner costs more than 90°.
- Arrival times at pickup and delivery vertices are aligned to the 0.1 s command grid. Without this, the
  tracker would cut a reversal short and could miss a goal near the disc edge.
- `track_command` is a dead-beat arc tracker that targets the reference pose one command step ahead. The
  planner's rollout and the agents use this same function.

### Coordination (`timing.py`, `planner.py`)
- Coordination uses path–velocity decomposition with priorities. Robot *k* keeps its path and chooses, each
  command step, whether to advance, wait, or back up. A breadth-first search over (time, progress) finds the
  earliest safe arrival against the robots already planned, keeping a 1.32 m centre distance. Backtracking
  waits as late as possible, so progress happens as early as possible.
- **Parking:** if a robot's final pose blocks a later robot (for example both finish at the same delivery
  spot), it gets a leg to the nearest spot clear of every other path.
  **Evasion:** if a robot's start pose is in an earlier robot's way, it first drives to such a spot.
- **Search:** the top 6 annealing candidates are each tried with heuristic priority orders, then more orders
  are tried for the most promising ones. Every coordinated plan is rolled out at 0.01 s and checked for static
  clearance and robot-to-robot distance. Pickups, deliveries, capacities and the score are replayed exactly,
  and the best verified plan wins.
- **Budget:** a 15 s soft budget, extended up to 45 s if nothing valid has been found yet. The global
  planning penalty only starts at 60 s.

### Agent (`agent.py`)
- `GlobalPlanMessage` (Pydantic) carries each robot's reference pose (x, y, ψ) at every command step, plus the
  routes and the predicted score.
- `get_commands` tracks the robot's own reference, about 1 ms per call. A safety layer stops the robot if
  another robot is observed off its plan and the next step would bring them close. The method never raises.
- **Fallbacks:**
  - If the planner crashes, it is retried with path refinement turned off; if that also fails, every robot
    stands still.
  - If no coordinated plan exists at all, a **reactive** mode is used: each robot advances along its reference
    only when the next step is clear, and higher-ranked robots have priority. This never triggered on any
    generated config.

## Results

Official pipeline (`main.py -e 14`) on the public cases: every goal delivered, no collisions.

| Case | Topology | Score | Completion time |
|---|---|---|---|
| config_0 | maze, 1 robot, 1 goal | 320.6 | 37.5 s |
| config_1 | warehouse, 1 robot, 5 goals | 978.9 | 29.2 s |
| config_2 | warehouse, 4 robots, 6 goals | 1182.2 | 16.1 s |
| config_3 | freespace, 3 robots, 12 goals | 1983.8 | 22.1 s |

For reference, the TA baseline on the *private* cases averages 1289.6 (freespace about 1750, single robot
700–950, warehouse about 1300). The private instances differ from these, so this is not a direct comparison.

Generated configs (`tests/ex14/make_configs.py`):

| Set | Configs | Valid and complete |
|---|---|---|
| dev (freespace / warehouse / single / maze) | 31 | 30 (the 31st is a maze that cannot be finished in 60 s) |
| stress | 40 | 40 |
| hard (6–8 robots, up to 20 goals, narrow aisles) | 12 | 12 |

Parameter studies (planner only, dev set):
- A 12 s budget scores the same as 35 s.
- A 0.05 m static margin breaks validity, and a 0.06 m robot margin gains only +0.35 on average, so the margins
  stay at 0.10 m and 0.12 m.
- Smaller pickup/delivery insets gain +1.5 on average.

## Tests and tools (`tests/ex14/`)

- 34 fast unit tests, run with `pytest tests/ex14 -m "not slow" -n 4`. They cover the geometry,
  trajectories/tracker (including against the `dg_commons` model), the scheduler, routing (DP checked against
  brute force), refinement, the planner (validity, capacity replay, parking) and the agent.
- 26 slow closed-loop tests, run with `-m slow`. They cover the public cases with score floors, the local
  configs, and planner prediction == simulator score.
- `run_scenarios.py` runs the official simulator and scorer headless. `plan_only.py` (with `--set`, `--json`)
  gives fast score predictions, and `compare.py` compares runs side by side.
