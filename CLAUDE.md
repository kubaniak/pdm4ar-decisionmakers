# PDM4AR exercises — working notes

- Python env: `.venv/` (Poetry, Python 3.11) is created by the cloud environment's setup script.
  Always use `.venv/bin/python`. `MPLBACKEND=agg` and `DISABLE_CONTRACTS=1` are set in the environment.
- Run an exercise with the official report: `.venv/bin/python src/pdm4ar/main.py -e 13` → `out/13/index.html`
  (public cases selected in `src/pdm4ar/exercises_def/ex13/get_config.py`).
- Only `src/pdm4ar/exercises/exNN/` is submitted; do not modify `exercises_def/` (simulator, evaluation,
  official configs).

## Exercise 13 (robust spaceship docking)

Solution: `src/pdm4ar/exercises/ex13/`
- `spaceship.py` SymPy dynamics; `discretization.py` adds `BatchFirstOrderHold` (vectorised FOH, used by the planner;
  the template `FirstOrderHold` B matrices are inaccurate)
- `geometry.py` ship circle cover, analytic obstacles + gradients, exact shapely clearance
- `planner.py` SCvx (cvxpy/CLARABEL, DPP-compiled once), multi-start initial plan, warm-started replans
- `tracker.py` TV-LQR + disturbance observer/feed-forward; `agent.py` replanning policy

Tests / tools (`tests/ex13/`, need `pytest`, `pytest-xdist`):
- fast unit tests: `.venv/bin/python -m pytest tests/ex13 -m "not slow" -n 4`
- closed-loop scenarios: `.venv/bin/python -m pytest tests/ex13 -m slow -n 4` (several minutes)
- headless runner with scores: `.venv/bin/python tests/ex13/run_scenarios.py [configs...]` (default: public cases)
- one scenario verbosely (replans, collisions): `.venv/bin/python tests/ex13/diagnose.py cfg.yaml`
- regenerate local configs: `.venv/bin/python tests/ex13/make_configs.py`;
  random disturbance stress set: `... make_configs.py --stress 48 --out <dir>`

Gotcha: dg_commons' `Simulator` keeps `disabled_players` etc. as class attributes — after a collision every later
simulation in the same process is broken. `tests/ex13/scenario_utils.run_simulation` resets them.

## Exercise 14 (multi-agent goal collection)

Template synced from the PDM4AR/exercises `master` (remote `template`); `exercises_def/ex14/` has `scoring/`,
`simulation/`, `test_cases/` sub-packages. Public cases: `test_cases/config_0..3.yaml`.

Solution: `src/pdm4ar/exercises/ex14/` — everything is planned centrally in `Pdm4arGlobalPlanner.send_plan`,
agents only track their broadcast reference (dynamics are deterministic, so the plan is executed exactly).
- `geometry.py` free space (obstacles inflated by radius+0.1), visibility roadmap between key points
  (robot starts, goals, collection-point samples); paths avoid foreign goal discs (else they'd be auto-picked)
- `routing.py` task allocation: exact DP for when to deliver (capacity batches) + simulated annealing over
  assignment/order; objective = official score model (assigned goals only go to their robot)
- `refine.py` moves pickup/delivery points inside their discs, string-pulls polylines (time = len/2 + rot/4)
- `trajectory.py` rotate-then-drive nominal trajectory (reverse driving allowed), event vertices aligned to the
  0.1 s grid, dead-beat tracker `track_command` (shared by planner rollout and agent), exact arc rollout
- `timing.py` prioritised time-scaling (wait/forward/back along own path) against earlier robots
- `planner.py` orchestration: candidates x priority orders, parking/evasion legs for blocking robots, exact
  rollout + replay of pickup/delivery rules and score (matches the simulator within ~0.05 points);
  15 s soft budget (45 s if nothing valid); last resort "reactive" mode
- `agent.py` message (reference poses per robot at every command step), tracker, safety stop

Tests / tools (`tests/ex14/`):
- unit tests: `.venv/bin/python -m pytest tests/ex14 -m "not slow" -n 4`; closed loop: `-m slow`
- headless official simulation + score: `.venv/bin/python tests/ex14/run_scenarios.py [configs...]`
- planner only (predicts the score, fast): `.venv/bin/python tests/ex14/plan_only.py cfgs... [--set k=v] [--json f]`,
  compare runs: `tests/ex14/compare.py a.json b.json`
- configs: `tests/ex14/make_configs.py [--n N --seed S --out DIR] [--hard]` (freespace / warehouse / single / maze)

Gotcha: import `pdm4ar.exercises_def.ex14.ex14` before `pdm4ar.exercises.ex14.agent` (circular import otherwise);
`Simulator` class attributes must be reset between runs (`tests/ex14/scenario_utils.run_simulation`).
