"""
Run only the global planner on configs (no simulator); its exact rollout predicts the official score.

    python tests/ex14/plan_only.py tests/ex14/configs/*.yaml [--set route_budget=3]
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))


def plan_one(args):
    path, overrides = args
    import dataclasses
    import logging

    logging.disable(logging.WARNING)
    from scenario_utils import load, world_from_config

    from pdm4ar.exercises.ex14.planner import CentralPlanner, PlannerParams

    w = world_from_config(load(path))
    params = dataclasses.replace(PlannerParams(), **overrides)
    t = time.perf_counter()
    try:
        cp = CentralPlanner(w, params)
        plan = cp.plan()
    except Exception as e:
        import traceback

        return {"name": Path(path).name, "error": traceback.format_exc()}
    o = plan.outcome
    return {
        "name": Path(path).name,
        "time": time.perf_counter() - t,
        "score": o.score if o else float("nan"),
        "valid": bool(o and o.valid),
        "complete": o.complete_time if o else None,
        "R": len(w.names),
        "G": len(w.goals),
        "coll": o.collisions[:2] if o else ["no plan"],
        "log": cp.log,
        "info": {k: v for k, v in plan.info.items() if k != "log"},
    }


def main(argv=None):
    from run_scenarios import resolve

    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--json", type=Path, default=None, help="write {config: score} to this file")
    args = ap.parse_args(argv)
    from scenario_utils import PUBLIC

    overrides = {k: ast.literal_eval(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    paths = [resolve(p) for p in args.configs] or PUBLIC
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        res = list(ex.map(plan_one, [(str(p), overrides) for p in paths]))
    tot = 0.0
    bad = 0
    for r in res:
        if "error" in r:
            print(f"ERR {r['name']}\n{r['error']}")
            bad += 1
            continue
        ok = r["valid"] and r["complete"] is not None
        bad += not ok
        tot += r["score"]
        print(f"{'OK ' if ok else 'BAD'} {r['name']:<20} R={r['R']} G={r['G']:2d} score={r['score']:8.2f} "
              f"T={r['complete'] if r['complete'] is None else round(r['complete'], 2)} plan={r['time']:.1f}s "
              f"{r['info']} {'' if ok else r['coll']}")
        if args.verbose:
            print("    " + "\n    ".join(r["log"]))
    print(f"mean score {tot / max(1, len(res)):.2f}  bad={bad}/{len(res)}")
    if args.json:
        import json

        args.json.write_text(json.dumps({r["name"]: (r.get("score"), r.get("valid"), r.get("time")) for r in res}))


if __name__ == "__main__":
    main()
