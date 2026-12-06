"""
Headless closed-loop runner for ex14 scenarios (no video / report), in parallel.

    python tests/ex14/run_scenarios.py                         # public cases (config_0..3)
    python tests/ex14/run_scenarios.py tests/ex14/configs/*.yaml

Prints one line per scenario (score and metric breakdown) and the average score.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _run_one(path):
    logging.disable(logging.WARNING)
    import warnings

    warnings.filterwarnings("ignore")
    from scenario_utils import run_config, load

    try:
        ctx, avg, per, score, wall = run_config(load(path))
    except Exception as e:  # report and continue with the other scenarios
        import traceback

        return {"name": Path(path).name, "score": 0.0, "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"}
    n_goals = len(ctx.shared_goals_manager.all_goals)
    return {
        "name": Path(path).name,
        "score": score,
        "avg": avg,
        "n_goals": n_goals,
        "wall": wall,
        "per": per,
    }


def resolve(p: str) -> Path:
    from scenario_utils import EX14_DEF

    path = Path(p)
    if path.exists():
        return path
    return EX14_DEF / p


def main(argv=None):
    from scenario_utils import PUBLIC, summary

    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--per-player", action="store_true")
    args = ap.parse_args(argv)
    paths = [resolve(p) for p in args.configs] or PUBLIC
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(_run_one, [str(p) for p in paths]))
    n_fail = 0
    for r in results:
        if "error" in r:
            n_fail += 1
            print(f"ERR  {r['name']:<32} {r['error']}")
            continue
        avg = r["avg"]
        ok = avg.num_collided_players == 0 and avg.task_accomplishment_time < avg.max_sim_time
        n_fail += not ok
        print(f"{'OK ' if ok else 'FAIL'} {r['name']:<32} score={r['score']:8.2f} goals={r['n_goals']:2d} "
              f"{summary(avg)} wall={r['wall']:.0f}s")
        if args.per_player:
            for pm in r["per"]:
                print(f"       {pm.player_name}: deliv={pm.num_goal_delivered} rev={pm.revenue:.1f} "
                      f"coll={pm.collided} dist={pm.travelled_distance:.1f} comp={pm.avg_computation_time:.4f}")
    scores = [r["score"] for r in results]
    print(f"average score {sum(scores) / len(scores):.2f} over {len(scores)} scenarios; failures: {n_fail}")
    return results


if __name__ == "__main__":
    main()
