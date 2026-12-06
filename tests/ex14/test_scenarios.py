"""Closed-loop simulations with the official simulator and scoring (slow)."""
import pytest

from scenario_utils import EX14_DEF, LOCAL_CONFIGS, load, run_config

PUBLIC = ["config_0.yaml", "config_1.yaml", "config_2.yaml", "config_3.yaml"]
# conservative lower bounds (current solution scores: 321, 978, 1181, 1982)
MIN_SCORE = {"config_0.yaml": 300, "config_1.yaml": 950, "config_2.yaml": 1150, "config_3.yaml": 1950}


@pytest.mark.slow
@pytest.mark.parametrize("name", PUBLIC)
def test_public_config(name):
    ctx, avg, per, score, _ = run_config(load(EX14_DEF / name))
    assert avg.num_collided_players == 0
    assert avg.num_goals_delivered == len(ctx.shared_goals_manager.all_goals)
    assert avg.task_accomplishment_time < 60
    assert avg.avg_computation_time < 0.05
    assert score >= MIN_SCORE[name]


LOCAL = sorted(p.name for p in LOCAL_CONFIGS.glob("*.yaml"))


@pytest.mark.slow
@pytest.mark.parametrize("name", LOCAL)
def test_local_config_no_collision(name):
    ctx, avg, per, score, _ = run_config(load(LOCAL_CONFIGS / name))
    assert avg.num_collided_players == 0
    # every goal that the planner considers reachable in time is delivered
    if not name.startswith(("single_3", "maze_100")):
        assert avg.num_goals_delivered == len(ctx.shared_goals_manager.all_goals)


@pytest.mark.slow
@pytest.mark.parametrize("name", PUBLIC + [f"../../../../../tests/ex14/configs/{n}" for n in LOCAL[:4]])
def test_planner_prediction_matches_simulation(name):
    """The planner's exact rollout predicts the official score (up to computation-time effects)."""
    from scenario_utils import world_from_config

    from pdm4ar.exercises.ex14.planner import CentralPlanner, PlannerParams

    path = EX14_DEF / name
    cfg = load(path)
    plan = CentralPlanner(world_from_config(cfg), PlannerParams()).plan()
    ctx, avg, per, score, _ = run_config(cfg)
    assert score == pytest.approx(plan.outcome.score, abs=1.0)
