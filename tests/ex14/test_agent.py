"""Agent / global planner interface tests (message round trip, command limits, safety layer)."""
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

from pdm4ar.exercises.ex14.agent import GlobalPlanMessage, Pdm4arAgent


def make_agent(targets, others=None):
    from dg_commons.sim.models.diff_drive_structures import DiffDriveGeometry, DiffDriveParameters

    ag = Pdm4arAgent()
    ag.on_episode_init(
        SimpleNamespace(
            my_name="PDM4AR_1",
            model_geometry=DiffDriveGeometry.default(),
            model_params=DiffDriveParameters.default(omega_limits=(-10, 10)),
        )
    )
    msg = GlobalPlanMessage(
        names=["PDM4AR_1", *(others or {}).keys()],
        targets={"PDM4AR_1": np.asarray(targets).tolist(), **{k: np.asarray(v).tolist() for k, v in (others or {}).items()}},
    )
    ag.on_receive_global_plan(msg.model_dump_json())
    return ag


def obs(t, players):
    from dg_commons.sim.models.diff_drive import DiffDriveState

    return SimpleNamespace(
        time=Decimal(str(t)),
        players={n: SimpleNamespace(state=DiffDriveState(*p)) for n, p in players.items()},
    )


def test_follows_reference_and_respects_limits():
    tg = np.array([[0, 0, 0], [0.2, 0, 0], [0.4, 0, 0]])
    ag = make_agent(tg)
    cmd = ag.get_commands(obs(0.0, {"PDM4AR_1": (0, 0, 0)}))
    assert cmd.omega_l == pytest.approx(10.0) and cmd.omega_r == pytest.approx(10.0)
    # beyond the plan: stand still
    cmd = ag.get_commands(obs(0.3, {"PDM4AR_1": (0.4, 0, 0)}))
    assert cmd.omega_l == 0 and cmd.omega_r == 0
    # a large error is saturated to the wheel limits
    cmd = ag.get_commands(obs(0.0, {"PDM4AR_1": (-3, 0, 0)}))
    assert max(abs(cmd.omega_l), abs(cmd.omega_r)) <= 10 + 1e-9


def test_safety_stop_for_off_plan_robot():
    tg = np.array([[0, 0, 0], [0.2, 0, 0], [0.4, 0, 0]])
    other_plan = np.array([[5, 5, 0]] * 3)
    ag = make_agent(tg, {"PDM4AR_2": other_plan})
    # the other robot is far from its plan and right in front of us: stop
    cmd = ag.get_commands(obs(0.0, {"PDM4AR_1": (0, 0, 0), "PDM4AR_2": (1.3, 0, 0)}))
    assert cmd.omega_l == 0 and cmd.omega_r == 0
    # on its plan (even if close): trust the plan
    ag2 = make_agent(tg, {"PDM4AR_2": np.array([[1.3, 0, 0]] * 3)})
    cmd = ag2.get_commands(obs(0.0, {"PDM4AR_1": (0, 0, 0), "PDM4AR_2": (1.3, 0, 0)}))
    assert cmd.omega_l > 0


def test_global_plan_message_round_trip():
    msg = GlobalPlanMessage(names=["a"], targets={"a": [[0.0, 1.0, 2.0]]}, routes={"a": ["g1"]}, predicted_score=3.0)
    back = GlobalPlanMessage.model_validate_json(msg.model_dump_json())
    assert back == msg
