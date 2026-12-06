import logging
import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.disable(logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

# the exercise definition must be imported before the agent module (as in the official pipeline)
import pdm4ar.exercises_def.ex14.ex14  # noqa: E402,F401


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: closed-loop simulations / full planning of whole scenarios (minutes)")


@pytest.fixture(scope="session")
def kin():
    from pdm4ar.exercises.ex14.trajectory import Kin

    return Kin(wheelbase=1.0, wheelradius=0.2, omega_max=10.0, radius=0.6)


@pytest.fixture(scope="session")
def warehouse_world():
    from scenario_utils import EX14_DEF, load, world_from_config

    return world_from_config(load(EX14_DEF / "config_2.yaml"))
