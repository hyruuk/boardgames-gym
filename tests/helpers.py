"""What several test files do: make an env, press a button, wait."""

from __future__ import annotations

import numpy as np

from boardgames_gym.core.buttons import BUTTON_COUNT, BUTTONS
from boardgames_gym.env import BoardEnv
from boardgames_gym.testing.digest import make

IDLE = np.zeros(BUTTON_COUNT, np.int8)


def started(env_id: str, seed: int = 0, **arguments) -> BoardEnv:
    """An env that was reset and stepped once with no button down, so that its next press
    counts (an episode takes every button as held at its start)."""
    env = make(env_id, **{"reply_seconds": 0.1, "feedback_seconds": 0.1, **arguments})
    env.reset(seed=seed)
    env.step(IDLE)
    return env


def press(env: BoardEnv, *names: str) -> dict:
    """Press the named buttons together for one tick, let go for one, and return the sample
    of the tick they went down on."""
    action = IDLE.copy()
    for name in names:
        action[BUTTONS.index(name)] = 1
    env.step(action)
    sample = env.sample()
    if sample["phase"] != "done":
        env.step(IDLE)
    return sample


def wait(env: BoardEnv, ticks: int = 1) -> dict:
    """Step ``ticks`` times with no button down, and return the last sample."""
    for _ in range(ticks):
        env.step(IDLE)
    return env.sample()


def wait_for(env: BoardEnv, phase: str, limit: int = 2000) -> dict:
    """Step with no button down until the env is in ``phase``."""
    for _ in range(limit):
        if env.sample()["phase"] == phase:
            return env.sample()
        env.step(IDLE)
    raise AssertionError(f"no {phase} phase in {limit} ticks: {env.sample()}")
