"""Wrappers for agents.

:class:`MoveActions` lets an agent that thinks in moves play the env that people play with
buttons: it presses the buttons for it. What the env logs is then the same as for a person:
presses, tick by tick.
"""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np

from .core.buttons import BUTTON_COUNT


class MoveActions(gymnasium.Wrapper):
    """An action is an answer: one of ``info["answers"]``. In a game, and in a problem that
    asks for a move, that is a move in the game's notation (``e2e4``, ``c``), and
    ``info["legal_moves"]`` lists them too. In the other problems it is the move of one of
    the candidates, ``yes`` or ``no``, or the cell to bring the cursor to.

    A step presses the buttons that give the answer, each for one tick with one tick between
    them (:meth:`boardgames_gym.env.BoardEnv.presses`), then steps with no button held until
    the agent is asked again or the episode is over, and returns what the last of those
    ticks gave, with the rewards of all of them added up. ``reset`` steps in the same way to
    the first time the agent is asked: through a fixation and a preview, and through the
    opponent's move when the opponent starts.
    """

    def __init__(self, env: gymnasium.Env) -> None:
        super().__init__(env)
        self.action_space = gymnasium.spaces.Text(min_length=1, max_length=64)
        self._idle = np.zeros(BUTTON_COUNT, np.int8)

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        self.env.reset(seed=seed, options=options)
        # One tick with every button up first: at its start an episode takes them all as
        # held, so that a button still down from the episode before counts for nothing.
        observation, _, terminated, _, info = self.env.step(self._idle)
        observation, _, _, info = self._wait(observation, 0.0, terminated, info)
        return observation, self._with_moves(info)

    def step(self, action: str) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """:raises ValueError: ``action`` is none of the answers that can be given now."""
        observation, reward, terminated, info = None, 0.0, False, {}
        for button in self.env.unwrapped.presses(action):
            for held in (True, False):
                buttons = self._idle.copy()
                buttons[button] = held
                observation, gained, terminated, _, info = self.env.step(buttons)
                reward += gained
                if terminated:
                    return observation, reward, True, False, self._with_moves(info)
        observation, reward, terminated, info = self._wait(observation, reward, terminated, info)
        return observation, reward, terminated, False, self._with_moves(info)

    def _wait(self, observation: Any, reward: float, terminated: bool,
              info: dict[str, Any]) -> tuple[Any, float, bool, dict[str, Any]]:
        """Step with no button held until the agent is to move or the episode is over."""
        while not terminated and info["phase"] != "response":
            observation, gained, terminated, _, info = self.env.step(self._idle)
            reward += gained
        return observation, reward, terminated, info

    def _with_moves(self, info: dict[str, Any]) -> dict[str, Any]:
        env = self.env.unwrapped
        return {**info, "answers": env.answers(), "legal_moves": env.legal_moves()}
