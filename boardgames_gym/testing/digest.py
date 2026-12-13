"""One number for what an env does: the same in every process, or the game is not deterministic.

``python -m boardgames_gym.testing.digest ENV_ID [--import MODULE]`` prints it. The
conformance suite runs that in two processes with different ``PYTHONHASHSEED``s and compares
what they print: a game that orders anything by iterating over a set gives two numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import zlib

import numpy as np

from ..core.buttons import BUTTON_COUNT
from ..core.rng import Draws, mix
from ..env import BoardEnv
from ..game import envs, make_game
from ..problems.files import packs_for
from ..problems.model import Pack

#: Episodes a digest plays, and the ticks each lasts at most.
EPISODES, TICKS = 3, 600


def presses(seed: int, ticks: int, one_in: int = 8) -> list[np.ndarray]:
    """``ticks`` actions of buttons held at random, the same for the same ``seed`` everywhere:
    each button is down one tick in ``one_in``."""
    draws = Draws(seed)
    return [np.array([draws.below(one_in) == 0 for _ in range(BUTTON_COUNT)], np.int8)
            for _ in range(ticks)]


def make(env_id: str, **arguments) -> BoardEnv:
    """The env that ``env_id`` names, made with ``arguments`` over its own."""
    game, rules = envs()[env_id]
    return BoardEnv(game, **{**rules, **arguments})


def attempt_seconds(pack: Pack, response: float, other: float) -> float:
    """A length for the attempts at ``pack``'s problems that the longest of them fits in,
    when the time to answer is ``response`` seconds and the preview, each move of the script
    and the feedback take ``other`` seconds at most."""
    return max(problem.asked * response + (problem.scripted + 2) * other
               for problem in pack.problems) + 0.25


def digest(env_id: str) -> str:
    """The SHA-256 of what a few episodes of random presses give, games first, then attempts
    at the problems of each of the game's packs: every tick's sample, observation and scene,
    and what can be answered, in order."""
    hashed = hashlib.sha256()
    timing = {"fixation_seconds": [0.0, 0.1], "reply_seconds": 0.05, "feedback_seconds": 0.05}
    game, rules = envs()[env_id]
    envs_to_play = [make(env_id, side="random", **timing)]
    envs_to_play += [make(env_id, problems=name, order="shuffle", preview_seconds=0.05,
                          response_seconds=2.0, attempt_seconds=attempt_seconds(pack, 2.0, 0.05),
                          **timing)
                     for name, pack in packs_for(make_game(game, **rules)).items()]
    for env in envs_to_play:
        for episode in range(EPISODES):
            seed = mix(zlib.crc32(env_id.encode()), episode)
            observation, _ = env.reset(seed=seed % 2 ** 31)
            for action in presses(seed, TICKS):
                hashed.update(json.dumps(env.sample(), sort_keys=True).encode())
                hashed.update(repr(env.contents()).encode())
                hashed.update(" ".join(env.answers()).encode())
                for name in sorted(observation):
                    hashed.update(np.asarray(observation[name]).tobytes())
                observation, _, terminated, _, _ = env.step(action)
                if terminated:
                    break
            hashed.update(env.get_state())
    return hashed.hexdigest()


def save_frames(env_id: str, folder: str, frames: int = 6) -> list[str]:
    """Save ``frames`` frames of an episode of random presses as PNG files in ``folder``,
    spread over the episode, and return their paths: what a new game looks like."""
    import os

    import pygame
    env = make(env_id, render_mode="rgb_array", show_targets=True, fixation_seconds=0.0,
               reply_seconds=0.2, feedback_seconds=0.2)
    env.reset(seed=1)
    shots = [env.render()]
    for action in presses(zlib.crc32(env_id.encode()), 4000):
        terminated = env.step(action)[2]
        shots.append(env.render())
        if terminated:
            break
    os.makedirs(folder, exist_ok=True)
    paths = []
    for shot in range(frames):
        frame = shots[shot * (len(shots) - 1) // max(frames - 1, 1)]
        path = os.path.join(folder, f"{env_id}-{shot}.png")
        pygame.image.save(pygame.image.frombuffer(frame.tobytes(), frame.shape[1::-1], "RGB"),
                          path)
        paths.append(path)
    return paths


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("env_id")
    parser.add_argument("--import", dest="modules", action="append", default=[],
                        help="a module to import first: where a game outside the package "
                             "registers itself")
    options = parser.parse_args(arguments)
    for module in options.modules:
        importlib.import_module(module)
    print(digest(options.env_id))


if __name__ == "__main__":
    main()
