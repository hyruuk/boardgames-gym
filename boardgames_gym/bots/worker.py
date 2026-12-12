"""A bot in a process of its own, so that a search does not hold up the ticks.

A bot that searches can take longer than a tick to answer. The env asks it for its move when
the participant has played, goes on ticking, and takes the answer when the move is due: the
frames in between are on time, and the move is the same as if it had been worked out at once,
since it follows from the state and the seed alone.

``python -m boardgames_gym.bots.worker`` is that process. It reads one line of JSON a request
and writes one line a move: first which game, rules and bot; then, for each move asked for,
the position a game started from, the moves played since, and the seed.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import weakref
from typing import Any

from ..game import Game, make_game
from .registry import make, resolve


class Worker:
    """The other end of that process, for one game and one bot.

    :param game: the game the bot plays, with its rules.
    :param spec: the bot's spec.
    :raises RuntimeError: the process does not start, or cannot make the game or the bot.
    """

    def __init__(self, game: Game, spec: str) -> None:
        self._waiting = False
        self._process = subprocess.Popen(
            [sys.executable, "-m", "boardgames_gym.bots.worker"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
                 "PYGAME_HIDE_SUPPORT_PROMPT": "1"})
        self._finalizer = weakref.finalize(self, _stop, self._process)
        self._send({"module": type(game).__module__, "game": game.name,
                    "rules": game.describe(), "spec": spec})
        self._receive()

    def ask(self, start: str, moves: list[str], seed: int) -> None:
        """Ask for the bot's move after ``moves``, played from the position ``start``."""
        if self._waiting:
            self._receive()     # a move asked for and never taken: it is for a game left
        self._send({"start": start, "moves": list(moves), "seed": seed})
        self._waiting = True

    def answer(self) -> str:
        """The move asked for last, once it is there.

        :raises RuntimeError: no move was asked for, the bot failed, or its process ended.
        """
        if not self._waiting:
            raise RuntimeError("no move was asked of the bot")
        self._waiting = False
        return self._receive()["move"]

    def close(self) -> None:
        """End the process."""
        self._finalizer()

    def _send(self, message: dict[str, Any]) -> None:
        try:
            self._process.stdin.write(json.dumps(message) + "\n")
            self._process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise RuntimeError(f"the bot's process has ended "
                               f"(exit code {self._process.poll()})") from None

    def _receive(self) -> dict[str, Any]:
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError(f"the bot's process has ended (exit code {self._process.wait()})")
        answer = json.loads(line)
        if "error" in answer:
            raise RuntimeError(f"the bot's process failed: {answer['error']}")
        return answer


def _stop(process: subprocess.Popen) -> None:
    """End ``process``: at the end of its input it stops by itself."""
    for stream in (process.stdin, process.stdout):
        try:
            stream.close()
        except OSError:
            pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def serve() -> None:
    """Answer the requests that come on the standard input, until it ends."""
    requests, answers = sys.stdin, sys.stdout
    # Whatever a game or a library prints must not be taken for an answer.
    sys.stdout = sys.stderr

    def say(message: dict[str, Any]) -> None:
        answers.write(json.dumps(message) + "\n")
        answers.flush()

    try:
        first = json.loads(requests.readline())
        importlib.import_module(first["module"])    # where the game registers itself
        game = make_game(first["game"], **first["rules"])
        bot = make(resolve(first["spec"], game), game)
    except Exception as error:      # whatever it is, the env has to hear of it
        say({"error": repr(error)})
        return
    say({"ready": True})
    start, played, state = None, [], None
    for line in requests:
        request = json.loads(line)
        try:
            moves = request["moves"]
            if request["start"] != start or moves[:len(played)] != played:
                start, played, state = request["start"], [], game.decode(request["start"])
            for move in moves[len(played):]:
                state = game.apply(state, move)
            played = list(moves)
            say({"move": bot.choose(game, state, request["seed"])})
        except Exception as error:
            say({"error": repr(error)})
            start = None


if __name__ == "__main__":
    serve()
