"""A bot in a process of its own, so that a search does not hold up the ticks.

A bot that searches can take longer than a tick to answer. The env asks it for its move when
the participant has played, goes on ticking, and takes the answer when the move is due: the
frames in between are on time, and the move is the same as if it had been worked out at once,
since it follows from the state and the seed alone.

A move that is due and not there yet is waited for. What steps the env can ask first whether
it is there (:meth:`Worker.ready`), and step only then: a window stays alive that way, and
the episode is the same, since it counts ticks and reads no clock.

``python -m boardgames_gym.bots.worker`` is that process. It reads one line of JSON a request
and writes one line a move: first which game, rules and bot; then, for each move asked for,
the position a game started from, the moves played since, and the seed. A request may name
another bot (``spec``): the process plays as that one from then on. A bot that learns is
handed its memory with each request, and a request can ask for the memory after a game.
"""

from __future__ import annotations

import importlib
import json
import os
import queue
import subprocess
import sys
import threading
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
        self._first = {"module": type(game).__module__, "game": game.name,
                       "rules": game.describe(), "spec": spec}
        self._asked: dict[str, Any] | None = None       # the request not answered for yet
        #: What the bot noted of the move taken last with :meth:`answer`; None for nothing.
        self.notes: Any = None
        self._start()

    def _start(self) -> None:
        """Start the process, and wait until it has made the game and the bot."""
        self._process = subprocess.Popen(
            [sys.executable, "-m", "boardgames_gym.bots.worker"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
                 "PYGAME_HIDE_SUPPORT_PROMPT": "1"})
        # A thread reads what the process writes, so that asking whether a move is there
        # never waits, on any system.
        self._answers: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._reader = threading.Thread(target=_read, args=(self._process.stdout, self._answers),
                                        daemon=True)
        self._reader.start()
        self._finalizer = weakref.finalize(self, _stop, self._process, self._reader)
        self._send(self._first)
        self._take()

    def ask(self, start: str, moves: list[str], seed: int, spec: str | None = None,
            memory: Any = None) -> None:
        """Ask for the bot's move after ``moves``, played from the position ``start``. It
        never waits: a move asked for before and never taken is given up.

        :param spec: the bot that is asked, when it is not the one the process was started
            with: the process plays as that bot until another is named.
        :param memory: what a bot that learns has kept of the games before.
        """
        self._ask({"start": start, "moves": list(moves), "seed": seed, "memory": memory,
                   "spec": self._first["spec"] if spec is None else spec})

    def ask_to_learn(self, start: str, moves: list[str], memory: Any, player: int,
                     spec: str | None = None) -> None:
        """Ask for the memory of a bot that learns, once the game of ``moves`` from the
        position ``start`` is over. It never waits, as :meth:`ask` does not.

        :param memory: what the bot had kept before that game.
        :param player: the player the bot was in it.
        """
        self._ask({"learn": True, "start": start, "moves": list(moves), "memory": memory,
                   "player": player, "spec": self._first["spec"] if spec is None else spec})

    def _ask(self, request: dict[str, Any]) -> None:
        if self._asked is not None:
            if request == self._asked:
                return                      # asked already: its answer is on the way
            self._give_up()
        self._send(request)
        self._asked = request

    def _give_up(self) -> None:
        """Let go of an answer that was asked for and that nobody will take."""
        if self.ready():
            self._answers.get()             # there, and for a game that was left
        else:
            self.close()                    # the process is at it: a new one takes its place
            self._start()
        self._asked = None

    def ready(self) -> bool:
        """Whether :meth:`answer` or :meth:`learnt` returns at once: what was asked for is
        there, or the process has failed, or nothing was asked."""
        return self._asked is None or not self._answers.empty() or not self._reader.is_alive()

    def answer(self) -> str:
        """The move asked for last, waited for until it is there.

        :raises RuntimeError: no move was asked for, the bot failed, or its process ended.
        """
        if self._asked is None or "learn" in self._asked:
            raise RuntimeError("no move was asked of the bot")
        self._asked = None
        answer = self._take()
        self.notes = answer.get("notes")
        return answer["move"]

    def learnt(self) -> Any:
        """The memory asked for last, waited for until it is there.

        :raises RuntimeError: no memory was asked for, the bot failed, or its process ended.
        """
        if self._asked is None or "learn" not in self._asked:
            raise RuntimeError("no memory was asked of the bot")
        self._asked = None
        return self._take()["memory"]

    def close(self) -> None:
        """End the process, without waiting for what it is at."""
        if self._asked is not None and not self.ready():
            self._process.kill()
        self._asked = None
        self._finalizer()

    def _send(self, message: dict[str, Any]) -> None:
        try:
            self._process.stdin.write(json.dumps(message) + "\n")
            self._process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise RuntimeError(f"the bot's process has ended "
                               f"(exit code {self._process.poll()})") from None

    def _take(self) -> dict[str, Any]:
        """The next line of the process, waited for."""
        while True:
            try:
                line = self._answers.get(timeout=0.5)
                break
            except queue.Empty:
                if not self._reader.is_alive() and self._answers.empty():
                    line = None             # ended, and its last word was taken before
                    break
        if line is None:
            raise RuntimeError(f"the bot's process has ended (exit code {self._process.wait()})")
        answer = json.loads(line)
        if "error" in answer:
            raise RuntimeError(f"the bot's process failed: {answer['error']}")
        return answer


def _read(stream: Any, answers: queue.SimpleQueue) -> None:
    """Pass on each line the process writes, and None once it has ended."""
    try:
        for line in stream:
            answers.put(line)
    except (OSError, ValueError):
        pass                                # the stream was closed under it
    answers.put(None)


def _stop(process: subprocess.Popen, reader: threading.Thread) -> None:
    """End ``process``: at the end of its input it stops by itself."""
    try:
        process.stdin.close()
    except OSError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    reader.join(timeout=2)                  # it has read up to the end of what was written
    try:
        process.stdout.close()
    except OSError:
        pass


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
        spec = first["spec"]
        bot = make(resolve(spec, game), game)
    except Exception as error:      # whatever it is, the env has to hear of it
        say({"error": repr(error)})
        return
    say({"ready": True})
    start, played, state = None, [], None
    for line in requests:
        request = json.loads(line)
        try:
            if request.get("spec", spec) != spec:
                # Another bot from now on; the one before is let go, with what it runs.
                spec = request["spec"]
                bot = make(resolve(spec, game), game)
            moves = request["moves"]
            if request["start"] != start or moves[:len(played)] != played:
                start, played, state = request["start"], [], game.decode(request["start"])
            for move in moves[len(played):]:
                state = game.apply(state, move)
            played = list(moves)
            if request.get("learn"):
                say({"memory": bot.learn(game, state, request["memory"], request["player"])})
                continue
            learnt = (request.get("memory"),) if getattr(bot, "learns", False) else ()
            move = bot.choose(game, state, request["seed"], *learnt)
            noted = getattr(bot, "notes", None)
            say({"move": move, "notes": None if noted is None else noted()})
        except Exception as error:
            say({"error": repr(error)})
            start = None


if __name__ == "__main__":
    serve()
