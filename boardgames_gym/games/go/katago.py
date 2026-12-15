"""KataGo as an opponent that plays as people of a given rank play.

KataGo is a Go engine, free under an MIT licence (https://github.com/lightvector/KataGo). Its
author trained one of its networks on games between people, to say which move a player of a
given rank would play: from 20 kyu, a beginner, to 9 dan. This package brings neither: it
runs the ``katago`` program that is on the computer, with that network, which
``python -m boardgames_gym.games.go.katago`` fetches from KataGo's own release.

For each move the network is asked once what a player of the rank would play, and a move is
drawn as likely as the network says, with a draw from the bot's seed: the same position and
seed give the same move, on the same computer. The network looks at the position alone, not
at the moves that led to it.

The network was trained on full boards, and it does not end a game well on a small one: it
would fill its own eyes before it passed. So this bot ends a game by the rules of Go's own
bots. It puts no stone in an eye of its own, and none that stands with one liberty and takes
nothing. It passes when no other move is left, when the other side has passed and the count
is its own or nothing on the board is in doubt, and first when nothing is in doubt and the
count is its own.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from boardgames_gym.bots import Unavailable
from boardgames_gym.core.rng import Draws
from boardgames_gym.games.go.bots import _taken, _wins_the_count
from boardgames_gym.games.go.playout import in_doubt

if TYPE_CHECKING:
    from boardgames_gym.games.go import Go, State

#: The network trained on games between people: its file, where KataGo's author gives it,
#: and its hash.
NETWORK = "b18c384nbt-humanv0.bin.gz"
NETWORK_URL = f"https://github.com/lightvector/KataGo/releases/download/v1.15.0/{NETWORK}"
NETWORK_SHA256 = "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5"
#: The ranks the network knows, the weakest first.
RANKS = (*(f"{kyu}k" for kyu in range(20, 0, -1)), *(f"{dan}d" for dan in range(1, 10)))
#: How KataGo is told to work: one search, one thread, the board turned one way only, and
#: nothing written but answers. The same question then has the same answer.
_SETTINGS = """logToStderr = false
logAllRequests = false
logAllResponses = false
logSearchInfo = false
reportAnalysisWinratesAs = BLACK
maxVisits = 1
numAnalysisThreads = 1
numSearchThreadsPerAnalysisThread = 1
nnMaxBatchSize = 1
nnCacheSizePowerOfTwo = 12
nnMutexPoolSizePowerOfTwo = 10
nnRandomize = false
"""
#: Go as this package plays it, in KataGo's words.
_RULES = {"ko": "SIMPLE", "scoring": "AREA", "tax": "NONE", "suicide": False,
          "hasButton": False, "whiteHandicapBonus": "0", "friendlyPassOk": False}
#: A position with no more points in doubt than a line of the board has, over this, is
#: settled.
_LINES_A_DOUBT = 4


def folder() -> Path:
    """Where this package keeps what it fetches for KataGo: in the place the system keeps
    what an app can fetch again."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "boardgames-gym" / "katago"


def found(given: str | Sequence[str] | None = None) -> list[str]:
    """The command that runs KataGo: the one given, else the one the variable
    ``BOARDGAMES_KATAGO`` holds (a program, with arguments if it takes some), else the
    ``katago`` found where programs are.

    :raises Unavailable: no such program is on this computer.
    """
    if given is not None and not isinstance(given, str):
        return list(given)
    named = given or os.environ.get("BOARDGAMES_KATAGO") or "katago"
    command = shlex.split(named, posix=os.name != "nt") or [""]
    program = shutil.which(command[0].strip('"'))
    if program is None:
        raise Unavailable(
            f"katago: no program {command[0]!r} on this computer. Install KataGo (brew install "
            f"katago, or https://github.com/lightvector/KataGo/releases), or give its path in "
            f"the variable BOARDGAMES_KATAGO")
    return [program, *(word.strip('"') for word in command[1:])]


def network_file(given: str | None = None) -> Path:
    """The file of the network trained on games between people: the one given, else the one
    the variable ``BOARDGAMES_KATAGO_NETWORK`` names, else the one :func:`fetch` has put in
    :func:`folder`.

    :raises Unavailable: the file is not there.
    """
    path = Path(given or os.environ.get("BOARDGAMES_KATAGO_NETWORK") or folder() / NETWORK)
    if not path.is_file():
        raise Unavailable(
            f"katago: no network {path}. Fetch it (99 MB) with: python -m "
            f"boardgames_gym.games.go.katago; or give the path of {NETWORK} in the variable "
            f"BOARDGAMES_KATAGO_NETWORK")
    return path


def fetch() -> Path:
    """Fetch the network from KataGo's release into :func:`folder`, unless it is there, and
    check its hash.

    :raises RuntimeError: what came is not the file this package was written with.
    """
    path = folder() / NETWORK
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(NETWORK_URL) as source, open(partial, "wb") as file:
            shutil.copyfileobj(source, file, 1 << 20)
        partial.replace(path)
    if _hash(path) != NETWORK_SHA256:
        raise RuntimeError(f"{path} is not the network this package was written with: its "
                           f"hash is {_hash(path)}, not {NETWORK_SHA256}. Remove it, and "
                           f"fetch it again")
    return path


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Engine:
    """KataGo's analysis engine, run as a program of its own.

    :param command: the program and its arguments.
    :param network: the file of the network it works with.
    :raises RuntimeError: the program does not start, or does not answer.
    """

    def __init__(self, command: Sequence[str], network: Path) -> None:
        settings = folder() / "analysis.cfg"
        settings.parent.mkdir(parents=True, exist_ok=True)
        settings.write_text(_SETTINGS, encoding="utf-8")
        self._command = [*command, "analysis", "-config", str(settings), "-model", str(network)]
        try:
            self._process = subprocess.Popen(
                self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        except OSError as error:
            raise RuntimeError(f"{self._command[0]} does not start: {error}") from None
        self._closer = weakref.finalize(self, _stop, self._process)
        self._asked = 0
        self.version = str(self._ask({"action": "query_version"}).get("version", ""))

    def _ask(self, question: dict[str, Any]) -> dict[str, Any]:
        self._asked += 1
        try:
            self._process.stdin.write(json.dumps({"id": str(self._asked), **question}) + "\n")
            self._process.stdin.flush()
            line = self._process.stdout.readline()
        except (OSError, ValueError):
            line = ""
        if not line:
            raise RuntimeError(f"{self._command[0]} has stopped: run it by hand to see why: "
                               f"{shlex.join(self._command)}")
        answer = json.loads(line)
        if "error" in answer:
            raise RuntimeError(f"katago: {answer['error']}")
        return answer

    def policy(self, size: int, stones: Sequence[tuple[str, str]], black_moves: bool,
               komi: float, rank: str) -> list[float]:
        """How likely a player of ``rank`` is to play on each point, row by row from the
        top, then to pass; a point that cannot be played is under zero.

        :param stones: each stone on the board, as its colour (``B`` or ``W``) and its
            point (``C3``).
        """
        return self._ask({
            "initialStones": [list(stone) for stone in stones],
            "initialPlayer": "B" if black_moves else "W", "moves": [], "rules": _RULES,
            "komi": komi, "boardXSize": size, "boardYSize": size, "maxVisits": 1,
            "includePolicy": True, "overrideSettings": {"humanSLProfile": f"rank_{rank}"},
        })["policy"]

    def close(self) -> None:
        """Stop the program."""
        self._closer()


def _stop(process: subprocess.Popen) -> None:
    """Stop the engine's program, whatever it is doing."""
    try:
        process.stdin.close()
        process.wait(timeout=3)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        process.kill()
    process.stdout.close()


class KataGo:
    """Plays Go as people of ``rank`` play.

    :param rank: from ``20k`` to ``1k``, then ``1d`` to ``9d``.
    :param program: the command that runs KataGo, when it is not the ``katago`` of this
        computer (see :func:`found`).
    :param network: the network's file, when it is not where :func:`fetch` puts it.
    :raises ValueError: ``rank`` is none of :data:`RANKS`.
    :raises Unavailable: the game is capture-go, or the program or the network is not on
        this computer.
    """

    #: An answer can take longer than a tick: the env asks for its move in another process.
    slow = True

    def __init__(self, game: Go, rank: str = "10k", program: str | Sequence[str] | None = None,
                 network: str | None = None) -> None:
        if rank not in RANKS:
            raise ValueError(f"katago rank {rank!r}: one of 20k to 1k, or 1d to 9d")
        if game.capture_win is not None:
            raise Unavailable("katago plays Go, and not capture-go")
        self.rank = rank
        self._command = found(program)
        self._network = network_file(network)
        self._engine: Engine | None = None

    def _running(self) -> Engine:
        """The engine, started when it is first needed."""
        if self._engine is None:
            self._engine = Engine(self._command, self._network)
        return self._engine

    def choose(self, game: Go, state: State, seed: int) -> str:
        position = game.position(state)
        mine = position.turn
        # What a person might play: the rules allow it, it is no eye of their own, and it
        # does not stand with one liberty unless it takes something.
        places = [place for place in position.board.inside
                  if position.allowed(place) and not position.is_eye(place, mine)
                  and (position.liberties_after(place) >= 2 or _taken(position, place))]
        if not places:
            return "pass"
        settled = in_doubt(position.board, state.stones, state.turn) <= (
            game.size // _LINES_A_DOUBT)
        if state.passes and (settled or _wins_the_count(game, state)):
            return "pass"           # the other side says the game is over, and it is
        if settled and _wins_the_count(game, state):
            return "pass"           # nothing is left to play for, and the count is its own
        stones = [("BW"[stone == "O"], game.point(place).upper())
                  for place, stone in zip(position.board.inside, state.stones) if stone != "."]
        policy = self._running().policy(game.size, stones, state.turn == 0, game.komi,
                                        self.rank)
        weights = [max(round(1_000_000 * policy[position.board.index[place]]), 0)
                   for place in places]
        draws = Draws(seed)
        if not any(weights):
            return game.point(draws.choice(places))
        return game.point(places[draws.weighted(weights)])

    def about(self) -> dict[str, Any]:
        """The program and the network this bot's moves come from: the program's version and
        the hash of its file, the network's name and hash. An episode replays with the
        same two, on the same computer."""
        return dict(_program(tuple(self._command), self._network))


@functools.cache
def _program(command: tuple[str, ...], network: Path) -> dict[str, str]:
    """What ``command`` runs with ``network``: the program's version and the hash of its
    file, the network's name and hash. It is asked once for the two: every rank of one
    program with one network is the same program."""
    engine = Engine(command, network)
    try:
        version = engine.version
    finally:
        engine.close()
    return {"name": f"KataGo {version}", "sha256": _hash(Path(os.path.realpath(command[-1]))),
            "network": network.name, "network_sha256": _hash(network)}


def main() -> None:
    """Fetch the network, and say where it is."""
    print(f"fetching {NETWORK_URL} (99 MB), unless it is there", file=sys.stderr)
    print(fetch())


if __name__ == "__main__":
    main()
