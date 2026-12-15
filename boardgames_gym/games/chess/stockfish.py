"""Stockfish as an opponent, at a strength given in Elo.

Stockfish is a chess engine, free under the GPL (https://stockfishchess.org). This package
does not bring it: it runs the ``stockfish`` program that is on the computer, and asks it for
its best lines. What is done with the lines is done here, with draws from the bot's seed:
the same position and seed give the same move, with the same Stockfish.

From 1320 Elo up, a strength is Stockfish's own. Its "UCI_Elo" setting was anchored by its
developers on the ratings of engines at blitz (CCRL), from 1320 to 3190. Stockfish plays
weaker by a rule that draws from the clock; this module follows the same rule and draws from
the seed. The engine searches to a depth that grows with the strength and keeps four lines;
each line's score is pushed up, the more the weaker the level and by a draw, and the line
that then stands highest is played.

Below 1320 the engine looks one move deep at every legal move, and a move is drawn, the more
likely the better it scores. How much more is a temperature, in pawns: at half a pawn the
best move is played most of the time, at several pawns nearly any move is. The strength of
each temperature was measured in matches between neighbouring levels, down from the 1320 of
Stockfish's rule (:mod:`boardgames_gym.games.chess.calibrate` plays them). A player that
moves at random is about 240 under zero on that scale, and the lowest strengths play a part
of their moves as it does.

Measured on 2026-12-13 with Stockfish 19, 400 games for each pair of levels. This module's
version of Stockfish's rule scored 0.48, 0.51 and 0.45 against Stockfish's own at 1320, 1700
and 2100, which is what two players of one strength score.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
import shlex
import shutil
import subprocess
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import chess

from boardgames_gym.bots import Unavailable
from boardgames_gym.core.rng import Draws

if TYPE_CHECKING:
    from boardgames_gym.games.chess import Chess, State

#: The strengths that can be asked for. Stockfish's own setting goes on to 3190, at depths
#: that take ten seconds a move.
LOWEST, HIGHEST = 0, 3000
#: The range of Stockfish's own "UCI_Elo", and the levels it spans.
_OWN_LOWEST, _OWN_HIGHEST, _TOP_LEVEL = 1320, 3190, 19.0
#: How many lines Stockfish keeps to pick a weaker move among.
_LINES = 4
#: A pawn, in the hundredths of a pawn that Stockfish gives scores in: its rule caps the
#: spread of the four lines at one pawn of its own units, which are worth this many.
_PAWN = 68
#: What a mate counts as, in hundredths of a pawn: more than any score. So a level that
#: draws its move by score plays a mate in one whenever there is one, and can finish a game
#: that it has won.
_MATE = 100_000
#: Under 1320: the strength measured at each temperature, in pawns, at which a move is
#: drawn (see the module), the weakest first. The first row is the player that moves at
#: random, which has no temperature. Between two rows the temperature's logarithm follows
#: the strength in a straight line; between the first two, the weaker the level, the more
#: of its moves are at random.
TEMPERATURES: tuple[tuple[int, float | None], ...] = (
    (-242, None), (109, 8.0), (295, 4.0), (635, 2.0), (1047, 1.0), (1429, 0.5))


def found(given: str | Sequence[str] | None = None) -> list[str]:
    """The command that runs Stockfish: the one given, else the one the variable
    ``BOARDGAMES_STOCKFISH`` holds (a program, with arguments if it takes some), else the
    ``stockfish`` found where programs are.

    :raises Unavailable: no such program is on this computer.
    """
    if given is not None and not isinstance(given, str):
        return list(given)
    named = given or os.environ.get("BOARDGAMES_STOCKFISH") or "stockfish"
    command = shlex.split(named, posix=os.name != "nt") or [""]
    program = shutil.which(command[0].strip('"'))
    if program is None:
        raise Unavailable(
            f"stockfish: no program {command[0]!r} on this computer. Install Stockfish "
            f"(brew install stockfish, apt install stockfish, or "
            f"https://stockfishchess.org/download), or give its path in the variable "
            f"BOARDGAMES_STOCKFISH")
    return [program, *(word.strip('"') for word in command[1:])]


def level_of(elo: int) -> float:
    """The level, from 0 to 19, that Stockfish gives its strength ``elo``, from 1320 up."""
    part = (elo - _OWN_LOWEST) / (_OWN_HIGHEST - _OWN_LOWEST)
    level = ((37.2473 * part - 40.8525) * part + 22.2943) * part - 0.311438
    return min(max(level, 0.0), _TOP_LEVEL)


def under_stockfish(elo: int) -> tuple[float, float]:
    """How a strength under 1320 plays: the temperature, in pawns, at which it draws a move,
    and the part of its moves that it plays at random instead (all of them at the strength
    of the player that moves at random, and under it)."""
    (random_mover, _), (first, warmest) = TEMPERATURES[:2]
    if elo <= random_mover:
        return warmest, 1.0
    if elo < first:
        return warmest, (first - elo) / (first - random_mover)
    for (low, warm), (high, cold) in zip(TEMPERATURES[1:], TEMPERATURES[2:]):
        if elo <= high:
            part = (elo - low) / (high - low)
            return math.exp(math.log(warm) + part * (math.log(cold) - math.log(warm))), 0.0
    return TEMPERATURES[-1][1], 0.0


def as_stockfish_picks(lines: Sequence[tuple[str, int]], level: float, draws: Draws) -> str:
    """The move of one of ``lines`` (a move and its score, the best first), picked as
    Stockfish picks at ``level``: each score is pushed up by how far it is under the best,
    times a weakness that falls with the level, and by a draw as large as the spread of the
    scores, a pawn at most; the highest then is played."""
    top = max(score for _, score in lines)
    spread = min(top - min(score for _, score in lines), _PAWN)
    weakness = 120 - 2 * level
    best, highest = lines[0][0], -math.inf
    for move, score in lines:
        push = int(weakness * (top - score) + spread * draws.below(int(weakness))) // 128
        if score + push >= highest:
            best, highest = move, score + push
    return best


def drawn_by_score(lines: Sequence[tuple[str, int]], temperature: float, draws: Draws) -> str:
    """The move of one of ``lines``, drawn: a move is e times less likely for each
    ``temperature`` pawns that its score is under the best."""
    top = max(score for _, score in lines)
    weights = [max(round(1_000_000 * math.exp((score - top) / (100.0 * temperature))), 0)
               for _, score in lines]
    return lines[draws.weighted(weights)][0]


class Engine:
    """A chess engine that speaks UCI, run as a program of its own: one thread, a small
    memory, and nothing kept from one search to the next.

    :param command: the program and its arguments.
    :raises RuntimeError: the program does not start, or does not speak UCI.
    """

    def __init__(self, command: Sequence[str]) -> None:
        self._command = list(command)
        try:
            self._process = subprocess.Popen(
                self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        except OSError as error:
            raise RuntimeError(f"{self._command} does not start: {error}") from None
        self._closer = weakref.finalize(self, _stop, self._process)
        self.name = ""
        self._say("uci")
        for line in self._until("uciok"):
            if line.startswith("id name "):
                self.name = line[len("id name "):]
        self._say("setoption name Threads value 1", "setoption name Hash value 16")
        self._wait()

    def _say(self, *lines: str) -> None:
        try:
            self._process.stdin.write("".join(f"{line}\n" for line in lines))
            self._process.stdin.flush()
        except (OSError, ValueError):
            raise RuntimeError(f"{self._command} has stopped") from None

    def _until(self, first_word: str) -> list[str]:
        """What the engine writes, up to the line that starts with ``first_word``."""
        lines = []
        while True:
            line = self._process.stdout.readline()
            if not line:
                raise RuntimeError(f"{self._command} stopped before it said {first_word!r}")
            lines.append(line.strip())
            if lines[-1].split(" ", 1)[0] == first_word:
                return lines

    def _wait(self) -> None:
        self._say("isready")
        self._until("readyok")

    def lines(self, board: chess.Board, depth: int, count: int) -> list[tuple[str, int]]:
        """The ``count`` best lines at ``depth`` in the position of ``board``, the moves
        that led to it told too (a position that comes again is a draw): each line as its
        first move and its score for the side to move, in hundredths of a pawn, the best
        first. The search starts from nothing: what was kept of another is wiped."""
        moves = " ".join(move.uci() for move in board.move_stack)
        self._say("ucinewgame", f"setoption name UCI_Chess960 value {str(board.chess960).lower()}",
                  f"setoption name MultiPV value {count}")
        self._wait()
        self._say(f"position fen {board.root().fen()}" + (f" moves {moves}" if moves else ""),
                  f"go depth {depth}")
        found: dict[int, tuple[int, str, int]] = {}
        for line in self._until("bestmove"):
            words = line.split()
            if words[:1] != ["info"] or "pv" not in words or "score" not in words:
                continue
            if "lowerbound" in words or "upperbound" in words:
                continue
            kind, value = words[words.index("score") + 1:words.index("score") + 3]
            score = int(value) if kind == "cp" else (
                _MATE - abs(int(value)) if int(value) > 0 else -_MATE + abs(int(value)))
            place = int(words[words.index("multipv") + 1]) if "multipv" in words else 1
            # A deeper search of the same line takes the place of a shallower one.
            found[place] = (int(words[words.index("depth") + 1]),
                            words[words.index("pv") + 1], score)
        deepest = max((reached for reached, _, _ in found.values()), default=0)
        return [(move, score) for _, (reached, move, score) in sorted(found.items())
                if reached == deepest]

    def own_move(self, board: chess.Board, depth: int, elo: int) -> str:
        """The move Stockfish itself plays at its strength ``elo``, searching to ``depth``:
        its own rule, with its own draws from the clock. It is here to measure this module's
        levels against, and no episode is played with it."""
        self._say("ucinewgame", "setoption name UCI_LimitStrength value true",
                  f"setoption name UCI_Elo value {elo}", "setoption name MultiPV value 1")
        self._wait()
        moves = " ".join(move.uci() for move in board.move_stack)
        self._say(f"position fen {board.root().fen()}" + (f" moves {moves}" if moves else ""),
                  f"go depth {depth}")
        move = self._until("bestmove")[-1].split()[1]
        self._say("setoption name UCI_LimitStrength value false")
        return move

    def close(self) -> None:
        """Stop the program."""
        self._closer()


def _stop(process: subprocess.Popen) -> None:
    """Stop an engine's program, whatever it is doing."""
    try:
        process.stdin.write("quit\n")
        process.stdin.close()
        process.wait(timeout=2)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        process.kill()
    process.stdout.close()


class Stockfish:
    """Plays chess with Stockfish, at ``elo``.

    :param elo: the strength, from 0 (any move at random) to 3000.
    :param program: the command that runs Stockfish, when it is not the ``stockfish`` of
        this computer (see :func:`found`).
    :raises ValueError: ``elo`` is not a whole number from 0 to 3000, or there is no
        Stockfish to run.
    """

    #: A search can take longer than a tick: the env asks for its move in another process.
    slow = True

    def __init__(self, game: Chess, elo: int = 1500,
                 program: str | Sequence[str] | None = None) -> None:
        if isinstance(elo, bool) or not isinstance(elo, int) or not LOWEST <= elo <= HIGHEST:
            raise ValueError(f"stockfish elo {elo!r}: a whole number from {LOWEST} to {HIGHEST}")
        self.elo = elo
        self._command = found(program)
        self._engine: Engine | None = None

    def _running(self) -> Engine:
        """The engine, started when it is first needed."""
        if self._engine is None:
            self._engine = Engine(self._command)
        return self._engine

    def choose(self, game: Chess, state: State, seed: int) -> str:
        draws = Draws(seed)
        if self.elo >= _OWN_LOWEST:
            level = level_of(self.elo)
            lines = self._running().lines(state.board, 1 + int(level), _LINES)
            return as_stockfish_picks(lines, level, draws)
        temperature, at_random = under_stockfish(self.elo)
        if draws.below(1000) < 1000 * at_random:
            return draws.choice(state.moves)
        return drawn_by_score(self._running().lines(state.board, 1, len(state.moves)),
                              temperature, draws)

    def about(self) -> dict[str, Any]:
        """The program this bot's moves come from: the name it gives itself, and the hash of
        its file. An episode replays with the same program."""
        return dict(_program(tuple(self._command)))


@functools.cache
def _program(command: tuple[str, ...]) -> dict[str, str]:
    """What ``command`` runs: the name the program gives itself and the hash of its file.
    It is asked once a command: every strength of one program is the same program."""
    digest = hashlib.sha256()
    with open(os.path.realpath(command[-1]), "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    engine = Engine(command)
    try:
        return {"name": engine.name, "sha256": digest.hexdigest()}
    finally:
        engine.close()
