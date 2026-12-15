"""An opponent that adapts to the participant: it plays as well as the participant has played.

The design is the dynamic difficulty adaptation of Bontchev and Ivanov, "Dynamic adaptation
of difficulty in chess", 2024 IEEE 12th International Conference on Intelligent Systems (IS),
doi:10.1109/IS61756.2024.10705231. Their system scores every legal move of a position with
Stockfish, rates each move of the player against those scores, updates a rating of the
player after each move, and plays moves of that rating, with some chance in the choice. At
the start of a game, when it knows little of the player, it leans on a neutral choice, and
it relies on the rating more with each move. This opponent does the same, move for move.

Two formulas are not theirs. They rate a move by where its score lies between the worst and
the best move of the position, and aim the engine's move at the score that lies at the
player's mean rating between its own worst and best. Against players who rarely give
anything away, that engine gives a little away with every move: tried here against this
package's Stockfish levels, their formulas left a level of 1000 Elo three quarters of the
points, and levels from 1400 Elo up more than nine tenths. So the rating here is the
sharpness with which the player picks good moves, and the engine picks its own as sharply:

- A move's worth is the share of the points it leaves its mover, from 0 to 1, by Stockfish's
  score at :data:`DEPTH`.
- A player of sharpness ``s`` is taken to draw a move with a weight of ``exp(s x worth)``.
  The sharpness that makes the participant's moves most likely is the rating. A position in
  which every move is worth the same says nothing of it, so a game that is decided does not
  make a player look good.
- The rating starts from a prior around :data:`START` and follows the participant's moves
  more with each one (their "certainty"). It is kept from one game of an episode to the
  next, the older moves weighing less (their weight on the latest moves).
- The opponent draws its move with the same sharpness, times ``sharper``. In a position it
  is winning, where the share no longer tells one move from another, it goes by Stockfish's
  score itself (:func:`aim`): an opponent that draws among moves that all keep a game won
  does not finish it.

Measured on 2026-12-14 with Stockfish 19 against this package's Stockfish levels of 200,
600, 1000, 1400, 1800 and 2200 Elo (``python -m boardgames_gym.games.chess.adaptive_levels``),
48 games in a row against each, with the memory kept: the levels took 0.52, 0.48, 0.43, 0.49,
0.49 and 0.68 of the points, in games of some 40 moves of which few were drawn, and at the
end of a game their sharpness was noted as 2.4, 6.6, 11.2, 21.2, 24.4 and 31.8 (the medians).
So it finds a level and gives it an even game, up to 1800 Elo; a judge that looks
:data:`DEPTH` moves deep tells good play from very good play only on the average of many
moves. Those levels are no people: how people fare against it is not measured yet.
``docs/bots.md`` has the rest of what was measured.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import chess

from boardgames_gym.core.rng import Draws
from boardgames_gym.games.chess.stockfish import _MATE, Engine, _program, found

if TYPE_CHECKING:
    from boardgames_gym.games.chess import Chess, State

#: How deep Stockfish looks to score the moves of a position.
DEPTH = 6
#: The sharpness measured for each of this package's Stockfish levels, the weakest first:
#: what turns a sharpness into a level that reads like an Elo, and back. They are the medians
#: of two runs of 24 games in a row against each level, made while this module was written.
#: Three later runs of 48 games, played with them, gave 2.4 to 2.7, 6.4 to 6.6, 10.9 to 11.8,
#: 18.7 to 22.1, 24.4 to 25.5 and 29.5 to 31.8.
LEVELS = ((200, 2.7), (600, 6.4), (1000, 11.0), (1400, 19.9), (1800, 25.3), (2200, 31.3))
#: The level the rating starts around, when nothing is known of the participant.
START = 1000
#: How wide the prior is, in logarithms of the sharpness: two times in three the sharpness
#: is within a factor of two of its start.
_SPREAD = 0.75
#: The sharpnesses that are weighed against each other, the least first: from a player who
#: moves nearly at random to one who nearly always plays the best move.
_GRID = tuple(math.exp(math.log(0.5) + step * (math.log(64.0) - math.log(0.5)) / 47)
              for step in range(48))
#: After this many more moves of the participant, a move weighs e times less in the rating.
_MEMORY = 400.0
#: A score in hundredths of a pawn is worth this share of the points: the curve Lichess
#: gives for the chances of a game from the engine's score.
_SHARE = 0.00368208
#: For the opponent's own choice, a position counts as no more won than this score, in
#: hundredths of a pawn; only a mate counts for more.
_WON = 1500


def share(score: int) -> float:
    """The share of the points that a score, in hundredths of a pawn, is worth to the mover."""
    if abs(score) > _MATE // 2:
        return 1.0 if score > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-_SHARE * score))


def aim(score: int) -> float:
    """What a score is worth to the opponent when it chooses its own move. Up to an even
    score it is the share of the points. Above, it goes on at the rate the share has at an
    even score, up to :data:`_WON`, and a mate is worth more, the sooner the more. So in a
    position that is won, where the share no longer tells one move from another, the
    opponent still prefers the better move, and finishes the game."""
    if score <= 0:
        return share(score)
    if score > _MATE // 2:
        score = _WON + 100 * max(11 - (_MATE - score), 1)       # a mate in so many moves
    else:
        score = min(score, _WON)
    return 0.5 + _SHARE / 4 * score


def level_of(sharpness: float) -> int:
    """The level, read like an Elo, of the Stockfish level that plays as sharply: on a
    straight line between the levels measured, and beyond the last of them, from 0 to 3000."""
    points = LEVELS
    for (low, soft), (high, sharp) in zip(points, points[1:]):
        if sharpness <= sharp or (high, sharp) == points[-1]:
            level = low + (sharpness - soft) * (high - low) / (sharp - soft)
            return min(max(round(level), 0), 3000)
    return points[-1][0]


def sharpness_of(level: float) -> float:
    """The sharpness of a level: the other way round."""
    points = LEVELS
    for (low, soft), (high, sharp) in zip(points, points[1:]):
        if level <= high or (high, sharp) == points[-1]:
            return max(soft + (level - low) * (sharp - soft) / (high - low), _GRID[0])
    return points[-1][1]


def likelihoods(worths: Sequence[float], played: float) -> list[float]:
    """How likely a move worth ``played`` is, among moves of ``worths``, for a player of
    each sharpness of the grid: its logarithm."""
    top = max(worths)
    return [sharpness * (played - top)
            - math.log(sum(math.exp(sharpness * (worth - top)) for worth in worths))
            for sharpness in _GRID]


class Adaptive:
    """Plays chess as sharply as the participant has played, with Stockfish's scores.

    :param start: the level, read like an Elo, that the rating starts around.
    :param sharper: how many times sharper than the participant it plays: 1 for as sharp,
        more for an opponent that is harder to beat.
    :param program: the command that runs Stockfish, when it is not the ``stockfish`` of
        this computer.
    :raises ValueError: ``start`` or ``sharper`` is out of range, or there is no Stockfish
        to run.
    """

    #: A search can take longer than a tick: the env asks for its move in another process.
    slow = True
    #: It keeps a memory from one game of an episode to the next.
    learns = True

    def __init__(self, game: Chess, start: int = START, sharper: float = 1.0,
                 program: str | Sequence[str] | None = None) -> None:
        if isinstance(start, bool) or not isinstance(start, (int, float)) or not 0 <= start <= 3000:
            raise ValueError(f"adaptive start {start!r}: a level from 0 to 3000")
        if isinstance(sharper, bool) or not isinstance(sharper, (int, float)) or not (
                0.25 <= sharper <= 4):
            raise ValueError(f"adaptive sharper {sharper!r}: a number from 0.25 to 4")
        self._prior = [-(math.log(sharpness) - math.log(sharpness_of(start))) ** 2
                       / (2 * _SPREAD ** 2) for sharpness in _GRID]
        self._sharper = float(sharper)
        self._command = found(program)
        self._engine: Engine | None = None
        # What is worked out of the game that is played, so that it is worked out once: a
        # search does not depend on what was searched before, so none of it changes a move.
        self._scores: dict[tuple[str, ...], dict[str, int]] = {}
        self._rated: dict[tuple[str, ...], tuple[list[float], float]] = {}
        self._noted: dict[str, Any] | None = None

    def _scored(self, board: chess.Board) -> dict[str, int]:
        """Each legal move of the position with Stockfish's score of it for the mover, in
        hundredths of a pawn; worked out once a position of a game."""
        key = (board.root().fen(), *(move.uci() for move in board.move_stack))
        if key not in self._scores:
            if self._engine is None:
                self._engine = Engine(self._command)
            scored = dict(self._engine.lines(board, DEPTH, board.legal_moves.count()))
            # A move the search did not reach the end of counts as the worst it reached.
            least = min(scored.values(), default=0)
            self._scores[key] = {move.uci(): scored.get(move.uci(), least)
                                 for move in board.legal_moves}
        return self._scores[key]

    def _worth(self, board: chess.Board) -> dict[str, float]:
        """Each legal move of the position with the share of the points it leaves its mover."""
        return {move: share(score) for move, score in self._scored(board).items()}

    def _seen(self, board: chess.Board, colour: bool) -> list[tuple[list[float], float]]:
        """For each move ``colour`` has played in the game of ``board``, in order: how
        likely it is at each sharpness, and the share of the points it gave away."""
        replay, seen, played = board.root(), [], [board.root().fen()]
        for move in board.move_stack:
            played.append(move.uci())
            if replay.turn == colour:
                key = tuple(played)
                if key not in self._rated:
                    worths = self._worth(replay)
                    worth = worths[move.uci()]
                    self._rated[key] = (likelihoods(list(worths.values()), worth),
                                        max(worths.values()) - worth)
                seen.append(self._rated[key])
            replay.push(move)
        return seen

    def _forget(self) -> None:
        """Let go of what was worked out of a game that is over."""
        self._scores.clear()
        self._rated.clear()

    def _fit(self, memory: Any, seen: Sequence[tuple[list[float], float]]) -> list[float]:
        """What speaks for each sharpness of the grid: the memory of the games before, the
        older the fainter, and the moves seen in this one."""
        fading = math.exp(-len(seen) / _MEMORY)
        kept = memory["fit"] if memory else [0.0] * len(_GRID)
        return [fading * before + sum(likely[place] for likely, _ in seen)
                for place, before in enumerate(kept)]

    def _rating(self, fit: Sequence[float]) -> float:
        """The sharpness that the prior and the moves speak for: the mean of its logarithm."""
        weighed = [before + now for before, now in zip(self._prior, fit)]
        top = max(weighed)
        weights = [math.exp(one - top) for one in weighed]
        return math.exp(sum(weight * math.log(sharpness)
                            for weight, sharpness in zip(weights, _GRID)) / sum(weights))

    def choose(self, game: Chess, state: State, seed: int, memory: Any = None) -> str:
        board = state.board
        if len(board.move_stack) < 2:
            self._forget()                  # its first move of a game
        seen = self._seen(board, not board.turn)
        rating = self._rating(self._fit(memory, seen))
        aims = {move: aim(score) for move, score in self._scored(board).items()}
        moves = sorted(aims, key=lambda move: (-aims[move], move))
        top = aims[moves[0]]
        weights = [max(round(1_000_000 * math.exp(self._sharper * rating * (aims[move] - top))),
                       0) for move in moves]
        counted = (memory["moves"] if memory else 0.0) * math.exp(-len(seen) / _MEMORY)
        self._noted = {"sharpness": round(rating, 2), "like_elo": level_of(rating),
                       "moves": round(counted + len(seen), 1),
                       "gave_away": round(seen[-1][1], 4) if seen else None}
        return moves[Draws(seed).weighted(weights)]

    def notes(self) -> dict[str, Any] | None:
        """What the move chosen last was drawn with: the participant's ``sharpness``, the
        level it reads as (``like_elo``), how many of their ``moves`` it rests on, and the
        share of the points that their latest move ``gave_away``."""
        return self._noted

    def learn(self, game: Chess, state: State, memory: Any, player: int) -> dict[str, Any]:
        """The memory once the game that ended in ``state`` is over: what the participant's
        moves of every game so far speak for, at each sharpness of the grid."""
        seen = self._seen(state.board, player != 0)
        counted = (memory["moves"] if memory else 0.0) * math.exp(-len(seen) / _MEMORY)
        self._forget()
        return {"moves": round(counted + len(seen), 3),
                "fit": [round(one, 6) for one in self._fit(memory, seen)]}

    def about(self) -> dict[str, Any]:
        """The program this bot's scores come from: the name it gives itself, and the hash
        of its file. An episode replays with the same program."""
        return dict(_program(tuple(self._command)))

