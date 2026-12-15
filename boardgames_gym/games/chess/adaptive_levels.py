"""Measure the adaptive opponent against stand-in participants: this package's own Stockfish
levels.

``python -m boardgames_gym.games.chess.adaptive_levels`` plays, against each level, some first
games with an opponent that knows nothing, and then games that follow each other with an
opponent that keeps what it learns. It prints how fast the rating settles in a first game,
the points the level takes, how the games go, and the sharpness the opponent gives the level:
what :data:`boardgames_gym.games.chess.adaptive.LEVELS` is to be. With ``--step`` the opponent
is on a staircase of its own settings, as an env plays it with ``staircase``: after a game
the stand-in wins the opponent is that much sharper, after a game it loses that much less.
With ``--rule paper`` it measures, in the same games, the adaptation of Bontchev and Ivanov
by the formulas of their paper (:class:`AsThePaper`). It needs Stockfish, and takes some
minutes. The same options give the same games.

A stand-in is no person: a Stockfish level errs in its own way. The numbers say that the
opponent finds a level and how far it is from an even game against such a player, and
nothing of how people fare against it.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from statistics import median, quantiles
from typing import TYPE_CHECKING, Any

import chess

from boardgames_gym.core.rng import Draws, mix
from boardgames_gym.game import make_game
from boardgames_gym.games.chess.adaptive import DEPTH, LEVELS, Adaptive
from boardgames_gym.games.chess.stockfish import Engine, Stockfish, found

if TYPE_CHECKING:
    from boardgames_gym.games.chess import Chess, State

#: The moves of the stand-in in a first game after which the rating is read.
READ_AFTER = (5, 10, 20, 30)
#: For :class:`AsThePaper`: no score counts for more than this, in hundredths of a pawn.
CAP = 1500
#: For :class:`AsThePaper`: the player's moves after which the rating is trusted in full.
CERTAIN = 20


class AsThePaper:
    """The adaptation of Bontchev and Ivanov, "Dynamic adaptation of difficulty in chess"
    (2024, doi:10.1109/IS61756.2024.10705231), by the formulas of the paper, to measure
    beside the opponent's own.

    The accuracy of a move is where its score lies between the worst and the best move of
    its position, from 0 to 1. The player's rating starts at 0.5 and is a running mean of
    the accuracies, in which the latest move weighs ``accuracy_multiplier`` moves (their
    formulas 2 to 4). The engine aims at the score that lies at the rating between its own
    worst and best move, times its certainty of the rating, and plays the move whose score
    is nearest to the aim.

    Three things that the paper does not give are assumed here: no score counts for more
    than :data:`CAP`, the certainty rises in a straight line over the player's first
    :data:`CERTAIN` moves, and one move in five is drawn among the three nearest to the aim.
    Each game starts from a rating of 0.5.
    """

    def __init__(self, game: Chess) -> None:
        self._engine = Engine(found())
        self._scores: dict[tuple[str, ...], dict[str, int]] = {}
        self._noted: dict[str, Any] | None = None

    def _scored(self, board: chess.Board) -> dict[str, int]:
        """Each legal move of the position with its score for the mover."""
        key = (board.root().fen(), *(move.uci() for move in board.move_stack))
        if key not in self._scores:
            lines = self._engine.lines(board, DEPTH, board.legal_moves.count())
            scored = {move: max(min(score, CAP), -CAP) for move, score in lines}
            worst = min(scored.values(), default=0)
            self._scores[key] = {move.uci(): scored.get(move.uci(), worst)
                                 for move in board.legal_moves}
        return self._scores[key]

    def _rating(self, board: chess.Board, colour: bool) -> tuple[float, int]:
        """The rating of ``colour`` after its moves in the game, and how many they are."""
        replay, rating, turns = board.root(), 0.5, 0
        for move in board.move_stack:
            if replay.turn == colour:
                scores = self._scored(replay)
                best, worst = max(scores.values()), min(scores.values())
                accuracy = 1.0 if best == worst else (scores[move.uci()] - worst) / (best - worst)
                turns += 1
                multiplier = 2 + min(turns / 3.5, 8)
                if turns >= 20:
                    multiplier -= min(turns / 10, 4)
                rating = (rating * turns + accuracy * multiplier) / (turns + multiplier)
            replay.push(move)
        return rating, turns

    def choose(self, game: Chess, state: State, seed: int, memory: Any = None) -> str:
        board = state.board
        rating, turns = self._rating(board, not board.turn)
        scores = self._scored(board)
        best, worst = max(scores.values()), min(scores.values())
        aim = min(turns / CERTAIN, 1.0) * (worst + rating * (best - worst))
        nearest = sorted(scores, key=lambda move: (abs(scores[move] - aim), move))
        self._noted = {"rating": round(rating, 3), "moves": turns}
        draws = Draws(seed)
        return draws.choice(nearest[:3]) if draws.below(5) == 0 else nearest[0]

    def notes(self) -> dict[str, Any] | None:
        return self._noted

    def learn(self, game: Chess, state: State, memory: Any, player: int) -> None:
        self._scores.clear()


def measured(job: tuple[int, int, int, float, str, float]) -> dict[str, Any]:
    """Play against the Stockfish level ``level``: ``fresh`` first games, each with an
    opponent that knows nothing, then ``games`` games with one that keeps what it learns.

    :param job: the level, ``fresh``, ``games``, the opponent's ``sharper``, the rule the
        opponent plays by (``adaptive``, or ``paper`` for :class:`AsThePaper`), and the
        ``step`` its ``sharper`` moves by after each game that is not drawn; 1 for none.
    :return: the ``level``; ``early``, for each move of :data:`READ_AFTER`, what the
        opponent noted after that move of the stand-in in each first game, sorted (the
        level for ``adaptive``, the rating for ``paper``); and of the games that follow each
        other, in order: the stand-in's ``points``, the ``plies`` played, what was noted
        at the ``ends`` (the sharpness for ``adaptive``, the rating for ``paper``), and the
        ``sharper`` each was played with.
    """
    level, fresh, games, sharper, rule, step = job
    game = make_game("chess")
    stand_in = Stockfish(game, elo=level)
    early_note, end_note = (("like_elo", "sharpness") if rule == "adaptive"
                            else ("rating", "rating"))

    def opponent() -> Any:
        return Adaptive(game, sharper=sharper) if rule == "adaptive" else AsThePaper(game)

    def play(number: int, bot: Any, memory: Any) -> tuple[Any, float, list[dict], int]:
        bot_is_white, state, noted = number % 2 == 1, game.initial(), []
        while game.result(state) is None:
            seed = mix(level, number, len(state.board.move_stack))
            if state.board.turn == bot_is_white:
                move = bot.choose(game, state, seed, memory)
                noted.append(bot.notes())
            else:
                move = stand_in.choose(game, state, seed)
            state = game.apply(state, move)
        winner = game.result(state).winner
        points = 0.5 if winner is None else float((winner == 0) != bot_is_white)
        memory = bot.learn(game, state, memory, 0 if bot_is_white else 1)
        return memory, points, noted, len(state.board.move_stack)

    early = []
    for number in range(fresh):
        noted = [note for note in play(1000 + number, opponent(), None)[2] if note["moves"] >= 1]
        early.append([noted[min(move, len(noted)) - 1][early_note] for move in READ_AFTER])
    bot, memory, points, plies, ends, sharpers = opponent(), None, [], [], [], []
    for number in range(games):
        memory, point, noted, length = play(number, bot, memory)
        points.append(point)
        plies.append(length)
        ends.append(noted[-1][end_note])
        sharpers.append(sharper)
        if step != 1.0 and point != 0.5:
            # The next step of the staircase: the same bot, which takes its memory along.
            sharper = min(max(sharper * (step if point == 1.0 else 1 / step), 0.25), 4.0)
            bot = opponent()
    return {"level": level, "early": [sorted(column) for column in zip(*early)],
            "points": points, "plies": plies, "ends": ends, "sharper": sharpers}


def middle(values: Sequence[float], places: int = 0) -> str:
    """The median of the values, and the two values the middle half of them lies between."""
    if len(values) < 2:
        return f"{values[0]:.{places}f}" if values else "-"
    low, _, high = quantiles(values, n=4)
    return f"{median(values):.{places}f} ({low:.{places}f} to {high:.{places}f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--games", type=int, default=24, help="games that follow each other")
    parser.add_argument("--fresh", type=int, default=8, help="first games, each from nothing")
    parser.add_argument("--sharper", type=float, default=1.0, help="the opponent's sharper")
    parser.add_argument("--step", type=float, default=1.0,
                        help="how many times sharper the opponent is after a game the "
                             "stand-in wins, and less sharp after one it loses; 1 for no step")
    parser.add_argument("--rule", choices=("adaptive", "paper"), default="adaptive",
                        help="the rule the opponent plays by: its own, or the paper's formulas")
    parser.add_argument("--workers", type=int, default=6, help="processes that play")
    options = parser.parse_args()
    if options.games < 1 or options.fresh < 0 or options.workers < 1:
        parser.error("--games and --workers are 1 or more, and --fresh is 0 or more")
    own = options.rule == "adaptive"
    if options.step < 1 or (options.step != 1 and not own):
        parser.error("--step is 1 or more, and for the adaptive rule")
    jobs = [(level, options.fresh, options.games, options.sharper, options.rule, options.step)
            for level, _ in LEVELS]
    with ProcessPoolExecutor(options.workers) as pool:
        found_out = list(pool.map(measured, jobs))
    print((f"adaptive, sharper {options.sharper:g}" if own else "the paper's formulas")
          + (f", a step of {options.step:g} after each game" if options.step != 1 else "")
          + f"; against each level, first games: {options.fresh}, games that follow each "
            f"other: {options.games}")
    if options.fresh:
        print(f"\nThe {'level' if own else 'rating'} noted in a first game after the "
              f"stand-in's move 5, 10, 20 and 30: the median, and where the middle half lies")
    for one in found_out:
        if options.fresh:
            print(f"{one['level']:5}   " + "".join(
                f"{middle(column, 0 if own else 2):24}" for column in one["early"]))
    print("\nThe games that follow each other")
    print(f"level   share of the points   drawn   moves    {'sharpness' if own else 'rating'} "
          f"at a game's end" + ("                         sharper in the later half"
                                if options.step != 1 else ""))
    print("        all, the later half           a game   median (least to most), and in the "
          "later half" + ("   median (least to most)" if options.step != 1 else ""))
    places = 1 if own else 2
    for one in found_out:
        games, ends = len(one["points"]), sorted(one["ends"])
        half = games // 2
        later, stepped = one["ends"][half:], sorted(one["sharper"][half:])
        print(f"{one['level']:5}   {sum(one['points']) / games:6.2f}, "
              f"{sum(one['points'][half:]) / (games - half):4.2f}          "
              f"{one['points'].count(0.5) / games:5.2f}   {median(one['plies']) / 2:6.0f}   "
              + f"{median(ends):5.{places}f} ({ends[0]:.{places}f} to {ends[-1]:.{places}f}), "
                f"{median(later):.{places}f}".ljust(48)
              + (f"{median(stepped):.2f} ({stepped[0]:.2f} to {stepped[-1]:.2f})"
                 if options.step != 1 else ""))
    if own:
        levels = tuple((one["level"], round(median(one["ends"]), 1)) for one in found_out)
        print(f"\nLEVELS = {levels}")


if __name__ == "__main__":
    main()
