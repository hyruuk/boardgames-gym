"""Measure the strengths of the Stockfish opponent that are under Stockfish's own.

``python -m boardgames_gym.games.chess.calibrate`` plays matches between levels: a player
that moves at random, players that draw a move by its score at a temperature, this module's
version of Stockfish's own levels, and, to check that version, Stockfish's own. It then gives
each level the Elo that fits the results best, the version of Stockfish's 1320 being 1320.
The table it prints goes into :data:`boardgames_gym.games.chess.stockfish.TEMPERATURES`.

A game is played by the rules of :mod:`boardgames_gym.games.chess`; one that lasts
:data:`LONGEST` moves is a draw.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from zlib import crc32

from boardgames_gym.core.rng import Draws, mix
from boardgames_gym.game import make_game
from boardgames_gym.games.chess import stockfish

#: A game longer than this many moves of both sides is a draw.
LONGEST = 400
#: The temperatures measured, in pawns.
TEMPERATURES = (8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.12)
#: The strengths of Stockfish's own that this module's version is checked at.
CHECKED = (1320, 1700, 2100)


class Player:
    """A level, by its name: ``random``, ``t2`` (a move drawn at 2 pawns), ``ours1320`` (this
    module's version of Stockfish's 1320), ``theirs1320`` (Stockfish's own)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._engine: stockfish.Engine | None = None

    def choose(self, state, seed: int) -> str:
        draws = Draws(seed)
        if self.name == "random":
            return draws.choice(state.moves)
        if self._engine is None:
            self._engine = stockfish.Engine(stockfish.found())
        for whose in ("ours", "theirs"):
            if self.name.startswith(whose):
                elo = int(self.name[len(whose):])
                level = stockfish.level_of(elo)
                if whose == "theirs":
                    return self._engine.own_move(state.board, 1 + int(level), elo)
                lines = self._engine.lines(state.board, 1 + int(level), 4)
                return stockfish.as_stockfish_picks(lines, level, draws)
        lines = self._engine.lines(state.board, 1, len(state.moves))
        return stockfish.drawn_by_score(lines, float(self.name[1:]), draws)


def play(first: str, second: str, games: int, start: int = 0) -> tuple[int, int, int]:
    """Play ``games`` games between two levels, the colours in turn: the wins of the first,
    the draws, the wins of the second."""
    game = make_game("chess")
    players = (Player(first), Player(second))
    tally = [0, 0, 0]
    for number in range(start, start + games):
        white = number % 2
        state = game.initial()
        seed = mix(crc32(first.encode()), crc32(second.encode()), number)
        while game.result(state) is None and len(state.board.move_stack) < LONGEST:
            mover = white if state.board.turn else 1 - white
            move = players[mover].choose(state, mix(seed, len(state.board.move_stack)))
            state = game.apply(state, move)
        result = game.result(state)
        if result is None or result.winner is None:
            tally[1] += 1
        else:
            tally[0 if (result.winner == 0) == (white == 0) else 2] += 1
    return tally[0], tally[1], tally[2]


def _played(job: tuple[str, str, int, int]) -> tuple[str, str, tuple[int, int, int]]:
    return job[0], job[1], play(*job)


def fit(results: dict[tuple[str, str], tuple[int, int, int]], anchor: str,
        anchor_elo: float) -> dict[str, float]:
    """The Elo of each level that fits the results best, ``anchor`` being ``anchor_elo``."""
    names = sorted({name for pair in results for name in pair})
    elo = dict.fromkeys(names, 0.0)
    for _ in range(4000):
        for name in names:
            games = points = expected = 0.0
            for (first, second), (wins, draws, losses) in results.items():
                if name not in (first, second):
                    continue
                other = second if name == first else first
                played = wins + draws + losses
                games += played
                points += (wins if name == first else losses) + draws / 2
                expected += played / (1 + 10 ** ((elo[other] - elo[name]) / 400))
            if games:
                elo[name] += 200 * (points - expected) / games
    return {name: value - elo[anchor] + anchor_elo for name, value in elo.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--games", type=int, default=200, help="games a pair of levels")
    parser.add_argument("--workers", type=int, default=8, help="processes that play")
    parser.add_argument("--no-check", action="store_true",
                        help="leave out the matches against Stockfish's own levels")
    options = parser.parse_args()
    ladder = ["random", *(f"t{temperature:g}" for temperature in TEMPERATURES)]
    pairs = list(zip(ladder, ladder[1:])) + list(zip(ladder, ladder[2:]))
    pairs += [(name, "ours1320") for name in ladder[3:]]
    checked = () if options.no_check else CHECKED
    pairs += [(f"ours{elo}", f"theirs{elo}") for elo in checked]
    share = max(options.games // options.workers, 2)
    jobs = [(first, second, share, start * share) for first, second in pairs
            for start in range(options.games // share)]
    results: dict[tuple[str, str], tuple[int, int, int]] = {}
    with ProcessPoolExecutor(options.workers) as pool:
        for first, second, tally in pool.map(_played, jobs):
            before = results.get((first, second), (0, 0, 0))
            results[first, second] = tuple(one + other for one, other in zip(before, tally))
    for (first, second), (wins, draws, losses) in results.items():
        played = wins + draws + losses
        print(f"{first:>10} against {second:<10} +{wins} ={draws} -{losses}   "
              f"{(wins + draws / 2) / played:.3f} of {played}")
    measured = fit(results, "ours1320", 1320.0)
    print()
    for name in sorted(measured, key=measured.get):
        print(f"{name:>10} {measured[name]:7.0f}")
    print("\nTEMPERATURES = (")
    print(f"    ({round(measured['random'])}, None),")
    for temperature in TEMPERATURES:
        print(f"    ({round(measured[f't{temperature:g}'])}, {temperature:g}),")
    print(")")
    for elo in checked:
        wins, draws, losses = results[f"ours{elo}", f"theirs{elo}"]
        score = (wins + draws / 2) / (wins + draws + losses)
        apart = 400 * math.log10(score / (1 - score)) if 0 < score < 1 else math.inf
        print(f"this module's {elo} against Stockfish's own: {score:.3f}, {apart:+.0f} Elo")


if __name__ == "__main__":
    main()
