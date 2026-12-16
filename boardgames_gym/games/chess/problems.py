"""The packs of chess, and how they are made from Lichess's puzzle database.

Lichess makes its puzzles from its players' games, rates each by how the people who try it do
(Glicko-2), tags it with themes, and gives the whole database to the public domain (CC0):
https://database.lichess.org/#puzzles. ``python -m boardgames_gym.games.chess.problems FILE``
reads a copy of ``lichess_db_puzzle.csv.zst`` and writes the packs of this folder's ``packs``,
the same bytes each time for the same copy: every choice follows from :data:`SEED`.

Only puzzles many people have tried are taken (:func:`well_tried`), and only positions that
python-chess takes as legal, with a solution it can play. As on Lichess, the position starts
one move before the puzzle: the opponent's move is played first (a problem's ``setup``), and
any move that mates at once is right (``any_win``).

A puzzle has one category: the first of ``categories.toml`` that has one of the themes
Lichess gives it (:func:`cell_of`). Its labels say so (``category``, the ``stage`` that
teaches it, and ``theme``, the Lichess theme by which it fitted), with its ``band`` of
ratings and every theme it has (``themes``).

``core``
    Up to :data:`PER_CELL` puzzles of each category in each of :data:`BANDS` of ratings: the
    bank that the course and the trial builder draw from. Each puzzle is in one pool
    (``labels["pool"]``, :func:`pool_of`): ``teach`` for the course, ``more`` for practice,
    ``test`` for trials, which no participant has met in practice.
``mate-in-1``, ``tactics-easy``, ``tactics-medium``, ``tactics-hard``
    Puzzles to play, by category and by rating.
``mate-in-1-choice``
    One mating move among three that do not mate: checks first, then captures, since those
    are the moves that tempt.
``mate-in-1-judge``
    "Can the side to move give checkmate with one move?": as many positions where it can
    as where it cannot, paired by how many pieces are on the board. Half of those where it
    cannot are mates in two, which look like the others; half are other tactics.
``cursor``
    A square to bring the cursor to, on the positions of puzzles.
"""

from __future__ import annotations

import csv
import hashlib
import heapq
import io
import shutil
import subprocess
import sys
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path

import chess

from boardgames_gym.core.rng import Draws, mix
from boardgames_gym.game import make_game
from boardgames_gym.problems.categories import Category, categories_of
from boardgames_gym.problems.derive import as_control, as_judgement, asked_in
from boardgames_gym.problems.files import save
from boardgames_gym.problems.model import POOLS, Candidate, Problem, check

#: What every choice of the generator follows from.
SEED = 1
#: The low ends of the bands of ratings of the core bank, each 200 wide.
BANDS = tuple(range(600, 2600, 200))
#: The most puzzles the core bank takes of one category in one band.
PER_CELL = 150
#: The pool of each sixth of the core bank: half of it is for trials, a sixth for the course.
SIXTHS = ("test", "test", "test", "teach", "more", "more")
assert set(SIXTHS) == set(POOLS)
_FOLDER = Path(__file__).parent / "packs"
_COLUMNS = ("PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays",
            "Themes", "GameUrl", "OpeningTags")


def lines(source: Path) -> Iterator[str]:
    """The lines of the database's file, as Lichess gives it: read with the ``zstd`` command.

    :raises RuntimeError: there is no ``zstd`` command, or it does not read the file to its
        end.
    """
    if shutil.which("zstd") is None:
        raise RuntimeError("reading the database needs the zstd command "
                           "(https://facebook.github.io/zstd/)")
    held = None
    with subprocess.Popen(["zstd", "-dc", str(source)], stdout=subprocess.PIPE) as process:
        for line in io.TextIOWrapper(process.stdout, encoding="utf-8", newline=""):
            if held is not None:
                yield held
            held = line
    if process.returncode:
        # A file cut short reads well up to where it stops, and its last line there may be
        # half a line: that one is held back, and packs are not made from the rest.
        raise RuntimeError(f"zstd did not read {source} to its end "
                           f"(exit code {process.returncode})")
    if held is not None:
        yield held


def well_tried(row: dict[str, str]) -> bool:
    """Whether many people have tried the puzzle, liked it, and its rating has settled."""
    return (int(row["NbPlays"]) >= 1000 and int(row["Popularity"]) >= 80
            and int(row["RatingDeviation"]) <= 80)


@cache
def categories() -> tuple[Category, ...]:
    """The categories of chess, in the order a puzzle is given one."""
    return categories_of(make_game("chess"))


def fitted(themes: Sequence[str]) -> tuple[Category, str] | None:
    """The category of a puzzle that has these themes, and the theme by which it fits: the
    first category that has one of them; None when no category has. A category with no
    themes is one of the rules, which no puzzle is about."""
    for category in categories():
        theme = next((theme for theme in category.found.get("themes", ()) if theme in themes),
                     None)
        if theme is not None:
            return category, theme
    return None


def cell_of(row: dict[str, str]) -> tuple[str, int] | None:
    """The category and the band the puzzle counts for in the core bank, or None."""
    rating = int(row["Rating"])
    fits = fitted(row["Themes"].split())
    if fits is None or not BANDS[0] <= rating < BANDS[-1] + 200:
        return None
    return fits[0].id, rating // 200 * 200


def pool_of(puzzle: str) -> str:
    """The pool of the puzzle with this id. It follows from the id and :data:`SEED` alone,
    so a puzzle keeps its pool whatever else the bank holds."""
    return SIXTHS[mix(SEED, zlib.crc32(f"pool/{puzzle}".encode())) % len(SIXTHS)]


def chosen(source: Path) -> dict[tuple[str, int], list[dict[str, str]]]:
    """For each category and band, the well-tried puzzles the generator keeps: the
    :data:`PER_CELL` whose ids come first once scrambled with :data:`SEED`, and twice as
    many again in reserve for the puzzles python-chess refuses and for the smaller packs."""
    kept: dict[tuple[str, int], list[tuple[int, str, dict[str, str]]]] = {}
    reader = csv.DictReader(lines(source))
    if tuple(reader.fieldnames or ())[:len(_COLUMNS)] != _COLUMNS:
        raise ValueError(f"{source} is not Lichess's puzzle database: its columns are "
                         f"{reader.fieldnames}")
    for row in reader:
        cell = cell_of(row) if well_tried(row) else None
        if cell is None:
            continue
        key = mix(SEED, zlib.crc32(row["PuzzleId"].encode()))
        heap = kept.setdefault(cell, [])
        # A heap of the smallest keys: the largest of them is on top, to be pushed out.
        entry = (-key, row["PuzzleId"], row)
        if len(heap) < 3 * PER_CELL:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    return {cell: [row for _, _, row in sorted(heap, reverse=True)]
            for cell, heap in sorted(kept.items())}


def problem_of(game, row: dict[str, str], cell: tuple[str, int]) -> Problem | None:
    """The puzzle as a problem to play, or None when python-chess does not take its position
    or its moves."""
    try:
        board = chess.Board(row["FEN"])
        if not board.is_valid():
            return None
        moves = []
        for text in row["Moves"].split():
            move = board.parse_uci(text)        # Lichess writes castling in two ways
            moves.append(board.uci(move))
            board.push(move)
        after_setup = game.apply(game.decode(row["FEN"]), moves[0])
    except ValueError:
        return None
    if len(moves) < 2 or len(moves) % 2 or (cell[0].startswith("mate.")
                                           and not board.is_checkmate()):
        return None
    category, theme = fitted(row["Themes"].split())
    facts = game.features(after_setup)
    first = chess.Move.from_uci(moves[1])
    made = Problem(
        row["PuzzleId"], row["FEN"], setup=(moves[0],), line=tuple(moves[1:]), any_win=True,
        base_id=f"lichess/{row['PuzzleId']}",
        difficulty={"rating": int(row["Rating"]), "deviation": int(row["RatingDeviation"]),
                    "plays": int(row["NbPlays"]), "popularity": int(row["Popularity"])},
        covariates={**facts, "moves": len(moves) // 2,
                    "capture": int(after_setup.board.is_capture(first)),
                    "gives_check": int(after_setup.board.gives_check(first))},
        labels={"category": category.id, "stage": category.stage, "theme": theme,
                "band": cell[1], "themes": row["Themes"].split()})
    try:
        check(game, made)
    except ValueError:
        return None
    return made


def _mates(game, state) -> list[str]:
    """The moves that give checkmate at once."""
    return [move for move in game.legal_moves(state)
            if game.apply(state, move).board.is_checkmate()]


def _draws(what: str) -> Draws:
    """The draws for one thing the generator makes, by its name: they are the same whatever
    else it makes, and in whatever order."""
    return Draws(mix(SEED, zlib.crc32(what.encode())))


def as_choice(game, problem: Problem) -> Problem | None:
    """A mate in one as a choice: its mating move among three moves that do not mate, checks
    first, then captures, since those are the ones that tempt; None when the position has
    several mates or fewer than three other moves. ``checks_offered`` is added to what a
    design may match on: how many of the four moves give check."""
    state = asked_in(game, problem)
    mates = _mates(game, state)
    others = [move for move in game.legal_moves(state) if move not in mates]
    if len(mates) != 1 or len(others) < 3:
        return None
    board = state.board

    def plainness(move: str) -> int:
        parsed = chess.Move.from_uci(move)
        return 0 if board.gives_check(parsed) else 1 if board.is_capture(parsed) else 2

    draws = _draws(f"{problem.id}-choice")
    # The sort keeps the shuffled order among moves that tempt as much as each other.
    foils = sorted(draws.shuffled(others), key=plainness)[:3]
    offered = [Candidate(mates[0], True), *(Candidate(move) for move in foils)]
    side = game.player_names[game.to_move(state)]
    checks = 1 + sum(plainness(move) == 0 for move in foils)
    return Problem(
        f"{problem.id}-choice", problem.position, format="choice", setup=problem.setup,
        candidates=tuple(draws.shuffled(offered)), prompt=f"{side}: which move is checkmate?",
        base_id=problem.base_id, difficulty=problem.difficulty,
        covariates={**problem.covariates, "checks_offered": checks}, labels=problem.labels)


def _in_turn(lists: list[list[Problem]]) -> list[Problem]:
    """The problems of several lists, one of each in turn, until all are through."""
    longest = max(map(len, lists), default=0)
    return [one[place] for place in range(longest) for one in lists if place < len(one)]


def packs(source: Path) -> dict[str, list[Problem]]:
    """Every pack, by name, from the database's file."""
    game = make_game("chess")
    made: dict[tuple[str, int], list[Problem]] = {}
    for cell, rows in chosen(source).items():
        problems = (problem_of(game, row, cell) for row in rows)
        made[cell] = [problem for problem in problems if problem is not None]
    core = [replace(problem, labels={**problem.labels, "pool": pool_of(problem.id)})
            for cell in made for problem in made[cell][:PER_CELL]]
    # The smaller packs take only puzzles the core bank leaves: none is in both.
    spare = {cell: problems[PER_CELL:] for cell, problems in made.items()}
    # Mates in one: a third of each band to play, a third as choices, a third to judge.
    mates = [spare[cell] for cell in spare if cell[0] == "mate.in-1"]
    to_play = _in_turn([band[0::3] for band in mates])
    choices = [as_choice(game, problem)
               for problem in _in_turn([band[1::3] for band in mates])[:450]]
    choices = [problem for problem in choices if problem is not None]
    def judged(problem: Problem) -> Problem:
        return as_judgement(game, problem, "mate_in_1", f"{problem.id}-judge")

    yes = [judged(problem) for problem in _in_turn([band[2::3] for band in mates])[:300]]
    # Positions where it cannot: mates in two, which look like mates in one, and tactics of
    # the themes that are no mate, a pair of each kind in turn.
    near = _in_turn([spare[cell] for cell in spare if cell[0] == "mate.in-2"])[:400]
    far = _in_turn([spare[cell] for cell in spare if not cell[0].startswith("mate.")])[:400]
    cannot = [[asked for asked in map(judged, kind) if asked.answer is False]
              for kind in (near, far)]
    pairs = []
    for asked in yes:
        # One with as many pieces on the board, give or take two.
        kind = cannot[len(pairs) // 2 % 2]
        match = next((other for other in kind if abs(other.covariates["pieces"]
                                                      - asked.covariates["pieces"]) <= 2), None)
        if match is not None and len(pairs) < 300:
            kind.remove(match)
            pairs += [asked, match]
    by_rating = {"easy": (600, 1200), "medium": (1200, 1800), "hard": (1800, 2600)}
    tactics = {}
    for name, (low, high) in by_rating.items():
        tactics[f"tactics-{name}"] = _in_turn(
            [spare[cell] for cell in spare if low <= cell[1] < high])[:300]
    squares = [chess.square_name(square) for square in chess.SQUARES]
    cursor = [as_control(problem, _draws(f"{problem.id}-locate").choice(squares))
              for problem in tactics["tactics-medium"][:100]]
    return {"core": core, "mate-in-1": to_play[:300], "mate-in-1-choice": choices[:300],
            "mate-in-1-judge": _draws("mate-in-1-judge").shuffled(pairs), **tactics,
            "cursor": cursor}


_TITLES = {
    "core": "The core bank: sixty categories in ten bands of ratings",
    "mate-in-1": "Mate in one", "mate-in-1-choice": "Mate in one: which move?",
    "mate-in-1-judge": "Can the side to move mate with one move?",
    "tactics-easy": "Tactics rated under 1200", "tactics-medium": "Tactics rated 1200 to 1800",
    "tactics-hard": "Tactics rated 1800 and more", "cursor": "Bring the cursor to a square",
}


def write(source: Path, folder: Path = _FOLDER) -> list[Path]:
    """Write every pack to ``folder`` from the database's file, and return the files."""
    folder.mkdir(exist_ok=True)
    with open(source, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    written = []
    for name, problems in packs(source).items():
        header = {
            "title": _TITLES[name], "game": "chess", "licence": "CC0-1.0",
            "author": "Lichess (lichess.org), from its players' games and attempts",
            "source": "https://database.lichess.org/#puzzles", "source_sha256": digest,
            "generator": "python -m boardgames_gym.games.chess.problems", "seed": SEED,
        }
        path = folder / (f"{name}.jsonl.gz" if name == "core" else f"{name}.jsonl")
        save(path, problems, header)
        written.append(path)
    return written


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m boardgames_gym.games.chess.problems "
                 "lichess_db_puzzle.csv.zst")
    for path in write(Path(sys.argv[1])):
        print(path)
