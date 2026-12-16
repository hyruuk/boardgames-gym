"""The packs of chess: what they hold, that python-chess agrees with every answer, and that
they are what their generator writes from Lichess's database."""

import hashlib
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import chess
import pytest

from boardgames_gym.game import make_game
from boardgames_gym.games.chess import problems as generator
from boardgames_gym.problems.files import load, packs_for, shipped
from boardgames_gym.problems.model import check

GAME = make_game("chess")
PACKS = packs_for(GAME)
#: The packs made from Lichess's database; ``basics`` is made from the rules
#: (tests/test_chess_basics.py).
NAMES = ("core", "cursor", "mate-in-1", "mate-in-1-choice", "mate-in-1-judge", "tactics-easy",
         "tactics-hard", "tactics-medium")


def asked_in(problem) -> chess.Board:
    """The board a problem's participant answers on: after its setup."""
    board = chess.Board(problem.position)
    for move in problem.setup:
        board.push_uci(move)
    return board


def mates(board: chess.Board) -> list[str]:
    found = []
    for move in list(board.legal_moves):
        board.push(move)
        if board.is_checkmate():
            found.append(move.uci())
        board.pop()
    return found


def test_chess_ships_its_packs_each_in_the_public_domain_and_from_lichess():
    assert sorted(PACKS) == sorted((*NAMES, "basics"))
    for pack in (PACKS[name] for name in NAMES):
        assert pack.header["licence"] == "CC0-1.0" and pack.header["game"] == "chess"
        assert pack.header["source"] == "https://database.lichess.org/#puzzles"
        assert len(pack.header["source_sha256"]) == 64
    assert len({PACKS[name].header["source_sha256"] for name in NAMES}) == 1


def test_a_puzzle_takes_the_first_category_that_has_one_of_its_themes():
    def category_of(*themes):
        fits = generator.fitted(themes)
        return fits and (fits[0].id, fits[1])

    # A narrow category comes before a wide one.
    assert category_of("fork", "mateIn2", "smotheredMate") == ("mate.smothered", "smotheredMate")
    assert category_of("mateIn2", "fork", "short") == ("mate.in-2", "mateIn2")
    assert category_of("endgame", "rookEndgame", "fork") == ("tactics.fork", "fork")
    assert category_of("advancedPawn", "rookEndgame", "crushing") == ("endgame.rook",
                                                                      "rookEndgame")
    assert category_of("sacrifice", "deflection") == ("tactics.deflection", "deflection")
    # What has no theme with a name is calculation, by its goal.
    assert category_of("advantage", "middlegame", "short") == ("calculation", "advantage")
    assert category_of("middlegame") is None


def test_the_core_bank_has_each_category_in_bands_of_ratings_and_one_category_a_puzzle():
    core = PACKS["core"].problems
    cells = Counter((problem.labels["category"], problem.labels["band"]) for problem in core)
    assert 40_000 <= len(core) <= 90_000 and max(cells.values()) == generator.PER_CELL
    assert {category for category, _ in cells} == {category.id
                                                   for category in generator.categories()
                                                   if "themes" in category.found}
    assert {band for _, band in cells} == set(generator.BANDS)
    assert len({problem.id for problem in core}) == len(core)
    for problem in core[::97]:
        labels, rating = problem.labels, problem.difficulty["rating"]
        assert labels["band"] <= rating < labels["band"] + 200
        category, theme = generator.fitted(labels["themes"])
        assert (labels["category"], labels["stage"], labels["theme"]) == (
            category.id, category.stage, theme)
        assert problem.difficulty["plays"] >= 1000 and problem.difficulty["deviation"] <= 80
        assert (problem.format, len(problem.setup), problem.any_win) == ("play", 1, True)
        assert problem.base_id == f"lichess/{problem.id}"


def test_half_of_the_core_bank_is_kept_for_trials_and_a_pool_follows_from_the_id():
    core = PACKS["core"].problems
    pools = Counter(problem.labels["pool"] for problem in core)
    assert set(pools) == {"test", "teach", "more"}
    assert 0.48 < pools["test"] / len(core) < 0.52
    assert 0.15 < pools["teach"] / len(core) < 0.185
    assert all(problem.labels["pool"] == generator.pool_of(problem.id) for problem in core)
    # In each category that is large enough to tell, too.
    sizes = Counter(problem.labels["category"] for problem in core)
    kept = Counter(problem.labels["category"] for problem in core
                   if problem.labels["pool"] == "test")
    for category, size in sizes.items():
        if size >= 300:
            assert 0.4 < kept[category] / size < 0.6, category
    # The smaller packs have no pool: they are no part of the bank.
    assert not any("pool" in problem.labels for problem in PACKS["mate-in-1"].problems)


@pytest.mark.parametrize("name", NAMES)
def test_python_chess_takes_every_position_and_plays_every_line(name):
    problems = PACKS[name].problems
    for problem in (problems[::23] if name == "core" else problems):
        check(GAME, problem)
        board = asked_in(problem)
        assert problem.covariates["pieces"] == len(board.piece_map())
        for move in problem.line:
            board.push_uci(move)
        if problem.format == "play" and problem.labels["category"].startswith("mate."):
            assert board.is_checkmate(), f"{problem.id}: its line does not end in mate"
        if problem.format == "play" and problem.labels["theme"].startswith("mateIn"):
            moves, longest = (len(problem.line) + 1) // 2, int(problem.labels["theme"][-1])
            # Lichess's last theme of the kind, mate in five, is mate in five or more.
            assert moves == longest or (longest == 5 and moves > 5)


def test_the_puzzles_to_play_are_three_hundred_a_pack_by_theme_and_by_rating():
    assert [len(PACKS[name].problems) for name in ("mate-in-1", "tactics-easy",
                                                    "tactics-medium", "tactics-hard")] == [300] * 4
    assert {problem.labels["theme"] for problem in PACKS["mate-in-1"].problems} == {"mateIn1"}
    for name, (low, high) in (("tactics-easy", (600, 1200)), ("tactics-medium", (1200, 1800)),
                              ("tactics-hard", (1800, 2600))):
        ratings = [problem.difficulty["rating"] for problem in PACKS[name].problems]
        assert low <= min(ratings) and max(ratings) < high
        assert len({problem.labels["theme"] for problem in PACKS[name].problems}) >= 8
    in_core = {problem.base_id for problem in PACKS["core"].problems}
    assert not in_core & {problem.base_id for problem in PACKS["mate-in-1"].problems}


def test_a_choice_offers_the_one_mating_move_among_three_that_do_not_mate():
    problems = PACKS["mate-in-1-choice"].problems
    assert len(problems) == 300
    places = Counter()
    for problem in problems:
        board = asked_in(problem)
        right = [candidate.move for candidate in problem.candidates if candidate.correct]
        assert len(problem.candidates) == 4 and mates(board) == right
        places[[candidate.correct for candidate in problem.candidates].index(True)] += 1
        checks = [board.gives_check(chess.Move.from_uci(candidate.move))
                  for candidate in problem.candidates]
        assert problem.covariates["checks_offered"] == sum(checks)
        # A move that only looks like mate is offered before one that does not: where a
        # foil gives no check, no move left out gives one.
        if not all(checks):
            offered = {candidate.move for candidate in problem.candidates}
            assert not any(board.gives_check(move) for move in board.legal_moves
                           if move.uci() not in offered)
    assert min(places.values()) >= 50                       # the right move is on every button


def test_the_judgements_are_true_and_as_many_yes_as_no_with_as_many_pieces():
    problems = PACKS["mate-in-1-judge"].problems
    answers = Counter(problem.answer for problem in problems)
    assert answers[True] == answers[False] >= 100
    for problem in problems:
        assert problem.answer == bool(mates(asked_in(problem)))
        assert "give checkmate with one move" in problem.question
    pieces = {answer: sorted(problem.covariates["pieces"] for problem in problems
                             if problem.answer is answer) for answer in (True, False)}
    mean = {answer: sum(counts) / len(counts) for answer, counts in pieces.items()}
    assert abs(mean[True] - mean[False]) <= 1.0
    # Half of the positions where it cannot are mates in two: they look like the others.
    themes = Counter(problem.labels["theme"] for problem in problems if not problem.answer)
    assert themes["mateIn2"] == answers[False] // 2 and themes["mateIn1"] == 0
    assert len(themes) >= 8


def test_the_cursor_pack_points_at_squares_of_real_positions():
    problems = PACKS["cursor"].problems
    assert len(problems) == 100 and {problem.format for problem in problems} == {"locate"}
    assert len({problem.target for problem in problems}) > 30


def test_a_database_file_cut_short_is_refused_and_so_is_another_file(tmp_path):
    if shutil.which("zstd") is None:
        pytest.skip("there is no zstd command")
    rows = ("PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,"
            "OpeningTags\n" + "".join(
                f"{number:05d},r6k/pp2r2p/4Rp1Q/3p4/8/1N1P2R1/PqP2bPP/7K b - - 0 24,"
                f"f2g3 e6e7 b2b1 b3c1 b1c1 h6c1,1866,76,95,10675,crushing hangingPiece long,"
                f"https://lichess.org/787zsVup/black#48,\n" for number in range(20000)))
    whole = tmp_path / "whole.csv.zst"
    subprocess.run(["zstd", "-q", "-o", str(whole)], input=rows.encode(), check=True)
    kept = generator.chosen(whole)
    assert list(kept) == [("tactics.hanging-piece", 1800)]
    assert len(kept["tactics.hanging-piece", 1800]) == 3 * generator.PER_CELL
    cut = tmp_path / "cut.csv.zst"
    cut.write_bytes(whole.read_bytes()[:-40])
    with pytest.raises(RuntimeError, match="did not read .* to its end"):
        generator.chosen(cut)
    other = tmp_path / "other.csv.zst"
    subprocess.run(["zstd", "-q", "-o", str(other)], input=b"id,position\n1,x\n", check=True)
    with pytest.raises(ValueError, match="is not Lichess's puzzle database"):
        generator.chosen(other)


def test_the_shipped_packs_are_what_the_generator_writes_from_the_database(tmp_path):
    source = os.environ.get("BOARDGAMES_LICHESS_PUZZLES")
    if not source:
        pytest.skip("BOARDGAMES_LICHESS_PUZZLES names no copy of lichess_db_puzzle.csv.zst")
    with open(source, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != PACKS["core"].header["source_sha256"]:
        pytest.skip("the copy of the database is not the one the packs were made from")
    for written in generator.write(Path(source), tmp_path):
        name = written.name.removesuffix(".gz").removesuffix(".jsonl")
        # The hash of what a file holds: the same however its bytes were compressed.
        assert load(written).sha256 == load(shipped(GAME)[name]).sha256, written.name
