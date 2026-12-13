"""The packs of Go: what they hold, that the rules agree with every answer, and that they
are what their generator writes."""

from collections import Counter

import pytest

from boardgames_gym.game import make_game
from boardgames_gym.games.go import problems as generator
from boardgames_gym.problems.files import load, packs_for, shipped

SIZES = (5, 7, 9)
GAMES = {size: make_game("go", size=size) for size in SIZES}
PACKS = {size: packs_for(GAMES[size]) for size in SIZES}


def state_of(size: int, problem):
    return GAMES[size].decode(problem.position)


@pytest.mark.parametrize("size", SIZES)
def test_a_size_has_its_five_packs_and_no_position_twice(size):
    packs = PACKS[size]
    board = f"{size}x{size}"
    assert {name: len(pack.problems) for name, pack in packs.items()} == {
        f"capture-{board}": 150, f"capture-choice-{board}": 150, f"capture-judge-{board}": 150,
        f"core-{board}": 500, f"cursor-{board}": 50}
    for pack in packs.values():
        assert pack.header["rules"] == {"size": size} and pack.header["licence"] == "CC0-1.0"
    positions = Counter(problem.base_id for pack in packs.values() for problem in pack.problems)
    assert max(positions.values()) == 1 and len(positions) == 1000
    for pack in packs.values():
        for problem in pack.problems:
            # Nothing captured or played yet: capture-go takes the position too.
            assert problem.position.endswith(" 0 0 0 0")
            assert problem.base_id.startswith(f"go-{board}/") and problem.labels["size"] == size
    families = Counter(problem.labels["family"] for problem in packs[f"core-{board}"].problems)
    assert families == generator.CORE


def test_the_packs_are_for_go_and_for_capture_go_of_their_size():
    assert set(packs_for(make_game("go"))) == set(PACKS[9])
    assert set(packs_for(make_game("go", size=7, capture_win=1))) == set(PACKS[7])
    assert set(packs_for(make_game("go", size=5, capture_win=1))) == set(PACKS[5])
    assert packs_for(make_game("go", size=13)) == {}


@pytest.mark.parametrize("size", SIZES)
def test_a_capture_with_one_move_has_one_move_that_captures(size):
    game = GAMES[size]
    board = f"{size}x{size}"
    problems = [*PACKS[size][f"capture-{board}"].problems,
                *(problem for problem in PACKS[size][f"core-{board}"].problems
                  if problem.labels["family"] == "capture-1")]
    assert len(problems) == 350
    for problem in problems:
        state = state_of(size, problem)
        assert game.capturing_moves(state) == list(problem.line), problem.id
        taken = game.apply(state, problem.line[0]).captures[state.turn]
        assert problem.covariates["target"] == taken >= 1
        assert problem.covariates["stones"] == len(game.pieces(state))
        assert problem.prompt == f"{game.player_names[state.turn]} to move: capture"


@pytest.mark.parametrize("size", SIZES)
def test_an_escape_is_the_one_move_that_leaves_nothing_to_capture(size):
    game = GAMES[size]
    escapes = [problem for problem in PACKS[size][f"core-{size}x{size}"].problems
               if problem.labels["family"] == "escape-1"]
    for problem in escapes[::3]:
        state = state_of(size, problem)
        assert not game.capturing_moves(state)
        in_atari = [liberties for _, liberties in game.chains(state, state.turn)
                    if len(liberties) == 1]
        assert in_atari == [problem.line], problem.id
        safe = [move for move in game.legal_moves(state)
                if not game.capturing_moves(game.apply(state, move))]
        assert safe == list(problem.line), problem.id        # a pass leaves it too


@pytest.mark.parametrize("size", SIZES)
def test_a_capture_in_two_is_forced_and_its_first_move_is_the_only_one(size):
    game = GAMES[size]
    twos = [problem for problem in PACKS[size][f"core-{size}x{size}"].problems
            if problem.labels["family"] == "capture-2"]
    assert len(twos) == 150

    def forces_a_capture(state, first: str) -> bool:
        """Whether, after ``first``, every answer leaves the player a capture."""
        after = game.apply(state, first)
        if game.result(after) is not None or game.capturing_moves(after):
            return False
        return all(game.capturing_moves(game.apply(after, answer))
                   for answer in game.legal_moves(after))

    for problem in twos[::6]:
        state = state_of(size, problem)
        first, answer, then = problem.line
        assert not game.capturing_moves(state), problem.id
        after = game.apply(game.apply(state, first), answer)
        assert game.capturing_moves(after) == sorted([then, *problem.accept],
                                                     key=game.legal_moves(after).index)
        forcing = [move for move in game.legal_moves(state)
                   if move != "pass" and forces_a_capture(state, move)]
        assert forcing == [first], problem.id
        assert problem.difficulty == {"depth": 2} and problem.covariates["target"] >= 1


@pytest.mark.parametrize("size", SIZES)
def test_a_choice_offers_the_one_capture_among_three_moves_that_take_nothing(size):
    game = GAMES[size]
    places = Counter()
    for problem in PACKS[size][f"capture-choice-{size}x{size}"].problems:
        state = state_of(size, problem)
        right = [candidate.move for candidate in problem.candidates if candidate.correct]
        assert len(problem.candidates) == 4 and game.capturing_moves(state) == right
        places[[candidate.correct for candidate in problem.candidates].index(True)] += 1
        assert 0 <= problem.covariates["ataris_offered"] <= 3
    assert min(places.values()) >= 20


@pytest.mark.parametrize("size", SIZES)
def test_the_judgements_are_true_and_paired_by_the_stones_on_the_board(size):
    game = GAMES[size]
    problems = PACKS[size][f"capture-judge-{size}x{size}"].problems
    stones = {True: [], False: []}
    for problem in problems:
        state = state_of(size, problem)
        assert problem.answer is game.judge(state, "capture_in_1"), problem.id
        assert problem.question == (f"Can {game.player_names[state.turn]} capture a stone "
                                    f"with one move?")
        stones[problem.answer].append(problem.covariates["stones"])
        if not problem.answer:              # it looks as if it could: a chain has two liberties
            assert any(len(liberties) == 2
                       for _, liberties in game.chains(state, 1 - state.turn)), problem.id
    assert len(stones[True]) == len(stones[False]) == 75
    assert sorted(stones[True]) == sorted(stones[False])


@pytest.mark.parametrize("size", SIZES)
def test_the_cursor_pack_points_at_points_of_the_board(size):
    cells = {cell.id for cell in GAMES[size].board().cells}
    problems = PACKS[size][f"cursor-{size}x{size}"].problems
    assert {problem.format for problem in problems} == {"locate"}
    assert all(problem.target in cells for problem in problems)
    assert len({problem.target for problem in problems}) > min(20, size * size // 2)


def test_the_shipped_packs_are_what_the_generator_writes(tmp_path):
    written = generator.write(tmp_path)
    assert len(written) == 15
    here = shipped(GAMES[9])
    for path in written:
        name = path.name.removesuffix(".jsonl")
        assert path.read_bytes() == here[name].read_bytes(), name
        assert load(path).problems == load(here[name]).problems
