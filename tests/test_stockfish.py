"""Stockfish as an opponent: how a strength picks its move, the program it runs, and what
the env says of it. A stand-in program plays the engine, so that the tests need none; the
tests of Stockfish itself run where it is installed."""

import sys
from pathlib import Path

import pytest

from boardgames_gym.bots.registry import make, resolve
from boardgames_gym.core.rng import Draws
from boardgames_gym.game import make_game
from boardgames_gym.games.chess.stockfish import (HIGHEST, TEMPERATURES, Engine, Stockfish,
                                                  as_stockfish_picks, drawn_by_score, found,
                                                  level_of, under_stockfish)
from boardgames_gym.play.menu import StartMenu
from boardgames_gym.testing.digest import make as make_env
from helpers import IDLE, wait_for

STAND_IN = [sys.executable, str(Path(__file__).with_name("standin_engine.py"))]
CHESS = make_game("chess")
#: White mates with the queen on h7, and can also take a pawn or do nothing much.
MATE_IN_ONE = "6k1/5ppp/8/6N1/8/8/8/3Q2K1 w - - 0 1"


def there() -> bool:
    """Whether Stockfish is on this computer."""
    try:
        found()
    except ValueError:
        return False
    return True


needs_stockfish = pytest.mark.skipif(not there(), reason="Stockfish is not on this computer")


@pytest.fixture
def stand_in(monkeypatch):
    """The stand-in program takes Stockfish's place, in this process and in a bot's own."""
    monkeypatch.setenv("BOARDGAMES_STOCKFISH", " ".join(f'"{word}"' for word in STAND_IN))


def test_a_strength_has_the_level_stockfish_gives_it():
    assert level_of(1320) == 0.0 and level_of(1000) == 0.0
    assert level_of(2000) == pytest.approx(4.185, abs=0.001)
    assert level_of(3000) == pytest.approx(13.753, abs=0.001)
    assert [1 + int(level_of(elo)) for elo in (1320, 1700, 2100, 2500, 2800, 3000)] == [
        1, 3, 5, 7, 11, 14]                                 # the depth it searches to


def test_stockfishs_rule_plays_the_best_line_when_the_others_are_far_under_it():
    lines = [("best", 150), ("second", -700), ("third", -720), ("fourth", -900)]
    assert {as_stockfish_picks(lines, 13.0, Draws(seed)) for seed in range(60)} == {"best"}
    close = [("best", 40), ("second", 25), ("third", 10), ("fourth", -20)]
    played = [as_stockfish_picks(close, 0.0, Draws(seed)) for seed in range(200)]
    assert set(played) == {"best", "second", "third", "fourth"}     # a weak level plays any
    strong = [as_stockfish_picks(close, 19.0, Draws(seed)) for seed in range(200)]
    assert strong.count("fourth") < played.count("fourth")
    assert as_stockfish_picks(close, 5.0, Draws(7)) == as_stockfish_picks(close, 5.0, Draws(7))
    mate = [("mate", 99_999), ("good", 500)]
    assert {as_stockfish_picks(mate, 0.0, Draws(seed)) for seed in range(40)} == {"mate"}


def test_a_move_is_drawn_the_more_likely_the_better_it_scores():
    lines = [("best", 100), ("fine", 50), ("poor", -300), ("losing", -900)]
    cold = [drawn_by_score(lines, 0.05, Draws(seed)) for seed in range(100)]
    assert set(cold) == {"best"}
    warm = [drawn_by_score(lines, 2.0, Draws(seed)) for seed in range(400)]
    assert warm.count("best") > warm.count("fine") > warm.count("poor") > warm.count("losing")
    hot = [drawn_by_score(lines, 50.0, Draws(seed)) for seed in range(400)]
    assert hot.count("losing") > 60                                 # nearly any move
    # A mate is played whenever there is one: so a weak level can finish a game it has won.
    mate = [("mate", 99_999), *((f"quiet{number}", 0) for number in range(20))]
    assert {drawn_by_score(mate, 8.0, Draws(seed)) for seed in range(100)} == {"mate"}


def test_under_stockfishs_own_strengths_the_weaker_plays_warmer_and_more_at_random():
    (random_mover, none), (first, warmest) = TEMPERATURES[:2]
    assert none is None and [elo for elo, _ in TEMPERATURES] == sorted(
        elo for elo, _ in TEMPERATURES)
    assert random_mover < 0 < first < 1320 < TEMPERATURES[-1][0]    # the table spans the range
    assert under_stockfish(random_mover) == (warmest, 1.0)          # every move at random
    assert under_stockfish(first) == (pytest.approx(warmest), 0.0)
    temperature, at_random = under_stockfish(0)
    assert temperature == warmest and 0.0 < at_random < 1.0
    assert at_random == pytest.approx((first - 0) / (first - random_mover))
    steps = [under_stockfish(elo)[0] for elo in range(first, 1320, 20)]
    assert steps == sorted(steps, reverse=True) and steps[-1] < 1.0 < steps[0]
    for elo, measured in TEMPERATURES[1:-1]:
        assert under_stockfish(elo) == (pytest.approx(measured), 0.0)


def test_the_bot_plays_what_the_engines_lines_and_its_seed_give():
    state = CHESS.decode(MATE_IN_ONE)
    strong = Stockfish(CHESS, elo=HIGHEST, program=STAND_IN)
    assert {strong.choose(CHESS, state, seed) for seed in range(8)} == {"d1d8"}   # the mate
    weak = Stockfish(CHESS, elo=900, program=STAND_IN)
    assert {weak.choose(CHESS, state, seed) for seed in range(8)} == {"d1d8"}     # it too
    quiet = CHESS.initial()
    moves = [weak.choose(CHESS, quiet, seed) for seed in range(40)]
    assert set(moves) <= set(quiet.moves) and len(set(moves)) > 3
    assert moves == [Stockfish(CHESS, elo=900, program=STAND_IN).choose(CHESS, quiet, seed)
                     for seed in range(40)]
    lowest = Stockfish(CHESS, elo=0, program=["no", "such", "program"])
    assert lowest.choose(CHESS, state, 3) in state.moves             # it asks no engine
    assert strong.about()["name"] == "Stand-in 1" and len(strong.about()["sha256"]) == 64


def test_the_engine_is_told_the_moves_that_led_to_the_position():
    engine = Engine(STAND_IN)
    state = CHESS.apply(CHESS.apply(CHESS.initial(), "e2e4"), "d7d5")
    lines = engine.lines(state.board, 3, 4)
    assert lines[0] == ("e4d5", 100) and len(lines) == 4             # it takes the pawn
    assert len(engine.lines(state.board, 1, 200)) == len(state.moves)
    assert engine.name == "Stand-in 1"
    engine.close()
    with pytest.raises(RuntimeError, match="has stopped|stopped before"):
        engine.lines(state.board, 1, 1)


@pytest.mark.parametrize("arguments, message", [
    ({"elo": 3001}, "from 0 to 3000"), ({"elo": -1}, "from 0 to 3000"),
    ({"elo": 1500.5}, "whole number"), ({"elo": True}, "whole number")])
def test_a_strength_that_cannot_be_played_is_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        Stockfish(CHESS, program=STAND_IN, **arguments)


def test_a_computer_with_no_stockfish_says_how_to_get_one(monkeypatch):
    monkeypatch.setenv("BOARDGAMES_STOCKFISH", "no-such-stockfish")
    with pytest.raises(ValueError, match="Install Stockfish.*BOARDGAMES_STOCKFISH"):
        resolve("stockfish?elo=1500", CHESS)
    with pytest.raises(RuntimeError, match="does not start"):
        Engine(["no-such-stockfish"])
    assert found(STAND_IN) == STAND_IN
    # The menu then starts on an opponent that needs no engine.
    chess_menu = StartMenu({"game": "Chess-v0"})
    opponent = next(row for row in chess_menu.rows() if row.key == "opponent")
    assert opponent.shown == "alphabeta?depth=2" and "stockfish?elo=1200" in opponent.values


def test_the_env_plays_against_it_and_says_which_program_it_was(stand_in):
    menu = StartMenu({"game": "Chess-v0"})
    assert next(row for row in menu.rows() if row.key == "opponent").shown == "stockfish?elo=1200"
    env = make_env("Chess-v0", opponent="stockfish?elo=1500", side="black", reply_seconds=0.1)
    env.reset(seed=4)
    sample = wait_for(env, "response")
    assert sample["ply"] == 1 and env.step(IDLE)                 # white, the bot, has moved
    opponent = env.provenance()["opponent"]
    assert (opponent["spec"], opponent["options"]) == ("stockfish?elo=1500", {"elo": 1500})
    assert opponent["program"]["name"] == "Stand-in 1" and env.provenance()["replay"] == (
        "seed and actions")
    again = make_env("Chess-v0", opponent="stockfish?elo=1500", side="black", reply_seconds=0.1)
    again.reset(seed=4)
    assert wait_for(again, "response")["position"] == sample["position"]
    env.close()
    again.close()
    assert "program" not in make_env("Chess-v0", opponent="greedy").provenance()["opponent"]


@needs_stockfish
def test_stockfish_itself_gives_the_same_move_to_the_same_position_and_seed():
    state = CHESS.apply(CHESS.apply(CHESS.initial(), "e2e4"), "e7e5")
    for elo in (700, 1320, 2000):
        first, second = (make(resolve(f"stockfish?elo={elo}", CHESS), CHESS) for _ in range(2))
        moves = [first.choose(CHESS, state, seed) for seed in range(5)]
        assert moves == [second.choose(CHESS, state, seed) for seed in range(5)], elo
        assert set(moves) <= set(state.moves)
    assert first.about()["name"].startswith("Stockfish")


@needs_stockfish
def test_stockfish_itself_mates_when_it_is_strong_and_loses_to_itself_when_it_is_weak():
    strong = make(resolve("stockfish?elo=2400", CHESS), CHESS)
    weak = make(resolve("stockfish?elo=500", CHESS), CHESS)
    state = CHESS.initial()
    while CHESS.result(state) is None and len(state.board.move_stack) < 300:
        mover = strong if state.board.turn else weak
        state = CHESS.apply(state, mover.choose(CHESS, state, len(state.board.move_stack)))
    assert CHESS.result(state).winner == 0 and CHESS.result(state).reason == "checkmate"
