"""The opponent that adapts to the participant: how a move is weighed, how the rating follows
the moves, and what the env says of it. A stand-in program plays the engine, so that the
tests need none; the test of Stockfish itself runs where it is installed."""

import json
import math
import sys
from pathlib import Path

import chess
import pytest

from boardgames_gym.bots.registry import make, resolve
from boardgames_gym.core.rng import Draws
from boardgames_gym.game import make_game
from boardgames_gym.games.chess.adaptive import (_GRID, LEVELS, START, Adaptive, aim, level_of,
                                                 likelihoods, share, sharpness_of)
from boardgames_gym.games.chess.stockfish import _MATE, found
from boardgames_gym.play.menu import StartMenu, against
from boardgames_gym.testing.digest import make as make_env
from boardgames_gym.wrappers import MoveActions
from standin_engine import scored

STAND_IN = [sys.executable, str(Path(__file__).with_name("standin_engine.py"))]
CHESS = make_game("chess")
FAST = {"reply_seconds": 0.0, "feedback_seconds": 0.05}


def there() -> bool:
    """Whether Stockfish is on this computer."""
    try:
        found()
    except ValueError:
        return False
    return True


@pytest.fixture
def stand_in(monkeypatch):
    """The stand-in program takes Stockfish's place, in this process and in a bot's own."""
    monkeypatch.setenv("BOARDGAMES_STOCKFISH", " ".join(f'"{word}"' for word in STAND_IN))


def drawn(sharpness: float, moves: int, seed: int) -> list[tuple[list[float], float]]:
    """What is seen of a player who draws each move with ``sharpness``, in positions of
    eight moves whose worths are drawn too: for each move, how likely it is at each
    sharpness of the grid, and what it gave away."""
    draws, seen = Draws(seed), []
    for _ in range(moves):
        worths = [draws.below(1000) / 1000 * 0.5 + 0.25 for _ in range(8)]
        top = max(worths)
        weights = [round(1_000_000 * math.exp(sharpness * (worth - top))) for worth in worths]
        played = worths[draws.weighted(weights)]
        seen.append((likelihoods(worths, played), top - played))
    return seen


def test_a_score_is_worth_a_share_of_the_points():
    assert share(0) == 0.5 and share(100) == pytest.approx(0.591, abs=0.001)
    assert share(-100) == pytest.approx(1 - share(100))
    assert [share(score) for score in (-900, -300, 0, 300, 900)] == sorted(
        share(score) for score in (-900, -300, 0, 300, 900))
    assert (share(99_999), share(-99_998)) == (1.0, 0.0)            # a mate, either way


def test_what_a_score_is_worth_to_the_opponent_goes_on_above_an_even_score():
    # Up to an even score it is the share of the points, and it leaves it at the same rate.
    assert aim(-300) == share(-300) and aim(0) == share(0) == 0.5 and aim(-_MATE + 1) == 0.0
    assert aim(20) == pytest.approx(share(20), abs=1e-4)
    # Where the share has no more to tell, a better score is still worth more, up to a point.
    assert share(900) < share(1500) < 1 < aim(900) < aim(1500) == aim(3000)
    # A mate is worth more than any score, and the sooner the more.
    mate_in = {moves: aim(_MATE - moves) for moves in (1, 3, 12, 40)}
    assert mate_in[1] > mate_in[3] > mate_in[12] == mate_in[40] > aim(3000)


def test_in_a_position_that_is_won_it_gives_the_mate_it_has(stand_in):
    # White is a queen and a rook up, and five of its moves are mate. By the pieces on the
    # board, which is all the stand-in program counts, every move keeps the game won: so by
    # the share of the points alone it would play any of them.
    game = make_game("chess", fen="7k/8/6Q1/8/8/8/8/K5R1 w - - 0 1")
    state, bot = game.initial(), Adaptive(game)
    moves = game.legal_moves(state)
    mates = {move for move in moves if game.apply(state, move).board.is_checkmate()}
    assert len(mates) == 5 and len(moves) > 30
    worths = bot._worth(state.board)
    assert max(worths.values()) - min(worths.values()) < 0.01
    assert {bot.choose(game, state, seed) for seed in range(40)} <= mates


def test_a_sharpness_reads_as_a_level_and_back():
    for level, sharpness in LEVELS:
        assert level_of(sharpness) == level
        assert sharpness_of(level) == pytest.approx(sharpness)
    for level in range(250, 2200, 150):
        assert abs(level_of(sharpness_of(level)) - level) <= 1
    # Beyond the levels measured it goes on in a straight line, within what makes sense.
    assert level_of(_GRID[0]) == 0 and 2200 < level_of(40.0) <= 3000
    assert _GRID[0] <= sharpness_of(0) < sharpness_of(200)
    assert sharpness_of(3000) > sharpness_of(2200)


def test_a_position_whose_moves_are_worth_the_same_says_nothing_of_a_player():
    same = likelihoods([0.5] * 5, 0.5)
    assert max(same) - min(same) < 1e-9
    best = likelihoods([0.9, 0.5, 0.4, 0.1], 0.9)
    worst = likelihoods([0.9, 0.5, 0.4, 0.1], 0.1)
    assert best == sorted(best) and worst == sorted(worst, reverse=True)


def test_the_rating_is_the_sharpness_a_player_draws_moves_with(stand_in):
    bot = Adaptive(CHESS)
    start = bot._rating(bot._fit(None, []))
    assert start == pytest.approx(sharpness_of(START), rel=0.05)    # nothing seen: the prior
    sharp = bot._rating(bot._fit(None, drawn(20.0, 400, seed=1)))
    soft = bot._rating(bot._fit(None, drawn(5.0, 400, seed=1)))
    assert 16 < sharp < 25 and 4 < soft < 6.5
    # A few moves move the rating a little, more moves more: it leans on them by degrees.
    few = bot._rating(bot._fit(None, drawn(40.0, 5, seed=2)))
    more = bot._rating(bot._fit(None, drawn(40.0, 60, seed=2)))
    assert start < few < more


def test_what_was_learnt_in_the_games_before_counts_and_fades(stand_in):
    bot = Adaptive(CHESS)
    old, new = drawn(30.0, 300, seed=3), drawn(4.0, 300, seed=4)
    memory = {"moves": 300.0, "fit": bot._fit(None, old)}
    with_memory = bot._rating(bot._fit(memory, []))
    assert with_memory > 20                           # the games before speak, with no move yet
    after = bot._rating(bot._fit(memory, new))
    alone = bot._rating(bot._fit(None, new))
    assert alone < after < with_memory                # and the later moves weigh more
    assert after < (with_memory + alone) / 2


def test_it_learns_from_a_game_that_is_over_and_starts_the_next_from_there(stand_in):
    bot = Adaptive(CHESS)
    state = CHESS.initial()
    for move in ("f2f3", "e7e5", "g2g4", "d8h4"):       # black mates: the bot was white
        state = CHESS.apply(state, move)
    memory = bot.learn(CHESS, state, None, 0)
    assert memory["moves"] == 2 and len(memory["fit"]) == len(_GRID)
    assert json.loads(json.dumps(memory)) == memory
    assert Adaptive(CHESS).learn(CHESS, state, None, 0) == memory
    bot.choose(CHESS, CHESS.initial(), 1, memory)
    assert bot.notes()["moves"] == 2.0 and bot.notes()["gave_away"] is None
    fresh = Adaptive(CHESS)
    fresh.choose(CHESS, CHESS.initial(), 1)
    assert fresh.notes()["moves"] == 0.0 and fresh.notes()["like_elo"] != bot.notes()["like_elo"]


#: White's queen can take a rook, two knights, a bishop or a pawn, or take nothing.
PIECES_TO_TAKE = "4k3/8/1n1b1r2/8/2pQp3/8/1n4b1/4K3 w - - 0 1"


def test_in_a_game_its_rating_follows_how_the_participant_plays(stand_in):
    def noted(picks: str) -> list[dict]:
        """The bot's notes of a game in which white plays the move the stand-in scores
        highest each time, or the one it scores lowest."""
        env = make_env("Chess-v0", opponent="adaptive", side="white", fen=PIECES_TO_TAKE,
                       **FAST)
        try:
            player = MoveActions(env)
            _, info = player.reset(seed=5)
            notes, terminated = [], False
            while not terminated and len(notes) < 8:
                ranked = scored(chess.Board(info["position"]))
                move = ranked[0][0] if picks == "best" else ranked[-1][0]
                _, _, terminated, _, info = player.step(move)
                notes.append(json.loads(info["notes"]))
            said = env.provenance()["opponent"]
        finally:
            env.close()
        assert said["id"] == "adaptive" and said["program"]["name"] == "Stand-in 1"
        return notes

    best, worst = noted("best"), noted("worst")
    assert set(best[0]) == {"sharpness", "like_elo", "moves", "gave_away"}
    assert [note["moves"] for note in best[:3]] == [1.0, 2.0, 3.0]
    # Taking the rook gives nothing away, and speaks for a sharp player; taking nothing
    # gives the rook away, and speaks for a soft one.
    assert all(note["gave_away"] == 0.0 for note in best) and best[0]["like_elo"] > START
    assert worst[0]["gave_away"] > 0.05 and worst[0]["like_elo"] < START
    assert worst[-1]["like_elo"] < START < best[-1]["like_elo"]


def test_it_keeps_the_scores_of_one_game_only(stand_in):
    game = make_game("chess")
    bot = Adaptive(game)
    state = game.initial()
    for move in ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4"):
        state = game.apply(state, move)
    bot.choose(game, state, 1)
    # Three positions of white's with the move played in each, and the one the bot moves in.
    assert (len(bot._scores), len(bot._rated)) == (4, 3)
    # What it kept of a move is what it works out again.
    kept = bot._seen(state.board, chess.WHITE)
    assert kept == Adaptive(game)._seen(state.board, chess.WHITE) and len(kept) == 3
    worths = bot._worth(game.initial().board)
    assert kept[0] == (likelihoods(list(worths.values()), worths["e2e4"]),
                       max(worths.values()) - worths["e2e4"])
    bot.choose(game, game.apply(game.initial(), "d2d4"), 1)
    assert (len(bot._scores), len(bot._rated)) == (2, 1)


def test_on_a_staircase_of_its_own_settings_it_takes_what_it_has_learnt_along(stand_in):
    mate_in_one = "6k1/5ppp/8/6N1/8/8/8/3Q2K1 w - - 0 1"
    steps = ["adaptive?sharper=0.8", "adaptive", "adaptive?sharper=1.25"]
    env = make_env("Chess-v0", staircase=steps, staircase_start=0, games=3, side="white",
                   fen=mate_in_one, **FAST)
    try:
        player = MoveActions(env)
        player.reset(seed=1)
        terminated, kept = False, []
        while not terminated:
            terminated = player.step("d1d8")[2]
            kept.append(env._episode.memory["moves"])
        results = env.results()
    finally:
        env.close()
    assert [result["opponent"] for result in results] == steps
    assert kept[0] == 1 and kept == sorted(kept) and 2.9 < kept[-1] <= 3


def test_through_the_env_it_learns_from_each_game_of_an_episode(stand_in):
    mate_in_one = "6k1/5ppp/8/6N1/8/8/8/3Q2K1 w - - 0 1"
    board = chess.Board(mate_in_one)
    mate = next(move.uci() for move in board.legal_moves if board.gives_check(move)
                and not board.is_capture(move) and chess.square_rank(move.to_square) == 7)
    env = make_env("Chess-v0", opponent="adaptive", games=3, side="white", fen=mate_in_one,
                   **FAST)
    try:
        player = MoveActions(env)
        player.reset(seed=1)
        terminated, kept = False, []
        while not terminated:
            terminated = player.step(mate)[2]
            kept.append(env._episode.memory["moves"])
        state, results = env.get_state(), env.results()
    finally:
        env.close()
    # Each game is one move of the participant, and the bot's process learns from each.
    assert [result["outcome"] for result in results] == ["won"] * 3
    assert kept[0] == 1 and kept == sorted(kept) and 2.9 < kept[-1] <= 3
    assert len(json.loads(state)["memory"]["fit"]) == len(_GRID)


def test_a_game_against_it_replays_from_its_seed_and_its_moves(stand_in):
    def played(seed):
        env = make_env("Chess-v0", opponent="adaptive", side="black", **FAST)
        try:
            player, draws = MoveActions(env), Draws(seed)
            _, info = player.reset(seed=seed)
            record = [env.sample()]
            for _ in range(12):
                player.step(draws.choice(env.legal_moves()))
                record.append(env.sample())
            return record
        finally:
            env.close()

    assert played(3) == played(3) and played(3) != played(4)


def test_what_it_cannot_be_is_refused_with_why(stand_in, monkeypatch):
    with pytest.raises(ValueError, match="adaptive start 5000: a level from 0 to 3000"):
        resolve("adaptive?start=5000", CHESS)
    with pytest.raises(ValueError, match="adaptive sharper 9: a number from 0.25 to 4"):
        resolve("adaptive?sharper=9", CHESS)
    assert make(resolve("adaptive?start=1800&sharper=1.2", CHESS), CHESS).learns
    monkeypatch.setenv("BOARDGAMES_STOCKFISH", "no-such-stockfish")
    with pytest.raises(ValueError, match="Install Stockfish.*BOARDGAMES_STOCKFISH"):
        resolve("adaptive", CHESS)


def test_the_menu_offers_it_and_plays_it_game_after_game(stand_in):
    offered = next(row for row in StartMenu({"game": "Chess-v0"}).rows()
                   if row.key == "opponent").values
    assert "adaptive" in offered
    assert against("Chess-v0", "adaptive") == {"opponent": "adaptive", "games": None}
    setup = StartMenu({"game": "Chess-v0", "opponent": "adaptive"}).setup()
    assert setup.arguments["games"] is None and setup.title() == "Chess-v0 against adaptive"


@pytest.mark.skipif(not there(), reason="Stockfish is not on this computer")
def test_with_stockfish_it_plays_and_notes_what_it_plays_with():
    env = make_env("Chess-v0", opponent="adaptive", side="white", **FAST)
    try:
        player, draws = MoveActions(env), Draws(7)
        _, info = player.reset(seed=7)
        notes = []
        for _ in range(8):
            _, _, _, _, info = player.step(draws.choice(info["legal_moves"]))
            notes.append(json.loads(info["notes"]))
        program = env.provenance()["opponent"]["program"]
    finally:
        env.close()
    assert program["name"].startswith("Stockfish") and len(program["sha256"]) == 64
    assert all(0 <= note["like_elo"] <= 3000 and 0 <= note["gave_away"] <= 1 for note in notes)
    assert notes[-1]["like_elo"] < notes[0]["like_elo"]       # moves at random are no strong play
