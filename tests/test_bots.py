"""The bots: what each plays, that it plays the same again, and the process the slow ones
answer from."""

import numpy as np
import pytest

from boardgames_gym.bots.registry import GENERIC_BOTS, make, resolve
from boardgames_gym.bots.worker import Worker
from boardgames_gym.core.rng import Draws, mix
from boardgames_gym.game import CHANCE, make_game
from boardgames_gym.problems.files import find
from boardgames_gym.testing.digest import make as make_env
from boardgames_gym.wrappers import MoveActions

IDLE = np.zeros(12, np.int8)


def bot(spec: str, game):
    return make(resolve(spec, game), game)


def match(game, first: str, second: str, games: int) -> dict:
    """How ``games`` games between two bots end, each starting half of them: wins of the
    first bot, of the second, and draws."""
    bots = [bot(first, game), bot(second, game)]
    score = {"first": 0, "second": 0, "draw": 0}
    for number in range(games):
        seats = (0, 1) if number % 2 == 0 else (1, 0)
        state, ply = game.initial(), 0
        while game.result(state) is None:
            mover = game.to_move(state)
            if mover == CHANCE:
                outcomes = game.chance_outcomes(state)
                move = outcomes[Draws(mix(number, ply)).weighted([w for _, w in outcomes])][0]
            else:
                move = game.forced(state) or bots[seats[mover]].choose(game, state,
                                                                      mix(number, ply))
            state, ply = game.apply(state, move), ply + 1
        winner = game.result(state).winner
        score["draw" if winner is None else ("first", "second")[seats[winner]]] += 1
    return score


def test_a_spec_names_a_bot_and_its_options():
    game = make_game("toydrop")
    assert set(GENERIC_BOTS) == {"random", "greedy", "alphabeta", "mcts"}
    described = resolve("alphabeta?depth=3", game)
    assert (described.id, described.options, described.deterministic) == (
        "alphabeta", {"depth": 3}, True)
    assert described.record() == {"spec": "alphabeta?depth=3", "id": "alphabeta",
                                  "options": {"depth": 3}, "deterministic": True}
    assert bot("mcts?playouts=7", game).playouts == 7


@pytest.mark.parametrize("spec, message", [
    ("", "a spec such as"), ("nobody", "no bot 'nobody'"), ("random?", "no bot|unexpected|"),
    ("alphabeta?depth", "not option=value"), ("alphabeta?depth=0", "depth"),
    ("alphabeta?depth=deep", "depth"), ("alphabeta?nodes=3", "unexpected keyword"),
    ("mcts?playouts=0", "playouts"), ("random?depth=2", "unexpected keyword")])
def test_a_spec_that_names_no_bot_or_a_wrong_option_is_refused(spec, message):
    if spec == "random?":
        resolve(spec, make_game("toydrop"))          # nothing after the ?: no option at all
        return
    with pytest.raises(ValueError, match=message):
        resolve(spec, make_game("toydrop"))


@pytest.mark.parametrize("spec", ["greedy", "alphabeta?depth=2", "mcts?playouts=200"])
def test_a_bot_that_looks_ahead_wins_at_once_when_it_can(spec):
    game = make_game("toydrop")
    for seed in range(5):                   # the first column has one place left
        assert bot(spec, game).choose(game, game.decode("XO,X,O X"), seed) == "a"


@pytest.mark.parametrize("spec", ["alphabeta?depth=2", "mcts?playouts=400"])
def test_a_bot_that_looks_two_moves_ahead_hands_the_other_side_no_win(spec):
    game = make_game("toydrop")
    # A second disc in the first column or in the second leaves it one place from full.
    assert bot(spec, game).choose(game, game.decode("X,O,- X"), 3) == "c"


def test_a_bot_that_looks_three_moves_ahead_takes_a_stone_in_two_moves():
    capture_go = make_game("go", size=5, capture_win=1)
    problems = [problem for problem in find(capture_go, "core-5x5").problems
                if problem.labels.get("family") == "capture-2"][:6]
    assert len(problems) == 6
    for problem in problems:
        state = capture_go.decode(problem.position)
        assert bot("alphabeta?depth=3", capture_go).choose(capture_go, state, 1) == (
            problem.line[0]), problem.id


def test_alphabeta_mates_in_one_and_takes_a_free_queen():
    game = make_game("chess")
    mate = game.decode("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    assert bot("alphabeta?depth=1", game).choose(game, mate, 0) == "a1a8"
    hanging = game.decode("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    assert bot("alphabeta?depth=2", game).choose(game, hanging, 0) == "d1d5"
    assert bot("greedy", game).choose(game, hanging, 0) == "d1d5"


def test_the_same_state_and_seed_give_the_same_move_and_seeds_vary_the_ties():
    game = make_game("toydrop", cols=7, rows=4)
    start = game.initial()
    for spec in ("random", "greedy", "alphabeta?depth=2", "mcts?playouts=30"):
        moves = [bot(spec, game).choose(game, start, seed) for seed in range(12)]
        assert moves == [bot(spec, game).choose(game, start, seed) for seed in range(12)]
        assert all(move in game.legal_moves(start) for move in moves)
    assert len({bot("random", game).choose(game, start, seed) for seed in range(40)}) > 5


def test_a_bot_that_looks_ahead_beats_one_that_plays_at_random():
    game = make_game("toydrop", cols=7, rows=4)
    assert match(game, "greedy", "random", 10)["first"] >= 9
    assert match(game, "alphabeta?depth=2", "random", 10)["first"] >= 9
    assert match(game, "mcts?playouts=60", "random", 10)["first"] >= 8


def test_the_bots_play_a_game_with_dice_and_forced_moves():
    game = make_game("toydice", length=6)
    for first in ("greedy", "alphabeta?depth=2", "mcts?playouts=20"):
        score = match(game, first, "random", 4)
        assert sum(score.values()) == 4


def test_the_process_answers_what_the_bot_answers():
    game = make_game("toydrop", cols=7, rows=4)
    worker, here = Worker(game, "alphabeta?depth=3"), bot("alphabeta?depth=3", game)
    try:
        state, moves = game.initial(), []
        start = game.encode(state)
        for ply in range(8):
            worker.ask(start, moves, ply)
            move = worker.answer()
            assert move == here.choose(game, state, ply)
            state, moves = game.apply(state, move), [*moves, move]
        worker.ask(start, moves[:3], 99)                 # asked, and never taken
        worker.ask(start, moves[:2], 5)                  # another game: it starts over
        before = game.decode(start)
        for move in moves[:2]:
            before = game.apply(before, move)
        assert worker.answer() == here.choose(game, before, 5)
        with pytest.raises(RuntimeError, match="no move was asked"):
            worker.answer()
    finally:
        worker.close()
    assert worker._process.poll() is not None            # the process has ended


def test_a_process_that_cannot_make_its_bot_or_is_asked_nonsense_says_so():
    game = make_game("toydrop")
    with pytest.raises(RuntimeError, match="no bot 'nobody'"):
        Worker(game, "nobody")
    worker = Worker(game, "alphabeta")
    try:
        worker.ask("nonsense", [], 0)
        with pytest.raises(RuntimeError, match="the bot's process failed"):
            worker.answer()
        worker.ask(game.encode(game.initial()), [], 0)   # and it goes on after that
        assert worker.answer() in game.legal_moves(game.initial())
    finally:
        worker.close()
    with pytest.raises(RuntimeError, match="has ended"):
        worker.ask(game.encode(game.initial()), [], 0)


#: A bot that is at its move for longer than any test lasts.
ENDLESS = "mcts?playouts=100000"


def test_asking_never_waits_and_a_process_at_a_move_nobody_takes_is_given_up():
    game = make_game("toydrop", cols=9, rows=9)
    start = game.encode(game.initial())
    worker = Worker(game, ENDLESS)
    try:
        assert worker.ready()                            # nothing is asked
        worker.ask(start, [], 0)
        first = worker._process
        assert not worker.ready()
        worker.ask(start, [], 0)                         # the same again: it is on its way
        assert worker._process is first and first.poll() is None
        worker.ask(start, ["d"], 1)                      # another: the first is given up
        assert worker._process is not first and first.poll() is not None
        assert not worker.ready()
    finally:
        worker.close()
    assert worker._process.poll() is not None and worker.ready()
    with pytest.raises(RuntimeError, match="no move was asked"):
        worker.answer()


def test_a_move_that_is_there_and_never_taken_is_thrown_away():
    game = make_game("toydrop")
    start = game.encode(game.initial())
    worker = Worker(game, "alphabeta?depth=1")
    try:
        worker.ask(start, [], 0)
        while not worker.ready():
            pass
        process = worker._process
        worker.ask(start, ["b"], 1)                      # the first answer is for nobody
        assert worker._process is process
        after = game.apply(game.initial(), "b")
        assert worker.answer() == bot("alphabeta?depth=1", game).choose(game, after, 1)
    finally:
        worker.close()


def test_the_env_says_when_a_step_would_wait_for_the_bot():
    env = make_env("ToyDropTall-v0", opponent=ENDLESS, reply_seconds=0.1)
    try:
        env.reset(seed=2)
        assert not env.thinking()
        env.step(IDLE)
        select = IDLE.copy()
        select[4] = 1
        env.step(select)                                 # the participant's move
        assert env.sample()["move_by"] == "participant" and not env.thinking()
        for _ in range(4):                               # the move is due at the sixth tick
            env.step(IDLE)
            assert not env.thinking()
        env.step(IDLE)
        assert env.thinking() and env.sample()["phase"] == "reply"
    finally:
        env.close()
    assert env._worker._process.poll() is not None       # and closing does not wait either


def test_a_game_stepped_only_when_the_bot_is_there_is_the_same_game():
    arguments = {"opponent": "alphabeta?depth=3", "reply_seconds": 0.05, "feedback_seconds": 0.0}
    waited, held = make_env("ToyDropWide-v0", **arguments), make_env("ToyDropWide-v0",
                                                                    **arguments)
    try:
        waited.reset(seed=6)
        held.reset(seed=6)
        select = IDLE.copy()
        select[4] = 1
        for tick in range(400):
            action = select if tick % 7 == 0 else IDLE
            waited.step(action)                          # waits for the bot when it has to
            while held.thinking():
                pass                                     # a window would draw here
            held.step(action)
            assert waited.sample() == held.sample()
            if waited.sample()["phase"] == "done":
                break
        assert waited.sample()["ply"] >= 6
    finally:
        waited.close()
        held.close()


def test_mcts_can_stop_its_playouts_early_and_ask_the_game_how_it_stands():
    game = make_game("toydrop", cols=7, rows=4)
    state = game.initial()
    short, whole = bot("mcts?playouts=60&plies=4", game), bot("mcts?playouts=60", game)
    assert (short.plies, whole.plies) == (4, None)
    assert short.choose(game, state, 3) == short.choose(game, state, 3)
    assert short.choose(game, state, 3) in game.legal_moves(state)
    for spec, message in (("mcts?plies=0", "mcts plies 0"), ("mcts?plies=1.5", "mcts plies"),
                          ("mcts?plies=many", "mcts plies")):
        with pytest.raises(ValueError, match=message):
            resolve(spec, game)


def test_chess_has_an_mcts_of_its_own_that_plays_a_game_out_for_a_few_moves():
    chess = make_game("chess")
    assert bot("mcts", chess).plies == 8 and bot("mcts?playouts=200&plies=12", chess).plies == 12
    assert bot("mcts", make_game("toydrop")).plies is None
    queen = chess.decode("rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3")
    mate = chess.decode("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    searching = bot("mcts?playouts=200", chess)
    assert searching.choose(chess, queen, 1) == "f3h4"   # the knight takes the queen
    assert searching.choose(chess, mate, 1) == "a1a8"


def played(opponent: str, seed: int, **arguments) -> list:
    """The positions of a game in which the participant plays moves drawn from ``seed``."""
    env = MoveActions(make_env("ToyDropWide-v0", opponent=opponent, reply_seconds=0.1,
                               feedback_seconds=0.0, **arguments))
    draws = Draws(seed)
    _, info = env.reset(seed=seed)
    positions, terminated = [], info["phase"] == "done"
    while not terminated:
        _, _, terminated, _, info = env.step(draws.choice(info["legal_moves"]))
        positions.append((info["position"], info["outcome"]))
    env.close()
    return positions


def test_a_game_against_a_bot_that_searches_is_the_same_each_time():
    for side in ("red", "yellow"):
        first = played("alphabeta?depth=3", 4, side=side)
        assert first == played("alphabeta?depth=3", 4, side=side) and first[-1][1]


def test_a_savestate_taken_while_the_bots_move_is_awaited_goes_on_the_same():
    arguments = {"opponent": "alphabeta?depth=3", "reply_seconds": 0.2, "feedback_seconds": 0.1}
    env, other = make_env("ToyDropWide-v0", **arguments), make_env("ToyDropWide-v0", **arguments)
    try:
        env.reset(seed=2)
        env.step(IDLE)
        select = IDLE.copy()
        select[4] = 1
        env.step(select)
        assert env.sample()["phase"] == "reply" and env.sample()["move_by"] == "participant"
        env.step(IDLE)
        saved = env.get_state()
        other.reset(seed=9)
        other.set_state(saved)
        for _ in range(40):
            mine, theirs = env.step(IDLE), other.step(IDLE)
            assert env.sample() == other.sample() and mine[1:4] == theirs[1:4]
        assert env.sample()["ply"] == 2
    finally:
        env.close()
        other.close()


def test_closing_the_env_ends_the_bots_process_and_fast_bots_have_none():
    env = make_env("ToyDropWide-v0", opponent="alphabeta")
    process = env._worker._process
    assert process.poll() is None
    env.close()
    assert process.poll() is not None
    assert make_env("ToyDropWide-v0", opponent="greedy")._worker is None
    assert make_env("CaptureGo5x5-v0", problems="capture-5x5",
                    opponent="alphabeta")._worker is None
