"""A staircase: game after game in one episode, each against the opponent one step up after a
game won and one step down after a game lost."""

import sys
from pathlib import Path

import pytest

from boardgames_gym.bots.registry import make as make_bot
from boardgames_gym.bots.registry import resolve
from boardgames_gym.bots.worker import Worker
from boardgames_gym.core.rng import Draws
from boardgames_gym.game import make_game
from boardgames_gym.play.menu import STAIRCASE, Setup, StartMenu, against
from boardgames_gym.testing.digest import make
from boardgames_gym.wrappers import MoveActions
from helpers import IDLE

STEPS = ["random", "greedy", "alphabeta?depth=2"]
FAST = {"reply_seconds": 0.0, "feedback_seconds": 0.05}
STAND_IN = [sys.executable, str(Path(__file__).with_name("standin_engine.py"))]


def staircase(env_id="ToyDrop-v0", steps=STEPS, **arguments):
    """A staircase of game after game with no end, unless ``arguments`` say how many."""
    return make(env_id, **{"staircase": steps, "games": None, **FAST, **arguments})


def play(env, seed, moves=None):
    """Play an episode of ``env`` to its end with moves drawn from ``seed`` (or the first
    move each time, when ``moves`` is "first"); return each step's sample and reward."""
    player, draws = MoveActions(env), Draws(seed)
    _, info = player.reset(seed=seed)
    record, terminated = [], False
    while not terminated:
        move = info["legal_moves"][0] if moves == "first" else draws.choice(info["legal_moves"])
        _, reward, terminated, _, info = player.step(move)
        record.append((env.sample(), reward))
    return record


@pytest.mark.parametrize("arguments, said", [
    ({"staircase": ["random"], "games": None}, "the specs of two opponents or more"),
    ({"staircase": "random", "games": None}, "the specs of two opponents or more"),
    ({"staircase": ["random", "nobody"], "games": None}, "no bot 'nobody'"),
    ({"staircase": STEPS, "games": None, "opponent": "greedy"}, "in place of an opponent"),
    ({"staircase": STEPS, "games": None, "staircase_start": 3},
     "a step of the staircase, from 0 to 2"),
    ({"staircase": STEPS, "games": None, "staircase_start": True}, "a step of the staircase"),
    ({"staircase": STEPS}, "a staircase takes more than one game"),
    ({"staircase": STEPS, "games": 0}, "a whole number of games, 1 or more"),
    ({"games": True}, "a whole number of games, 1 or more"),
    ({"staircase_start": 1}, "staircase_start is for a staircase"),
])
def test_what_is_no_staircase_is_refused_with_why(arguments, said):
    with pytest.raises(ValueError, match=said):
        make("ToyDrop-v0", **arguments)
    with pytest.raises(ValueError, match="a staircase is for games"):
        make("CaptureGo5x5-v0", staircase=STEPS, problems="capture-5x5")
    with pytest.raises(ValueError, match="games is for games against a bot"):
        make("CaptureGo5x5-v0", problems="capture-5x5", games=3)


def test_a_game_won_is_followed_by_a_step_up_and_a_game_lost_by_a_step_down():
    env = staircase(staircase_start=1, games=12)
    record = play(env, seed=5)
    results = env.results()
    assert len(results) == 12 and {"won", "lost"} <= {result["outcome"] for result in results}
    level, off_the_end = 1, 0
    for result in results:
        assert (result["level"], result["opponent"]) == (level, STEPS[level])
        wanted = level + {"won": 1, "lost": -1}.get(result["outcome"], 0)
        level = min(max(wanted, 0), 2)
        off_the_end += wanted != level
    assert off_the_end                              # it met an end, and stayed on the stairs
    # Each game gives its own reward, and the episode ends with the last game's feedback.
    won = sum(result["outcome"] == "won" for result in results)
    lost = sum(result["outcome"] == "lost" for result in results)
    assert sum(reward for _, reward in record) == won - lost
    last = record[-1][0]
    assert (last["phase"], last["games"], last["outcome"]) == ("done", 12, results[-1]["outcome"])
    assert last["opponent"] == results[-1]["opponent"] and last["level"] == results[-1]["level"]


def test_a_sample_says_whom_the_game_is_played_against_and_on_which_step():
    env = staircase(staircase_start=2, games=2, feedback_seconds=0.5)
    player = MoveActions(env)
    _, info = player.reset(seed=1)
    assert (info["opponent"], info["level"], info["games"]) == ("alphabeta?depth=2", 2, 0)
    while info["games"] == 0:
        _, _, _, _, info = player.step(info["legal_moves"][0])
    # While the feedback of a game is shown, the sample has that game's result; then the
    # next game starts with none.
    first = env.results()[0]
    assert first["level"] == 2 and info["level"] in (1, 2) and info["outcome"] == ""
    plain = make("ToyDrop-v0", opponent="greedy")
    plain.reset(seed=1)
    assert (plain.sample()["opponent"], plain.sample()["level"], plain.sample()["games"]) == (
        "greedy", -1, 0)
    assert plain.results() == [] and plain.provenance()["staircase"] is None
    problems = make("CaptureGo5x5-v0", problems="capture-5x5")
    problems.reset(seed=0)
    assert problems.sample()["opponent"] == ""


def test_with_no_number_of_games_a_staircase_goes_on():
    env = staircase(steps=["random", "random"])
    player, draws = MoveActions(env), Draws(2)
    _, info = player.reset(seed=2)
    for _ in range(400):
        _, _, terminated, _, info = player.step(draws.choice(info["legal_moves"]))
        assert not terminated
    assert info["games"] > 20 and len(env.results()) == info["games"]


def test_an_episode_of_a_staircase_replays_from_its_seed_and_its_moves():
    first = play(staircase(staircase_start=1, games=6), seed=11)
    again = play(staircase(staircase_start=1, games=6), seed=11)
    other = play(staircase(staircase_start=1, games=6), seed=12)
    assert first == again and first != other


def test_two_games_on_one_step_are_not_the_same_game():
    env = staircase(steps=["random", "random"], games=6)
    record = play(env, seed=3, moves="first")
    games: dict[int, list[str]] = {}
    for sample, _ in record:
        games.setdefault(sample["games"], []).append(sample["position"])
    # The participant plays the first move each time: the opponent's draws make the games.
    assert len({tuple(positions) for positions in list(games.values())[:-1]}) > 1


def test_a_cross_comes_before_each_game_of_a_staircase():
    env = staircase(games=3, fixation_seconds=[0.1, 0.5])
    env.reset(seed=4)
    lengths, phase, ticks = [], "fixation", 0
    terminated = False
    while not terminated:
        moves = env.legal_moves()
        buttons = env.presses(moves[0]) if moves else [None]
        for button in buttons:
            for held in ((1, 0) if button is not None else (0,)):
                action = IDLE.copy()
                if button is not None:
                    action[button] = held
                terminated = env.step(action)[2]
                now = env.sample()["phase"]
                if phase == "fixation" and now != "fixation":
                    lengths.append(ticks)
                ticks = ticks + 1 if now == phase else 1
                phase = now
                if terminated:
                    break
            if terminated:
                break
    # One cross a game, each of a length of its own, drawn between 0.1 and 0.5 s (the first
    # is counted from the first step, a tick after the reset).
    assert len(lengths) == 3 and all(5 <= length <= 30 for length in lengths)
    assert len(set(lengths)) > 1


def test_a_state_of_a_staircase_goes_on_in_another_env_and_in_no_other_kind():
    env = staircase(staircase_start=1, games=5)
    player, draws = MoveActions(env), Draws(8)
    _, info = player.reset(seed=8)
    played, record, saved, terminated = [], [], None, False
    while not terminated:
        if saved is None and info["games"] == 2:
            saved = (env.get_state(), len(played))
        played.append(draws.choice(info["legal_moves"]))
        _, reward, terminated, _, info = player.step(played[-1])
        record.append((env.sample(), reward))
    other = staircase(staircase_start=1, games=5)
    other.reset(seed=1)
    other.set_state(saved[0])
    assert other.get_state() == saved[0] and len(other.results()) == 2
    again = MoveActions(other)
    for place in range(saved[1], len(played)):
        reward = again.step(played[place])[1]
        assert (other.sample(), reward) == record[place]
    assert other.results() == env.results()
    for unlike in (make("ToyDrop-v0", **FAST), staircase(steps=["random", "greedy"]),
                   staircase(steps=[*STEPS, "random"])):
        unlike.reset(seed=1)
        with pytest.raises(ValueError, match="not a state of this env"):
            unlike.set_state(saved[0])
    plain = make("ToyDrop-v0", **FAST)
    plain.reset(seed=1)
    with pytest.raises(ValueError, match="not a state of this env"):
        other.set_state(plain.get_state())


def test_the_provenance_names_every_opponent_of_the_staircase():
    env = staircase(staircase_start=1, games=4)
    said = env.provenance()
    assert said["opponent"] is None and said["replay"] == "seed and actions"
    assert said["staircase"] == {
        "opponents": [resolve(spec, env.game).record() for spec in STEPS], "start": 1}
    assert said["games"] == 4 and make("ToyDrop-v0").provenance()["games"] == 1


def test_the_process_of_a_bot_plays_as_another_bot_when_asked():
    game = make_game("toydrop")
    start = game.encode(game.initial())
    worker = Worker(game, "random")
    try:
        for spec in ("alphabeta?depth=3", "random", "greedy", "alphabeta?depth=3"):
            worker.ask(start, ["a"], 7, spec)
            here = make_bot(resolve(spec, game), game)
            assert worker.answer() == here.choose(game, game.apply(game.initial(), "a"), 7)
        worker.ask(start, ["a"], 7)                  # with no name, the one it started as
        assert worker.answer() == make_bot(resolve("random", game), game).choose(
            game, game.apply(game.initial(), "a"), 7)
        worker.ask(start, [], 0, "nobody")
        with pytest.raises(RuntimeError, match="no bot 'nobody'"):
            worker.answer()
    finally:
        worker.close()


def test_a_staircase_with_a_bot_that_searches_asks_every_bot_in_its_process():
    steps = ["random", "mcts?playouts=30"]
    env = staircase(steps=steps, staircase_start=1, games=3)
    try:
        assert env._worker is not None
        first = play(env, seed=6)
        levels = [result["level"] for result in env.results()]
    finally:
        env.close()
    other = staircase(steps=steps, staircase_start=1, games=3)
    try:
        assert play(other, seed=6) == first and len(levels) == 3
    finally:
        other.close()


def test_chess_and_go_have_a_staircase_of_twenty_steps():
    chess, go = make_game("chess"), make_game("go")
    assert chess.staircase == tuple(f"stockfish?elo={elo}" for elo in range(100, 2001, 100))
    assert go.staircase[0] == "katago?rank=20k" and go.staircase[-1] == "katago?rank=1k"
    assert len(chess.staircase) == len(go.staircase) == 20
    assert make_game("toydrop").staircase == ()


def test_the_menu_offers_the_staircase_where_its_bots_can_be_made(monkeypatch):
    monkeypatch.setenv("BOARDGAMES_STOCKFISH", " ".join(f'"{word}"' for word in STAND_IN))

    def opponents(menu):
        return next(row for row in menu.rows() if row.key == "opponent").values

    assert opponents(StartMenu({"game": "Chess-v0"}))[-1] == STAIRCASE
    setup = StartMenu({"game": "Chess-v0", "opponent": STAIRCASE, "side": "black"}).setup()
    assert setup.arguments["staircase"] == list(make_game("chess").staircase)
    assert setup.arguments["staircase_start"] == 5 and "opponent" not in setup.arguments
    assert setup.arguments["games"] is None
    assert setup.arguments["side"] == "black"
    assert setup.title() == "Chess-v0: a staircase of 20 opponents"
    assert STAIRCASE not in opponents(StartMenu({"game": "ToyDrop-v0"}))
    monkeypatch.setenv("BOARDGAMES_STOCKFISH", "no-such-stockfish")
    assert STAIRCASE not in opponents(StartMenu({"game": "Chess-v0"}))
    assert against("Chess-v0", "greedy") == {"opponent": "greedy"}
    with pytest.raises(ValueError, match="ToyDrop-v0 has no staircase of its own"):
        against("ToyDrop-v0", STAIRCASE)
    assert Setup("Chess-v0", {"opponent": "greedy"}).title() == "Chess-v0 against greedy"


def test_a_staircase_of_stockfish_is_played_and_its_program_is_named_once(monkeypatch):
    monkeypatch.setenv("BOARDGAMES_STOCKFISH", " ".join(f'"{word}"' for word in STAND_IN))
    env = make("Chess-v0", staircase=["stockfish?elo=100", "stockfish?elo=200"], games=2,
               side="black", **FAST)
    try:
        said = env.provenance()["staircase"]["opponents"]
        assert [one["options"] for one in said] == [{"elo": 100}, {"elo": 200}]
        assert said[0]["program"] == said[1]["program"] and said[0]["program"]["name"]
        player = MoveActions(env)
        _, info = player.reset(seed=0)
        assert info["ply"] == 1 and info["opponent"] == "stockfish?elo=100"
    finally:
        env.close()
