"""An episode of several games against one opponent, and a bot that learns from one game of
it to the next: its memory, which the env keeps for it, and what it notes of its moves."""

import json

import numpy as np
import pytest

from boardgames_gym.bots.worker import Worker
from boardgames_gym.core.rng import Draws
from boardgames_gym.game import make_game
from boardgames_gym.play.menu import against
from boardgames_gym.testing.digest import make
from boardgames_gym.wrappers import MoveActions

FAST = {"reply_seconds": 0.0, "feedback_seconds": 0.05}
IDLE = np.zeros(12, np.int8)


def play(env, seed):
    """Play an episode of ``env`` to its end with moves drawn from ``seed``; return each
    step's sample and reward."""
    player, draws = MoveActions(env), Draws(seed)
    _, info = player.reset(seed=seed)
    record, terminated = [], False
    while not terminated:
        _, reward, terminated, _, info = player.step(draws.choice(info["legal_moves"]))
        record.append((env.sample(), reward))
    return record


def test_an_episode_holds_as_many_games_as_it_is_told():
    env = make("ToyDrop-v0", opponent="greedy", games=3, **FAST)
    record = play(env, seed=2)
    results = env.results()
    assert [result["opponent"] for result in results] == ["greedy"] * 3
    assert {result["level"] for result in results} == {-1}
    assert all(result["notes"] is None for result in results)       # greedy notes nothing
    won = sum(result["outcome"] == "won" for result in results)
    lost = sum(result["outcome"] == "lost" for result in results)
    assert sum(reward for _, reward in record) == won - lost
    last = record[-1][0]
    assert (last["phase"], last["games"], last["notes"]) == ("done", 3, "")
    # One game is an episode of one game, with nothing kept of games that are over.
    one = make("ToyDrop-v0", opponent="greedy", **FAST)
    assert play(one, seed=2)[-1][0]["games"] == 0 and one.results() == []


def test_with_no_number_of_games_an_episode_goes_on():
    env = make("ToyDrop-v0", opponent="random", games=None, **FAST)
    player, draws = MoveActions(env), Draws(4)
    _, info = player.reset(seed=4)
    for _ in range(300):
        _, _, terminated, _, info = player.step(draws.choice(info["legal_moves"]))
        assert not terminated
    assert info["games"] > 20 and env.provenance()["games"] is None


def test_a_bot_that_learns_is_handed_back_what_it_kept_of_the_games_before():
    env = make("ToyDrop-v0", opponent="learner", games=4, side="red", **FAST)
    record = play(env, seed=3)
    results = env.results()
    # In each game it has seen one game more, and it says so of each of its moves.
    assert [result["notes"]["games"] for result in results] == [0, 1, 2, 3]
    discs = [result["notes"]["discs"] for result in results]
    assert discs[0] == 0 and discs == sorted(discs) and discs[3] > discs[1]
    told = [json.loads(sample["notes"])["games"] for sample, _ in record if sample["notes"]]
    assert sorted(set(told)) == [0, 1, 2, 3] and told == sorted(told)
    assert env._episode.memory == {"games": 4, "discs": env._episode.memory["discs"],
                                   "player": 1}
    # Its notes are those of the move it played last, and a new episode starts with none.
    env.reset(seed=3)
    assert env.sample()["notes"] == "" and env._episode.memory is None


def test_in_an_episode_of_one_game_a_bot_that_learns_has_nothing_to_remember():
    env = make("ToyDrop-v0", opponent="learner", side="red", **FAST)
    record = play(env, seed=1)
    assert {json.loads(sample["notes"])["games"] for sample, _ in record if sample["notes"]} == {0}
    assert env._episode.memory is None and env.results() == []


def test_a_state_holds_what_the_bot_has_learnt():
    arguments = {"opponent": "learner", "games": 5, "side": "red", **FAST}
    env = make("ToyDrop-v0", **arguments)
    player, draws = MoveActions(env), Draws(6)
    _, info = player.reset(seed=6)
    played, record, saved, terminated = [], [], None, False
    while not terminated:
        if saved is None and info["games"] == 3:
            saved = (env.get_state(), len(played))
        played.append(draws.choice(info["legal_moves"]))
        _, reward, terminated, _, info = player.step(played[-1])
        record.append((env.sample(), reward))
    assert json.loads(saved[0])["memory"]["games"] == 3
    other = make("ToyDrop-v0", **arguments)
    other.reset(seed=1)
    other.set_state(saved[0])
    again = MoveActions(other)
    for place in range(saved[1], len(played)):
        reward = again.step(played[place])[1]
        assert (other.sample(), reward) == record[place]
    assert other.results() == env.results()


def test_a_bot_that_learns_in_a_process_of_its_own_plays_the_same_games():
    here = make("ToyDrop-v0", opponent="learner", games=4, side="yellow", **FAST)
    there = make("ToyDrop-v0", opponent="slowlearner", games=4, side="yellow", **FAST)
    try:
        assert there._worker is not None and here._worker is None
        mine, theirs = play(here, seed=9), play(there, seed=9)
        kept = there._episode.memory
    finally:
        there.close()

    def but_the_name(record):
        return [({**sample, "opponent": ""}, reward) for sample, reward in record]

    assert but_the_name(mine) == but_the_name(theirs)
    assert here._episode.memory == kept and kept["games"] == 4


def test_the_process_of_a_bot_gives_its_notes_and_its_memory():
    game = make_game("toydrop")
    start = game.encode(game.initial())
    worker = Worker(game, "slowlearner")
    try:
        worker.ask(start, ["a"], 1, memory={"games": 2, "discs": 9})
        assert worker.answer() == "c" and worker.notes == {"games": 2, "discs": 9}
        worker.ask_to_learn(start, ["a", "b", "a", "b", "a"], {"games": 2, "discs": 9}, 1)
        with pytest.raises(RuntimeError, match="no move was asked"):
            worker.answer()
        assert worker.learnt() == {"games": 3, "discs": 14, "player": 1}
        worker.ask(start, [], 0)
        assert worker.answer() == "a" and worker.notes == {"games": 0, "discs": 0}
        # A bot that notes nothing has no notes, and one asked for that never came is let go.
        worker.ask(start, [], 0, "greedy")
        assert worker.answer() in game.legal_moves(game.initial()) and worker.notes is None
        worker.ask(start, ["b"], 5, "slowlearner")
        with pytest.raises(RuntimeError, match="no memory was asked"):
            worker.learnt()
        worker.ask_to_learn(start, ["a"], None, 0, "slowlearner")
        assert worker.learnt()["games"] == 1
    finally:
        worker.close()


def test_a_bot_in_a_process_of_its_own_learns_while_the_result_is_shown():
    arguments = {"opponent": "slowlearner", "games": 2, "side": "red", "reply_seconds": 0.0,
                 "feedback_seconds": 0.1}
    env, other = make("ToyDrop-v0", **arguments), make("ToyDrop-v0", **arguments)
    try:
        waits, saved, samples, memories = [], [], {}, {}
        step = env.step

        def watched(action):
            episode = env._episode
            if episode.phase == "feedback" and episode.learning:
                # Would this step wait, had the process not answered yet?
                ready, env._worker.ready = env._worker.ready, lambda: False
                waits.append((episode.phase_tick, env.thinking()))
                env._worker.ready = ready
                saved.append(env.get_state())
            result = step(action)
            samples[episode.tick], memories[episode.tick] = env.sample(), episode.memory
            return result

        env.step = watched
        play(env, seed=5)
        # The feedback is six ticks long: the memory is taken on the tick that ends it, and
        # that is the one step that waits for it.
        assert waits == [(tick, tick == 5) for tick in range(6)] * 2
        assert env._episode.memory["games"] == 2 and not env._episode.learning
        # A state taken while the bot learns asks for it again.
        other.reset(seed=1)
        other.set_state(saved[0])
        assert other._episode.learning and other._episode.memory is None
        while other._episode.phase == "feedback":
            other.step(IDLE)
            assert other.sample() == samples[other._episode.tick]
        assert other._episode.memory == memories[other._episode.tick]
        assert other._episode.memory["games"] == 1 and not other._episode.learning
    finally:
        env.close()
        other.close()


def test_on_a_staircase_what_a_bot_learnt_goes_on_to_the_same_bot_only():
    steps = ["learner", "learner?ahead=1", "greedy", "learner?ahead=2"]
    env = make("ToyDrop-v0", staircase=steps, staircase_start=1, games=40, side="red", **FAST)
    play(env, seed=7)                   # a seed whose games go up to the last step and down
    results = env.results()
    learnt, handed_on, begun_again = 0, 0, 0
    for before, result in zip([None, *results], results):
        same_bot = before is not None and (before["opponent"].split("?")[0]
                                           == result["opponent"].split("?")[0])
        learnt = learnt + 1 if same_bot else 0
        if result["opponent"] == "greedy":
            assert result["notes"] is None
            continue
        assert result["notes"]["games"] == learnt
        handed_on += same_bot and before["opponent"] != result["opponent"]
        begun_again += before is not None and not same_bot
    assert handed_on and begun_again


def test_a_bot_that_learns_is_played_game_after_game_from_the_menu():
    assert against("ToyDrop-v0", "learner") == {"opponent": "learner", "games": None}
    assert against("ToyDrop-v0", "greedy") == {"opponent": "greedy"}
    with pytest.raises(ValueError, match="no bot 'nobody'"):
        against("ToyDrop-v0", "nobody")
