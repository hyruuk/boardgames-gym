"""An agent that thinks in moves plays the env people play, through its buttons."""

import pytest

from boardgames_gym.core.rng import Draws
from boardgames_gym.testing.digest import make
from boardgames_gym.wrappers import MoveActions


@pytest.mark.parametrize("env_id", ["TicTacToe-v0", "ConnectFour-v0", "ToyPicks-v0",
                                    "ToyDice-v0"])
def test_whole_games_are_played_move_by_move(env_id):
    env = MoveActions(make(env_id, side="random", fixation_seconds=0.1, reply_seconds=0.05,
                           feedback_seconds=0.05))
    draws = Draws(3)
    for seed in range(6):
        _, info = env.reset(seed=seed)
        terminated, total = info["phase"] == "done", 0.0
        while not terminated:
            assert info["phase"] == "response" and info["legal_moves"]
            move = draws.choice(info["legal_moves"])
            ply = info["ply"]
            _, reward, terminated, _, info = env.step(move)
            total += reward
            assert info["ply"] > ply
        assert info["outcome"] in ("won", "lost", "draw")
        assert total == {"won": 1.0, "lost": -1.0, "draw": 0.0}[info["outcome"]]


def test_a_move_that_is_not_legal_is_refused():
    env = MoveActions(make("TicTacToe-v0"))
    env.reset(seed=0)
    with pytest.raises(ValueError, match="not a move"):
        env.step("z9")
    env.step("b2")
    with pytest.raises(ValueError, match="not a move"):
        env.step("b2")


def test_the_presses_of_a_move_start_by_taking_back_what_was_picked():
    from helpers import press, started
    env = started("ToyPicks-v0")
    press(env, "select")                                    # a2 is picked
    names = [("up", "down", "left", "right", "select", "back", "previous", "next")[button]
             for button in env.presses("b1:big")]
    assert names[0] == "back" and names[-1] == "select" and names.count("select") == 2
    for name in names:
        sample = press(env, name)
    assert sample["move"] == "b1:big"
