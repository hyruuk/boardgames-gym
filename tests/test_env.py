"""The env: an episode's phases and their lengths in ticks, what it logs, what it refuses."""

import json

import gymnasium
import numpy as np
import pytest

import boardgames_gym  # noqa: F401  (registers the envs)
from boardgames_gym.core.buttons import BUTTON_COUNT, BUTTONS
from boardgames_gym.env import PHASES, SAMPLE_FIELDS
from boardgames_gym.testing.digest import make, presses
from boardgames_gym.wrappers import MoveActions
from helpers import IDLE, press, started, wait, wait_for


def test_the_phases_last_the_ticks_their_seconds_make_at_the_envs_rate():
    env = make("ToyDrop-v0", fps=20, fixation_seconds=0.5, reply_seconds=0.25,
               feedback_seconds=0.2)
    env.reset(seed=0)
    assert env.sample()["phase"] == "fixation" and env.contents().overlay == "fixation"
    phases = [wait(env)["phase"] for _ in range(11)]
    assert phases == ["fixation"] * 9 + ["response"] * 2   # 0.5 s at 20 ticks a second
    press(env, "select")
    assert env.sample()["phase"] == "reply"
    ticks = 1                                              # the tick after the press
    while wait(env)["phase"] == "reply":
        ticks += 1
    assert ticks + 1 == 5                                  # played 0.25 s after the move
    assert env.sample()["move_by"] == "bot"


def test_the_fixation_is_drawn_from_its_range_by_the_seed():
    env = make("ToyDrop-v0", fps=60, fixation_seconds=[0.5, 1.0])
    lengths = set()
    for seed in range(40):
        env.reset(seed=seed)
        ticks = 0
        while env.sample()["phase"] == "fixation":
            env.step(IDLE)
            ticks += 1
        lengths.add(ticks)
        env.reset(seed=seed)
        again = 0
        while env.sample()["phase"] == "fixation":
            env.step(IDLE)
            again += 1
        assert again == ticks                              # the same seed, the same length
    assert min(lengths) >= 30 and max(lengths) <= 60 and len(lengths) > 10


def test_the_reward_comes_on_the_tick_the_game_ends_and_the_episode_after_the_feedback():
    env = MoveActions(make("ToyDrop-v0", fps=10, feedback_seconds=0.5, reply_seconds=0.1))
    for seed in range(30):
        observation, info = env.reset(seed=seed)
        total, terminated = 0.0, False
        while not terminated:
            observation, reward, terminated, truncated, info = env.step(info["legal_moves"][0])
            total += reward
        assert info["phase"] == "done" and not truncated
        assert total == {"won": 1.0, "lost": -1.0}[info["outcome"]]


def test_the_result_stays_on_the_screen_for_the_feedback_then_the_episode_is_over():
    env = started("ToyDrop-v0", fps=10, feedback_seconds=0.5, reply_seconds=0.1,
                  opponent="random")
    player = MoveActions(env)
    rewards = []
    while env.sample()["phase"] not in ("feedback", "done"):
        if env.sample()["phase"] == "response":
            move = env.legal_moves()[0]
            for button in env.presses(move):
                for held in (1, 0):
                    action = IDLE.copy()
                    action[button] = held
                    if env.sample()["phase"] in ("feedback", "done"):
                        break
                    rewards.append(env.step(action)[1])
        else:
            rewards.append(env.step(IDLE)[1])
    assert player.unwrapped is env
    assert rewards[-1] in (1.0, -1.0, 0.0) and env.sample()["outcome"]
    banner = env.contents().banner
    assert banner.endswith(env.sample()["reason"])
    for _ in range(4):
        _, reward, terminated, _, _ = env.step(IDLE)
        assert (reward, terminated, env.sample()["phase"]) == (0.0, False, "feedback")
    _, _, terminated, _, info = env.step(IDLE)
    assert terminated and info["phase"] == "done"
    with pytest.raises(ValueError, match="the episode is over"):
        env.step(IDLE)


def test_the_same_seed_and_actions_give_the_same_episode():
    def run():
        env = make("ToyDropWide-v0", side="random", fixation_seconds=[0.0, 0.2])
        env.reset(seed=11)
        record = []
        for action in presses(5, 500):
            observation, reward, terminated, _, _ = env.step(action)
            record.append((json.dumps(env.sample(), sort_keys=True), reward,
                           observation["marks"].tobytes(), env.contents()))
            if terminated:
                break
        return record
    assert run() == run()


def test_seeds_vary_the_side_that_is_drawn_and_the_bots_moves():
    env = make("ToyDropWide-v0", side="random", reply_seconds=0.0)
    sides, replies = set(), set()
    for seed in range(40):
        env.reset(seed=seed)
        sides.add(env.sample()["side"])
        wait_for(env, "response")
        replies.add(env.sample()["position"])
    assert sides == {0, 1} and len(replies) > 3


def test_a_sample_has_every_field_and_only_whole_numbers_and_words():
    env = started("ToyDropWide-v0")
    sample = press(env, "select")
    assert tuple(sample) == SAMPLE_FIELDS == env.sample_fields
    assert all(type(value) in (int, str) for value in sample.values())
    # The window opened at reset; one tick with no button, then the tick of the press.
    assert sample["rt_ticks"] == 2 and sample["ply"] == 1 and sample["to_move"] == 1
    assert wait(env)["rt_ticks"] == -1


def test_a_press_before_the_window_opens_is_counted_as_early_and_does_nothing():
    env = make("ToyDrop-v0", fixation_seconds=0.5)
    env.reset(seed=0)
    env.step(IDLE)
    action = IDLE.copy()
    action[4] = 1
    env.step(action)
    sample = env.sample()
    assert (sample["early_presses"], sample["events"], sample["ply"]) == (1, "", 0)
    assert wait(env)["early_presses"] == 0


def test_the_observation_shows_the_board_the_marks_and_whose_move_it_is():
    env = started("Go-v0", size=3, show_last_move=True)
    press(env, "select")
    observation = env.step(IDLE)[0]
    assert observation["board"].shape == (2, 3, 3) and observation["board"][0, 1, 1] == 1
    assert observation["marks"][3, 1, 1] == 1              # the last move
    assert observation["phase"] == PHASES.index("reply") and observation["to_move"] == 1
    wait_for(env, "response")
    observation = env.step(IDLE)[0]
    assert observation["marks"][0].sum() == 1              # the cursor
    assert observation["marks"][2].sum() == 7              # what can be picked: the free points
    assert observation["options"].tolist() == [1, 0, 0, 0] # and the pass, with a button
    assert observation in env.observation_space
    # A move that is a whole column is no cell: the plane of what can be picked is empty.
    dropping = started("ToyDrop-v0")
    assert dropping.step(IDLE)[0]["marks"][2].sum() == 0


def test_the_hints_are_where_a_picked_piece_can_go():
    position = {"fen": "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "opponent": "greedy",
                "side": "white"}
    env = started("Chess-v0", show_targets=True, **position)
    assert env.contents().targets == ()             # a mark on every piece says little
    for button in env.presses("e4d5")[:-1]:         # pick the pawn, and go to what it takes
        press(env, BUTTONS[button])
    scene = env.contents()
    assert (scene.picked, scene.targets, scene.blocked) == (("e4",), ("d5", "e5"), ())
    quiet = started("Chess-v0", **position)
    for button in quiet.presses("e4d5")[:-1]:
        press(quiet, BUTTONS[button])
    assert quiet.contents().targets == ()           # and nothing when hints are off


def test_where_most_empty_cells_can_be_picked_no_hint_is_on_them():
    env = started("Go-v0", size=3, show_targets=True)
    assert (env.contents().targets, env.contents().blocked) == ((), ())
    observation = env.step(IDLE)[0]
    assert observation["marks"][2].sum() == 9       # a model is still told every one


def test_provenance_says_what_an_episode_depends_on():
    env = make("ToyDropWide-v0", fps=30, opponent="random", fixation_seconds=[1, 2],
               reply_seconds=0.5)
    provenance = env.provenance()
    assert json.loads(json.dumps(provenance)) == provenance
    assert provenance["game"] == "toydrop" and provenance["rules"] == {"cols": 7, "rows": 4}
    assert provenance["fps"] == 30 and provenance["replay"] == "seed and actions"
    assert provenance["ticks"]["fixation"] == [30, 60] and provenance["ticks"]["reply"] == 15
    assert provenance["opponent"] == {"spec": "random", "id": "random", "options": {},
                                      "deterministic": True}
    assert len(provenance["buttons"]) == BUTTON_COUNT


def test_a_state_of_another_game_or_no_state_at_all_is_refused():
    env = started("ToyDrop-v0")
    other = started("ToyDropWide-v0")
    for state in (other.get_state(), b"", b"{}", b"\xff", json.dumps({"schema": 99}).encode()):
        with pytest.raises(ValueError, match="not a state of this env"):
            env.set_state(state)
    env.set_state(env.get_state())                          # its own: fine


@pytest.mark.parametrize("arguments, message", [
    ({"fps": 0}, "fps"), ({"fps": "fast"}, "fps"), ({"side": 2}, "side"),
    ({"side": "green"}, "side"), ({"opponent": "nobody"}, "no bot 'nobody'"),
    ({"opponent": "random?depth"}, "not option=value"),
    ({"opponent": "random?depth=2"}, "unexpected keyword"),
    ({"fixation_seconds": [2, 1]}, "low end"), ({"fixation_seconds": [1, 2, 3]}, "range"),
    ({"reply_seconds": -1}, "reply_seconds"), ({"feedback_seconds": "1"}, "feedback_seconds"),
    ({"option_labels": ["A", "B"]}, "four names"), ({"render_mode": "human"}, "render_mode"),
    ({"render_size": [10, 10]}, "render_size"), ({"rows": 99}, "toydrop")])
def test_an_argument_out_of_range_is_refused_when_the_env_is_made(arguments, message):
    with pytest.raises(ValueError, match=message):
        make("ToyDrop-v0", **arguments)


def test_an_action_that_is_not_twelve_buttons_and_a_step_before_reset_are_refused():
    env = make("ToyDrop-v0")
    with pytest.raises(ValueError, match="reset"):
        env.step(IDLE)
    with pytest.raises(ValueError, match="reset"):
        env.sample()
    env.reset(seed=0)
    with pytest.raises(ValueError, match="12 buttons"):
        env.step(np.zeros(11, np.int8))


def test_frames_are_drawn_only_with_a_render_mode_and_at_the_size_asked_for():
    assert make("ToyDrop-v0").render() is None
    env = make("ToyDrop-v0", render_mode="rgb_array", render_size=(640, 480))
    env.reset(seed=0)
    assert env.render().shape == (480, 640, 3)


def test_gymnasium_makes_the_env_and_plays_it_through_its_wrappers():
    env = gymnasium.make("Go-v0", render_mode="rgb_array", feedback_seconds=0.1)
    observation, info = env.reset(seed=4)
    assert observation in env.observation_space and info["phase"] == "response"
    for action in presses(9, 50):
        observation, reward, terminated, truncated, info = env.step(action)
    assert env.render().shape == (768, 1024, 3)
    env.close()


def test_a_game_whose_rule_has_the_name_of_an_argument_of_the_env_is_refused():
    from boardgames_gym.env import BoardEnv
    from boardgames_gym.game import register_game
    from toys import ToyDrop

    @register_game
    class Shadowing(ToyDrop):
        name = "shadowing"

        def __init__(self, side: int = 3) -> None:
            super().__init__(cols=side, rows=side)

    with pytest.raises(ValueError, match=r"rules \['side'\] have the names of arguments"):
        BoardEnv("shadowing")
