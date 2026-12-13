"""Problems: what a pack holds, which problem an episode plays, and how an attempt goes in
each of the four formats."""

import json

import pytest

from boardgames_gym.game import make_game
from boardgames_gym.games.kinarow import problems as kinarow_problems
from boardgames_gym.problems.files import find, load, packs_for, save, shipped
from boardgames_gym.problems.model import Pack, check, problem_from
from boardgames_gym.problems.order import index_at
from boardgames_gym.testing.digest import make
from boardgames_gym.wrappers import MoveActions
from helpers import IDLE, press, wait, wait_for

#: Black wins with c3 (the top row).
WIN = {"id": "win", "position": "XX./OO./... X", "line": ["c3"]}
#: Black forks with c3; white stops one line with b3; black wins on the other with c2.
FORK = {"id": "fork", "position": "X../.O./..X X", "line": ["c3", "b3", "c2"]}
#: White's a2 is the setup; then black wins with c3.
AFTER_A_MOVE = {"id": "after", "position": "XX./.O./... O", "setup": ["a2"], "line": ["c3"]}
CHOICE = {"id": "choice", "format": "choice", "position": "XX./OO./... X",
          "candidates": [{"move": "a1"}, {"move": "c3", "correct": True}, {"move": "c1"}]}
JUDGE = {"id": "judge", "format": "judge", "position": "XX./OO./... X",
         "question": "Can black win with one move?", "answer": True, "marks": ["c3"]}
LOCATE = {"id": "locate", "format": "locate", "position": ".../.../... X", "target": "c1"}
ALL = [WIN, FORK, AFTER_A_MOVE, CHOICE, JUDGE, LOCATE]


def attempt(problem: dict, **arguments):
    """An env at the start of an attempt at ``problem``, one tick with no button played."""
    env = make("TicTacToe-v0", problems=[problem], **{"reply_seconds": 0.1,
                                                     "feedback_seconds": 0.1, **arguments})
    env.reset(seed=0)
    env.step(IDLE)
    return env


def answer(env, *answers: str) -> list[dict]:
    """Give each of ``answers`` when the env asks, and return the samples of the ticks on
    which they were given."""
    given = []
    for one in answers:
        wait_for(env, "response")
        for button in env.presses(one):
            sample = press(env, ("up", "down", "left", "right", "select", "back", "previous",
                                 "next", "option1", "option2", "option3", "option4")[button])
        given.append(sample)
    return given


# ---- what a pack holds -------------------------------------------------------------------


def test_a_problem_goes_to_plain_data_and_back_with_nothing_it_does_not_need():
    for entry in ALL:
        problem = problem_from(entry)
        assert problem.record() == {"format": "play", **entry}
        assert problem_from(problem.record()) == problem
    assert problem_from({**JUDGE, "answer": False}).record()["answer"] is False


def test_a_pack_is_hashed_by_its_problems_and_finds_them_by_id_or_place():
    pack = Pack("mine", tuple(problem_from(entry) for entry in ALL))
    assert pack.sha256 == Pack("other", pack.problems).sha256
    assert pack.sha256 != Pack("mine", pack.problems[:-1]).sha256
    assert pack.index("fork") == pack.index(1) == 1
    for missing in ("nope", 6, -1, True):
        with pytest.raises(ValueError, match="has no problem"):
            pack.index(missing)
    with pytest.raises(ValueError, match="ids given twice"):
        Pack("mine", (problem_from(WIN), problem_from(WIN)))
    with pytest.raises(ValueError, match="no problem"):
        Pack("mine", ())


@pytest.mark.parametrize("entry, message", [
    ({**WIN, "line": []}, "needs a line"), ({**WIN, "format": "guess"}, "format"),
    ({**WIN, "id": "two words"}, "no space"), ({**WIN, "time_limit": 0}, "time_limit"),
    ({**WIN, "lines": ["c3"]}, "unknown keys"), ({"id": "x"}, "an id and a position"),
    ({**WIN, "line": "c3"}, "line is a list"),
    ({**CHOICE, "candidates": [{"move": "a1"}]}, "two to four"),
    ({**CHOICE, "candidates": [{"move": "a1"}, {"move": "a1", "correct": True}]}, "different"),
    ({**CHOICE, "candidates": [{"move": "a1"}, {"move": "c3"}]}, "exactly one correct"),
    ({**CHOICE, "candidates": ["a1", "c3"]}, "each candidate is a table"),
    ({**JUDGE, "answer": None}, "a question and an answer"),
    ({**LOCATE, "target": ""}, "needs a target")])
def test_a_problem_that_is_wrong_in_itself_is_refused(entry, message):
    with pytest.raises(ValueError, match=message):
        problem_from(entry)


@pytest.mark.parametrize("entry, message", [
    ({**WIN, "position": "XX/OO X"}, "no state of kinarow"),
    ({**WIN, "line": ["a3"]}, "move 1 of its line, 'a3', is not legal"),
    ({**FORK, "line": ["c3", "b3"]}, "not the participant's"),
    ({**AFTER_A_MOVE, "setup": ["a3"]}, "setup move 'a3' is not legal"),
    ({**WIN, "position": "XXX/OO./... O"}, "nobody is to move"),
    ({**WIN, "accept": ["a3"]}, "accepted moves"),
    ({**CHOICE, "candidates": [{"move": "a3"}, {"move": "c3", "correct": True}]}, "candidates"),
    ({**JUDGE, "marks": ["z9"]}, "marks"), ({**LOCATE, "target": "z9"}, "target")])
def test_a_problem_that_does_not_fit_its_game_is_refused(entry, message):
    with pytest.raises(ValueError, match=message):
        check(make_game("kinarow"), problem_from(entry))


def test_a_pack_is_read_from_toml_and_from_json_lines_and_written_the_same_each_time(tmp_path):
    problems = [problem_from(entry) for entry in ALL]
    header = {"title": "mine", "game": "kinarow", "rules": {"rows": 3}}
    for name in ("mine.jsonl", "mine.jsonl.gz"):
        pack = save(tmp_path / name, problems, header)
        assert (pack.name, pack.problems, pack.header) == ("mine", tuple(problems), header)
        first = (tmp_path / name).read_bytes()
        assert save(tmp_path / name, problems, header).sha256 == pack.sha256
        assert (tmp_path / name).read_bytes() == first
    assert load(tmp_path / "mine.jsonl").sha256 == load(tmp_path / "mine.jsonl.gz").sha256
    (tmp_path / "hand.toml").write_text(
        '[pack]\ntitle = "by hand"\n\n[[problem]]\nid = "win"\nposition = "XX./OO./... X"\n'
        'line = ["c3"]\n\n[[problem]]\nid = "choice"\nformat = "choice"\n'
        'position = "XX./OO./... X"\ncandidates = [{move = "a1"}, {move = "c3", correct = true}]\n')
    pack = load(tmp_path / "hand.toml")
    assert [problem.id for problem in pack.problems] == ["win", "choice"]
    assert pack.problems[1].candidates[1].correct and pack.header == {"title": "by hand"}


@pytest.mark.parametrize("name, content, message", [
    ("pack.txt", "", "its name ends with"), ("pack.jsonl", "", "its first line"),
    ("pack.jsonl", '{"pack": {}}\n{"id": "x"}\n', "an id and a position"),
    ("pack.toml", "[packs]\n", "unknown tables"), ("pack.toml", "[pack]\n", "has no problem"),
    ("pack.toml", "not toml at all", "pack file"), ("pack.jsonl", "{not json", "pack file")])
def test_a_file_that_holds_no_pack_is_refused(tmp_path, name, content, message):
    (tmp_path / name).write_text(content)
    with pytest.raises(ValueError, match=message):
        load(tmp_path / name)
    with pytest.raises(ValueError, match="pack file"):
        load(tmp_path / "missing.toml")


def test_a_game_finds_its_own_packs_by_name_and_only_those_for_its_rules():
    tictactoe = make_game("kinarow")
    connect_four = make_game("kinarow", rows=6, cols=7, k=4, gravity=True)
    assert set(shipped(tictactoe)) == {"tictactoe", "fourinarow", "connectfour"}
    assert set(packs_for(tictactoe)) == {"tictactoe"}
    assert set(packs_for(connect_four)) == {"connectfour"}
    assert len(find(tictactoe, "tictactoe").problems) == 108
    with pytest.raises(ValueError, match="not for kinarow with"):
        find(tictactoe, "connectfour")
    with pytest.raises(ValueError, match="neither a pack of kinarow's"):
        find(tictactoe, "chess")
    with pytest.raises(ValueError, match="a pack's name"):
        find(tictactoe, 3)
    with pytest.raises(ValueError, match="not legal"):
        find(tictactoe, [{**WIN, "line": ["a3"]}])


def test_the_shipped_packs_are_what_their_generator_writes(tmp_path):
    for written in kinarow_problems.write(tmp_path):
        shipped_file = shipped(make_game("kinarow"))[written.name.removesuffix(".jsonl")]
        assert written.read_bytes() == shipped_file.read_bytes(), (
            f"{written.name} is not what python -m boardgames_gym.games.kinarow.problems writes")


# ---- which problem an episode plays ------------------------------------------------------


def test_the_seed_is_the_place_in_the_packs_order():
    env = make("TicTacToe-v0", problems=ALL)
    played = []
    for seed in range(8):
        env.reset(seed=seed)
        played.append(env.sample()["problem"])
    assert played == [f"inline/{entry['id']}" for entry in (ALL + ALL)[:8]]
    env.reset(seed=3)
    assert [env.reset()[1]["problem"] for _ in range(3)] == [
        "inline/judge", "inline/locate", "inline/win"]      # no seed: the one after the last


def test_in_shuffled_order_every_run_of_seeds_plays_every_problem_once():
    env = make("TicTacToe-v0", problems=ALL, order="shuffle")
    runs = [[env.reset(seed=6 * run + place)[1]["problem"] for place in range(6)]
            for run in range(4)]
    assert all(sorted(run) == sorted(f"inline/{entry['id']}" for entry in ALL) for run in runs)
    assert len({tuple(run) for run in runs}) > 1
    assert [index_at(place, 6, "shuffle") for place in range(6)] == [
        index_at(place, 6, "shuffle") for place in range(6)]
    with pytest.raises(ValueError, match="order"):
        index_at(0, 6, "random")


def test_the_options_name_a_problem_whatever_the_seed():
    env = make("TicTacToe-v0", problems=ALL)
    assert env.reset(seed=0, options={"problem": "judge"})[1]["problem"] == "inline/judge"
    assert env.reset(seed=5, options={"problem": 2})[1]["problem"] == "inline/after"
    with pytest.raises(ValueError, match="has no problem"):
        env.reset(seed=0, options={"problem": "nope"})
    with pytest.raises(ValueError, match="plays games"):
        make("TicTacToe-v0").reset(seed=0, options={"problem": 0})


def test_the_participant_is_the_player_to_move_in_the_problem():
    env = attempt({**WIN, "position": "OO./XX./... O", "line": ["c3"]}, side="black")
    assert env.sample()["side"] == 1 and env.contents().prompt == "white to move"


# ---- an attempt, format by format --------------------------------------------------------


def test_the_right_move_passes_a_play_problem_and_the_reward_comes_on_that_tick():
    env = attempt(WIN, fps=10, feedback_seconds=0.3)
    wait_for(env, "response")
    rewards = []
    for button in env.presses("c3"):
        action = IDLE.copy()
        action[button] = 1
        rewards.append(env.step(action)[1])
        if env.sample()["phase"] == "response":
            rewards.append(env.step(IDLE)[1])
    sample = env.sample()
    assert rewards[-1] == 1.0 and sum(rewards) == 1.0
    assert (sample["outcome"], sample["reason"], sample["chosen"], sample["step"]) == (
        "passed", "solved", "c3", 1)
    assert sample["phase"] == "feedback" and env.contents().banner == "correct"
    assert [env.step(IDLE)[2] for _ in range(3)] == [False, False, True]


def test_a_wrong_move_fails_it_and_is_not_played():
    env = attempt(WIN)
    sample = answer(env, "a1")[0]
    assert (sample["outcome"], sample["reason"], sample["chosen"]) == (
        "failed", "wrong_move", "a1")
    assert sample["position"] == "XX./OO./... X" and sample["events"].endswith("wrong_move")
    assert env.contents().banner == "wrong"


def test_with_retry_a_wrong_move_lets_the_attempt_go_on():
    env = attempt(WIN, on_wrong="retry")
    assert answer(env, "a1")[0]["outcome"] == ""
    assert env.sample()["phase"] == "response" and env.sample()["picked"] == ""
    assert answer(env, "c3")[0]["outcome"] == "passed"


def test_a_line_of_several_moves_is_played_with_the_scripts_answers_between():
    env = attempt(FORK, fps=20, reply_seconds=0.2)
    first = answer(env, "c3")[0]
    assert (first["outcome"], first["step"], first["phase"]) == ("", 1, "reply")
    ticks = 0
    while env.sample()["phase"] == "reply":
        sample = wait(env)
        ticks += 1
    assert (sample["move"], sample["move_by"], sample["step"]) == ("b3", "script", 2)
    assert ticks == 3                                       # the press's release, then 0.2 s
    assert answer(env, "c2")[0]["outcome"] == "passed"
    assert env.sample()["position"] == "XOX/.OX/..X O"


def test_a_setup_move_is_shown_being_played_before_anything_is_asked():
    env = make("TicTacToe-v0", problems=[AFTER_A_MOVE], fps=20, preview_seconds=0.25,
               reply_seconds=0.2)
    env.reset(seed=0)
    assert (env.sample()["phase"], env.sample()["position"]) == ("preview", "XX./.O./... O")
    phases = [wait(env)["phase"] for _ in range(9)]
    assert phases == ["preview"] * 4 + ["reply"] * 4 + ["response"]
    sample = env.sample()
    assert (sample["position"], sample["step"], sample["side"]) == ("XX./OO./... X", 1, 0)
    assert env.contents().last_move == ("a2",)
    assert answer(env, "c3")[0]["outcome"] == "passed"


def test_any_move_that_wins_passes_when_the_problem_says_so_and_so_does_an_accepted_one():
    two_wins = {"id": "two", "position": "XX./OOX/..X X", "line": ["c3"]}
    assert answer(attempt(two_wins), "a1")[0]["outcome"] == "failed"
    assert answer(attempt({**two_wins, "accept": ["a1"]}), "a1")[0]["outcome"] == "passed"
    sample = answer(attempt({**two_wins, "any_win": True, "position": "XX./OOX/.XX X"}), "a1")[0]
    assert (sample["outcome"], sample["position"]) == ("passed", "XX./OOX/XXX O")


def test_a_choice_problem_is_answered_with_one_option_button():
    env = attempt(CHOICE, option_labels=("A", "B", "X", "Y"))
    scene = env.contents()
    assert scene.cursor is None and scene.prompt == "black to move: which move?"
    assert scene.marks == (("cell", ("a1",), "A"), ("cell", ("c3",), "B"), ("cell", ("c1",), "X"))
    assert press(env, "select")["events"] == "ignored"
    assert press(env, "option4")["events"] == "ignored"     # three candidates only
    sample = press(env, "option2")
    assert (sample["outcome"], sample["chosen"], sample["rt_ticks"]) == ("passed", "c3", 6)
    assert sample["position"] == "XX./OO./... X"            # a choice plays no move
    wrong = press(attempt(CHOICE), "option1")
    assert (wrong["outcome"], wrong["reason"], wrong["chosen"]) == ("failed", "wrong_choice",
                                                                    "a1")


def test_a_judge_problem_is_answered_yes_or_no_with_the_two_first_options():
    env = attempt(JUDGE)
    scene = env.contents()
    assert scene.prompt == "Can black win with one move?" and scene.pointed == ("c3",)
    assert [(option.button, option.text) for option in scene.options] == [("1", "yes"),
                                                                         ("2", "no")]
    assert press(env, "option3")["events"] == "ignored"
    sample = press(env, "option1")
    assert (sample["outcome"], sample["chosen"]) == ("passed", "yes")
    sample = press(attempt(JUDGE), "option2")
    assert (sample["outcome"], sample["reason"], sample["chosen"]) == ("failed", "wrong_answer",
                                                                       "no")
    swapped = attempt(JUDGE, yes_option=2)
    assert [option.text for option in swapped.contents().options] == ["no", "yes"]
    assert press(swapped, "option2")["outcome"] == "passed"


def test_a_locate_problem_is_passed_by_selecting_its_target_with_the_cursor():
    env = attempt(LOCATE)
    scene = env.contents()
    assert (scene.cursor, scene.pointed, scene.prompt) == ("b2", ("c1",), "go to the mark")
    assert press(env, "next")["events"] == ""               # nothing to cycle through
    assert [press(env, name)["cursor"] for name in ("right", "down")] == ["c2", "c1"]
    sample = press(env, "select")
    assert (sample["outcome"], sample["chosen"], sample["position"]) == (
        "passed", "c1", ".../.../... X")
    wrong = press(attempt(LOCATE), "select")
    assert (wrong["outcome"], wrong["reason"], wrong["chosen"]) == ("failed", "wrong_target",
                                                                    "b2")
    again = attempt(LOCATE, on_wrong="retry")
    assert press(again, "select")["outcome"] == ""
    assert answer(again, "c1")[0]["outcome"] == "passed"


# ---- time and feedback -------------------------------------------------------------------


def test_an_attempt_not_answered_in_time_is_failed_as_too_late():
    env = make("TicTacToe-v0", problems=[CHOICE], fps=10, response_seconds=0.5,
               feedback_seconds=0.2)
    env.reset(seed=0)
    phases = [wait(env)["phase"] for _ in range(5)]
    assert phases == ["response"] * 4 + ["feedback"]
    sample = env.sample()
    assert (sample["outcome"], sample["reason"], sample["rt_ticks"]) == ("failed", "timeout", -1)
    assert env.contents().banner == "too late"


def test_an_answer_on_the_last_tick_of_the_window_still_counts():
    env = make("TicTacToe-v0", problems=[CHOICE], fps=10, response_seconds=0.5)
    env.reset(seed=0)
    wait(env, 4)
    action = IDLE.copy()
    action[9] = 1                                           # option 2, on the fifth tick
    env.step(action)
    assert (env.sample()["outcome"], env.sample()["rt_ticks"]) == ("passed", 5)


def test_a_problems_own_time_limit_comes_before_the_envs():
    env = make("TicTacToe-v0", problems=[{**CHOICE, "time_limit": 0.2}], fps=10,
               response_seconds=5)
    env.reset(seed=0)
    assert [wait(env)["outcome"] for _ in range(2)] == ["", "failed"]


def test_each_response_window_of_a_line_has_the_whole_limit():
    env = attempt(FORK, fps=10, response_seconds=1.0, reply_seconds=0.1)
    wait(env, 2)
    assert answer(env, "c3")[0]["tick"] == 8                # most of the first window is used
    wait_for(env, "response")
    assert wait(env, 8)["phase"] == "response"              # 8 more ticks: a window of its own
    assert wait(env, 2)["reason"] == "timeout"


def test_a_press_during_the_preview_is_early_and_answers_nothing():
    env = make("TicTacToe-v0", problems=[CHOICE], fps=10, preview_seconds=0.5)
    env.reset(seed=0)
    env.step(IDLE)
    action = IDLE.copy()
    action[9] = 1
    env.step(action)
    assert (env.sample()["early_presses"], env.sample()["outcome"]) == (1, "")
    assert env.contents().marks == ()                       # the candidates are not shown yet
    wait_for(env, "response")
    assert len(env.contents().marks) == 3


def test_the_feedback_shows_the_outcome_the_solution_too_or_nothing():
    for feedback, banner, marks in (("outcome", "wrong", 3), ("solution", "wrong", 1),
                                    ("none", "", 3)):
        env = attempt(CHOICE, feedback=feedback)
        press(env, "option1")
        scene = env.contents()
        assert (scene.banner, len(scene.marks)) == (banner, marks)
    env = attempt(CHOICE, feedback="solution")
    press(env, "option1")
    assert env.contents().marks == (("cell", ("c3",), "2"),)
    env = attempt(WIN, feedback="solution")
    answer(env, "a1")
    assert env.contents().marks == (("cell", ("c3",), ""),)
    env = attempt(JUDGE, feedback="solution")
    press(env, "option2")
    assert env.contents().banner == "wrong: yes"


def test_with_no_feedback_time_the_episode_ends_on_the_tick_of_the_answer():
    env = attempt(CHOICE, feedback_seconds=0.0)
    action = IDLE.copy()
    action[9] = 1
    _, reward, terminated, _, info = env.step(action)
    assert (reward, terminated, info["phase"], info["outcome"]) == (1.0, True, "done", "passed")


def ticks_of(env, option: int | None, at: int = 0) -> list[str]:
    """The phase of every tick of an attempt in which option button ``option`` is pressed
    on tick ``at`` of the response window, or nothing is."""
    env.reset(seed=0)
    phases, answered = [], 0
    for _ in range(1000):
        action = IDLE.copy()
        if env.sample()["phase"] == "response":
            if option is not None and answered == at:
                action[7 + option] = 1
            answered += 1
        _, _, terminated, _, info = env.step(action)
        phases.append(info["phase"])
        if terminated:
            return phases
    raise AssertionError("the attempt does not end")


def test_with_attempt_seconds_an_attempt_lasts_as_long_whenever_it_is_answered():
    def env(**arguments):
        return make("TicTacToe-v0", problems=[CHOICE], fps=10, fixation_seconds=0.3,
                    response_seconds=1.0, feedback_seconds=0.2, **arguments)

    timed = env(attempt_seconds=1.5)
    at_once, late = ticks_of(timed, 2, at=1), ticks_of(timed, 2, at=8)
    wrong, nothing = ticks_of(timed, 1, at=3), ticks_of(timed, None)
    for phases in (at_once, late, wrong, nothing):
        assert len(phases) == 3 + 15 and phases[-1] == "done"       # the cross, then 1.5 s
        assert phases[-2] == "rest"
    assert at_once.count("rest") > late.count("rest") > nothing.count("rest") == 3
    assert nothing.count("response") == 10 and nothing.count("feedback") == 2
    free = env()                                    # without it, the answer ends the attempt
    assert len(ticks_of(free, 2, at=1)) < len(ticks_of(free, 2, at=8)) < len(ticks_of(free, None))
    assert "rest" not in ticks_of(free, None)


def test_an_attempt_time_that_a_problem_can_outlast_is_refused():
    def env(problems, **arguments):
        return make("TicTacToe-v0", problems=problems, **arguments)

    with pytest.raises(ValueError, match=r"attempt_seconds 1.1: problem 'choice' can take "
                                         r"1.2 s \(its preview, 0 moves of the script, 1 "
                                         r"answers of 1 s and the feedback\)"):
        env([CHOICE], response_seconds=1.0, feedback_seconds=0.2, attempt_seconds=1.1)
    env([CHOICE], response_seconds=1.0, feedback_seconds=0.2, attempt_seconds=1.2)
    # A setup move and a line of three: two moves of the script, two answers.
    longer = [AFTER_A_MOVE, FORK]
    with pytest.raises(ValueError, match="problem 'fork' can take 2.4 s .* 1 moves of the "
                                         "script, 2 answers of 1 s"):
        env(longer, response_seconds=1.0, reply_seconds=0.2, feedback_seconds=0.2,
            attempt_seconds=2.3)
    env(longer, response_seconds=1.0, reply_seconds=0.2, feedback_seconds=0.2,
        attempt_seconds=2.4)
    with pytest.raises(ValueError, match="attempt_seconds needs a time to answer in"):
        env([CHOICE], attempt_seconds=5.0)
    timed = {**CHOICE, "time_limit": 3.0}           # a problem's own limit counts
    with pytest.raises(ValueError, match="problem 'choice' can take 4 s"):
        env([timed], feedback_seconds=1.0, attempt_seconds=3.5)
    env([timed], feedback_seconds=1.0, attempt_seconds=4.0)


def test_the_rest_of_an_attempts_time_shows_the_cross_and_takes_no_answer():
    env = attempt(CHOICE, attempt_seconds=2.0, response_seconds=1.5, feedback_seconds=0.0)
    press(env, "option2")
    assert (env.sample()["phase"], env.sample()["outcome"]) == ("rest", "passed")
    assert env.contents().overlay == "fixation" and env.answers() == []
    before = env.sample()["outcome"]
    press(env, "option1")                           # a press now changes nothing
    assert env.sample()["outcome"] == before and env.sample()["early_presses"] >= 0
    assert env.provenance()["ticks"]["attempt"] == 120
    with pytest.raises(ValueError, match="attempt_seconds is for problems"):
        make("TicTacToe-v0", attempt_seconds=2.0)
    with pytest.raises(ValueError, match="attempt_seconds -1"):
        make("TicTacToe-v0", problems=[CHOICE], attempt_seconds=-1)


# ---- what is logged, and agents ----------------------------------------------------------


def test_a_sample_names_the_problem_its_format_and_the_step_of_its_line():
    env = attempt(FORK)
    sample = env.sample()
    assert (sample["problem"], sample["format"], sample["step"], sample["chosen"]) == (
        "inline/fork", "play", 0, "")
    game = make("TicTacToe-v0")
    game.reset(seed=0)
    assert (game.sample()["problem"], game.sample()["format"]) == ("", "game")


def test_provenance_names_the_pack_its_hash_and_its_order():
    env = make("TicTacToe-v0", problems="tictactoe", order="shuffle", response_seconds=10,
               preview_seconds=0.5, feedback="solution", on_wrong="retry", yes_option=2)
    provenance = env.provenance()
    assert json.loads(json.dumps(provenance)) == provenance
    problems = provenance["problems"]
    assert (problems["pack"], problems["count"], problems["order"]) == ("tictactoe", 108,
                                                                        "shuffle")
    assert problems["sha256"] == env.pack.sha256 and problems["header"]["licence"] == "CC0-1.0"
    assert provenance["ticks"]["response"] == 600 and provenance["ticks"]["preview"] == 30
    assert (provenance["feedback"], provenance["on_wrong"], provenance["yes_option"]) == (
        "solution", "retry", 2)
    assert make("TicTacToe-v0").provenance()["problems"] is None


def test_an_agent_answers_every_format_through_the_buttons():
    env = MoveActions(make("TicTacToe-v0", problems=ALL, fixation_seconds=0.1,
                           preview_seconds=0.1, reply_seconds=0.05, feedback_seconds=0.05))
    for seed, entry in enumerate(ALL):
        _, info = env.reset(seed=seed)
        assert info["problem"] == f"inline/{entry['id']}" and info["answers"]
        assert bool(info["legal_moves"]) == (entry.get("format", "play") == "play")
        terminated, total = False, 0.0
        while not terminated:
            _, reward, terminated, _, info = env.step(env.unwrapped.solution())
            total += reward
        assert (info["outcome"], total) == ("passed", 1.0)
    env.reset(seed=3)
    with pytest.raises(ValueError, match="no answer to this problem"):
        env.step("b2")
    game = make("TicTacToe-v0")
    game.reset(seed=0)
    with pytest.raises(ValueError, match="no problem asks"):
        game.solution()                                     # a game has no solution


def test_a_state_of_another_pack_is_refused():
    env, other = attempt(WIN), attempt(CHOICE)
    with pytest.raises(ValueError, match="not a state of this env"):
        env.set_state(other.get_state())
    env.set_state(env.get_state())


@pytest.mark.parametrize("arguments, message", [
    ({"problems": "nope"}, "neither a pack"), ({"order": "random"}, "order"),
    ({"feedback": "all"}, "feedback"), ({"on_wrong": "stop"}, "on_wrong"),
    ({"yes_option": 3}, "yes_option"), ({"yes_option": True}, "yes_option"),
    ({"response_seconds": -1}, "response_seconds"), ({"preview_seconds": "1"}, "preview_seconds"),
    ({"problems": [{"id": "x", "position": "bad", "line": ["a1"]}]}, "no state of kinarow")])
def test_an_argument_of_the_problems_out_of_range_is_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        make("TicTacToe-v0", **{"problems": ALL, **arguments})
